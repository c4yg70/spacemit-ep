// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "core/cpu_utils.h"
#include "paddle/common/pad_geometry.h"

namespace spacemit::operator_impl {
namespace {

int64_t PadSource(const common::PadAxis & axis, int64_t index, common::PadMode mode) {
    const auto relative = index - axis.prefix;
    if (relative >= 0 && relative < axis.retained) {
        return axis.crop + relative;
    }
    if (mode == common::PadMode::kConstant) {
        return -1;
    }
    if (mode == common::PadMode::kEdge) {
        return axis.crop + std::clamp(relative, int64_t{ 0 }, axis.retained - 1);
    }
    return axis.crop + (relative < 0 ? -relative : axis.retained - 2 - (relative - axis.retained));
}

class SpinePadDispatch final : public ComputeDispatch {
  public:
    SpinePadDispatch(const OperatorItem & item, DLDataType dtype) :
        dtype_(dtype),
        mode_(common::ParsePadMode(item.GetStringAttribute("mode", "constant"))),
        paddings_(item.GetIntsAttribute("paddings")) {
        if (mode_ != common::PadMode::kConstant) {
            return;
        }
        if (item.HasAttribute("pad_value_bits")) {
            const auto bits = item.GetIntAttribute("pad_value_bits");
            SPINE_EXPECT(!item.HasAttribute("pad_value") && bits >= 0 &&
                             ((dtype_ == core::dtype::kFloat32 && bits <= UINT32_MAX) ||
                              (dtype_ == core::dtype::kFloat16 && bits <= UINT16_MAX)),
                         "Pad requires one valid floating-point fill encoding");
            if (dtype_ == core::dtype::kFloat32) {
                SetFill(static_cast<uint32_t>(bits));
            } else {
                SetFill(static_cast<uint16_t>(bits));
            }
        } else if (dtype_ == core::dtype::kFloat32) {
            SetFill(item.GetFloatAttribute("pad_value", 0.f));
        } else if (dtype_ == core::dtype::kFloat16) {
            SetFill(static_cast<_spe_fp16_>(item.GetFloatAttribute("pad_value", 0.f)));
        } else if (dtype_ == core::dtype::kInt64) {
            SetFill(item.GetIntAttribute("pad_value", 0));
        } else if (dtype_ == core::dtype::kInt32) {
            SetFill(static_cast<int32_t>(item.GetIntAttribute("pad_value", 0)));
        } else if (dtype_ == core::dtype::kInt8) {
            SetFill(static_cast<int8_t>(item.GetIntAttribute("pad_value", 0)));
        } else if (dtype_ == core::dtype::kBool) {
            SetFill(static_cast<uint8_t>(item.GetBoolAttribute("pad_value", false)));
        } else {
            SPINE_EXPECT(dtype_ == core::dtype::kUInt8, "Pad fill dtype is unsupported");
            SetFill(static_cast<uint8_t>(item.GetIntAttribute("pad_value", 0)));
        }
    }

    std::string_view Name() const override { return "pad"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == 1 && item.HasInput(0) && inputs[0].dtype == dtype_ && output.dtype == dtype_,
                     "Pad requires one tensor with the same input and output dtype");
        const auto rank = inputs[0].shape.size();
        SPINE_EXPECT(rank && output.shape.size() == rank && paddings_.size() == 2 * rank, "Pad rank mismatch");
        axes_.resize(rank);
        for (size_t d = 0; d < rank; ++d) {
            SPINE_EXPECT(
                common::ResolvePadAxis(inputs[0].shape[d], paddings_[2 * d], paddings_[2 * d + 1], mode_, axes_[d]) &&
                    axes_[d].output == output.shape[d],
                "Pad result shape disagrees with its paddings");
        }
        source_      = detail::Layout(inputs[0]);
        destination_ = detail::Layout(output);
        workers_     = options.workers;
        if (mode_ == common::PadMode::kConstant) {
            fill_kernel_ = mlir::speir::spekernel::get_spe_fill_n_function(options.arch, destination_.element_bytes);
            SPINE_EXPECT(fill_kernel_, "Pad fill kernel is unavailable");
        }
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *,
             int64_t worker,
             int64_t workers,
             spert::Context *) const override {
        detail::ValidateWorker(worker, workers, workers_);
        auto       pos = detail::PartitionStart(destination_.count, worker, workers);
        const auto end = detail::PartitionStart(destination_.count, worker + 1, workers);
        if (pos == end) {
            return;
        }

        auto * input  = static_cast<const uint8_t *>(detail::BufferData(inputs[0]));
        auto * output = static_cast<uint8_t *>(detail::BufferData(outputs[0]));
        source_.ValidateBase(input);
        destination_.ValidateBase(output);
        SPINE_EXPECT(bindings_validated_ || !LayoutsOverlap(input, source_.span, output, destination_.span),
                     "Pad input and output must not overlap");

        const auto width = destination_.shape.back(), bytes = destination_.element_bytes;
        auto       fill = fill_;
        while (pos < end) {
            const auto column  = pos % width;
            auto       length  = std::min(end - pos, width - column);
            auto       row     = pos / width;
            int64_t    offset  = 0;
            bool       outside = false;
            for (size_t d = axes_.size() - 1; d-- > 0;) {
                const auto mapped = PadSource(axes_[d], row % destination_.shape[d], mode_);
                if (mapped < 0) {
                    outside = true;
                    break;
                }
                offset += mapped * source_.strides[d];
                row /= destination_.shape[d];
            }
            auto * target = output + destination_.Offset(pos);
            if (outside) {
                fill_kernel_(target, length, &fill);
            } else {
                const auto & axis     = axes_.back();
                const auto   mapped   = PadSource(axis, column, mode_);
                const auto   relative = column - axis.prefix;
                if (mapped < 0) {
                    if (relative < 0) {
                        length = std::min(length, -relative);
                    }
                    fill_kernel_(target, length, &fill);
                } else {
                    // Only the retained interior has increasing source coordinates.
                    length =
                        (relative >= 0 && relative < axis.retained) ? std::min(length, axis.retained - relative) : 1;
                    spe_memcpy(target, input + offset + mapped * bytes, length * bytes);
                }
            }
            pos += length;
        }
    }

  private:
    template <typename T> void SetFill(T value) { std::memcpy(&fill_, &value, sizeof(value)); }

    DLDataType                                      dtype_;
    common::PadMode                                 mode_;
    core::SpineDims                                 paddings_;
    std::vector<common::PadAxis>                    axes_;
    TensorLayout                                    source_, destination_;
    mlir::speir::spekernel::spe_fill_n_function_def fill_kernel_;
    uint64_t                                        fill_{ 0 };
    int64_t                                         workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreatePadDispatch(const OperatorItem & item,
                                                   const std::vector<SpineTensorInfo> &,
                                                   const SpineTensorInfo & output,
                                                   const NativeKernelOptions &) {
    return std::make_unique<SpinePadDispatch>(item, output.dtype);
}
}  // namespace spacemit::operator_impl
