// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"

namespace spacemit::operator_impl {
namespace ext       = mlir::speir::spekernel_ext;
namespace artifacts = cinn::backends;

namespace {
using GatherKernel = decltype(&ext::scalar::spe_gather<1, int32_t>);

template <size_t bytes, typename Index> GatherKernel SelectGather(uint64_t arch, artifacts::SpeKernelDType dtype) {
    const auto ns = artifacts::SelectSpeGatherNs(arch, bytes, static_cast<int>(dtype));
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
    if (ns.arch == artifacts::SpeKernelArch::kRvv) {
        return ext::rvv::spe_gather<bytes, Index>;
    }
#endif
    SPINE_EXPECT(ns.arch == artifacts::SpeKernelArch::kScalar, "GatherElements artifact unavailable");
    return ext::scalar::spe_gather<bytes, Index>;
}

template <typename Index> GatherKernel SelectWidth(uint64_t arch, int64_t bytes, artifacts::SpeKernelDType dtype) {
    switch (bytes) {
        case 1:
            return SelectGather<1, Index>(arch, dtype);
        case 2:
            return SelectGather<2, Index>(arch, dtype);
        case 4:
            return SelectGather<4, Index>(arch, dtype);
        case 8:
            return SelectGather<8, Index>(arch, dtype);
        default:
            SPINE_THROW_INVALID_ARGUMENT("GatherElements data width must be 1, 2, 4 or 8 bytes");
    }
}

class SpineGatherElementsDispatch final : public ComputeDispatch {
  public:
    SpineGatherElementsDispatch(const OperatorItem &                 item,
                                const std::vector<SpineTensorInfo> & inputs,
                                const SpineTensorInfo &              output,
                                const NativeKernelOptions &          options) :
        dtype_(output.dtype),
        index_dtype_(inputs.at(1).dtype),
        arch_(options.arch),
        raw_axis_(item.GetIntAttribute("axis", 0)),
        bytes_(core::DTypeBytes(dtype_)),
        index_bytes_(core::DTypeBytes(index_dtype_)) {
        SPINE_EXPECT(inputs.size() == 2 && item.HasInput(0) && item.HasInput(1),
                     "GatherElements requires data and index inputs");
        if (index_dtype_ == core::dtype::kInt32) {
            kernel_ = SelectWidth<int32_t>(arch_, bytes_, artifacts::SpeKernelDType::kInt32);
        } else if (index_dtype_ == core::dtype::kInt64) {
            kernel_ = SelectWidth<int64_t>(arch_, bytes_, artifacts::SpeKernelDType::kInt64);
        } else {
            SPINE_THROW_INVALID_ARGUMENT("GatherElements indices must be INT32 or INT64");
        }
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override { return "gather_elements"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        ValidateDataSlots(item, 2);
        SPINE_EXPECT(options.arch == arch_ && inputs.size() == 2 && inputs[0].dtype == dtype_ &&
                         output.dtype == dtype_ && inputs[1].dtype == index_dtype_ &&
                         item.GetIntAttribute("axis", 0) == raw_axis_,
                     "GatherElements redispatch must preserve its kernel tuple");
        for (const auto & input : inputs) {
            TensorBytes(input);
        }
        TensorBytes(output);
        const auto & data_shape  = inputs[0].shape;
        const auto & index_shape = inputs[1].shape;
        rank_                    = static_cast<int64_t>(data_shape.size());
        SPINE_EXPECT(rank_ >= 1 && static_cast<int64_t>(index_shape.size()) == rank_ && output.shape == index_shape,
                     "GatherElements requires rank >= 1 and matching index/output shapes");
        axis_ = raw_axis_ < 0 ? raw_axis_ + rank_ : raw_axis_;
        SPINE_EXPECT(axis_ >= 0 && axis_ < rank_, "GatherElements axis out of range");

        input_layout_  = detail::Layout(inputs[0]);
        index_layout_  = detail::Layout(inputs[1]);
        output_layout_ = detail::Layout(output);
        count_         = output_layout_.count;
        axis_extent_   = data_shape[axis_];
        last_dim_      = index_shape[rank_ - 1];
        SPINE_EXPECT(input_layout_.strides[axis_] % bytes_ == 0 && input_layout_.strides[rank_ - 1] % bytes_ == 0 &&
                         index_layout_.strides[rank_ - 1] % index_bytes_ == 0 &&
                         output_layout_.strides[rank_ - 1] % bytes_ == 0,
                     "GatherElements requires element-aligned strides");
        axis_pitch_  = input_layout_.strides[axis_] / bytes_;
        data_step_   = axis_ == rank_ - 1 ? 0 : input_layout_.strides[rank_ - 1] / bytes_;
        index_step_  = index_layout_.strides[rank_ - 1] / index_bytes_;
        output_step_ = output_layout_.strides[rank_ - 1] / bytes_;
        SPINE_EXPECT(last_dim_ <= 1 || output_step_ != 0, "GatherElements output lanes must be disjoint");

        if (count_ > 0) {
            SPINE_EXPECT(axis_extent_ > 0, "GatherElements requires positive axis extent for nonempty output");
            for (int64_t d = 0; d < rank_; ++d) {
                if (d != axis_) {
                    SPINE_EXPECT(index_shape[d] <= data_shape[d],
                                 "GatherElements non-axis index extent exceeds data extent");
                }
            }
            if (item.IsConstantInput(1)) {
                const auto * data = static_cast<const uint8_t *>(item.GetInput(1).data);
                SPINE_EXPECT(data, "GatherElements constant indices are unavailable");
                for (int64_t i = 0; i < count_; ++i) {
                    const auto *  ptr   = data + index_layout_.Offset(i);
                    const int64_t index = index_dtype_ == core::dtype::kInt64 ?
                                              *reinterpret_cast<const int64_t *>(ptr) :
                                              *reinterpret_cast<const int32_t *>(ptr);
                    SPINE_EXPECT(index >= -axis_extent_ && index < axis_extent_, "GatherElements index out of bounds");
                }
            }
        }
        workers_ = options.workers;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(workspace);
        UNUSED_PARAMETER(context);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        auto       pos = detail::PartitionStart(count_, worker_id, worker_num);
        const auto end = detail::PartitionStart(count_, worker_id + 1, worker_num);
        if (pos == end) {
            return;
        }
        const auto * data    = static_cast<const uint8_t *>(detail::BufferData(inputs[0]));
        const auto * indices = static_cast<const uint8_t *>(detail::BufferData(inputs[1]));
        auto *       output  = static_cast<uint8_t *>(detail::BufferData(outputs[0]));
        SPINE_EXPECT(data && indices && output, "missing GatherElements binding");
        if (!bindings_validated_) {
            input_layout_.ValidateBase(data);
            index_layout_.ValidateBase(indices);
            output_layout_.ValidateBase(output);
            SPINE_EXPECT(!LayoutsOverlap(data, input_layout_.span, output, output_layout_.span) &&
                             !LayoutsOverlap(indices, index_layout_.span, output, output_layout_.span),
                         "GatherElements requires distinct output storage");
        }
        while (pos < end) {
            int64_t       rem = pos;
            const int64_t col = rem % last_dim_;
            rem /= last_dim_;
            int64_t data_offset   = axis_ == rank_ - 1 ? 0 : col * input_layout_.strides[rank_ - 1];
            int64_t index_offset  = col * index_layout_.strides[rank_ - 1];
            int64_t output_offset = col * output_layout_.strides[rank_ - 1];
            for (int64_t d = rank_ - 2; d >= 0; --d) {
                const int64_t coord = rem % index_layout_.shape[d];
                rem /= index_layout_.shape[d];
                if (d != axis_) {
                    data_offset += coord * input_layout_.strides[d];
                }
                index_offset += coord * index_layout_.strides[d];
                output_offset += coord * output_layout_.strides[d];
            }
            const int64_t width = std::min(end - pos, last_dim_ - col);
            kernel_(data + data_offset, indices + index_offset, output + output_offset, axis_extent_, axis_pitch_,
                    data_step_, index_step_, output_step_, width);
            pos += width;
        }
    }

  private:
    TensorLayout     input_layout_, index_layout_, output_layout_;
    const DLDataType dtype_, index_dtype_;
    const uint64_t   arch_;
    const int64_t    raw_axis_;
    const int64_t    bytes_, index_bytes_;
    GatherKernel     kernel_{ nullptr };
    int64_t          rank_{ 0 }, axis_{ 0 }, axis_extent_{ 0 }, axis_pitch_{ 0 };
    int64_t          last_dim_{ 0 }, data_step_{ 0 }, index_step_{ 0 }, output_step_{ 0 };
    int64_t          count_{ 0 }, workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateGatherElementsDispatch(const OperatorItem &                 item,
                                                              const std::vector<SpineTensorInfo> & inputs,
                                                              const SpineTensorInfo &              output,
                                                              const NativeKernelOptions &          options) {
    return std::make_unique<SpineGatherElementsDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
