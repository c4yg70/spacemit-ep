// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/tensor_copy_utils.h"
#include "backend/default/operator_item.h"
#include "paddle/common/slice_geometry.h"

namespace spacemit::operator_impl {
namespace {
class SpineSliceDispatch final : public ComputeDispatch {
  public:
    SpineSliceDispatch(const OperatorItem &            item,
                       const std::vector<TensorSpec> & inputs,
                       const TensorSpec &              output,
                       const NativeKernelOptions &     options) :
        dtype_(output.dtype),
        bytes_(core::SpineDTypeToBytes(dtype_)),
        axes_(item.GetIntsAttribute("axes")),
        starts_(item.GetIntsAttribute("starts")),
        ends_(item.GetIntsAttribute("ends")),
        steps_(item.GetIntsAttribute("strides")),
        kernel_(detail::SelectTensorCopy(dtype_, options.arch)) {
        SPINE_EXPECT(inputs.size() == 1 && item.HasInput(0), "Slice parameters must be imported as attributes");
        if (steps_.empty()) {
            steps_.assign(axes_.size(), 1);
        }
        SPINE_EXPECT(axes_.size() == starts_.size() && axes_.size() == ends_.size() && axes_.size() == steps_.size(),
                     "Slice parameter lengths differ");
        std::vector<bool> seen(inputs[0].shape.size());
        for (size_t i = 0; i < axes_.size(); ++i) {
            axes_[i] = detail::TensorAxis(axes_[i], seen.size());
            SPINE_EXPECT(!seen[axes_[i]] && steps_[i] != 0, "Slice requires unique axes and nonzero steps");
            seen[axes_[i]] = true;
        }
    }

    std::string_view Name() const override { return "slice"; }

    void ReDispatch(const OperatorItem &,
                    const std::vector<TensorSpec> & inputs,
                    const TensorSpec &              output,
                    const NativeKernelOptions &     options) override {
        detail::ValidateOptions(options);
        const auto & input = inputs[0];
        SPINE_EXPECT(input.dtype == dtype_ && output.dtype == dtype_ && input.shape.size() == output.shape.size(),
                     "Slice dtype/rank mismatch");
        TensorBytes(input);
        TensorBytes(output);
        auto expected = input.shape;
        starts_full_.assign(expected.size(), 0);
        steps_full_.assign(expected.size(), 1);
        for (size_t i = 0; i < axes_.size(); ++i) {
            const auto axis = axes_[i];
            SPINE_EXPECT(axis < static_cast<int64_t>(expected.size()), "Slice input rank changed");
            const auto range   = common::NormalizeSliceRange(input.shape[axis], starts_[i], ends_[i], steps_[i]);
            expected[axis]     = range.size;
            starts_full_[axis] = range.start;
            steps_full_[axis]  = steps_[i];
        }
        SPINE_EXPECT(expected == output.shape, "Slice result shape disagrees with its bounds");
        input_layout_  = detail::Layout(input);
        output_layout_ = detail::Layout(output);
        shape_         = output.shape;
        count_         = detail::Product(shape_);
        workers_       = options.workers;
        strides_.resize(shape_.size());
        int64_t pitch = 1;
        for (size_t d = shape_.size(); d-- > 0;) {
            strides_[d] = pitch;
            pitch       = detail::Multiply(pitch, input.shape[d]);
        }
        columns_ = 1;
        prefix_  = shape_.size();
        if (!count_) {
            return;
        }
        // Collapse a contiguous suffix, including its first partial dimension.
        // A strided innermost dimension becomes one-element rows.
        while (prefix_ && steps_full_[prefix_ - 1] == 1) {
            --prefix_;
            columns_ = detail::Multiply(columns_, shape_[prefix_]);
            if (starts_full_[prefix_] != 0 || shape_[prefix_] != input.shape[prefix_]) {
                break;
            }
        }
    }

    void Run(const std::vector<core::SpineMemref *> & inputs,
             std::vector<core::SpineMemref *> &       outputs,
             void *                                   workspace,
             int64_t                                  worker_id,
             int64_t                                  worker_num,
             spert::Context *                         context) const override {
        UNUSED_PARAMETER(workspace);
        UNUSED_PARAMETER(context);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        auto       begin = detail::PartitionStart(count_, worker_id, worker_num);
        const auto end   = detail::PartitionStart(count_, worker_id + 1, worker_num);
        if (!input_layout_.Compact() || !output_layout_.Compact()) {
            while (begin < end) {
                int64_t source = 0, remaining = begin;
                for (size_t d = shape_.size(); d-- > 0;) {
                    const auto coordinate = remaining % shape_[d];
                    remaining /= shape_[d];
                    source += (starts_full_[d] + coordinate * steps_full_[d]) * input_layout_.strides[d];
                }
                int64_t length = 1;
                if (!shape_.empty() && steps_full_.back() == 1) {
                    length = std::min(
                        { end - begin, shape_.back() - begin % shape_.back(), output_layout_.Run(begin, end) });
                }
                kernel_(detail::BufferData(inputs[0]), source, length * bytes_, detail::BufferData(outputs[0]),
                        output_layout_.Offset(begin), length * bytes_, 1, length);
                begin += length;
            }
            return;
        }
        while (begin < end) {
            const auto column = begin % columns_, width = std::min(columns_ - column, end - begin);
            int64_t    source = 0, remaining = begin;
            for (size_t d = shape_.size(); d-- > 0;) {
                const auto coordinate = remaining % shape_[d];
                remaining /= shape_[d];
                source += (starts_full_[d] + coordinate * steps_full_[d]) * strides_[d];
            }
            int64_t rows = 1, input_pitch = 0;
            if (prefix_ && column == 0 && width == columns_ && steps_full_[prefix_ - 1] > 0) {
                const auto axis = prefix_ - 1;
                rows            = std::min((end - begin) / columns_, shape_[axis] - (begin / columns_) % shape_[axis]);
                // If only one row fits, a huge legal step need not fit a byte pitch.
                if (rows > 1) {
                    input_pitch = steps_full_[axis] * strides_[axis] * bytes_;
                }
            }
            kernel_(detail::BufferData(inputs[0]), source * bytes_, input_pitch, detail::BufferData(outputs[0]),
                    begin * bytes_, columns_ * bytes_, rows, width);
            begin += rows * width;
        }
    }

  private:
    TensorLayout     input_layout_, output_layout_;
    core::SpineDType dtype_;
    int64_t          bytes_, count_{ 0 }, workers_{ 1 }, columns_{ 1 };
    size_t           prefix_{ 0 };
    core::SpineDims  axes_, starts_, ends_, steps_, starts_full_, steps_full_, shape_, strides_;
    mlir::speir::spekernel::spe_memcpy2d_function_def kernel_;
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateSliceDispatch(const OperatorItem &            item,
                                                     const std::vector<TensorSpec> & inputs,
                                                     const TensorSpec &              output,
                                                     const NativeKernelOptions &     options) {
    return std::make_unique<SpineSliceDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
