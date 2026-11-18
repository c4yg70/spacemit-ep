// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/tensor_copy_utils.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
namespace {
class SpineSplitDispatch final : public ComputeDispatch {
  public:
    SpineSplitDispatch(const OperatorItem &            item,
                       const std::vector<TensorSpec> & inputs,
                       const std::vector<TensorSpec> & outputs,
                       const NativeKernelOptions &     options) :
        dtype_(inputs.at(0).dtype),
        bytes_(core::SpineDTypeToBytes(dtype_)),
        axis_(detail::TensorAxis(item.GetIntAttribute("axis", 0), inputs[0].shape.size())),
        kernel_(detail::SelectTensorCopy(dtype_, options.arch)),
        widths_(outputs.size()),
        offsets_(outputs.size()) {
        SPINE_EXPECT(inputs.size() == 1 && item.HasInput(0) && !outputs.empty(),
                     "Split requires data and at least one result; sections must be imported as attributes");
    }

    std::string_view Name() const override { return "split"; }

    void ReDispatch(const OperatorItem &,
                    const std::vector<TensorSpec> & inputs,
                    const std::vector<TensorSpec> & outputs,
                    const NativeKernelOptions &     options) override {
        detail::ValidateOptions(options);
        const auto & shape = inputs[0].shape;
        SPINE_EXPECT(inputs[0].dtype == dtype_ && axis_ < static_cast<int64_t>(shape.size()),
                     "Split input metadata changed");
        TensorBytes(inputs[0]);
        outer_           = detail::Product(core::SpineDims(shape.begin(), shape.begin() + axis_));
        const auto inner = detail::Product(core::SpineDims(shape.begin() + axis_ + 1, shape.end()));
        input_pitch_     = detail::Multiply(detail::Multiply(shape[axis_], inner), bytes_);
        int64_t section  = 0;
        for (size_t i = 0; i < widths_.size(); ++i) {
            const auto & output = outputs[i];
            SPINE_EXPECT(output.dtype == dtype_ && output.shape.size() == shape.size(),
                         "Split result type/rank mismatch");
            TensorBytes(output);
            for (size_t d = 0; d < shape.size(); ++d) {
                SPINE_EXPECT(d == static_cast<size_t>(axis_) || output.shape[d] == shape[d],
                             "Split changes a nonsplit dimension");
            }
            offsets_[i] = detail::Multiply(detail::Multiply(section, inner), bytes_);
            widths_[i]  = detail::Multiply(output.shape[axis_], inner);
            section     = detail::Add(section, output.shape[axis_]);
        }
        SPINE_EXPECT(section == shape[axis_], "Split sections do not cover the input axis");
        workers_      = options.workers;
        input_layout_ = detail::Layout(inputs[0]);
        output_layouts_.clear();
        for (const auto & output : outputs) {
            output_layouts_.push_back(detail::Layout(output));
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
        for (size_t i = 0; i < widths_.size(); ++i) {
            const auto count = outer_ * widths_[i];
            if (!input_layout_.Compact() || !output_layouts_[i].Compact()) {
                auto       begin = detail::PartitionStart(count, worker_id, worker_num);
                const auto end   = detail::PartitionStart(count, worker_id + 1, worker_num);
                while (begin < end) {
                    const auto column = begin % widths_[i], row = begin / widths_[i];
                    const auto length = std::min(end - begin, widths_[i] - column);
                    detail::CopyPhysicalRange(detail::BufferData(inputs[0]), input_layout_,
                                              row * (input_pitch_ / bytes_) + offsets_[i] / bytes_ + column,
                                              detail::BufferData(outputs[i]), output_layouts_[i], begin, length);
                    begin += length;
                }
            } else {
                detail::CopyTensorRows(kernel_, detail::BufferData(inputs[0]), offsets_[i], input_pitch_,
                                       detail::BufferData(outputs[i]), 0, widths_[i] * bytes_, widths_[i], bytes_,
                                       detail::PartitionStart(count, worker_id, worker_num),
                                       detail::PartitionStart(count, worker_id + 1, worker_num));
            }
        }
    }

  private:
    TensorLayout                                      input_layout_;
    std::vector<TensorLayout>                         output_layouts_;
    core::SpineDType                                  dtype_;
    int64_t                                           bytes_, axis_, outer_{ 0 }, input_pitch_{ 0 }, workers_{ 1 };
    mlir::speir::spekernel::spe_memcpy2d_function_def kernel_;
    core::SpineDims                                   widths_, offsets_;
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateSplitDispatch(const OperatorItem &            item,
                                                     const std::vector<TensorSpec> & inputs,
                                                     const std::vector<TensorSpec> & outputs,
                                                     const NativeKernelOptions &     options) {
    return std::make_unique<SpineSplitDispatch>(item, inputs, outputs, options);
}
}  // namespace spacemit::operator_impl
