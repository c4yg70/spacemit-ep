// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/tensor_copy_utils.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
namespace {
class SpineSplitDispatch final : public ComputeDispatch {
  public:
    SpineSplitDispatch(const OperatorItem &                 item,
                       const std::vector<SpineTensorInfo> & inputs,
                       const std::vector<SpineTensorInfo> & outputs,
                       const NativeKernelOptions &          options) :
        bytes_(core::DTypeBytes(inputs.at(0).dtype)),
        axis_(detail::TensorAxis(item.GetIntAttribute("axis", 0), inputs[0].shape.size())),
        kernel_(detail::SelectTensorCopy(inputs[0].dtype, options.arch)),
        widths_(outputs.size()),
        offsets_(outputs.size()) {
        SPINE_EXPECT(inputs.size() == 1 && item.HasInput(0) && !outputs.empty(),
                     "Split requires data and at least one result; sections must be imported as attributes");
    }

    std::string_view Name() const override { return "split"; }

    void ReDispatch(const OperatorItem &,
                    const std::vector<SpineTensorInfo> & inputs,
                    const std::vector<SpineTensorInfo> & outputs,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        auto       shape  = inputs[0].shape;
        const auto extent = shape.at(axis_);
        TensorBytes(inputs[0]);
        outer_           = detail::Product(core::SpineDims(shape.begin(), shape.begin() + axis_));
        const auto inner = detail::Product(core::SpineDims(shape.begin() + axis_ + 1, shape.end()));
        input_pitch_     = detail::Multiply(detail::Multiply(extent, inner), bytes_);
        int64_t section  = 0;
        for (size_t i = 0; i < widths_.size(); ++i) {
            const auto & output = outputs[i];
            TensorBytes(output);
            shape[axis_] = output.shape.at(axis_);
            SPINE_EXPECT(output.shape == shape, "Split changes a nonsplit dimension");
            offsets_[i] = detail::Multiply(detail::Multiply(section, inner), bytes_);
            widths_[i]  = detail::Multiply(output.shape[axis_], inner);
            section     = detail::Add(section, output.shape[axis_]);
        }
        SPINE_EXPECT(section == extent, "Split sections do not cover the input axis");
        workers_      = options.workers;
        input_layout_ = detail::Layout(inputs[0]);
        output_layouts_.clear();
        for (const auto & output : outputs) {
            output_layouts_.push_back(detail::Layout(output));
        }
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
    TensorLayout                                            input_layout_;
    std::vector<TensorLayout>                               output_layouts_;
    const int64_t                                           bytes_, axis_;
    int64_t                                                 outer_{ 0 }, input_pitch_{ 0 }, workers_{ 1 };
    const mlir::speir::spekernel::spe_memcpy2d_function_def kernel_;
    core::SpineDims                                         widths_, offsets_;
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateSplitDispatch(const OperatorItem &                 item,
                                                     const std::vector<SpineTensorInfo> & inputs,
                                                     const std::vector<SpineTensorInfo> & outputs,
                                                     const NativeKernelOptions &          options) {
    for (const auto & output : outputs) {
        SPINE_EXPECT(output.dtype == inputs.at(0).dtype, "Split dtype mismatch");
    }
    return std::make_unique<SpineSplitDispatch>(item, inputs, outputs, options);
}
}  // namespace spacemit::operator_impl
