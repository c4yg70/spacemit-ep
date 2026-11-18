// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_physical_row_schedule.h"
#include "backend/default/impl/tensor_copy_utils.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
namespace {
class SpineConcatDispatch final : public ComputeDispatch {
  public:
    SpineConcatDispatch(const OperatorItem &            item,
                        const std::vector<TensorSpec> & inputs,
                        const TensorSpec &              output,
                        const NativeKernelOptions &     options) :
        dtype_(output.dtype),
        bytes_(core::SpineDTypeToBytes(dtype_)),
        axis_(detail::TensorAxis(item.GetIntAttribute("axis", 0), output.shape.size())),
        kernel_(detail::SelectTensorCopy(dtype_, options.arch)),
        widths_(inputs.size()),
        offsets_(inputs.size()) {
        SPINE_EXPECT(!inputs.empty(), "Concat requires data operands");
        for (size_t i = 0; i < inputs.size(); ++i) {
            SPINE_EXPECT(item.HasInput(i), "Concat has an absent operand");
        }
    }

    std::string_view Name() const override { return "concat"; }

    void ReDispatch(const OperatorItem &,
                    const std::vector<TensorSpec> & inputs,
                    const TensorSpec &              output,
                    const NativeKernelOptions &     options) override {
        detail::ValidateOptions(options);
        const auto & shape = output.shape;
        SPINE_EXPECT(output.dtype == dtype_ && axis_ < static_cast<int64_t>(shape.size()),
                     "Concat output metadata changed");
        TensorBytes(output);
        outer_             = detail::Product(core::SpineDims(shape.begin(), shape.begin() + axis_));
        const auto inner   = detail::Product(core::SpineDims(shape.begin() + axis_ + 1, shape.end()));
        int64_t    section = 0;
        for (size_t i = 0; i < widths_.size(); ++i) {
            const auto & input = inputs[i];
            SPINE_EXPECT(input.dtype == dtype_ && input.shape.size() == shape.size(),
                         "Concat input type/rank mismatch");
            TensorBytes(input);
            for (size_t d = 0; d < shape.size(); ++d) {
                SPINE_EXPECT(d == static_cast<size_t>(axis_) || input.shape[d] == shape[d],
                             "Concat nonaxis dimensions differ");
            }
            offsets_[i] = detail::Multiply(detail::Multiply(section, inner), bytes_);
            widths_[i]  = detail::Multiply(input.shape[axis_], inner);
            section     = detail::Add(section, input.shape[axis_]);
        }
        SPINE_EXPECT(section == shape[axis_], "Concat output axis does not match its inputs");
        workers_       = options.workers;
        output_layout_ = detail::Layout(output);
        input_layouts_.clear();
        destination_layouts_.clear();
        rows_.resize(inputs.size());
        physical_offsets_.resize(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            input_layouts_.push_back(detail::Layout(inputs[i]));
            destination_layouts_.emplace_back(inputs[i].shape, dtype_, output_layout_.strides.data());
            rows_[i].Schedule(input_layouts_[i], destination_layouts_[i]);
            physical_offsets_[i] = input_layouts_[i].count ? output_layout_.Offset(offsets_[i] / bytes_) : 0;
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
            auto       begin = detail::PartitionStart(count, worker_id, worker_num);
            const auto end   = detail::PartitionStart(count, worker_id + 1, worker_num);
            while (begin < end) {
                const auto rectangle = rows_[i].Slice(input_layouts_[i], destination_layouts_[i], begin, end);
                kernel_(detail::BufferData(inputs[i]), rectangle.input_offset, rectangle.input_pitch,
                        detail::BufferData(outputs[0]), physical_offsets_[i] + rectangle.output_offset,
                        rectangle.output_pitch, rectangle.rows, rectangle.columns);
                begin += rectangle.Count();
            }
        }
    }

  private:
    TensorLayout                                      output_layout_;
    std::vector<TensorLayout>                         input_layouts_, destination_layouts_;
    std::vector<detail::PhysicalRowSchedule>          rows_;
    core::SpineDims                                   physical_offsets_;
    core::SpineDType                                  dtype_;
    int64_t                                           bytes_, axis_, outer_{ 0 }, workers_{ 1 };
    mlir::speir::spekernel::spe_memcpy2d_function_def kernel_;
    core::SpineDims                                   widths_, offsets_;
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateConcatDispatch(const OperatorItem &            item,
                                                      const std::vector<TensorSpec> & inputs,
                                                      const TensorSpec &              output,
                                                      const NativeKernelOptions &     options) {
    return std::make_unique<SpineConcatDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
