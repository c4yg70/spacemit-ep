// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_nary_broadcast_schedule.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/operator_item.h"

#include <vector>

namespace spacemit::operator_impl {
namespace {

class SpineNaryDispatch final : public ComputeDispatch {
  public:
    SpineNaryDispatch(const OperatorItem &                 item,
                      const std::vector<SpineTensorInfo> & inputs,
                      const SpineTensorInfo &              output,
                      const NativeKernelOptions &          options) :
        dtype_(output.dtype),
        bytes_(core::DTypeBytes(dtype_)),
        num_inputs_(inputs.size()),
        function_(detail::SelectNary2D(options.arch, dtype_, detail::NaryOperation(item.OpType()))) {
        SPINE_EXPECT(num_inputs_ >= 1, "Default n-ary requires at least one operand");
        for (size_t i = 0; i < num_inputs_; ++i) {
            SPINE_EXPECT(item.HasInput(i), "Default n-ary has an absent operand at slot {}", i);
            SPINE_EXPECT(inputs[i].dtype == dtype_, "Default n-ary operand dtype mismatch at slot {}", i);
        }
        if (!function_) {
            SPINE_THROW_INVALID_ARGUMENT("Default n-ary kernel unavailable: {}", item.OpType());
        }
    }

    std::string_view Name() const override { return "nary"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == num_inputs_, "Default n-ary operand count changed across redispatch");
        for (size_t i = 0; i < num_inputs_; ++i) {
            SPINE_EXPECT(item.HasInput(i), "Default n-ary has an absent operand at slot {}", i);
            SPINE_EXPECT(inputs[i].dtype == dtype_, "Default n-ary operand dtype mismatch at slot {}", i);
            TensorBytes(inputs[i]);
        }
        SPINE_EXPECT(output.dtype == dtype_, "Default n-ary output dtype mismatch");
        TensorBytes(output);
        workers_       = options.workers;
        output_layout_ = detail::Layout(output);
        input_layouts_.clear();
        input_layouts_.reserve(num_inputs_);
        for (const auto & spec : inputs) {
            input_layouts_.push_back(detail::Layout(spec));
        }
        schedule_.ScheduleTensors(inputs, output);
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
        int64_t begin = detail::PartitionStart(schedule_.Count(), worker_id, worker_num);
        int64_t end   = detail::PartitionStart(schedule_.Count(), worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        void * output = detail::BufferData(outputs[0]);
        if (!output) {
            SPINE_THROW_INVALID_ARGUMENT("missing native n-ary output binding");
        }
        std::vector<void *> in_ptrs(num_inputs_);
        for (size_t i = 0; i < num_inputs_; ++i) {
            void * ptr = detail::BufferData(inputs[i]);
            if (!ptr) {
                SPINE_THROW_INVALID_ARGUMENT("missing native n-ary input binding at slot {}", i);
            }
            in_ptrs[i] = ptr;
            if (!bindings_validated_) {
                detail::ValidateElementwiseAlias(ptr, input_layouts_[i], output, output_layout_, dtype_);
            }
        }

        detail::NaryBroadcastSchedule::SliceResult slice;
        slice.in_offsets.resize(num_inputs_);
        slice.in_pitches.resize(num_inputs_);
        slice.in_rows.resize(num_inputs_);
        slice.in_cols.resize(num_inputs_);

        while (begin < end) {
            schedule_.Slice(begin, end, slice);
            for (size_t i = 0; i < num_inputs_; ++i) {
                slice.in_offsets[i] *= bytes_;
                slice.in_pitches[i] *= bytes_;
            }
            function_(in_ptrs.data(), slice.in_offsets.data(), slice.in_pitches.data(), slice.in_rows.data(),
                      slice.in_cols.data(), static_cast<int64_t>(num_inputs_), output, slice.output_offset * bytes_,
                      slice.output_pitch * bytes_, slice.rows, slice.cols);
            begin += slice.rows * slice.cols;
        }
    }

  private:
    const DLDataType             dtype_;
    const int64_t                bytes_;
    const size_t                 num_inputs_;
    const detail::Nary2DFunction function_;

    TensorLayout                  output_layout_;
    std::vector<TensorLayout>     input_layouts_;
    detail::NaryBroadcastSchedule schedule_;
    int64_t                       workers_{ 1 };
};

}  // namespace

std::unique_ptr<ComputeDispatch> CreateNaryDispatch(const OperatorItem &                 item,
                                                    const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) {
    return std::make_unique<SpineNaryDispatch>(item, inputs, output, options);
}

}  // namespace spacemit::operator_impl
