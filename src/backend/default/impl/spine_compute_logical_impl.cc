// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_binary_broadcast_schedule.h"
#include "backend/default/impl/spine_physical_row_schedule.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/impl/spine_pointwise_tcm.h"
#include "backend/default/operator_item.h"
#include "core/pointwise_ops.h"
#include "spe_kernel_artifacts.h"

namespace spacemit::operator_impl {
namespace {
namespace ext = mlir::speir::spekernel_ext;

class SpineLogicalUnaryDispatch final : public ComputeDispatch {
  public:
    SpineLogicalUnaryDispatch(const OperatorItem & item, const NativeKernelOptions & options, ext::spe_logical_op op) :
        function_(detail::SelectLogicalUnary2D(options.arch, op)),
        staging_(core::dtype::kUInt8, options) {
        SPINE_EXPECT(function_, "Default logical unary kernel unavailable: {}", item.OpType());
    }

    std::string_view Name() const override { return "logical_unary"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        ValidateDataSlots(item, 1);
        SPINE_EXPECT(inputs.size() == 1 && inputs[0].shape == output.shape, "Default logical geometry mismatch");
        TensorBytes(inputs[0]);
        TensorBytes(output);
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        rows_.Schedule(input_layout_, output_layout_);
        staging_.Schedule(options);
        count_   = detail::Product(output.shape);
        workers_ = options.workers;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(workspace);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        const int64_t begin = detail::PartitionStart(count_, worker_id, worker_num);
        const int64_t end   = detail::PartitionStart(count_, worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        void * input  = detail::BufferData(inputs[0]);
        void * output = detail::BufferData(outputs[0]);
        SPINE_EXPECT(input && output, "missing Default logical unary binding");
        if (!bindings_validated_) {
            detail::ValidateElementwiseAlias(input, input_layout_, output, output_layout_, core::dtype::kBool);
        }
        for (auto pos = begin; pos < end;) {
            const auto rectangle = rows_.Slice(input_layout_, output_layout_, pos, end);
            staging_.ComputeUnary(function_, rectangle, input, output, context);
            pos += rectangle.Count();
        }
    }

  private:
    const detail::LogicalUnary2DFunction function_;

    TensorLayout                input_layout_, output_layout_;
    detail::PhysicalRowSchedule rows_;
    detail::PointwiseTcmStaging staging_;
    int64_t                     count_{ 0 }, workers_{ 1 };
};

class SpineLogicalBinaryDispatch final : public ComputeDispatch {
  public:
    SpineLogicalBinaryDispatch(const OperatorItem & item, const NativeKernelOptions & options, ext::spe_logical_op op) :
        function_(detail::SelectLogicalBinary2D(options.arch, op)),
        staging_(core::dtype::kUInt8, options) {
        SPINE_EXPECT(function_, "Default logical binary kernel unavailable: {}", item.OpType());
    }

    std::string_view Name() const override { return "logical_binary"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        ValidateDataSlots(item, 2);
        SPINE_EXPECT(inputs.size() == 2, "Default logical geometry mismatch");
        TensorBytes(inputs[0]);
        TensorBytes(inputs[1]);
        TensorBytes(output);
        lhs_layout_    = detail::Layout(inputs[0]);
        rhs_layout_    = detail::Layout(inputs[1]);
        output_layout_ = detail::Layout(output);
        schedule_.ScheduleTensors(inputs[0], inputs[1], output);
        staging_.Schedule(options);
        workers_ = options.workers;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(workspace);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        int64_t       begin = detail::PartitionStart(schedule_.Count(), worker_id, worker_num);
        const int64_t end   = detail::PartitionStart(schedule_.Count(), worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        void * lhs    = detail::BufferData(inputs[0]);
        void * rhs    = detail::BufferData(inputs[1]);
        void * output = detail::BufferData(outputs[0]);
        SPINE_EXPECT(lhs && rhs && output, "missing Default logical binary binding");
        if (!bindings_validated_) {
            detail::ValidateElementwiseAlias(lhs, lhs_layout_, output, output_layout_, core::dtype::kBool);
            detail::ValidateElementwiseAlias(rhs, rhs_layout_, output, output_layout_, core::dtype::kBool);
        }
        while (begin < end) {
            const auto rectangle = schedule_.Slice(begin, end);
            staging_.ComputeBinary(function_, rectangle, lhs, rhs, output, context);
            begin += rectangle.rows * rectangle.cols;
        }
    }

  private:
    const detail::LogicalBinary2DFunction function_;

    TensorLayout                    lhs_layout_, rhs_layout_, output_layout_;
    detail::BinaryBroadcastSchedule schedule_;
    detail::PointwiseTcmStaging     staging_;
    int64_t                         workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateLogicalDispatch(const OperatorItem &                 item,
                                                       const std::vector<SpineTensorInfo> & inputs,
                                                       const SpineTensorInfo &              output,
                                                       const NativeKernelOptions &          options) {
    const auto * descriptor = core::FindPointwise(item.OpType());
    SPINE_EXPECT(descriptor && descriptor->family == core::PointwiseFamily::kLogical,
                 "unsupported Default logical operation: {}", item.OpType());
    ValidateDataSlots(item, descriptor->data_arity);
    SPINE_EXPECT(inputs.size() == descriptor->data_arity && inputs[0].dtype == output.dtype &&
                     (inputs.size() == 1 || inputs[1].dtype == output.dtype) && output.dtype == core::dtype::kBool,
                 "Default logical operand type mismatch");
    const auto op = static_cast<ext::spe_logical_op>(cinn::backends::SpeKernelLogicalOpId(item.OpType()));
    if (descriptor->data_arity == 1) {
        return std::make_unique<SpineLogicalUnaryDispatch>(item, options, op);
    }
    return std::make_unique<SpineLogicalBinaryDispatch>(item, options, op);
}
}  // namespace spacemit::operator_impl
