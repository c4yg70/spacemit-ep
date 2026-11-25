// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_binary_broadcast_schedule.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/impl/spine_pointwise_tcm.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
namespace {
namespace sk = mlir::speir::spekernel;

class SpineBinaryDispatch final : public ComputeDispatch {
  public:
    SpineBinaryDispatch(const std::string &         kind,
                        const SpineTensorInfo &     lhs,
                        const SpineTensorInfo &     rhs,
                        const SpineTensorInfo &     output,
                        const NativeKernelOptions & options) :
        kind_(kind),
        dtype_(output.dtype),
        arch_(options.arch),
        prelu_(kind == "pd_op.prelu") {
        sk::spe_binary_op op;
        if (kind_ == "pd_op.add") {
            op = sk::spe_binary_op::ADD;
        } else if (kind_ == "pd_op.multiply") {
            op = sk::spe_binary_op::MUL;
        } else if (kind_ == "pd_op.subtract") {
            op = sk::spe_binary_op::SUB;
        } else if (kind_ == "pd_op.divide") {
            op = sk::spe_binary_op::DIV;
        } else if (kind_ == "pd_op.pow") {
            op = sk::spe_binary_op::POW;
        } else if (prelu_) {
            op = sk::spe_binary_op::PReLU;
        } else {
            SPINE_THROW_INVALID_ARGUMENT("unsupported native binary operation: {}", kind_);
        }
        function_ = detail::SelectBinary2D(arch_, dtype_, op);
        Schedule(lhs, rhs, output, options);
    }

    std::string_view Name() const override { return "binary"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        ValidateBinaryGeometry(item, inputs, output);
        ValidateDataSlots(item, 2);
        if (inputs.size() < 2 || item.OpType() != kind_ || options.arch != arch_) {
            SPINE_THROW_INVALID_ARGUMENT("binary redispatch cannot change operation or kernel architecture");
        }
        Schedule(inputs[0], inputs[1], output, options);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(workspace);
        void * output = detail::BufferData(outputs[0]);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        int64_t begin = detail::PartitionStart(schedule_.Count(), worker_id, worker_num),
                end   = detail::PartitionStart(schedule_.Count(), worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        if (!detail::BufferData(inputs[0]) || !detail::BufferData(inputs[1]) || !output) {
            SPINE_THROW_INVALID_ARGUMENT("missing native binary binding");
        }
        if (!bindings_validated_) {
            detail::ValidateElementwiseAlias(detail::BufferData(inputs[0]), lhs_layout_, output, output_layout_,
                                             dtype_);
        }
        if (!bindings_validated_) {
            detail::ValidateElementwiseAlias(detail::BufferData(inputs[1]), rhs_layout_, output, output_layout_,
                                             dtype_);
        }
        while (begin < end) {
            const auto rectangle = schedule_.Slice(begin, end);
            const bool staged =
                staging_.RunBinary(rectangle, detail::BufferData(inputs[0]), detail::BufferData(inputs[1]), output,
                                   context, [&](void * lhs, void * rhs, void * result, int64_t count) {
                                       const auto pitch = count * bytes_;
                                       function_(lhs, 0, pitch, rhs, 0, pitch, result, 0, pitch, 1, count, 1, count);
                                   });
            if (!staged) {
                function_(detail::BufferData(inputs[0]), rectangle.lhs_offset * bytes_, rectangle.lhs_pitch * bytes_,
                          detail::BufferData(inputs[1]), rectangle.rhs_offset * bytes_, rectangle.rhs_pitch * bytes_,
                          output, rectangle.output_offset * bytes_, rectangle.output_pitch * bytes_, rectangle.lhs_rows,
                          rectangle.lhs_cols, rectangle.rhs_rows, rectangle.rhs_cols);
            }
            begin += rectangle.rows * rectangle.cols;
        }
    }

  private:
    void Schedule(const SpineTensorInfo &     lhs,
                  const SpineTensorInfo &     rhs,
                  const SpineTensorInfo &     output,
                  const NativeKernelOptions & options) {
        detail::ValidateOptions(options);
        if (lhs.dtype != dtype_ || rhs.dtype != dtype_ || output.dtype != dtype_) {
            SPINE_THROW_INVALID_ARGUMENT("native binary dispatch dtype mismatch");
        }
        TensorBytes(lhs);
        TensorBytes(rhs);
        if (prelu_ && (rhs.shape.size() > lhs.shape.size() || output.shape != lhs.shape)) {
            SPINE_THROW_INVALID_ARGUMENT("pd_op.prelu slope must broadcast into the data shape");
        }
        bytes_   = core::DTypeBytes(dtype_);
        workers_ = options.workers;
        TensorBytes(output);
        lhs_layout_    = detail::Layout(lhs);
        rhs_layout_    = detail::Layout(rhs);
        output_layout_ = detail::Layout(output);
        schedule_.ScheduleTensors(lhs, rhs, output);
        staging_.Prepare(dtype_, options, dtype_ != core::dtype::kInt32 && lhs.shape == rhs.shape);
        if (!function_) {
            SPINE_THROW_INVALID_ARGUMENT("native binary kernel unavailable for current broadcast");
        }
    }

    TensorLayout                    lhs_layout_, rhs_layout_, output_layout_;
    std::string                     kind_;
    DLDataType                      dtype_;
    uint64_t                        arch_;
    detail::Binary2DFunction        function_{ nullptr };
    detail::BinaryBroadcastSchedule schedule_;
    detail::PointwiseTcmStaging     staging_;
    int64_t                         workers_{ 1 }, bytes_{ 0 };
    bool                            prelu_{ false };
};

}  // namespace

std::unique_ptr<ComputeDispatch> CreateBinaryDispatch(const std::string &         kind,
                                                      const SpineTensorInfo &     lhs,
                                                      const SpineTensorInfo &     rhs,
                                                      const SpineTensorInfo &     output,
                                                      const NativeKernelOptions & options) {
    return std::make_unique<SpineBinaryDispatch>(kind, lhs, rhs, output, options);
}

}  // namespace spacemit::operator_impl
