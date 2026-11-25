// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_binary_broadcast_schedule.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/impl/spine_pointwise_quant_utils.h"
#include "backend/default/impl/spine_pointwise_tcm.h"

namespace spacemit::operator_impl {
namespace {
namespace sk = mlir::speir::spekernel;

class SpineBinaryInt8Dispatch final : public ComputeDispatch {
  public:
    SpineBinaryInt8Dispatch(const OperatorItem &                 item,
                            const std::vector<SpineTensorInfo> & inputs,
                            const SpineTensorInfo &              output,
                            const NativeKernelOptions &          options) :
        kind_(item.OpType()),
        arch_(options.arch),
        compute_dtype_(detail::PointwiseComputeDtype(item)),
        quantize_dtype_(detail::QuantizeDivisionDtype(item)),
        compute_bytes_(core::DTypeBytes(compute_dtype_)),
        encoding_specs_(inputs),
        prelu_(kind_ == "pd_op.prelu") {
        ValidateBinaryGeometry(item, inputs, output);
        encoding_ = detail::ReadPointwiseEncoding(item, inputs, output, true);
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
            SPINE_THROW_INVALID_ARGUMENT("no SPE INT8 binary kernel for {}", kind_);
        }
        // Native integer arithmetic cannot elide the source FP16 DQ/op roundings.
        if (compute_dtype_ == core::dtype::kFloat32 && quantize_dtype_ == core::dtype::kUndefined &&
            detail::NativePointwiseEncodingSupported(item, encoding_)) {
            function_ = detail::SelectBinaryInt8_2D(arch_, op);
        }
        if (!function_) {
            floating_ = detail::SelectBinary2D(arch_, compute_dtype_, op);
            decode_   = detail::SelectDequantize2D(arch_, core::dtype::kInt8, compute_dtype_);
            encode_   = detail::SelectQuantize2D(arch_, compute_dtype_, core::dtype::kInt8, quantize_dtype_);
        }
        Schedule(inputs[0], inputs[1], output, options);
    }

    std::string_view Name() const override { return "binary_int8"; }

    size_t WorkspaceBytes() const override { return scratch_.WorkspaceBytes(); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        ValidateBinaryGeometry(item, inputs, output);
        if (inputs.size() != encoding_specs_.size() || item.OpType() != kind_ || options.arch != arch_ ||
            detail::PointwiseComputeDtype(item) != compute_dtype_ ||
            detail::QuantizeDivisionDtype(item) != quantize_dtype_ || !item.HasInput(0) || !item.HasInput(1)) {
            SPINE_THROW_INVALID_ARGUMENT("INT8 binary redispatch cannot change operation or kernel architecture");
        }
        // Encoding values were captured at initialization. Redispatch validates
        // their contract without consulting caller-owned constant buffers.
        for (size_t i = 2; i < inputs.size(); ++i) {
            if (!item.HasInput(i) || !item.IsConstantInput(i) || inputs[i].dtype != encoding_specs_[i].dtype ||
                inputs[i].shape != encoding_specs_[i].shape) {
                SPINE_THROW_INVALID_ARGUMENT("INT8 binary redispatch cannot change encoding metadata");
            }
        }
        for (const auto * suffix : { "0", "1", "out" }) {
            if (item.GetStringAttribute(std::string("quantize_type_") + suffix, "pertensor") != "pertensor") {
                SPINE_THROW_INVALID_ARGUMENT("INT8 binary redispatch requires per-tensor encoding");
            }
        }
        Schedule(inputs[0], inputs[1], output, options);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        void * output = detail::BufferData(outputs[0]);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        int64_t begin = detail::PartitionStart(schedule_.Count(), worker_id, worker_num),
                end   = detail::PartitionStart(schedule_.Count(), worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        if (!detail::BufferData(inputs[0]) || !detail::BufferData(inputs[1]) || !output) {
            SPINE_THROW_INVALID_ARGUMENT("missing INT8 binary binding");
        }
        void * storage = function_ ? nullptr : scratch_.Storage(workspace, worker_id, context);
        if (!bindings_validated_) {
            detail::ValidateElementwiseAlias(detail::BufferData(inputs[0]), lhs_layout_, output, output_layout_,
                                             core::dtype::kInt8);
        }
        if (!bindings_validated_) {
            detail::ValidateElementwiseAlias(detail::BufferData(inputs[1]), rhs_layout_, output, output_layout_,
                                             core::dtype::kInt8);
        }
        while (begin < end) {
            const auto rectangle = schedule_.Slice(begin, end, function_ ? INT64_MAX : scratch_.Capacity());
            if (function_) {
                const bool staged =
                    staging_.RunBinary(rectangle, detail::BufferData(inputs[0]), detail::BufferData(inputs[1]), output,
                                       context, [&](void * lhs, void * rhs, void * result, int64_t count) {
                                           function_(lhs, 0, count, rhs, 0, count, result, 0, count, 1, count, 1, count,
                                                     encoding_.lhs_scale, encoding_.lhs_zero, encoding_.rhs_scale,
                                                     encoding_.rhs_zero, encoding_.output_scale, encoding_.output_zero);
                                       });
                if (!staged) {
                    function_(detail::BufferData(inputs[0]), rectangle.lhs_offset, rectangle.lhs_pitch,
                              detail::BufferData(inputs[1]), rectangle.rhs_offset, rectangle.rhs_pitch, output,
                              rectangle.output_offset, rectangle.output_pitch, rectangle.lhs_rows, rectangle.lhs_cols,
                              rectangle.rhs_rows, rectangle.rhs_cols, encoding_.lhs_scale, encoding_.lhs_zero,
                              encoding_.rhs_scale, encoding_.rhs_zero, encoding_.output_scale, encoding_.output_zero);
                }
            } else {
                auto *        lhs       = scratch_.Buffer(storage, 0);
                auto *        rhs       = scratch_.Buffer(storage, 1);
                auto *        computed  = scratch_.Buffer(storage, 2);
                const int64_t lhs_bytes = rectangle.lhs_cols * compute_bytes_;
                const int64_t rhs_bytes = rectangle.rhs_cols * compute_bytes_;
                const int64_t out_bytes = rectangle.cols * compute_bytes_;
                decode_(detail::BufferData(inputs[0]), rectangle.lhs_offset, rectangle.lhs_pitch, lhs, 0, lhs_bytes,
                        rectangle.lhs_rows, rectangle.lhs_cols, encoding_.lhs_scale, encoding_.lhs_zero);
                decode_(detail::BufferData(inputs[1]), rectangle.rhs_offset, rectangle.rhs_pitch, rhs, 0, rhs_bytes,
                        rectangle.rhs_rows, rectangle.rhs_cols, encoding_.rhs_scale, encoding_.rhs_zero);
                floating_(lhs, 0, lhs_bytes, rhs, 0, rhs_bytes, computed, 0, out_bytes, rectangle.lhs_rows,
                          rectangle.lhs_cols, rectangle.rhs_rows, rectangle.rhs_cols);
                encode_(computed, 0, out_bytes, output, rectangle.output_offset, rectangle.output_pitch, rectangle.rows,
                        rectangle.cols, encoding_.output_scale, encoding_.output_zero);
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
        if (lhs.dtype != core::dtype::kInt8 || rhs.dtype != core::dtype::kInt8 || output.dtype != core::dtype::kInt8) {
            SPINE_THROW_INVALID_ARGUMENT("INT8 binary dispatch dtype mismatch");
        }
        TensorBytes(lhs);
        TensorBytes(rhs);
        TensorBytes(output);
        workers_       = options.workers;
        lhs_layout_    = detail::Layout(lhs);
        rhs_layout_    = detail::Layout(rhs);
        output_layout_ = detail::Layout(output);
        schedule_.ScheduleTensors(lhs, rhs, output);
        staging_.Prepare(output.dtype, options, function_ && lhs.shape == rhs.shape);
        if (!function_) {
            scratch_.Schedule(schedule_.Count(), options, 3, compute_bytes_);
        }
    }

    TensorLayout                    lhs_layout_, rhs_layout_, output_layout_;
    std::string                     kind_;
    uint64_t                        arch_;
    const DLDataType                compute_dtype_;
    const DLDataType                quantize_dtype_;
    const int64_t                   compute_bytes_;
    std::vector<SpineTensorInfo>    encoding_specs_;
    detail::PointwiseEncoding       encoding_;
    detail::BinaryInt8_2DFunction   function_{ nullptr };
    detail::Binary2DFunction        floating_{ nullptr };
    detail::Dequantize2DFunction    decode_{ nullptr };
    detail::Quantize2DFunction      encode_{ nullptr };
    detail::PointwiseQdqScratch     scratch_;
    detail::BinaryBroadcastSchedule schedule_;
    detail::PointwiseTcmStaging     staging_;
    int64_t                         workers_{ 1 };
    bool                            prelu_{ false };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateInt8BinaryDispatch(const OperatorItem &                 item,
                                                          const std::vector<SpineTensorInfo> & inputs,
                                                          const SpineTensorInfo &              output,
                                                          const NativeKernelOptions &          options) {
    return std::make_unique<SpineBinaryInt8Dispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
