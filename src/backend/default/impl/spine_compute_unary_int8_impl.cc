// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_physical_row_schedule.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/impl/spine_pointwise_quant_utils.h"
#include "backend/default/impl/spine_pointwise_tcm.h"
#include "backend/default/impl/spine_unary_utils.h"
#include "spe_kernel_ext_utils.h"

#include <cstring>

namespace spacemit::operator_impl {
namespace {
namespace sk = mlir::speir::spekernel;

class SpineUnaryInt8Dispatch final : public ComputeDispatch {
  public:
    SpineUnaryInt8Dispatch(const OperatorItem &                 item,
                           const std::vector<SpineTensorInfo> & inputs,
                           const SpineTensorInfo &              output,
                           const NativeKernelOptions &          options) :
        kind_(item.OpType()),
        arch_(options.arch),
        compute_dtype_(detail::PointwiseComputeDtype(item)),
        quantize_dtype_(detail::QuantizeDivisionDtype(item)),
        compute_bytes_(core::DTypeBytes(compute_dtype_)),
        encoding_specs_(inputs) {
        encoding_ = detail::ReadPointwiseEncoding(item, inputs, output, false);
        config_   = detail::UnaryConfig(item, true);
        if (kind_ == "pd_op.clip") {
            detail::NormalizeClipBounds(config_);
        }
        // Native integer arithmetic cannot elide the source FP16 DQ/op roundings.
        if (compute_dtype_ == core::dtype::kFloat32 && quantize_dtype_ == core::dtype::kUndefined &&
            detail::NativePointwiseEncodingSupported(item, encoding_)) {
            function_ = detail::SelectUnaryInt8_2D(arch_, config_.op);
        }
        if (!function_) {
            config_ = detail::UnaryConfig(item, false);
            if (kind_ == "pd_op.clip") {
                detail::NormalizeClipBounds(config_);
                clip_ = detail::SelectClip2D(arch_, compute_dtype_);
                if (compute_dtype_ == core::dtype::kFloat16) {
                    const auto lo = static_cast<_spe_fp16_>(config_.parameters.Clip.minimum);
                    const auto hi = static_cast<_spe_fp16_>(config_.parameters.Clip.maximum);
                    std::memcpy(&clip_min_bits_, &lo, sizeof(lo));
                    std::memcpy(&clip_max_bits_, &hi, sizeof(hi));
                } else {
                    std::memcpy(&clip_min_bits_, &config_.parameters.Clip.minimum, sizeof(float));
                    std::memcpy(&clip_max_bits_, &config_.parameters.Clip.maximum, sizeof(float));
                }
            } else {
                floating_ = detail::SelectUnary2D(arch_, compute_dtype_, config_.op);
            }
            decode_ = detail::SelectDequantize2D(arch_, core::dtype::kInt8, compute_dtype_);
            encode_ = detail::SelectQuantize2D(arch_, compute_dtype_, core::dtype::kInt8, quantize_dtype_);
        }
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override { return "unary_int8"; }

    size_t WorkspaceBytes() const override { return scratch_.WorkspaceBytes(); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        if (inputs.size() != encoding_specs_.size() || item.OpType() != kind_ || options.arch != arch_ ||
            detail::PointwiseComputeDtype(item) != compute_dtype_ ||
            detail::QuantizeDivisionDtype(item) != quantize_dtype_ || !item.HasInput(0) ||
            inputs[0].dtype != core::dtype::kInt8 || output.dtype != core::dtype::kInt8 ||
            inputs[0].shape != output.shape) {
            SPINE_THROW_INVALID_ARGUMENT("INT8 unary redispatch cannot change operation, kernel architecture or dtype");
        }
        // Initialization owns the encoding values. Shape changes validate only
        // metadata and must not read the original constant buffers again.
        for (size_t i = 1; i < inputs.size(); ++i) {
            if (!item.HasInput(i) || !item.IsConstantInput(i) || inputs[i].dtype != encoding_specs_[i].dtype ||
                inputs[i].shape != encoding_specs_[i].shape) {
                SPINE_THROW_INVALID_ARGUMENT("INT8 unary redispatch cannot change encoding metadata");
            }
        }
        for (const auto * suffix : { "0", "out" }) {
            if (item.GetStringAttribute(std::string("quantize_type_") + suffix, "pertensor") != "pertensor") {
                SPINE_THROW_INVALID_ARGUMENT("INT8 unary redispatch requires per-tensor encoding");
            }
        }
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        rows_.Schedule(input_layout_, output_layout_);
        count_        = TensorBytes(output);
        workers_      = options.workers;
        vector_bytes_ = options.vector_bits / 8;
        if (function_) {
            staging_.Prepare(core::dtype::kInt8, options);
        } else {
            scratch_.Schedule(count_, options, 2, compute_bytes_);
        }
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        void * input  = detail::BufferData(inputs[0]);
        void * output = detail::BufferData(outputs[0]);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        const int64_t begin = detail::PartitionStart(count_, worker_id, worker_num),
                      end   = detail::PartitionStart(count_, worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        if (!input || !output) {
            SPINE_THROW_INVALID_ARGUMENT("missing INT8 unary binding");
        }
        if (!bindings_validated_) {
            detail::ValidateElementwiseAlias(input, input_layout_, output, output_layout_, core::dtype::kInt8);
        }
        auto config = config_;
        if (function_) {
            const auto precision_mode = config.precision_mode;
            for (auto pos = begin; pos < end;) {
                const auto rectangle = rows_.Slice(input_layout_, output_layout_, pos, end);
                const bool staged =
                    staging_.RunUnary(rectangle, output, context, [&](int64_t offset, void * scratch, int64_t count) {
                        if (offset == rectangle.input_offset &&
                            precision_mode == detail::ext::kUnaryQuantizeAutoLookup) {
                            // Freeze the original rectangle's arithmetic or LUT choice for all compact chunks.
                            config.precision_mode =
                                detail::ext::UnaryQuantizeUsesLookup(config.op, precision_mode, rectangle.rows,
                                                                     rectangle.columns, vector_bytes_) ?
                                    detail::ext::kUnaryQuantizeForceLookup :
                                    detail::ext::kUnaryQuantizeArithmetic;
                        }
                        function_(input, offset, count, scratch, 0, count, 1, count, &config, encoding_.lhs_scale,
                                  encoding_.lhs_zero, encoding_.output_scale, encoding_.output_zero);
                    });
                if (staged) {
                    config.precision_mode = precision_mode;
                } else {
                    function_(input, rectangle.input_offset, rectangle.input_pitch, output, rectangle.output_offset,
                              rectangle.output_pitch, rectangle.rows, rectangle.columns, &config, encoding_.lhs_scale,
                              encoding_.lhs_zero, encoding_.output_scale, encoding_.output_zero);
                }
                pos += rectangle.Count();
            }
            return;
        }
        auto * storage  = scratch_.Storage(workspace, worker_id, context);
        auto * decoded  = scratch_.Buffer(storage, 0);
        auto * computed = scratch_.Buffer(storage, 1);
        for (int64_t pos = begin; pos < end;) {
            const auto rectangle = rows_.Slice(input_layout_, output_layout_, pos, end, scratch_.Capacity());
            const auto length    = rectangle.Count();
            const auto bytes     = length * compute_bytes_;
            const auto pitch     = rectangle.columns * compute_bytes_;
            decode_(input, rectangle.input_offset, rectangle.input_pitch, decoded, 0, pitch, rectangle.rows,
                    rectangle.columns, encoding_.lhs_scale, encoding_.lhs_zero);
            if (clip_) {
                clip_(decoded, 0, bytes, computed, 0, bytes, 1, length, &clip_min_bits_, &clip_max_bits_);
            } else {
                floating_(decoded, 0, bytes, computed, 0, bytes, 1, length, &config);
            }
            encode_(computed, 0, pitch, output, rectangle.output_offset, rectangle.output_pitch, rectangle.rows,
                    rectangle.columns, encoding_.output_scale, encoding_.output_zero);
            pos += length;
        }
    }

  private:
    TensorLayout                       input_layout_, output_layout_;
    detail::PhysicalRowSchedule        rows_;
    detail::PointwiseTcmStaging        staging_;
    const std::string                  kind_;
    const uint64_t                     arch_;
    const DLDataType                   compute_dtype_;
    const DLDataType                   quantize_dtype_;
    const int64_t                      compute_bytes_;
    const std::vector<SpineTensorInfo> encoding_specs_;
    sk::spe_unary_config               config_{};
    detail::PointwiseEncoding          encoding_;
    int64_t                            count_{ 0 }, workers_{ 1 }, vector_bytes_{ 0 };
    detail::UnaryInt8_2DFunction       function_{ nullptr };
    detail::Unary2DFunction            floating_{ nullptr };
    detail::Clip2DFunction             clip_{ nullptr };
    uint64_t                           clip_min_bits_{ 0 }, clip_max_bits_{ 0 };
    detail::Dequantize2DFunction       decode_{ nullptr };
    detail::Quantize2DFunction         encode_{ nullptr };
    detail::PointwiseQdqScratch        scratch_;
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateUnaryInt8Dispatch(const OperatorItem &                 item,
                                                         const std::vector<SpineTensorInfo> & inputs,
                                                         const SpineTensorInfo &              output,
                                                         const NativeKernelOptions &          options) {
    return std::make_unique<SpineUnaryInt8Dispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
