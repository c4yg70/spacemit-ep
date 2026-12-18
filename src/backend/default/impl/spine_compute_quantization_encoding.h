// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/spine_physical_row_schedule.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl::detail {
// Metadata only: the caller owns scale/zero-point tensors and binds them for
// each invocation. Immutable encodings are also available at initialization.
class QuantizationEncoding {
  public:
    QuantizationEncoding(const OperatorItem &                 item,
                         const std::vector<SpineTensorInfo> & inputs,
                         const SpineTensorInfo &              output,
                         DLDataType                           integer_type,
                         std::string_view                     kind) :
        input_count_(inputs.size()),
        output_type_(output.dtype),
        integer_type_(integer_type),
        axis_(item.GetIntAttribute("axis", item.GetIntAttribute("quant_axis", 1))),
        has_zero_(item.HasInput(2)),
        constant_encoding_(item.IsConstantInput(1) && (!item.HasInput(2) || item.IsConstantInput(2))) {
        if (item.OpType() != kind) {
            SPINE_THROW_INVALID_ARGUMENT("incorrect Q/DQ operation for selected dispatch");
        }
        ValidateMetadata(item, inputs);
        scale_type_  = inputs[1].dtype;
        scale_shape_ = inputs[1].shape;
        channels_    = Product(scale_shape_);
        if (constant_encoding_ && (!item.GetInput(1).data || (has_zero_ && !item.GetInput(2).data))) {
            SPINE_THROW_INVALID_ARGUMENT("Q/DQ encoding is unbound at initialization");
        }
    }

    template <typename Predicate> void ValidateScales(const OperatorItem & item, Predicate valid) const {
        const auto & scale_view = item.GetInput(1);
        const auto   stride     = core::DTypeBytes(scale_view.dtype);
        for (int64_t channel = 0; channel < channels_; ++channel) {
            const auto * address = static_cast<const uint8_t *>(scale_view.data) + channel * stride;
            const float  scale   = ReadScale(address, 0);
            if (!std::isfinite(scale) || scale <= 0 || !valid(scale)) {
                SPINE_THROW_INVALID_ARGUMENT("Q/DQ scale is outside the selected kernel range");
            }
        }
    }

    void Schedule(const std::vector<SpineTensorInfo> & inputs,
                  const SpineTensorInfo &              output,
                  const NativeKernelOptions &          options) {
        ValidateOptions(options);
        if (inputs.size() != input_count_ || inputs[1].shape != scale_shape_ ||
            (has_zero_ && inputs[2].shape != scale_shape_)) {
            SPINE_THROW_INVALID_ARGUMENT("Q/DQ redispatch cannot change encoding shape");
        }
        if (inputs[0].shape != output.shape) {
            SPINE_THROW_INVALID_ARGUMENT("Q/DQ requires matching input and output shapes");
        }
        TensorBytes(inputs[0]);
        TensorBytes(output);
        const auto & shape = inputs[0].shape;
        input_layout_      = Layout(inputs[0]);
        output_layout_     = Layout(output);
        rows_.Schedule(input_layout_, output_layout_);
        count_   = Product(shape);
        workers_ = options.workers;
        inner_   = count_;
        if (channels_ != 1) {
            int64_t axis = axis_;
            if (axis < 0) {
                axis += static_cast<int64_t>(shape.size());
            }
            if (axis < 0 || axis >= static_cast<int64_t>(shape.size()) || shape[axis] != channels_) {
                SPINE_THROW_INVALID_ARGUMENT("invalid Q/DQ channel axis");
            }
            inner_ = 1;
            for (size_t i = axis + 1; i < shape.size(); ++i) {
                inner_ = Multiply(inner_, shape[i]);
            }
        }
    }

    void ValidateBindings(const std::vector<DLTensor *> & inputs, void * output, bool validated) const {
        if (!validated) {
            ValidateElementwiseAlias(detail::BufferData(inputs[0]), input_layout_, output, output_layout_,
                                     output_type_);
        }
        if (!detail::BufferData(inputs[0]) || !detail::BufferData(inputs[1]) ||
            (has_zero_ && !detail::BufferData(inputs[2])) || !output) {
            SPINE_THROW_INVALID_ARGUMENT("missing Q/DQ runtime buffer");
        }
    }

    float ReadScale(const void * data, int64_t channel) const {
        if (scale_type_ == core::dtype::kFloat16) {
            return float(static_cast<const _spe_fp16_ *>(data)[channel]);
        }
        return static_cast<const float *>(data)[channel];
    }

    int32_t ReadZeroPoint(const std::vector<DLTensor *> & inputs, int64_t channel) const {
        if (!has_zero_) {
            return 0;
        }
        switch (core::DTypeKey(integer_type_)) {
            case core::DTypeKey(core::dtype::kInt8):
                return static_cast<const int8_t *>(detail::BufferData(inputs[2]))[channel];
            case core::DTypeKey(core::dtype::kUInt8):
                return static_cast<const uint8_t *>(detail::BufferData(inputs[2]))[channel];
            case core::DTypeKey(core::dtype::kInt16):
                return static_cast<const int16_t *>(detail::BufferData(inputs[2]))[channel];
            case core::DTypeKey(core::dtype::kInt32):
                return static_cast<const int32_t *>(detail::BufferData(inputs[2]))[channel];
            default:
                SPINE_THROW_INVALID_ARGUMENT("unsupported Q/DQ integer dtype");
        }
    }

    int64_t Count() const { return count_; }

    int64_t Workers() const { return workers_; }

    bool HasConstantEncoding() const { return constant_encoding_; }

    int64_t Channel(int64_t pos) const { return channels_ == 1 ? 0 : (pos / inner_) % channels_; }

    PhysicalRowSchedule::Rectangle Segment(int64_t pos, int64_t end) const {
        const auto stop = pos + std::min(end - pos, inner_ - pos % inner_);
        return rows_.Slice(input_layout_, output_layout_, pos, stop);
    }

  private:
    void ValidateMetadata(const OperatorItem & item, const std::vector<SpineTensorInfo> & inputs) const {
        if (inputs.size() < 2 || !item.HasInput(0) || !item.HasInput(1) ||
            (inputs[1].dtype != core::dtype::kFloat32 && inputs[1].dtype != core::dtype::kFloat16) ||
            item.GetIntAttribute("block_size", 0) != 0) {
            SPINE_THROW_INVALID_ARGUMENT("Default Q/DQ requires F32/F16 non-blocked encoding");
        }
        const bool scalar_scale = inputs[1].shape.empty() || inputs[1].shape == core::SpineDims{ 1 };
        if (!constant_encoding_ && (item.OpType() != "pd_op.dequantize_linear" || !scalar_scale)) {
            SPINE_THROW_INVALID_ARGUMENT(
                "Default runtime Q/DQ encoding requires DequantizeLinear with a scalar F32/F16 scale");
        }
        for (size_t i = 3; i < inputs.size(); ++i) {
            if (item.HasInput(i)) {
                SPINE_THROW_INVALID_ARGUMENT("unsupported Q/DQ input slot");
            }
        }
        if (Product(inputs[1].shape) <= 0 || inputs[1].shape.size() > 1) {
            SPINE_THROW_INVALID_ARGUMENT("invalid Q/DQ scale shape");
        }
        if (item.HasInput(2) &&
            (inputs.size() <= 2 || inputs[2].dtype != integer_type_ || inputs[2].shape != inputs[1].shape)) {
            SPINE_THROW_INVALID_ARGUMENT("Q/DQ zero point must match scale shape and integer dtype");
        }
    }

    const size_t     input_count_;
    const DLDataType output_type_, integer_type_;
    const int64_t    axis_;
    const bool       has_zero_, constant_encoding_;
    DLDataType       scale_type_;
    core::SpineDims  scale_shape_;
    int64_t          channels_;

    TensorLayout        input_layout_, output_layout_;
    PhysicalRowSchedule rows_;
    int64_t             count_{ 0 }, inner_{ 0 }, workers_{ 1 };
};
}  // namespace spacemit::operator_impl::detail
