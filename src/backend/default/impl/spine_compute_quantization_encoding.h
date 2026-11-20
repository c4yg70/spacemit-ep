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
                         const NativeKernelOptions &          options,
                         DLDataType                           integer_type,
                         std::string_view                     kind) :
        kind_(kind),
        arch_(options.arch),
        encoding_specs_(inputs),
        integer_type_(integer_type),
        constant_encoding_(item.IsConstantInput(1) && (!item.HasInput(2) || item.IsConstantInput(2))) {
        if (item.OpType() != kind_) {
            SPINE_THROW_INVALID_ARGUMENT("incorrect Q/DQ operation for selected dispatch");
        }
        ValidateMetadata(item, inputs, output);
        scale_type_ = inputs[1].dtype;
        channels_   = Product(inputs[1].shape);
        axis_       = item.GetIntAttribute("axis", item.GetIntAttribute("quant_axis", 1));
        has_zero_   = item.HasInput(2);
        input_      = inputs[0];
        output_     = output;
        if (constant_encoding_ && (!item.GetInput(1).data || (has_zero_ && !item.GetInput(2).data))) {
            SPINE_THROW_INVALID_ARGUMENT("Q/DQ encoding is unbound at initialization");
        }
        Schedule(item, inputs, output, options);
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

    void Schedule(const OperatorItem &                 item,
                  const std::vector<SpineTensorInfo> & inputs,
                  const SpineTensorInfo &              output,
                  const NativeKernelOptions &          options) {
        ValidateOptions(options);
        ValidateMetadata(item, inputs, output);
        if (item.OpType() != kind_ || options.arch != arch_ || inputs.size() != encoding_specs_.size() ||
            inputs[0].dtype != input_.dtype || output.dtype != output_.dtype || item.HasInput(2) != has_zero_ ||
            item.GetIntAttribute("axis", item.GetIntAttribute("quant_axis", 1)) != axis_) {
            SPINE_THROW_INVALID_ARGUMENT("Q/DQ redispatch cannot change operation, dtype or kernel architecture");
        }
        for (size_t i = 1; i < inputs.size(); ++i) {
            if (item.HasInput(i) &&
                (inputs[i].dtype != encoding_specs_[i].dtype || inputs[i].shape != encoding_specs_[i].shape)) {
                SPINE_THROW_INVALID_ARGUMENT("Q/DQ redispatch cannot change encoding metadata");
            }
        }
        TensorBytes(inputs[0]);
        TensorBytes(output);
        input_         = inputs[0];
        output_        = output;
        input_layout_  = Layout(input_);
        output_layout_ = Layout(output_);
        rows_.Schedule(input_layout_, output_layout_);
        count_   = Product(input_.shape);
        workers_ = options.workers;
        inner_   = count_;
        if (channels_ != 1) {
            int64_t axis = axis_;
            if (axis < 0) {
                axis += input_.shape.size();
            }
            if (axis < 0 || axis >= static_cast<int64_t>(input_.shape.size()) || input_.shape[axis] != channels_) {
                SPINE_THROW_INVALID_ARGUMENT("invalid Q/DQ channel axis");
            }
            inner_ = 1;
            for (size_t i = axis + 1; i < input_.shape.size(); ++i) {
                inner_ = Multiply(inner_, input_.shape[i]);
            }
        }
    }

    void ValidateBindings(const std::vector<DLTensor *> & inputs, void * output, bool validated) const {
        if (!validated) {
            ValidateElementwiseAlias(detail::BufferData(inputs[0]), input_layout_, output, output_layout_,
                                     output_.dtype);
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

    DLDataType InputType() const { return input_.dtype; }

    DLDataType OutputType() const { return output_.dtype; }

    DLDataType IntegerType() const { return integer_type_; }

    int64_t Count() const { return count_; }

    int64_t Workers() const { return workers_; }

    bool HasConstantEncoding() const { return constant_encoding_; }

    int64_t Channel(int64_t pos) const { return channels_ == 1 ? 0 : (pos / inner_) % channels_; }

    PhysicalRowSchedule::Rectangle Segment(int64_t pos, int64_t end) const {
        const auto stop = pos + std::min(end - pos, inner_ - pos % inner_);
        return rows_.Slice(input_layout_, output_layout_, pos, stop);
    }

  private:
    void ValidateMetadata(const OperatorItem &                 item,
                          const std::vector<SpineTensorInfo> & inputs,
                          const SpineTensorInfo &              output) const {
        if (inputs.size() < 2 || !item.HasInput(0) || !item.HasInput(1) ||
            (inputs[1].dtype != core::dtype::kFloat32 && inputs[1].dtype != core::dtype::kFloat16) ||
            inputs[0].shape != output.shape || item.GetIntAttribute("block_size", 0) != 0) {
            SPINE_THROW_INVALID_ARGUMENT("Default Q/DQ requires F32/F16 non-blocked encoding and matching shapes");
        }
        if (!constant_encoding_ && (kind_ != "pd_op.dequantize_linear" || inputs[1].dtype != core::dtype::kFloat32 ||
                                    !inputs[1].shape.empty())) {
            SPINE_THROW_INVALID_ARGUMENT(
                "Default runtime Q/DQ encoding requires DequantizeLinear with a scalar F32 scale");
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

    const std::string                  kind_;
    const uint64_t                     arch_;
    const std::vector<SpineTensorInfo> encoding_specs_;
    const DLDataType                   integer_type_;
    const bool                         constant_encoding_;
    DLDataType                         scale_type_{ core::dtype::kFloat32 };
    SpineTensorInfo                    input_, output_;
    TensorLayout                       input_layout_, output_layout_;
    PhysicalRowSchedule                rows_;
    int64_t                            axis_{ 1 }, channels_{ 1 }, count_{ 0 }, inner_{ 0 }, workers_{ 1 };
    bool                               has_zero_{ false };
};
}  // namespace spacemit::operator_impl::detail
