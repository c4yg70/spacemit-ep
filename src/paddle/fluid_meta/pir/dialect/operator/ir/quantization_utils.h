// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "paddle/common/pointwise_quantization.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/value.h"

namespace paddle::dialect {

inline bool IsLocalAveragePool(std::string_view name) {
    return name == "pd_op.pool1d_avg" || name == "pd_op.pool2d_avg" || name == "pd_op.pool3d_avg";
}
inline bool IsLocalMaxPool(std::string_view name) {
    return name == "pd_op.pool1d_max" || name == "pd_op.pool2d_max" || name == "pd_op.pool3d_max";
}


// Scale precision and real result precision are independent. Without an
// explicit request, retain the historical scale-derived DQ result type.
inline ::pir::Type DequantizeResultDtype(const ::pir::AttributeMap & attrs, ::pir::Type scale_dtype) {
    const auto found = attrs.find("dtype");
    if (found == attrs.end()) return scale_dtype;
    const auto requested = found->second.dyn_cast<DataTypeAttribute>();
    if (!requested) throw std::invalid_argument("DQ dtype must be a DataTypeAttribute");
    if (requested.data() == ::phi::DataType::UNDEFINED) return scale_dtype;
    if (requested.data() == ::phi::DataType::FLOAT16)
        return ::pir::Float16Type::get(scale_dtype.ir_context());
    if (requested.data() == ::phi::DataType::FLOAT32)
        return ::pir::Float32Type::get(scale_dtype.ir_context());
    throw std::invalid_argument("DQ explicit dtype must be float16 or float32");
}

// Conv/MatMul arithmetic precision and result storage are independent. A real
// result of INT8 arithmetic has no output encoding; its epilogue dequantizes.
inline ::pir::Type QuantizedDenseResultDtype(const std::vector<::pir::Value> & inputs,
                                    const ::pir::AttributeMap & attrs) {
    const auto input_dtype = inputs.at(0).type().dyn_cast<::pir::DenseTensorType>().dtype();
    const auto found = attrs.find("out_dtype");
    if (found == attrs.end()) return input_dtype;
    const auto requested = found->second.dyn_cast<DataTypeAttribute>();
    if (!requested) throw std::invalid_argument("dense out_dtype must be a DataTypeAttribute");
    if (requested.data() == ::phi::DataType::UNDEFINED) return input_dtype;
    const auto precision = attrs.find("precision");
    const auto mode = precision == attrs.end() ? ::pir::StrAttribute{} : precision->second.dyn_cast<::pir::StrAttribute>();
    if (!mode || mode.AsString() != "int8" || !input_dtype.isa<::pir::Int8Type>() || inputs.size() != 9 ||
        !inputs[1].type().dyn_cast<::pir::DenseTensorType>().dtype().isa<::pir::Int8Type>() || inputs[7] || inputs[8] ||
        attrs.count("quantize_type_out") || attrs.count("quant_axis_out"))
        throw std::invalid_argument("real-output INT8 dense operation requires signed inputs and empty output encoding");
    if (requested.data() == ::phi::DataType::FLOAT16) return ::pir::Float16Type::get(input_dtype.ir_context());
    if (requested.data() == ::phi::DataType::FLOAT32) return ::pir::Float32Type::get(input_dtype.ir_context());
    throw std::invalid_argument("dense explicit out_dtype must be float16 or float32");
}

inline ::pir::Type MatmulResultDtype(const std::vector<::pir::Value> & inputs,
                                    const ::pir::AttributeMap & attrs) {
    return QuantizedDenseResultDtype(inputs, attrs);
}

inline ::pir::Attribute QuantizationAxisAttribute(const ::pir::AttributeMap & attrs) {
    auto found = attrs.find("axis");
    if (found == attrs.end()) {
        found = attrs.find("quant_axis");
    }
    return found == attrs.end() ? ::pir::Attribute() : found->second;
}

// An axis is meaningful only for per-channel/per-block encoding. Never invent
// axis=1 for a boundary with no axis attribute.
inline int64_t QuantizationAxis(const ::pir::AttributeMap & attrs) {
    const auto attr = QuantizationAxisAttribute(attrs);
    if (auto axis = attr.dyn_cast<::pir::Int64Attribute>()) {
        return axis.data();
    }
    if (auto axis = attr.dyn_cast<::pir::Int32Attribute>()) {
        return axis.data();
    }
    throw std::invalid_argument("per-channel/per-block QDQ requires an explicit integer axis");
}

inline std::string QuantizationType(const ::pir::AttributeMap & attrs, bool scalar_parameters) {
    bool blocked = false;
    if (const auto found = attrs.find("block_size"); found != attrs.end()) {
        const auto i64 = found->second.dyn_cast<::pir::Int64Attribute>();
        const auto i32 = found->second.dyn_cast<::pir::Int32Attribute>();
        if ((!i64 && !i32) || (i64 ? i64.data() : i32.data()) < 0) {
            throw std::invalid_argument("QDQ block_size must be a nonnegative integer");
        }
        blocked = (i64 ? i64.data() : i32.data()) > 0;
    }
    if (const auto found = attrs.find("quantize_type"); found != attrs.end()) {
        const auto type = found->second.dyn_cast<::pir::StrAttribute>();
        if (!type || (type.AsString() != "pertensor" && type.AsString() != "perchannel" &&
                      type.AsString() != "perblock")) {
            throw std::invalid_argument("quantize_type must be pertensor, perchannel or perblock");
        }
        if (blocked && type.AsString() != "perblock") {
            throw std::invalid_argument("nonzero QDQ block_size requires quantize_type=perblock");
        }
        return type.AsString();
    }
    if (blocked) {
        return "perblock";
    }
    return !QuantizationAxisAttribute(attrs) || scalar_parameters ? "pertensor" : "perchannel";
}

inline std::string QuantizationType(const ::pir::Operation * op) {
    const auto type = op->operand_source(1).type().dyn_cast<::pir::DenseTensorType>();
    if (!type) {
        throw std::invalid_argument("QDQ scale must be a dense tensor");
    }
    const auto dims = type.dims();
    return QuantizationType(op->attributes(), dims.size() == 0 || (dims.size() == 1 && dims[0] == 1));
}

// Operations that carry an integer payload unchanged, so an adjacent Q/DQ pair
// moves across them without new quantization operands. The shape-only views
// copy or permute existing elements; Slice/Gather select existing elements
// while preserving integer index/control operands; a nearest Resize selects one input element
// per output element unchanged. Linear interpolation blends neighbouring codes,
// so its integer result is a separate rounding of the f32 result rather than a
// relocation of it, and it stays in the real domain.
inline bool IsQuantizationTransparentOp(const ::pir::Operation * op) {
    const auto name = op->name();
    if (name == "pd_op.reshape" || name == "pd_op.flatten" || name == "pd_op.squeeze" || name == "pd_op.unsqueeze" ||
        name == "pd_op.transpose") {
        return true;
    }
    if (name == "pd_op.slice" || name == "pd_op.gather") {
        if (op->num_results() != 1 || !op->num_operands() || !op->operand_source(0) ||
            (name == "pd_op.gather" && (op->num_operands() != 2 || !op->operand_source(1)))) return false;
        // Only slot zero is payload. Dynamic shape/index tensors are retained
        // verbatim and must never be interpreted as another quantized input.
        for (uint32_t i = 1; i < op->num_operands(); ++i) {
            const auto control = op->operand_source(i);
            if (!control) continue;
            const auto tensor = control.type().dyn_cast<::pir::DenseTensorType>();
            if (!tensor || (!tensor.dtype().isa<::pir::Int32Type>() && !tensor.dtype().isa<::pir::Int64Type>()))
                return false;
        }
        return true;
    }
    if ((name == "pd_op.resize1d" || name == "pd_op.resize2d" || name == "pd_op.resize3d")) {
        const auto mode = op->attribute("mode").dyn_cast<::pir::StrAttribute>();
        return mode && mode.AsString() == "nearest";
    }
    return false;
}

inline size_t QuantizationOperandCount(std::string_view name) {
    if (name == "pd_op.conv1d" || name == "pd_op.conv2d" || name == "pd_op.conv2d_expand" || name == "pd_op.conv3d" || (name == "pd_op.conv1d_transpose" || name == "pd_op.conv2d_transpose" || name == "pd_op.conv3d_transpose") || name == "pd_op.matmul" || name == "pd_op.matmul_mmt4d") {
        return 9;
    }
    if (::common::pointwise_quantization::DefaultUnaryKind(name) || name == "pd_op.mean" || name == "pd_op.sum") return 5;
    if (::common::pointwise_quantization::DefaultBinaryKind(name)) return 8;
    if (IsLocalAveragePool(name) || IsLocalMaxPool(name)) {
        return 6;  // x, immutable pad, input/output encoding pairs.
    }
    if (name == "pd_op.poolnd_global_avg" || name == "pd_op.poolnd_global_max") {
        return 5;
    }
    if (name == "pd_op.rms_norm" || name == "pd_op.simplified_layer_norm") return 6;
    if (name == "pd_op.skip_simplified_layer_norm") return 10;
    if (name == "pd_op.instance_norm" || name == "pd_op.group_norm") return 7;
    if (name == "pd_op.layer_norm") {
        return 7;  // x, real gamma/beta, input and output encoding pairs.
    }
    if (name == "pd_op.se_module") {
        return 11;
    }
    return 0;
}

inline void NormalizeQuantizationOperands(std::string_view            name,
                                          std::vector<::pir::Value> * inputs,
                                          ::pir::AttributeMap *       attrs,
                                          ::pir::IrContext *          ctx) {
    const auto found = attrs->find("precision");
    ::pir::StrAttribute precision;
    if (found != attrs->end()) {
        precision = found->second.dyn_cast<::pir::StrAttribute>();
        if (!precision || (precision.AsString() != "float" && precision.AsString() != "int8"))
            throw std::invalid_argument("precision must be float or int8");
    }
    // Only encoded pointwise forms need the five/eight-slot ABI. Floating
    // forms retain their actual operands, including optional Clip bounds and
    // any existing null tail. Schema is not a backend capability whitelist.
    if ((::common::pointwise_quantization::DefaultUnaryKind(name) ||
         ::common::pointwise_quantization::DefaultBinaryKind(name) || name == "pd_op.mean" || name == "pd_op.sum") &&
        (!precision || precision.AsString() == "float")) return;
    const size_t count = QuantizationOperandCount(name);
    if (!count) return;
    if (inputs->size() > count) throw std::invalid_argument("too many quantization operands");
    inputs->resize(count);
    if (found == attrs->end()) attrs->emplace("precision", ::pir::StrAttribute::get(ctx, "float"));

}

}  // namespace paddle::dialect
