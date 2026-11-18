// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"

namespace pir::qdq {

inline bool ValidateQuantization(::pir::Operation *          op,
                                 const QuantizationContext & constants,
                                 int64_t                     channel_axis,
                                 bool                        weight) {
    // Existing shared epilogues/transport use reciprocal-F32 arithmetic.
    // Keep explicit ONNX division boundaries until a consumer proves support.
    if (op->HasAttribute("quantize_dtype")) return false;
    if (op->num_operands() != 3) {
        throw std::invalid_argument("QDQ requires explicit scale and zero point");
    }
    auto integer = op->name() == "pd_op.quantize_linear" ? op->result(0) : op->operand_source(0);
    if (!ValueDtype(integer).isa<::pir::Int8Type>() || !ValueDtype(op->operand_source(1)).isa<::pir::Float32Type>() ||
        !ValueDtype(op->operand_source(2)).isa<::pir::Int8Type>()) {
        throw std::invalid_argument("QDQ activation/weight requires i8 storage, f32 scale and i8 zero point");
    }
    const auto scale = constants.Read(op->operand_source(1));
    const auto zp    = constants.Read(op->operand_source(2));
    if (scale.empty() || zp.empty()) {
        return false;
    }
    if (std::any_of(scale.begin(), scale.end(), [](double s) { return !std::isfinite(s) || s <= 0; })) {
        throw std::invalid_argument("QDQ scale must be finite and positive");
    }
    const auto quantize_type = paddle::dialect::QuantizationType(op);
    if (quantize_type == "perblock") {
        return false;
    }
    if (scale.size() != zp.size() || ValueDims(op->operand_source(1)) != ValueDims(op->operand_source(2))) {
        throw std::invalid_argument("QDQ scale/zero point shapes differ");
    }
    if (quantize_type == "pertensor" && scale.size() != 1) {
        throw std::invalid_argument("per-tensor QDQ requires scalar parameters");
    }
    if (quantize_type == "perchannel") {
        const auto dims = ValueDims(integer);
        int64_t    axis = paddle::dialect::QuantizationAxis(op->attributes());
        if (axis < 0) {
            axis += dims.size();
        }
        if (axis < 0 || axis >= static_cast<int64_t>(dims.size()) || ValueDims(op->operand_source(1)).size() != 1 ||
            (dims[axis] >= 0 && dims[axis] != static_cast<int64_t>(scale.size()))) {
            throw std::invalid_argument("QDQ per-channel axis/shape is inconsistent with its parameter vector");
        }
        // An unknown channel extent is not a failed shape assertion. The
        // specialization cannot prove this encoding yet, so retain Q/DQ.
        if (channel_axis < 0 || axis != channel_axis || dims[axis] < 0) return false;
    }
    if (weight && std::any_of(zp.begin(), zp.end(), [](double z) { return z != 0; })) {
        throw std::invalid_argument("QDQ weight zero point must be zero");
    }
    return true;
}

inline bool IsIdentityRoundTrip(::pir::Operation * dq, const QuantizationContext & constants) {
    // Check the complete i8 domain using f32 DQ and Q arithmetic. Equal
    // encodings alone do not prove identity when an extreme scale overflows.
    const float scale = static_cast<float>(constants.Read(dq->operand_source(1)).front());
    const float zp    = static_cast<float>(constants.Read(dq->operand_source(2)).front());
    // Per-tensor extension Q multiplies by the f32 reciprocal, rounds, then
    // adds zp. A division here would miss reciprocal overflow.
    const float inverse_scale = 1.0 / static_cast<double>(scale);
    if (!std::isfinite(inverse_scale)) return false;
    for (int value = -128; value <= 127; ++value) {
        const float real       = (static_cast<float>(value) - zp) * scale;
        const float normalized = real * inverse_scale;
        if (!std::isfinite(normalized) || std::nearbyint(normalized) + zp != value) {
            return false;
        }
    }
    return true;
}

inline ::pir::DenseTensorType WithDtype(::pir::Value value, ::pir::Type dtype) {
    const auto type = AsTensorType(value);
    return ::pir::DenseTensorType::get(type.ir_context(), dtype, type.dims(), type.data_layout(), type.lod(), type.offset());
}

inline bool IsPerTensorBoundary(::pir::Operation * op, const QuantizationContext & constants) {
    if (!op || op->num_operands() != 3 || op->num_results() != 1) return false;
    const auto integer = IsNamed(op, "pd_op.quantize_linear") ? op->result(0) : op->operand_source(0);
    // These rewrites consume signed INT8 encodings. Other valid Q/DQ types
    // remain explicit boundaries rather than failing fusion validation.
    if (!ValueDtype(integer).isa<::pir::Int8Type>() || !ValueDtype(op->operand_source(1)).isa<::pir::Float32Type>() ||
        !ValueDtype(op->operand_source(2)).isa<::pir::Int8Type>()) return false;
    const auto dims = ValueDims(op->operand_source(1));
    // Use the same scalar map accepted by EncodingMatches. In particular,
    // one payload element in a rank-2 tensor must not become a canonical
    // encoding that fails to match its own newly inserted QDQ on the next run.
    return (dims.empty() || (dims.size() == 1 && dims.front() == 1)) &&
           paddle::dialect::QuantizationType(op) == "pertensor" && ValidateQuantization(op, constants, -1, false);
}

inline ::pir::Value InsertQdqBefore(::pir::Operation * anchor,
                                   ::pir::Block &     block,
                                   ::pir::Value       value,
                                   ::pir::Operation * encoding) {
    const auto scale = encoding->operand_source(1);
    const auto zp = encoding->operand_source(2);
    auto * q = CreateOpBefore(anchor, block, "pd_op.quantize_linear", {value, scale, zp}, encoding->attributes(),
                             WithDtype(value, ValueDtype(zp)));
    return CreateOpBefore(anchor, block, "pd_op.dequantize_linear", {q->result(0), scale, zp},
                          encoding->attributes(), value.type())->result(0);
}

}  // namespace pir::qdq
