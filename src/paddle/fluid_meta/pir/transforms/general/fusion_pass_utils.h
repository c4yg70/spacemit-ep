// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Shared helpers for the Swish and SE-module fusion passes.

#pragma once

#include <string>
#include <vector>

#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/value.h"

#include "paddle/fluid_meta/pir/dialect/operator/ir/quantization_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/quantization_context.h"

namespace pir {

inline bool IsNamed(const ::pir::Operation * op, const char * name) {
    return op != nullptr && op->name() == name;
}

// Quantization parameters may be distinct initializers with equal encodings.
// Unknown runtime values compare equal only when they are the same SSA value.
inline bool SameParameter(::pir::Value a, ::pir::Value b, const QuantizationContext * constants) {
    if (a == b) {
        return true;
    }
    if (!a || !b || a.type() != b.type() || constants == nullptr) {
        return false;
    }
    const auto * ad = constants->Find(a);
    const auto * bd = constants->Find(b);
    return ad && bd && *ad == *bd;
}

// Compare only encoding parameters and maps. Q and DQ deliberately have
// different result dtypes, so conversion-result types are checked by callers.
inline bool EncodingMatches(::pir::Operation *          a,
                             ::pir::Operation *          b,
                             ::pir::Value                integer,
                             const QuantizationContext * constants) {
    if (a->num_operands() != 3 || b->num_operands() != 3 ||
        !SameParameter(a->operand_source(1), b->operand_source(1), constants) ||
        !SameParameter(a->operand_source(2), b->operand_source(2), constants)) {
        return false;
    }
    const auto quantize_type = paddle::dialect::QuantizationType(a);
    if (quantize_type != paddle::dialect::QuantizationType(b) || quantize_type == "perblock") {
        return false;
    }
    const auto scale_dims = ValueDims(a->operand_source(1));
    if (quantize_type == "pertensor") {
        return scale_dims.empty() || (scale_dims.size() == 1 && scale_dims.front() == 1);
    }
    const auto data_dims = ValueDims(integer);
    const auto rank = static_cast<int64_t>(data_dims.size());
    auto normalized_axis = [rank](::pir::Operation * op) {
        const int64_t axis = paddle::dialect::QuantizationAxis(op->attributes());
        return axis < 0 ? axis + rank : axis;
    };
    const int64_t axis = normalized_axis(a);
    return scale_dims.size() == 1 && axis >= 0 && axis < rank && axis == normalized_axis(b) &&
           scale_dims.front() > 0 && data_dims[axis] == scale_dims.front();
}

// ORT may duplicate a DQ for each consumer's node unit. Compare that pure
// conversion without merging nodes or crossing another QDQ boundary.
inline bool SameDequantizedValue(::pir::Value a, ::pir::Value b, const QuantizationContext * constants) {
    if (a == b) {
        return true;
    }
    if (!a || !b || a.type() != b.type() || !a.type().isa<::pir::DenseTensorType>()) {
        return false;
    }
    auto * adq = a.defining_op();
    auto * bdq = b.defining_op();
    return IsNamed(adq, "pd_op.dequantize_linear") && IsNamed(bdq, "pd_op.dequantize_linear") &&
           adq->num_operands() == 3 && bdq->num_operands() == 3 &&
           adq->operand_source(0) == bdq->operand_source(0) &&
           EncodingMatches(adq, bdq, adq->operand_source(0), constants);
}

// Cross matching QDQ only inside an authorized composite.
inline ::pir::Value SkipQdq(::pir::Value                     value,
                            std::vector<::pir::Operation *> * wrap,
                            const QuantizationContext *       constants = nullptr) {
    auto * dq = value.defining_op();
    if (!IsNamed(dq, "pd_op.dequantize_linear") || dq->num_operands() != 3) {
        return value;
    }
    auto * q = dq->operand_source(0).defining_op();
    if (!IsNamed(q, "pd_op.quantize_linear") || q->HasAttribute("quantize_dtype") ||
        !EncodingMatches(q, dq, q->result(0), constants)) {
        return value;
    }
    wrap->push_back(dq);
    wrap->push_back(q);
    return q->operand_source(0);
}

// Create an op of `name` with the given operands/attrs/result type immediately
// before `anchor` (to keep topological order). Returns nullptr if the op is not
// registered.
inline ::pir::Operation * CreateOpBefore(::pir::Operation *                anchor,
                                         ::pir::Block &                    block,
                                         const std::string &               name,
                                         const std::vector<::pir::Value> & operands,
                                         const ::pir::AttributeMap &       attrs,
                                         ::pir::Type                       result_type) {
    auto op_info = anchor->ir_context()->GetRegisteredOpInfo(name);
    if (!op_info) {
        return nullptr;
    }
    auto normalized_operands = operands;
    auto normalized_attrs    = attrs;
    paddle::dialect::NormalizeQuantizationOperands(name, &normalized_operands, &normalized_attrs, anchor->ir_context());
    auto * op = ::pir::Operation::Create(normalized_operands, normalized_attrs, { result_type }, op_info);
    block.insert(::pir::Block::Iterator(*anchor), op);
    return op;
}

}  // namespace pir
