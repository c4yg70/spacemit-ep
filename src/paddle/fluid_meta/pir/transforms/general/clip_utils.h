// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/common/pointwise_quantization.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/quantization_context.h"

namespace pir {

inline bool ReadClipAttribute(Attribute attr, float * value) {
    if (auto scalar = attr.dyn_cast<FloatAttribute>()) *value = scalar.data();
    else if (auto scalar = attr.dyn_cast<DoubleAttribute>()) *value = static_cast<float>(scalar.data());
    else if (auto scalar = attr.dyn_cast<Int64Attribute>()) *value = static_cast<float>(scalar.data());
    else if (auto scalar = attr.dyn_cast<::paddle::dialect::ScalarAttribute>()) *value = scalar.data().to<float>();
    else return false;
    return !std::isnan(*value);
}

inline bool ReadClipScalar(Value value, const QuantizationContext * constants, float * result) {
    if (!value) return false;
    const auto values = constants ? constants->Read(value) : std::vector<double>{};
    if (values.size() == 1) {
        *result = static_cast<float>(values[0]);
        return !std::isnan(*result);
    }
    auto * op = value.defining_op();
    if (!op) return false;
    const auto dims = ValueDims(value);
    if (!dims.empty() && dims != std::vector<int64_t>{ 1 }) return false;
    if (const auto literal = ::paddle::dialect::ReadAssignValueSplat(value)) {
        *result = literal->to<float>();
        return !std::isnan(*result);
    }
    if (op->name() != "pd_op.full") return false;
    if (!op->HasAttribute("value") && op->num_operands() > 1 && op->operand_source(1))
        op = op->operand_source(1).defining_op();
    return op && ReadClipAttribute(op->attribute("value"), result);
}

enum class ClipBoundsStatus { kInvalid, kRuntime, kConstant };

// Encoded Clip has five slots: data plus two encoding pairs. Its bounds are
// attributes. Floating Clip keeps optional tensor bounds, which override attrs.
// An unreadable known constant is invalid, not a dynamic runtime bound.
inline ClipBoundsStatus ReadClipBounds(const Operation * op, const QuantizationContext * constants,
                                      ::common::pointwise_quantization::ClipBounds * bounds) {
    if (!op || op->name() != "pd_op.clip" || !op->num_operands() || !op->operand_source(0))
        return ClipBoundsStatus::kInvalid;
    const auto precision = op->attribute("precision").dyn_cast<StrAttribute>();
    const bool encoded = precision && precision.AsString() == "int8";
    if (encoded && op->num_operands() != 5) return ClipBoundsStatus::kInvalid;
    bool runtime = false;
    for (size_t i = 0; i < 2; ++i) {
        float * value = i == 0 ? &bounds->minimum : &bounds->maximum;
        if (!encoded && op->num_operands() > i + 1 && op->operand_source(i + 1)) {
            const auto input = op->operand_source(i + 1);
            const auto dtype = ValueDtype(input);
            const auto dims = ValueDims(input);
            if (dtype != ValueDtype(op->operand_source(0)) ||
                (!dtype.isa<Float32Type>() && !dtype.isa<Float16Type>()) ||
                (!dims.empty() && dims != std::vector<int64_t>{ 1 })) return ClipBoundsStatus::kInvalid;
            if (!ReadClipScalar(input, constants, value)) {
                auto * source = input.defining_op();
                bool known = constants && constants->Find(input);
                known = known || ::paddle::dialect::ReadAssignValueSplat(input).has_value();
                if (source && source->name() == "pd_op.full") {
                    if (!source->HasAttribute("value") && source->num_operands() > 1 && source->operand_source(1))
                        source = source->operand_source(1).defining_op();
                    known = known || (source && source->HasAttribute("value"));
                }
                if (known) return ClipBoundsStatus::kInvalid;
                runtime = true;
            }
        } else if (const auto attr = op->attribute(i == 0 ? "min" : "max")) {
            if (!ReadClipAttribute(attr, value)) return ClipBoundsStatus::kInvalid;
        }
    }
    if (!encoded) {
        for (size_t slot = 3; slot < op->num_operands(); ++slot)
            if (op->operand_source(slot)) return ClipBoundsStatus::kInvalid;
    }
    if (runtime) return ClipBoundsStatus::kRuntime;
    return ::common::pointwise_quantization::NormalizeClipBounds(bounds) ? ClipBoundsStatus::kConstant :
                                                                         ClipBoundsStatus::kInvalid;
}

inline bool ReadConstantClipBounds(const Operation * op, const QuantizationContext * constants,
                                   ::common::pointwise_quantization::ClipBounds * bounds) {
    return ReadClipBounds(op, constants, bounds) == ClipBoundsStatus::kConstant;
}
}  // namespace pir
