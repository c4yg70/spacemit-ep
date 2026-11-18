// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/gelu_fusion_pass.h"

#include <cmath>
#include <string>
#include <vector>

#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/quantization_context.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {

namespace {

constexpr double kHalf       = 0.5;
constexpr double kOne        = 1.0;
constexpr double kInvSqrtTwo = 0.70710678118654752440;
constexpr double kSqrtTwo    = 1.41421356237309504880;
constexpr double kTolerance  = 1.0e-6;

// A scalar initializer holding `expected`. The ONNX export materializes the
// gelu constants (0.5, 1.0, sqrt(2)) as rank-0 or one-element initializers.
bool IsScalarConstant(::pir::Value value, double expected, const QuantizationContext * constants) {
    if (constants == nullptr || !value || !constants->IsInitializer(value)) {
        return false;
    }
    const auto data = constants->Read(value);
    if (data.size() != 1) {
        return false;
    }
    // sqrt(2) is exported as a rounded f32, so compare with a tolerance that
    // scales with the magnitude rather than an absolute epsilon.
    return std::abs(data[0] - expected) <= kTolerance * std::max(1.0, std::abs(expected));
}

bool IsGraphOutput(const std::vector<::pir::Value> * outputs, ::pir::Value value) {
    if (outputs == nullptr) {
        return false;
    }
    for (const auto & output : *outputs) {
        if (output == value) {
            return true;
        }
    }
    return false;
}

// Every value the chain would erase must be private to it: a single consumer
// and not an exported graph output.
bool IntermediateIsPrivate(::pir::Value value, const std::vector<::pir::Value> * outputs) {
    return value && value.HasOneUse() && !IsGraphOutput(outputs, value);
}

// `mul(x, c)` or `mul(c, x)` returning x when c is the scalar constant `expected`.
::pir::Value MatchScaledOperand(::pir::Operation * mul,
                                double             expected,
                                const QuantizationContext * constants) {
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (IsScalarConstant(mul->operand_source(1 - attempt), expected, constants)) {
            return mul->operand_source(attempt);
        }
    }
    return ::pir::Value();
}

//   Mul(Mul(x, Add(Erf(Div(x, sqrt(2))), 1)), 0.5) -> Gelu(x)
//
// This is the export form of the exact (erf) GELU, `0.5 * x * (1 + erf(x /
// sqrt(2)))`. Both operand orders of the two multiplies and the add are
// accepted, and the divisor is taken from either `x / sqrt(2)` or the
// algebraically equal `x * (1 / sqrt(2))`. The tanh approximation is a
// different chain and deliberately not matched here.
bool TryFuseGelu(::pir::Operation *          candidate,
                 ::pir::Block &              block,
                 std::vector<::pir::Value> * outputs,
                 const QuantizationContext * constants) {
    if (constants == nullptr || !IsNamed(candidate, "pd_op.multiply")) {
        return false;
    }
    const ::pir::Value inner = MatchScaledOperand(candidate, kHalf, constants);
    auto *             scaled = inner ? inner.defining_op() : nullptr;
    if (!IsNamed(scaled, "pd_op.multiply")) {
        return false;
    }
    for (int attempt = 0; attempt < 2; ++attempt) {
        const ::pir::Value x = scaled->operand_source(attempt);
        auto *             add = scaled->operand_source(1 - attempt).defining_op();
        if (!IsNamed(add, "pd_op.add")) {
            continue;
        }
        const bool one_on_left  = IsScalarConstant(add->operand_source(0), kOne, constants);
        const bool one_on_right = IsScalarConstant(add->operand_source(1), kOne, constants);
        if (one_on_left == one_on_right) {
            continue;
        }
        auto * erf = add->operand_source(one_on_left ? 1 : 0).defining_op();
        if (!IsNamed(erf, "pd_op.erf")) {
            continue;
        }
        auto *         div  = erf->operand_source(0).defining_op();
        ::pir::Value   base = IsNamed(div, "pd_op.divide") &&
                                IsScalarConstant(div->operand_source(1), kSqrtTwo, constants) ?
                              div->operand_source(0) :
                              IsNamed(div, "pd_op.multiply") ? MatchScaledOperand(div, kInvSqrtTwo, constants) :
                                                               ::pir::Value();
        if (base != x) {
            continue;
        }
        // Everything below `candidate` disappears, so nothing outside the chain
        // may reference it.
        if (!IntermediateIsPrivate(inner, outputs) || !IntermediateIsPrivate(add->result(0), outputs) ||
            !IntermediateIsPrivate(erf->result(0), outputs) || !IntermediateIsPrivate(div->result(0), outputs)) {
            return false;
        }
        ::pir::AttributeMap attrs;
        attrs["approximate"] = ::pir::StrAttribute::get(candidate->ir_context(), "none");
        auto * fused = CreateOpBefore(candidate, block, "pd_op.gelu", { x }, attrs, candidate->result(0).type());
        if (fused == nullptr) {
            return false;
        }
        ReplaceValueAndOutputs(candidate->result(0), fused->result(0), outputs);
        for (auto * op : { candidate, scaled, add, erf, div }) {
            if (op->use_empty() && op->GetParent() != nullptr) {
                op->Erase();
            }
        }
        return true;
    }
    return false;
}

}  // namespace

GeluFusionPass::GeluFusionPass() : ::pir::Pass("gelu_fusion_pass", 2) {}

void GeluFusionPass::Run(::pir::Operation * op) {
    auto           module_op = op->dyn_cast<::pir::ModuleOp>();
    ::pir::Block & block     = module_op.block();
    auto *         outputs   = Has(kGraphOutputsAttr) ? &Get<std::vector<::pir::Value>>(kGraphOutputsAttr) : nullptr;
    auto *         constants = Has(kQuantizationContextAttr) ? &Get<QuantizationContext>(kQuantizationContextAttr) :
                                                               nullptr;

    bool changed;
    do {
        changed = false;
        for (auto & candidate : block) {
            if (TryFuseGelu(&candidate, block, outputs, constants)) {
                changed = true;
                break;
            }
        }
    } while (changed);
}

std::unique_ptr<::pir::Pass> CreateGeluFusionPass() {
    return std::make_unique<GeluFusionPass>();
}

}  // namespace pir

REGISTER_IR_PASS(gelu_fusion_pass, pir::GeluFusionPass);
