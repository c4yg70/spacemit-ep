// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/swish_fusion_pass.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace pir {

namespace {

constexpr float kHardSwishSlope     = 1.0f / 6.0f;
constexpr float kHardSwishOffset    = 0.5f;
constexpr float kAttributeTolerance = 1.0e-6f;

bool HasFloatAttributeNear(::pir::Operation * op, const char * name, float fallback, float expected) {
    const auto it    = op->attributes().find(name);
    float      value = fallback;
    if (it != op->attributes().end()) {
        const auto attr = it->second.dyn_cast<::pir::FloatAttribute>();
        if (!attr) {
            return false;
        }
        value = attr.data();
    }
    return std::abs(value - expected) <= kAttributeTolerance;
}

bool IsCanonicalHardSigmoid(::pir::Operation * op) {
    // Missing attrs carry the pd_op defaults (0.2, 0.5). The default slope is
    // deliberately not equivalent to HardSwish's 1/6 gate.
    return HasFloatAttributeNear(op, "slope", 0.2f, kHardSwishSlope) &&
           HasFloatAttributeNear(op, "offset", 0.5f, kHardSwishOffset);
}

bool HasGraphOutputResult(::pir::Operation * op, const std::vector<::pir::Value> * outputs) {
    if (outputs == nullptr) {
        return false;
    }
    for (uint32_t i = 0; i < op->num_results(); ++i) {
        for (const auto & output : *outputs) {
            if (output == op->result(i)) {
                return true;
            }
        }
    }
    return false;
}

//   Mul(x, sigmoid(x))      -> Swish(x)
//   Mul(x, hard_sigmoid(x)) -> HardSwish(x), only for the canonical 1/6, 0.5
//                              HardSwish gate.
// Either operand order is accepted and the activation side may be QDQ wrapped.
bool TryFuseSwish(::pir::Operation *          mul,
                   ::pir::Block &              block,
                   std::vector<::pir::Value> * outputs,
                   const QuantizationContext * constants) {
    if (!IsNamed(mul, "pd_op.multiply")) {
        return false;
    }
    for (int attempt = 0; attempt < 2; ++attempt) {
        ::pir::Value x = mul->operand_source(attempt);
        ::pir::Value s = mul->operand_source(1 - attempt);

        std::vector<::pir::Operation *> to_erase;
        ::pir::Value                    sig             = SkipQdq(s, &to_erase, constants);
        auto *                          sigmoid         = sig.defining_op();
        const bool                      is_sigmoid      = IsNamed(sigmoid, "pd_op.sigmoid");
        const bool                      is_hard_sigmoid = IsNamed(sigmoid, "pd_op.hard_sigmoid");
        if ((!is_sigmoid && !is_hard_sigmoid) || !SameDequantizedValue(sigmoid->operand_source(0), x, constants)) {
            continue;
        }
        const char * fused_name = nullptr;
        if (is_sigmoid) {
            fused_name = "pd_op.swish";
        } else if (IsCanonicalHardSigmoid(sigmoid)) {
            fused_name = "pd_op.hard_swish";
        } else {
            continue;
        }
        to_erase.push_back(sigmoid);

        auto * fused = CreateOpBefore(mul, block, fused_name, { x }, {}, mul->result(0).type());
        if (fused == nullptr) {
            return false;
        }
        ReplaceValueAndOutputs(mul->result(0), fused->result(0), outputs);
        mul->Erase();
        for (auto * op : to_erase) {
            if (op->use_empty() && !HasGraphOutputResult(op, outputs) && op->GetParent() != nullptr) {
                op->Erase();
            }
        }
        return true;
    }
    return false;
}

}  // namespace

SwishFusionPass::SwishFusionPass() : ::pir::Pass("swish_fusion_pass", 2) {}

void SwishFusionPass::Run(::pir::Operation * op) {
    auto           module_op = op->dyn_cast<::pir::ModuleOp>();
    ::pir::Block & block     = module_op.block();
    auto *         outputs   = Has(kGraphOutputsAttr) ? &Get<std::vector<::pir::Value>>(kGraphOutputsAttr) : nullptr;

    auto * constants = Has(kQuantizationContextAttr) ? &Get<QuantizationContext>(kQuantizationContextAttr) : nullptr;
    bool changed;
    do {
        changed = false;
        for (auto & candidate : block) {
            if (TryFuseSwish(&candidate, block, outputs, constants)) {
                changed = true;
                break;
            }
        }
    } while (changed);
}

std::unique_ptr<::pir::Pass> CreateSwishFusionPass() {
    return std::make_unique<SwishFusionPass>();
}

}  // namespace pir

REGISTER_IR_PASS(swish_fusion_pass, pir::SwishFusionPass);
