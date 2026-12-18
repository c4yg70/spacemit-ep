// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/swiglu_fusion_pass.h"

#include <iterator>
#include <optional>

#include "paddle/fluid_meta/pir/transforms/general/glu_fusion_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
namespace {

std::optional<AttributeMap> ExtractSwishAttrs(const Operation * op) {
    // pd_op.swiglu has fixed beta = 1.0 semantics (x * sigmoid(x) * gate).
    // Accept absent beta or explicit unit beta (SpineGraphImporter publishes
    // beta = 1.0f for imported Swish nodes), and reject non-unit or invalid beta.
    for (const auto & [name, attr] : op->attributes()) {
        if (glu_detail::IsIgnoredAttr(name, attr)) {
            continue;
        }
        if (name != "beta") {
            return std::nullopt;
        }
        if (const auto f = attr.dyn_cast<FloatAttribute>()) {
            if (f.data() != 1.0f) {
                return std::nullopt;
            }
        } else if (const auto d = attr.dyn_cast<DoubleAttribute>()) {
            if (d.data() != 1.0) {
                return std::nullopt;
            }
        } else {
            return std::nullopt;
        }
    }
    return AttributeMap{};
}

}  // namespace

SwiGLUFusionPass::SwiGLUFusionPass() : ::pir::Pass("swiglu_fusion_pass", 2) {}

bool SwiGLUFusionPass::CanApplyOn(::pir::Operation * op) const {
    return op != nullptr && op->isa<::pir::ModuleOp>();
}

void SwiGLUFusionPass::Run(::pir::Operation * op) {
    auto module_op = op ? op->dyn_cast<::pir::ModuleOp>() : ::pir::ModuleOp{};
    if (!module_op) {
        return;
    }
    ::pir::Block &              block          = module_op.block();
    auto *                      outputs        = ::pir::GraphOutputs(*this);
    ShapeConstraintIRAnalysis * shape_analysis = nullptr;
    if (auto * program = op->GetParentProgram()) {
        shape_analysis = &ShapeAnalysisManager::Instance().Get(program);
    }

    for (auto it = block.begin(); it != block.end();) {
        auto next = std::next(it);
        glu_detail::TryFuseGatedActivation(&*it, block, outputs, shape_analysis, "pd_op.swish", "pd_op.swiglu",
                                           ExtractSwishAttrs);
        it = next;
    }
}

std::unique_ptr<::pir::Pass> CreateSwiGLUFusionPass() {
    return std::make_unique<SwiGLUFusionPass>();
}

}  // namespace pir

REGISTER_IR_PASS(swiglu_fusion_pass, pir::SwiGLUFusionPass);
