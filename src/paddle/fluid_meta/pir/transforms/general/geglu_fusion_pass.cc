// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/geglu_fusion_pass.h"

#include <iterator>
#include <optional>
#include <string>

#include "paddle/fluid_meta/pir/transforms/general/glu_fusion_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
namespace {

std::optional<AttributeMap> ExtractGeluAttrs(const Operation * op) {
    std::string approximate = "none";
    for (const auto & [name, attr] : op->attributes()) {
        if (glu_detail::IsIgnoredAttr(name, attr)) {
            continue;
        }
        if (name != "approximate") {
            return std::nullopt;
        }
        if (const auto str = attr.dyn_cast<StrAttribute>()) {
            approximate = str.AsString();
        } else if (const auto flag = attr.dyn_cast<BoolAttribute>()) {
            approximate = flag.data() ? "tanh" : "none";
        } else {
            return std::nullopt;
        }
    }
    if (approximate != "none" && approximate != "tanh") {
        return std::nullopt;
    }
    AttributeMap attrs;
    attrs["approximate"] = StrAttribute::get(op->ir_context(), approximate);
    return attrs;
}

}  // namespace

GeGLUFusionPass::GeGLUFusionPass() : ::pir::Pass("geglu_fusion_pass", 2) {}

bool GeGLUFusionPass::CanApplyOn(::pir::Operation * op) const {
    return op != nullptr && op->isa<::pir::ModuleOp>();
}

void GeGLUFusionPass::Run(::pir::Operation * op) {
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
        glu_detail::TryFuseGatedActivation(&*it, block, outputs, shape_analysis, "pd_op.gelu", "pd_op.geglu",
                                           ExtractGeluAttrs);
        it = next;
    }
}

std::unique_ptr<::pir::Pass> CreateGeGLUFusionPass() {
    return std::make_unique<GeGLUFusionPass>();
}

}  // namespace pir

REGISTER_IR_PASS(geglu_fusion_pass, pir::GeGLUFusionPass);
