// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/graph_dead_code_elimination_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/quantization_context.h"
#include "paddle/pir/include/core/op_trait.h"

#include <unordered_set>
#include <vector>

#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/value.h"

namespace pir {

GraphDeadCodeEliminationPass::GraphDeadCodeEliminationPass() : ::pir::Pass("graph_dead_code_elimination_pass", 1) {}

bool GraphDeadCodeEliminationPass::CanApplyOn(::pir::Operation * op) const {
    return op->isa<::pir::ModuleOp>();
}

void GraphDeadCodeEliminationPass::Run(::pir::Operation * op) {
    if (!Has(kGraphOutputsAttr)) {
        return;  // no output info: nothing is safe to erase
    }

    auto           module_op = op->dyn_cast<::pir::ModuleOp>();
    ::pir::Block & block     = module_op.block();

    // Seed liveness from the graph outputs.
    const auto &                     outputs = Get<std::vector<::pir::Value>>(kGraphOutputsAttr);
    std::unordered_set<::pir::Value> live(outputs.begin(), outputs.end());
    for (const char * key : { kGraphInputsAttr, kQuantizationInitializersAttr }) {
        if (Has(key)) {
            const auto & bindings = Get<std::vector<Value>>(key);
            live.insert(bindings.begin(), bindings.end());
        }
    }

    std::vector<::pir::Operation *> ops;
    for (auto & o : block) {
        ops.push_back(&o);
    }

    // Reverse walk: an op is live iff any result is live; then its operand
    // producers become live too.
    for (auto it = ops.rbegin(); it != ops.rend(); ++it) {
        bool op_live = (*it)->HasTrait<SideEffectTrait>();
        for (uint32_t i = 0; i < (*it)->num_results(); ++i) {
            if (live.count((*it)->result(i))) {
                op_live = true;
                break;
            }
        }
        if (op_live) {
            for (::pir::Value src : (*it)->operands_source()) {
                if (src && src.defining_op()) {
                    live.insert(src);
                }
            }
        }
    }

    // Erase dead operations in reverse order (consumers before producers) so a
    // producer is never destroyed while a still-unerased consumer uses it.
    for (auto it = ops.rbegin(); it != ops.rend(); ++it) {
        bool dead = !(*it)->HasTrait<SideEffectTrait>();
        for (uint32_t i = 0; i < (*it)->num_results(); ++i) {
            if (live.count((*it)->result(i))) {
                dead = false;
                break;
            }
        }
        if (dead) {
            (*it)->Erase();
        }
    }
}

std::unique_ptr<::pir::Pass> CreateGraphDeadCodeEliminationPass() {
    return std::make_unique<GraphDeadCodeEliminationPass>();
}

}  // namespace pir

REGISTER_IR_PASS(graph_dead_code_elimination_pass, pir::GraphDeadCodeEliminationPass);
