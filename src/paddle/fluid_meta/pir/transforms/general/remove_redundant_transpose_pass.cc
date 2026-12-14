// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Ported from upstream paddle/fluid/pir/transforms/general/
// remove_redundant_transpose_pass.cc. Two rewrites:
//   1. transpose(x, identity_perm) -> x
//   2. transpose(transpose(x, p1), p2) -> transpose(x, p1 ∘ p2)

#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/remove_redundant_transpose_pass.h"

#include <string>
#include <vector>
#include <algorithm>

#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/operation.h"

namespace pir {

namespace {

bool IsNamed(::pir::Operation * op, const char * name) {
    return op != nullptr && op->name() == name;
}

bool IsIdentityPerm(const std::vector<int64_t> & perm) {
    for (size_t i = 0; i < perm.size(); ++i) {
        if (perm[i] != static_cast<int64_t>(i)) {
            return false;
        }
    }
    return true;
}

bool Exported(::pir::Value value, const std::vector<::pir::Value> * outputs) {
    return outputs && std::find(outputs->begin(), outputs->end(), value) != outputs->end();
}

void FoldToInput(::pir::Operation * op, ::pir::Value input, std::vector<::pir::Value> * outputs) {
    ReplaceValueAndOutputs(op->result(0), input, outputs);
    op->Erase();
}

// Creates a new pd_op.transpose of `input` with the composed `perm`, carrying
// the outer op's result type.
::pir::Operation * CreateTranspose(::pir::Operation * outer, ::pir::Value input, const std::vector<int64_t> & perm) {
    auto * ctx     = outer->ir_context();
    auto   op_info = ctx->GetRegisteredOpInfo("pd_op.transpose");

    std::vector<::pir::Attribute> perm_attrs;
    perm_attrs.reserve(perm.size());
    for (int64_t p : perm) {
        perm_attrs.push_back(::pir::Int64Attribute::get(ctx, p));
    }
    ::pir::AttributeMap attrs;
    attrs["perm"] = ::pir::ArrayAttribute::get(ctx, perm_attrs);

    std::vector<::pir::Type> result_types;
    for (uint32_t i = 0; i < outer->num_results(); ++i) {
        result_types.push_back(outer->result(i).type());
    }
    return ::pir::Operation::Create({ input }, attrs, result_types, op_info);
}

bool TryRewrite(::pir::Operation * op, ::pir::Block & block, std::vector<::pir::Value> * outputs) {
    if (!IsNamed(op, "pd_op.transpose")) {
        return false;
    }

    const auto outer_perm = ReadIntegerArrayAttr(op->attribute("perm"));
    if (!outer_perm || outer_perm->empty()) {
        return false;
    }
    const auto & perm2 = *outer_perm;

    // Pattern 2: merge consecutive transposes.
    auto * inner = op->operand_source(0).defining_op();
    if (IsNamed(inner, "pd_op.transpose")) {
        const auto inner_perm = ReadIntegerArrayAttr(inner->attribute("perm"));
        if (inner_perm && inner_perm->size() == perm2.size()) {
            const auto & perm1 = *inner_perm;
            std::vector<int64_t> composed(perm2.size());
            bool                 valid = true;
            for (size_t i = 0; i < perm2.size(); ++i) {
                if (perm2[i] < 0 || perm2[i] >= static_cast<int64_t>(perm1.size())) {
                    valid = false;
                    break;
                }
                composed[i] = perm1[perm2[i]];
            }
            if (valid) {
                if (IsIdentityPerm(composed)) {
                    FoldToInput(op, inner->operand_source(0), outputs);
                    if (inner->use_empty() && !Exported(inner->result(0), outputs)) {
                        inner->Erase();
                    }
                    return true;
                }
                auto *                 fused = CreateTranspose(op, inner->operand_source(0), composed);
                ::pir::Block::Iterator pos   = *op;
                block.insert(pos, fused);
                ReplaceValueAndOutputs(op->result(0), fused->result(0), outputs);
                op->Erase();
                if (inner->use_empty() && !Exported(inner->result(0), outputs)) {
                    inner->Erase();
                }
                return true;
            }
        }
        return false;
    }

    // Pattern 1: identity transpose.
    if (IsIdentityPerm(perm2)) {
        FoldToInput(op, op->operand_source(0), outputs);
        return true;
    }
    return false;
}

}  // namespace

RemoveRedundantTransposePass::RemoveRedundantTransposePass() : ::pir::Pass("remove_redundant_transpose_pass", 2) {}

void RemoveRedundantTransposePass::Run(::pir::Operation * op) {
    auto           module_op = op->dyn_cast<::pir::ModuleOp>();
    ::pir::Block & block     = module_op.block();
    auto *         outputs   = ::pir::GraphOutputs(*this);

    std::vector<::pir::Operation *> ops;
    for (auto & o : block) {
        ops.push_back(&o);
    }
    for (auto * o : ops) {
        if (o == nullptr || o->GetParent() == nullptr) {
            continue;
        }
        TryRewrite(o, block, outputs);
    }
}

std::unique_ptr<::pir::Pass> CreateRemoveRedundantTransposePass() {
    return std::make_unique<RemoveRedundantTransposePass>();
}

}  // namespace pir

REGISTER_IR_PASS(remove_redundant_transpose_pass, pir::RemoveRedundantTransposePass);
