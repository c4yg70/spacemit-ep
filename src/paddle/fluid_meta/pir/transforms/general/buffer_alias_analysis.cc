// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/buffer_alias_analysis.h"

namespace pir {
bool IsBufferView(const Operation * op) {
    if (!op || op->num_results() != 1 || !op->num_operands() || !op->operand_source(0)) return false;
    const auto & name = op->name();
    return name == "pd_op.reshape" || name == "pd_op.flatten" || name == "pd_op.squeeze" ||
           name == "pd_op.unsqueeze" || name == "pd_op.assign";
}

bool IsInplaceConvAdd(const Operation * op) {
    return op && op->name() == "pd_op.conv2d_im2col_mmt4d_with_binary";
}

Value ExactViewRoot(Value value) {
    while (value && IsBufferView(value.defining_op())) value = value.defining_op()->operand_source(0);
    return value;
}

Value InplaceStorageRoot(Value value) {
    while (value) {
        value = ExactViewRoot(value);
        auto * op = value.defining_op();
        if (!IsInplaceConvAdd(op)) break;
        value = op->operand_source(9);
    }
    return value;
}

bool CanOverwriteBuffer(Value residual, Operation * at,
                        const std::vector<Value> & outputs,
                        const std::unordered_set<Value> & immutable,
                        const std::vector<Value> & reads) {
    if (!residual || !at || !at->GetParent()) return false;
    const auto version = ExactViewRoot(residual);
    const auto storage = InplaceStorageRoot(residual);
    if (!storage || !storage.defining_op()) return false;  // External block arguments are borrowed.
    for (auto value : immutable) if (InplaceStorageRoot(value) == storage) return false;
    for (auto value : outputs) if (ExactViewRoot(value) == version) return false;
    for (auto value : reads) if (value && InplaceStorageRoot(value) == storage) return false;
    bool reached = false;
    for (auto & op : *at->GetParent()) {
        if (&op == at) { reached = true; continue; }
        // A view has no memory access, but every later reader of its version
        // participates below, even if the view was formed before this write.
        if (!reached || IsBufferView(&op)) continue;
        for (auto input : op.operands_source()) {
            if (input && ExactViewRoot(input) == version) return false;
        }
    }
    return reached;
}

std::unordered_set<Value> InplaceStorageRoots(const Block & block) {
    std::unordered_set<Value> roots;
    for (const auto & op : block) {
        if (!IsInplaceConvAdd(&op)) continue;
        auto value = op.operand_source(9);
        // Protect each materialized version as well as the initial root. This
        // prevents CSE from introducing new old-value readers across a write.
        while (value) {
            value = ExactViewRoot(value);
            roots.insert(value);
            auto * producer = value.defining_op();
            if (!IsInplaceConvAdd(producer)) break;
            value = producer->operand_source(9);
        }
    }
    return roots;
}
}  // namespace pir
