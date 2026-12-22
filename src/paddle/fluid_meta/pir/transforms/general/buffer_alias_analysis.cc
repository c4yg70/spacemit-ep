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

Value ExactViewRoot(Value value) {
    while (value && IsBufferView(value.defining_op())) value = value.defining_op()->operand_source(0);
    return value;
}
}  // namespace pir
