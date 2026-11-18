// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// The Paddle "pd_op" operator dialect (paddle::dialect namespace). Registers the
// 73 generic ops emitted by gen_generic_op.py (pd_op.h), plus the reduced manual
// ops (manual_op.h) and control-flow ops (control_flow_op.h).

#pragma once

#include "paddle/pir/include/core/dialect.h"
#include "paddle/pir/include/core/ir_context.h"

namespace paddle {
namespace dialect {

class OperatorDialect : public ::pir::Dialect {
  public:
    explicit OperatorDialect(::pir::IrContext * context);

    static const char * name() { return "pd_op"; }

    void PrintAttribute(::pir::Attribute attr, std::ostream & os) const override;
};

/// Register the OperatorDialect and every op into the global IrContext.
/// Idempotent and thread-safe; safe to call before each Import.
void RegisterOperatorDialect();

}  // namespace dialect
}  // namespace paddle

IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::OperatorDialect)
