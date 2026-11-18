// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Reduced from upstream .../pir/dialect/kernel/ir/kernel_dialect.h. Only the
// KernelDialect handle the CINN lowering registers (for phi fallback) is kept;
// the kernel ops (PhiKernelOp etc.) were not ported.

#pragma once

#include "paddle/pir/include/core/dialect.h"
#include "paddle/pir/include/core/ir_context.h"

namespace paddle {
namespace dialect {

class KernelDialect : public pir::Dialect {
  public:
    explicit KernelDialect(pir::IrContext * context);

    static const char * name() { return "pd_kernel"; }

    void PrintType(pir::Type type, std::ostream & os) const override {}

    void PrintAttribute(pir::Attribute attr, std::ostream & os) const override {}

    pir::OpPrintFn PrintOperation(const pir::Operation & op) const override { return nullptr; }

  private:
    void initialize();
};

}  // namespace dialect
}  // namespace paddle

IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::KernelDialect)
