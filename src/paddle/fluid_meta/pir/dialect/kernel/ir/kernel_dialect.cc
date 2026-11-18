// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Reduced from upstream .../pir/dialect/kernel/ir/kernel_dialect.cc.

#include "paddle/fluid_meta/pir/dialect/kernel/ir/kernel_dialect.h"

namespace paddle {
namespace dialect {

KernelDialect::KernelDialect(pir::IrContext * context) :
    pir::Dialect(name(), context, pir::TypeId::get<KernelDialect>()) {
    initialize();
}

void KernelDialect::initialize() {
    // Kernel ops were not ported; the dialect is registered so the CINN lowering
    // can GetOrRegisterDialect<KernelDialect>() for its phi-fallback path.
}

}  // namespace dialect
}  // namespace paddle

IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::KernelDialect)
