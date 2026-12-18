// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include "paddle/pir/include/pass/pass.h"

namespace pir {

// Fuses same-shape floating-point `pd_op.multiply(pd_op.swish(x), gate)`
// (or commuted operand order) into `pd_op.swiglu(x, gate)`.
class SwiGLUFusionPass : public ::pir::Pass {
  public:
    SwiGLUFusionPass();
    bool CanApplyOn(::pir::Operation * op) const override;
    void Run(::pir::Operation * op) override;
};

std::unique_ptr<::pir::Pass> CreateSwiGLUFusionPass();

}  // namespace pir
