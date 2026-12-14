// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Squeeze-and-excitation module fusion: Spatial mean/GAP + Conv(1x1) + Activation0 +
// Conv(1x1) + Activation1 + Mul(residual) -> pd_op.se_module. Activations independently
// support relu/swish/sigmoid. Complete INT8 boundaries permit a half-precision
// interior, bypassing matching activation QDQ while folding parameter DQ.
// A nonnegative signed INT8 FC QDQ may supply an encoded first ReLU.

#pragma once

#include <memory>

#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {

/// Fuses the SE block (GAP + two activated 1x1 convs + broadcast mul)
/// into pd_op.se_module.
class SEModuleFusionPass : public ::pir::Pass {
  public:
    explicit SEModuleFusionPass(bool bind_qdq = true);

  protected:
    void Run(::pir::Operation * op) override;

  private:
    bool bind_qdq_;
};

std::unique_ptr<::pir::Pass> CreateSEModuleFusionPass(bool bind_qdq = true);

}  // namespace pir
