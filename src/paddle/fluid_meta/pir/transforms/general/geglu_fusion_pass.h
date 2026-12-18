// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include "paddle/pir/include/pass/pass.h"

namespace pir {

// Fuses `mul(gelu(x, approximate), gate)` / `mul(gate, gelu(x, approximate))`
// into `pd_op.geglu(x, gate)` when both inputs are non-quantized FP32/FP16
// tensors proven to have identical shapes (no broadcasting).
class GeGLUFusionPass : public ::pir::Pass {
  public:
    GeGLUFusionPass();
    bool CanApplyOn(::pir::Operation * op) const override;
    void Run(::pir::Operation * op) override;
};

std::unique_ptr<::pir::Pass> CreateGeGLUFusionPass();

}  // namespace pir
