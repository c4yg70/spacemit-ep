// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Swish fusion: Sigmoid(x)*x -> pd_op.swish and canonical HardSigmoid(x)*x ->
// pd_op.hard_swish, with the activation result optionally wrapped in a
// QuantizeLinear+DequantizeLinear round-trip.

#pragma once

#include <memory>

#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {

/// Fuses Sigmoid+Mul into pd_op.swish and canonical HardSigmoid+Mul into
/// pd_op.hard_swish (generic pd_ops emitted from ops.yaml).
class SwishFusionPass : public ::pir::Pass {
  public:
    SwishFusionPass();

  protected:
    void Run(::pir::Operation * op) override;
};

std::unique_ptr<::pir::Pass> CreateSwishFusionPass();

}  // namespace pir
