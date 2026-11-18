// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Fuse a decomposed LayerNorm chain into a single pd_op.layer_norm.

#pragma once

#include "paddle/pir/include/pass/pass.h"

namespace pir {

class LayerNormFusionPass : public ::pir::Pass {
  public:
    LayerNormFusionPass();

    void Run(::pir::Operation * op) override;
};

std::unique_ptr<::pir::Pass> CreateLayerNormFusionPass();

}  // namespace pir
