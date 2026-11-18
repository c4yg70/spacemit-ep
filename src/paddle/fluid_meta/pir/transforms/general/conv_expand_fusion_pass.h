// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <memory>
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"

#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {

// Runtime graph inputs, excluding initializers. A missing list disables the pass.

// Mark eligible input-transpose Conv2D paths without changing their logical
// tensors, QDQ boundaries, OIHW weights or padding. Physical expansion belongs
// to kernel dispatch, not this semantic frontend pass.
class ConvExpandFusionPass : public ::pir::Pass {
  public:
    ConvExpandFusionPass();

  protected:
    void Run(::pir::Operation * op) override;
};

std::unique_ptr<::pir::Pass> CreateConvExpandFusionPass();

}  // namespace pir
