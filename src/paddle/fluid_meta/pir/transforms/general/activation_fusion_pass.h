// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <memory>

#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
// Keep dense operations semantic: their floating-point Relu/Clip epilogue is
// represented as attributes, never as a packed-layout or implementation op.
class ActivationFusionPass : public Pass {
  public:
    ActivationFusionPass();

  protected:
    void Run(Operation * op) override;
};

std::unique_ptr<Pass> CreateActivationFusionPass();
}  // namespace pir
