// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {

/// Recomputes the static output shape of shape-deterministic ops (transpose,
/// reshape, flatten, concat, split) from their input shapes and attributes.
/// Dynamic dimensions (negative) are propagated; results are written back via
/// Value::set_type.
class ShapeInferencePass : public ::pir::Pass {
  public:
    ShapeInferencePass();

  protected:
    bool CanApplyOn(::pir::Operation * op) const override;
    void Run(::pir::Operation * op) override;
};

std::unique_ptr<::pir::Pass> CreateShapeInferencePass();

}  // namespace pir
