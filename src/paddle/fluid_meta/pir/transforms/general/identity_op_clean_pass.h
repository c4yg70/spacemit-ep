// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Ported from upstream paddle/fluid/pir/transforms/general/identity_op_clean_pass.cc,
// adapted to the stub pd_op dialect. Removes identity ops: same-dtype cast and
// single-input concat.

#pragma once

#include <memory>

#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {

/// Removes identity operations (useless cast / concat) that pass their input
/// through unchanged.
class IdentityOpCleanPass : public ::pir::Pass {
  public:
    IdentityOpCleanPass();

  protected:
    void Run(::pir::Operation * op) override;
};

std::unique_ptr<::pir::Pass> CreateIdentityOpCleanPass();

}  // namespace pir
