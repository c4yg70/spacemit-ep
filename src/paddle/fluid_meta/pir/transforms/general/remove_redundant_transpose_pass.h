// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Ported from upstream paddle/fluid/pir/transforms/general/
// remove_redundant_transpose_pass.cc, adapted to the stub pd_op dialect
// (ops matched by name instead of typed pd_op classes).

#pragma once

#include <memory>

#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {

/// Removes identity transposes and merges consecutive transposes into a single
/// transpose with a composed permutation.
class RemoveRedundantTransposePass : public ::pir::Pass {
  public:
    RemoveRedundantTransposePass();

  protected:
    void Run(::pir::Operation * op) override;
};

std::unique_ptr<::pir::Pass> CreateRemoveRedundantTransposePass();

}  // namespace pir
