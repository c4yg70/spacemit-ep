// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {

/// Removes operations whose results are not reachable from the graph outputs.
class GraphDeadCodeEliminationPass : public ::pir::Pass {
  public:
    GraphDeadCodeEliminationPass();
    bool CanApplyOn(::pir::Operation * op) const override;

  protected:
    void Run(::pir::Operation * op) override;
};

std::unique_ptr<::pir::Pass> CreateGraphDeadCodeEliminationPass();

}  // namespace pir
