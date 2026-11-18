// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Fuse the decomposed erf-GELU chain into a single pd_op.gelu.

#pragma once

#include "paddle/pir/include/pass/pass.h"

namespace pir {

class GeluFusionPass : public ::pir::Pass {
  public:
    GeluFusionPass();

    void Run(::pir::Operation * op) override;
};

std::unique_ptr<::pir::Pass> CreateGeluFusionPass();

}  // namespace pir
