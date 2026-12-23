// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <memory>
#include <vector>

#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {

// For a validated permutation, will lowering move just one axis without
// involving the innermost axis?
bool IsSingleOuterAxisMove(const std::vector<int64_t> & perm);

// Shared by the semantic frontend and TileCompiler specialization. Rewrites
// one transpose, updates external output handles, and erases the original op.
void RewriteTranspose(Builder & builder, Operation * transpose, std::vector<Value> * outputs);

class TransposeRewritePass : public Pass {
  public:
    TransposeRewritePass();

  protected:
    void Run(Operation * op) override;
};

std::unique_ptr<Pass> CreateTransposeRewritePass();

}  // namespace pir
