// Copyright (c) 2026 SpacemiT Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <memory>
#include <vector>

#include "paddle/cinn/pass/pass.h"

namespace cinn {
namespace optim {

/// Fuse the per-op top-level `parallel` loops produced by the SPMD strip-mine
/// into a single outer `parallel` loop (the spert launch grid), substituting a
/// shared tile loop var and inserting a `spert_sync` intrinsic between the op
/// bodies. Runs after `Optimize` on the lowered function's stmt body.
class SpmdMergeTileLoopsPass : public FuncPass {
  public:
    explicit SpmdMergeTileLoopsPass(std::vector<bool> barrier_before) :
        FuncPass("spmd_merge_tile_loops"),
        barrier_before_(std::move(barrier_before)) {}

    LogicalResult Run(ir::LoweredFunc fn) override;

  private:
    // Per-op flag (indexed by the top-level loop order): true when a barrier is
    // required before that op because it reads a halo / full-reduce input.
    std::vector<bool> barrier_before_;
};

std::unique_ptr<FuncPass> CreateSpmdMergeTileLoopsPass(std::vector<bool> barrier_before = {});

}  // namespace optim
}  // namespace cinn
