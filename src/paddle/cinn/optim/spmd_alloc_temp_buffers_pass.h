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

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

#include "paddle/cinn/hlir/framework/spmd_scratch_layout.h"
#include "paddle/cinn/ir/stmt.h"
#include "paddle/cinn/pass/pass.h"

namespace cinn {
namespace optim {

/// Derive per-buffer lifetimes from the merged tile-loop body. Sequential
/// guarded statements and condition reads retain separate epochs; each compute
/// For nest remains one conservative epoch. Prepared values read in a serial
/// dispatch loop remain live through its last epoch. The returned byte offsets
/// and peak come from the shared largest-first placement. The allocation pass
/// uses one analysis result for physical offsets and the reported footprint.
hlir::framework::SpmdAllocationPlan ComputeSpmdScratchLayout(const std::vector<ir::Buffer> & temp_bufs,
                                                             const ir::stmt::BlockRef &      body);

/// Materialize `temp_bufs` (intermediate tensors produced by one op and consumed
/// by a later op) into explicit `Alloc` statements inside the merged tile loop,
/// then clear `temp_bufs`. CodeGenCSpine translates each `Alloc` into a pointer
/// into the worker's shared scratch at the buffer's `elem_offset`. This pass
/// calls `ComputeSpmdScratchLayout` on the pre-allocation body and stamps its
/// physical byte offsets. It preserves the tensors' shapes and logical origins.
class SpmdAllocTempBuffersPass : public FuncPass {
  public:
    /// Optional output receives the allocated peak in bytes, or zero without
    /// temp buffers. The caller owns it and keeps it alive through each Run.
    explicit SpmdAllocTempBuffersPass(std::size_t * peak_bytes = nullptr,
        const std::optional<hlir::framework::SpmdAllocationPlan> * expected_layout = nullptr)
        : FuncPass("spmd_alloc_temp_buffers"), peak_bytes_(peak_bytes), expected_layout_(expected_layout) {}

    LogicalResult Run(ir::LoweredFunc fn) override;

  private:
    std::size_t * peak_bytes_;
    const std::optional<hlir::framework::SpmdAllocationPlan> * expected_layout_;
};

std::unique_ptr<FuncPass> CreateSpmdAllocTempBuffersPass(std::size_t * peak_bytes = nullptr,
    const std::optional<hlir::framework::SpmdAllocationPlan> * expected_layout = nullptr);

}  // namespace optim
}  // namespace cinn
