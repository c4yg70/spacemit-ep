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

#include "paddle/cinn/optim/spmd_merge_tile_loops_pass.h"

#include <vector>

#include "paddle/cinn/ir/stmt.h"
#include "paddle/cinn/optim/replace_var_with_expr.h"
#include "paddle/cinn/runtime/intrinsic.h"
#include "paddle/common/enforce.h"

namespace cinn {
namespace optim {
namespace {

// The tile loops are the top-level `parallel` For stmts of the body, one per
// fused op, in program order.
std::vector<ir::stmt::For> CollectTileLoops(const ir::stmt::BlockRef & body) {
    std::vector<ir::stmt::For> result;
    for (const ir::stmt::StmtRef & stmt : body->stmts()) {
        if (stmt.isa<ir::stmt::For>()) {
            result.push_back(stmt.as<ir::stmt::For>());
        }
    }
    return result;
}

}  // namespace

LogicalResult SpmdMergeTileLoopsPass::Run(ir::LoweredFunc fn) {
    std::vector<ir::stmt::For> tile_loops = CollectTileLoops(fn->body_block);
    PADDLE_ENFORCE_GT(
        tile_loops.size(), 0UL,
        ::common::errors::InvalidArgument("SpmdMergeTileLoops expects at least one top-level parallel loop"));
    for (const ir::stmt::For & loop : tile_loops) {
        PADDLE_ENFORCE_EQ(
            loop->is_parallel(), true,
            ::common::errors::InvalidArgument("SpmdMergeTileLoops expects every top-level loop to be parallel"));
    }

    if (tile_loops.size() == 1) {
        // Already a single launch: nothing to fuse, no barrier needed.
        return LogicalResult::success();
    }

    // Use the first op's tile loop var as the shared var, and substitute every
    // other op's tile var with it so all ops run under one launch grid. Insert
    // a barrier only before ops that read a halo / full-reduce input; aligned
    // 1:1 ops keep running back-to-back on the same tile.
    PADDLE_ENFORCE_EQ(
        barrier_before_.empty() || barrier_before_.size() == tile_loops.size(), true,
        ::common::errors::InvalidArgument("SpmdMergeTileLoops barrier flags (size {}) do not match tile loop count {}",
                                          barrier_before_.size(), tile_loops.size()));
    const ir::Var                  tile = tile_loops[0]->loop_var();
    std::vector<ir::stmt::StmtRef> merged_stmts;
    for (size_t i = 0; i < tile_loops.size(); ++i) {
        const ir::stmt::For & loop = tile_loops[i];
        if (i > 0) {
            ReplaceVarWithExpr(loop->body(), loop->loop_var(), ir::Expr(tile));
        }
        for (const ir::stmt::StmtRef & stmt : loop->body()->stmts()) {
            merged_stmts.push_back(stmt);
        }
        if (i + 1 < tile_loops.size()) {
            // `barrier_before_[i + 1]` guards the edge into the next op; an
            // empty list keeps the historical always-sync behaviour.
            const bool needs_sync = barrier_before_.empty() || barrier_before_[i + 1];
            if (needs_sync) {
                merged_stmts.push_back(
                    ir::stmt::Evaluate(runtime::IntrinsicCall(cinn::common::Void(), "spert_sync", {})));
            }
        }
    }

    ir::stmt::BlockRef merged_body(merged_stmts);
    ir::stmt::For      merged_loop(tile, tile_loops[0]->min(), tile_loops[0]->extent(), tile_loops[0]->for_type(),
                                   tile_loops[0]->device_api(), merged_body);
    fn->body_block = ir::stmt::BlockRef({ merged_loop });
    return LogicalResult::success();
}

std::unique_ptr<FuncPass> CreateSpmdMergeTileLoopsPass(std::vector<bool> barrier_before) {
    return std::make_unique<SpmdMergeTileLoopsPass>(std::move(barrier_before));
}

}  // namespace optim
}  // namespace cinn
