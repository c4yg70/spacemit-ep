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

#include "paddle/cinn/optim/spmd_alloc_temp_buffers_pass.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "paddle/cinn/ir/tensor.h"
#include "paddle/cinn/ir/utils/ir_nodes_collector.h"
#include "paddle/common/enforce.h"

namespace cinn {
namespace optim {
namespace {

// Conditions and call arguments may reference a tensor anywhere in an
// expression, including through a Load or a guarded row pointer.
void CollectExpressionReads(const ir::Expr & expression, int64_t op,
                            std::unordered_map<std::string, int64_t> * death) {
    for (const auto & node : ir::ir_utils::CollectIRNodes(
             expression, [](const Expr * x) { return x->as_tensor() != nullptr; })) {
        const auto * tensor = node.as_tensor();
        if (tensor != nullptr && tensor->buffer.defined()) {
            auto & last_read = (*death)[tensor->buffer->name];
            last_read = std::max(last_read, op);
        }
    }
}

// Collect the scratch-buffer access facts inside ONE op's kernel loop nest,
// recording for each buffer name the op index at which it is first WRITTEN
// (birth) and last READ (death). A write also extends the buffer's death to its
// own op (a buffer is live from first write through last read). The traversal
// descends through For (loop axes of the same op) and IfThenElse, and stops at
// Evaluate nodes — an `ir::Call` there is a kernel / copy / epilogue call whose
// read/write args carry the accessed buffers.
//
// An argument is an arbitrary EXPRESSION, not necessarily a bare tensor: the
// v2 row-table ABI passes feature rows as `cond ? tensor+offset : nullptr`
// address exprs (spe_row_ptr), and pack/im2col calls mix tensors, offsets and
// scalars. Every tensor reference ANYWHERE inside the argument therefore
// touches the buffer — the bare-tensor check used to miss exactly the
// row-pointer reads, which pinned a producer's death at its write and let the
// allocator hand its slot to a later buffer while the row table still read it.
void CollectOpAccess(const ir::stmt::StmtRef & s, int64_t op,
                     std::unordered_map<std::string, int64_t> * birth,
                     std::unordered_map<std::string, int64_t> * death) {
    if (s.isa<ir::stmt::Evaluate>()) {
        auto ev = s.as<ir::stmt::Evaluate>();
        const auto * call = ev->value().As<ir::Call>();
        if (call == nullptr) {
            return;
        }
        const auto record_write = [ & ](const ir::Expr & arg) {
            for (const auto & node : ir::ir_utils::CollectIRNodes(
                     arg, [ ](const Expr * x) { return x->as_tensor() != nullptr; })) {
                const auto * t = node.as_tensor();
                if (t != nullptr && t->buffer.defined()) {
                    const auto & name = t->buffer->name;
                    if (birth->find(name) == birth->end()) {
                        (*birth)[name] = op;
                    }
                    auto & d      = (*death)[name];
                    d             = std::max(d, op);
                }
            }
        };
        for (const auto & r : call->read_args) {
            CollectExpressionReads(r, op, death);
        }
        for (const auto & w : call->write_args) {
            record_write(w);
        }
    } else if (s.isa<ir::stmt::For>()) {
        for (const auto & sub : s.as<ir::stmt::For>()->body()->stmts()) {
            CollectOpAccess(sub, op, birth, death);
        }
    } else if (s.isa<ir::stmt::IfThenElse>()) {
        auto ite = s.as<ir::stmt::IfThenElse>();
        CollectExpressionReads(ite->condition(), op, death);
        for (const auto & sub : ite->true_case()->stmts()) {
            CollectOpAccess(sub, op, birth, death);
        }
        for (const auto & sub : ite->false_case()->stmts()) {
            CollectOpAccess(sub, op, birth, death);
        }
    }
}

// Whether a top-level For is a DISPATCH layer (the parallel worker loop / the
// tile_inner loop emitted by BucketLower) rather than an op's own loop-schedule
// For nest. Structural, never a loop-variable-name convention: a dispatch For's
// body carries the per-op tile guards (IfThenElse statements, possibly mixed
// with group_prepare memcpys / spert_sync barriers), directly or through
// single-For wrappers with bare Evaluates around them
// (`shared_loop { prepare; inner_loop { guards } }`). This classifier is used
// only at dispatch level; compute loops inside a guard may also contain Ifs
// and must remain opaque to the guard-sequence walker.
bool IsDispatchFor(const ir::stmt::For & f) {
    const auto & stmts = f->body()->stmts();
    for (const auto & s : stmts) {
        if (s.isa<ir::stmt::IfThenElse>()) {
            return true;
        }
    }
    // Strip bare Evaluates (prepare memcpys / barriers) and look through a
    // single remaining For wrapper.
    const ir::stmt::StmtRef * only_for = nullptr;
    for (const auto & s : stmts) {
        if (s.isa<ir::stmt::Evaluate>()) {
            continue;
        }
        if (!s.isa<ir::stmt::For>() || only_for != nullptr) {
            return false;  // more than one non-Evaluate statement: not a wrapper
        }
        only_for = &s;
    }
    if (only_for != nullptr) {
        return IsDispatchFor(only_for->as<ir::stmt::For>());
    }
    return false;
}

// Walk the worker loop body and split it into ops. At the dispatch level:
//   * tile-guard IfThenElse nodes keep sequential branch statements distinct,
//     including guards combined by IfFusionPass. Each condition has a read
//     epoch; each compute For nest remains one conservative epoch. Aggregating
//     first write and last read/write across the branch sequence preserves
//     dependencies shared by branches or by later common consumers;
//   * a bare Evaluate (a group_prepare memcpy before the guards, or a
//     spert_sync barrier between folded groups) takes its OWN op index, so a
//     prepare-staged buffer's birth lands at its copy and its death at the
//     consuming compute op;
//   * a dispatch For (shared_loop / inner_loop) is transparent and descended.
// Inside a tile guard, nested conditional sequences remain transparent,
// while every compute For and all its nested accesses occupy one epoch.
//
// A SERIAL dispatch For (the inner tile loop) repeats its body k times per
// worker; its [first, last] op indices are recorded as a repeat range. A
// buffer born BEFORE the range but read inside it (a group_prepare constant)
// is re-read on EVERY iteration, so its true death is the range's end — see
// ComputeSpmdScratchLayout.
// At guard level, sequential statements retain separate epochs through
// nested conditionals. Compute For nests remain opaque: splitting their body
// could reuse storage that is read again on the next loop iteration.
// Hoisted preparation and compute statements also retain separate epochs.
void CollectGuardCaseOps(const ir::stmt::BlockRef & case_body, int64_t * op,
                         std::unordered_map<std::string, int64_t> * birth,
                         std::unordered_map<std::string, int64_t> * death) {
    for (const auto & sub : case_body->stmts()) {
        if (sub.isa<ir::stmt::IfThenElse>()) {
            const auto conditional = sub.as<ir::stmt::IfThenElse>();
            CollectExpressionReads(conditional->condition(), *op, death);
            ++(*op);
            CollectGuardCaseOps(conditional->true_case(), op, birth, death);
            CollectGuardCaseOps(conditional->false_case(), op, birth, death);
        } else {
            // Do not re-enter dispatch classification for a compute For, even
            // when its body contains a conditional.
            CollectOpAccess(sub, *op, birth, death);
            ++(*op);
        }
    }
}

void WalkOps(const ir::stmt::StmtRef & s, int64_t * op,
             std::unordered_map<std::string, int64_t> * birth,
             std::unordered_map<std::string, int64_t> * death,
             std::vector<std::pair<int64_t, int64_t>> * repeat_ranges,
             bool dispatch_level = true) {
    if (s.isa<ir::stmt::For>()) {
        auto for_stmt = s.as<ir::stmt::For>();
        if (dispatch_level && IsDispatchFor(for_stmt)) {
            const int64_t range_start = *op;
            for (const auto & sub : for_stmt->body()->stmts()) {
                WalkOps(sub, op, birth, death, repeat_ranges, dispatch_level);
            }
            if (!for_stmt->is_parallel()) {
                repeat_ranges->emplace_back(range_start, *op - 1);
            }
        } else {
            CollectOpAccess(s, *op, birth, death);
            ++(*op);
        }
    } else if (s.isa<ir::stmt::IfThenElse>()) {
        auto ite = s.as<ir::stmt::IfThenElse>();
        CollectExpressionReads(ite->condition(), *op, death);
        if (dispatch_level) {
            ++(*op);
            CollectGuardCaseOps(ite->true_case(), op, birth, death);
            CollectGuardCaseOps(ite->false_case(), op, birth, death);
        } else {
            for (const auto & sub : ite->true_case()->stmts()) {
                WalkOps(sub, op, birth, death, repeat_ranges, dispatch_level);
            }
            for (const auto & sub : ite->false_case()->stmts()) {
                WalkOps(sub, op, birth, death, repeat_ranges, dispatch_level);
            }
        }
    } else if (s.isa<ir::stmt::Evaluate>()) {
        CollectOpAccess(s, *op, birth, death);
        if (dispatch_level) {
            ++(*op);
        }
    }
}

hlir::framework::SpmdAllocationPlan ComputeSpmdScratchLayoutImpl(
    const std::vector<ir::Buffer> & temp_bufs,
    const ir::stmt::BlockRef & body,
    std::unordered_map<std::string, int64_t> * birth_out) {
    // A buffer's [birth, death] spans sequential statement epochs from its
    // first write through its last read/write. Conditions retain their reads;
    // compute loops retain all accesses at one conservative epoch. A/B/C all
    // enter the same largest-first placement used for final admission.
    std::unordered_map<std::string, int64_t> birth;
    std::unordered_map<std::string, int64_t> death;
    std::vector<std::pair<int64_t, int64_t>> repeat_ranges;
    int64_t                                  op = 0;
    for (const auto & stmt : body->stmts()) {
        WalkOps(stmt, &op, &birth, &death, &repeat_ranges);
    }

    std::vector<hlir::framework::SpmdScratchInterval> intervals;
    intervals.reserve(temp_bufs.size());
    for (const ir::Buffer & buf : temp_bufs) {
        const int64_t bytes = static_cast<int64_t>(buf->numel()) * buf->dtype.bytes();
        int64_t       b     = birth.count(buf->name) ? birth[buf->name] : 0;
        int64_t       d     = death.count(buf->name) ? death[buf->name] : 0;
        // A serial dispatch loop repeats its body per worker; a buffer born
        // BEFORE the loop and read INSIDE it (a group_prepare constant staged
        // once, consumed every iteration) is re-read on every iteration, so its
        // death extends to the loop's end. Loop-local buffers (born inside the
        // range) are rewritten before every read and keep their per-iteration
        // interval.
        for (const auto & [range_start, range_end] : repeat_ranges) {
            if (b < range_start && d >= range_start && d <= range_end) {
                d = range_end;
            }
        }
        intervals.push_back({ buf->name, bytes, b, d });
    }

    if (birth_out != nullptr) {
        *birth_out = std::move(birth);
    }
    return hlir::framework::SimulateSpmdAllocation(intervals);
}

}  // namespace

hlir::framework::SpmdAllocationPlan ComputeSpmdScratchLayout(const std::vector<ir::Buffer> & temp_bufs,
                                                             const ir::stmt::BlockRef &      body) {
    return ComputeSpmdScratchLayoutImpl(temp_bufs, body, nullptr);
}

LogicalResult SpmdAllocTempBuffersPass::Run(ir::LoweredFunc fn) {
    if (fn->temp_bufs.empty()) {
        PADDLE_ENFORCE_EQ(!expected_layout_ || !*expected_layout_ ||
            ((*expected_layout_)->peak_bytes == 0 && (*expected_layout_)->offset_by_name.empty()), true,
            ::common::errors::InvalidArgument("approved scratch buffers are missing before allocation"));
        if (peak_bytes_ != nullptr) {
            *peak_bytes_ = 0;
        }
        return LogicalResult::success();
    }

    // The explicit group composer produces one top-level worker For; its body
    // holds the merged per-op compute.
    PADDLE_ENFORCE_EQ(fn->body_block->stmts().size(), 1UL,
                      ::common::errors::InvalidArgument("SpmdAllocTempBuffers expects a single top-level tile loop"));
    ir::stmt::For      tile_loop = fn->body_block->stmts()[0].as<ir::stmt::For>();
    ir::stmt::BlockRef body      = tile_loop->body();

    std::unordered_map<std::string, int64_t> birth;
    const hlir::framework::SpmdAllocationPlan layout = ComputeSpmdScratchLayoutImpl(fn->temp_bufs, body, &birth);

    if (expected_layout_ && *expected_layout_) {
        PADDLE_ENFORCE_EQ(layout.peak_bytes == (*expected_layout_)->peak_bytes &&
                          layout.offset_by_name == (*expected_layout_)->offset_by_name, true,
                          ::common::errors::InvalidArgument("approved and final scratch layouts disagree"));
    }

    // Names may contain process addresses. Eliminate dependence on temp_bufs
    // collection / pointer order by emitting declarations in first-write order
    // (buffers never written by a Call ordered last), with physical offset as
    // the tie-breaker. This changes declarations only; the approved storage
    // layout stays fixed.
    struct OrderedBuffer {
        int64_t    unwritten_rank;
        int64_t    birth_epoch;
        int64_t    offset;
        ir::Buffer buffer;
    };
    std::vector<OrderedBuffer> ordered;
    ordered.reserve(fn->temp_bufs.size());
    for (const ir::Buffer & buffer : fn->temp_bufs) {
        const auto offset_it = layout.offset_by_name.find(buffer->name);
        PADDLE_ENFORCE_NE(offset_it, layout.offset_by_name.end(),
                          ::common::errors::InvalidArgument("missing scratch layout offset for buffer: %s",
                                                            buffer->name));
        const auto birth_it = birth.find(buffer->name);
        ordered.push_back({ birth_it == birth.end() ? int64_t{ 1 } : int64_t{ 0 },
                            birth_it == birth.end() ? int64_t{ 0 } : birth_it->second, offset_it->second, buffer });
    }
    std::stable_sort(ordered.begin(), ordered.end(), [](const OrderedBuffer & a, const OrderedBuffer & b) {
        return std::tie(a.unwritten_rank, a.birth_epoch, a.offset) <
               std::tie(b.unwritten_rank, b.birth_epoch, b.offset);
    });
    for (std::size_t i = 0; i < ordered.size(); ++i) {
        fn->temp_bufs[i] = std::move(ordered[i].buffer);
    }

    // Lay the buffers out at their (possibly shared) physical byte offsets and
    // emit the Alloc statements at the tile-loop head, then the compute body.
    std::vector<ir::stmt::StmtRef> new_stmts;
    new_stmts.reserve(fn->temp_bufs.size() + body->stmts().size());
    for (ir::Buffer & buf : fn->temp_bufs) {
        // TileView materialization owns logical index translation. The
        // allocator may only assign a fresh physical byte offset; accepting a
        // pre-existing non-zero value would silently apply a second offset.
        PADDLE_ENFORCE_EQ(buf->elem_offset.is_constant(), true,
                          ::common::errors::InvalidArgument(
                              "temporary buffer elem_offset must be a constant physical allocation offset"));
        PADDLE_ENFORCE_EQ(
            buf->elem_offset.as_int64(), 0,
            ::common::errors::InvalidArgument("temporary buffer already carries a physical allocation offset"));
        buf->elem_offset = ir::Expr(layout.offset_by_name.at(buf->name));
        new_stmts.push_back(ir::stmt::Alloc(buf, buf->dtype, buf->shape, ir::Expr(), ir::Expr()));
    }
    for (const ir::stmt::StmtRef & stmt : body->stmts()) {
        new_stmts.push_back(stmt);
    }
    body->set_stmts(new_stmts);

    // The buffers are now addressed explicitly in the body; codegen must not
    // emit them again.
    fn->temp_bufs.clear();
    if (peak_bytes_ != nullptr) {
        *peak_bytes_ = static_cast<std::size_t>(layout.peak_bytes);
    }
    return LogicalResult::success();
}

std::unique_ptr<FuncPass> CreateSpmdAllocTempBuffersPass(std::size_t * peak_bytes,
    const std::optional<hlir::framework::SpmdAllocationPlan> * expected_layout) {
    return std::make_unique<SpmdAllocTempBuffersPass>(peak_bytes, expected_layout);
}

}  // namespace optim
}  // namespace cinn
