// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Tile-body loop schedule (the third layer of the tile-compiler decision
// stack: micro-tile -> fusion/TCM -> loop schedule).
//
// The schedule is RULE-DERIVED, not hand-written per op. Each lowered kernel
// call declares the loop variables its addressing depends on (`loop_deps`) —
// that is the only per-op "fact" a lowering supplies. The executor then
// derives, by one rule, where each call must live:
//
//   placement(call) = max( index-of(v) over v in call.loop_deps )
//
// i.e. a call sits in the innermost loop axis it depends on, and is re-executed
// by every axis nested inside that. A call that does not depend on an inner
// block axis is therefore hoisted out of it automatically (e.g. the im2col/pack
// of a conv hoist out of the ocb loop, cutting their execution count from
// Nblock*Mblock to Mblock) — no per-op hoist rule, no case-by-case strategy.
//
// The default (empty) decision reproduces the loop-axis declaration order and
// the derived placements, so correctness follows from the declared facts.

#pragma once

#include <utility>
#include <vector>

#include "paddle/cinn/ir/ir.h"
#include "paddle/cinn/ir/stmt.h"

namespace cinn::hlir::spe {

/// One read from a tensor outside the call's named loop-local scratch set. Its
/// containing field selects DDR or group-level TCM residency. `numel` is the
/// base-macro-step volume for one call; every named block axis scales it
/// multiplicatively, and call placement supplies the execution count.
struct ExternalReadAccess {
    int64_t              numel{ 0 };
    std::vector<ir::Var> scale_axes;
    // Zero inherits SpeCallDecl::access_elem_bytes. A non-zero value describes
    // a differently typed operand (for example f32 bias on an f16 conv).
    int64_t              elem_bytes{ 0 };
    // Optional macro-step footprint whose current byte size is the access
    // volume. This represents affine pack windows that are not a pure product
    // of scale axes without adding another capacity object.
    std::string          footprint;
    // The kernel clips these scaled axes to the active microblock count.
    std::vector<ir::Var> tail_clipped_axes;
};

/// One lowered kernel call plus the access facts the schedule derives from:
/// which loop variables its addressing depends on, which loop-local scratch
/// buffers it writes/reads, and how many elements each write produces. These are
/// the declared FACTS; placement, swap legality and the cost model are all
/// RULE-derived from them — no per-op hoist, swap or ordering strategy.
struct SpeCallDecl {
    ir::Expr                call;        // an ir::Call expression (evaluate'd)
    std::vector<ir::Var>    loop_deps;   // loop vars the call's indices depend on
    std::vector<std::string> writes;      // loop-local scratch buffers written by this call
    std::vector<std::string> reads;       // loop-local scratch buffers read by this call
    std::vector<int64_t>    write_numel; // element count per written buffer (aligned with `writes`);
                                         // the cost model weights a write call's redundancy by this
    // Per-write macro-step scale axis (aligned with `writes`): the block loop var whose
    // step linearly scales `write_numel[w]`; an undefined var means the write's size is
    // macro-step independent (e.g. the weight stage depends on N only, not M). The
    // solver scales `write_numel` by the chosen macro step before costing, so the
    // pack/im2col write cost stays macro-step invariant (numel ∝ M, exec_count ∝ 1/M)
    // while the weight-copy cost shrinks as M grows. Named (not a positional index)
    // so a reordered axis list never desynchronises the scale target.
    std::vector<ir::Var>    write_scale;
    int64_t                 write_cost{1};  // per-element cost of the write, relative to a contiguous
                                            // copy (= 1). Gather/transform writes (im2col / pack /
                                            // tile_cpy) scale by kGatherWriteCost so the solver stops
                                            // trading an expensive gather for a cheap weight copy.
    // Stable call identity: the apply side fills `call` by id, so loop_deps / writes /
    // reads / write_numel / write_scale stay the declarer's single source of truth and
    // are never re-declared by the lowering.
    std::string             id;
    // Declared by compute calls (the scratch consumer that writes the group output, not
    // a loop-local scratch): its non-scratch output writes are disjoint across iterations
    // of every loop axis it depends on. This is what makes reordering the axes it sits
    // inside legal — the RAW hazard rule alone cannot see output aliasing, because
    // `writes` only records loop-local scratch. A compute call that does NOT declare this
    // is treated as order-sensitive (its dependent axes stay at their declared position).
    bool                    writes_disjoint_output{false};
    // Optional exact per-call read volume for each scratch buffer in `reads`.
    // A zero/missing entry means "read the current buffer footprint".  When an
    // entry is present, `read_scale` names the macro axis that scales it.  This
    // is needed for a whole-resident weight buffer: the footprint is the whole
    // tensor, while one compute call reads only its current N block.
    std::vector<int64_t>    read_numel;
    std::vector<ir::Var>    read_scale;
    // Optional per-read element width (aligned with `reads`); zero/missing
    // inherits access_elem_bytes.
    std::vector<int64_t>            read_elem_bytes;
    int64_t                 access_elem_bytes{1};
    std::vector<ExternalReadAccess> ddr_reads;
    // Reads from an in-group producer's TCM tensor that is not one of this
    // call's loop-local named scratch buffers (for example im2col reading the
    // previous fused conv's output).
    std::vector<ExternalReadAccess> tcm_tensor_reads;
    int64_t                         compute_ops{ 0 };
    std::vector<ir::Var>            compute_scale_axes;
    // Subset of compute_scale_axes whose kernel clips the last macro block.
    // Count ceil(extent/base_block) base blocks across the axis instead of
    // ceil(extent/macro_step)*scale. Base micro-block rounding is preserved.
    // Each axis must also be in loop_deps; other traffic still counts calls.
    std::vector<ir::Var>            compute_tail_clipped_axes;
    // An operator may lower one scheduled computation into several calls and
    // local loops (for example pooling followed by channel-wise requantization).
    // These statements retain the enclosing computation's access/placement facts.
    std::vector<ir::stmt::StmtRef> lowered_stmts;
    // Optional slot-aligned multi-axis read volumes. When supplied, these
    // replace read_scale; read_numel is the volume at one base microblock.
    std::vector<std::vector<ir::Var>> read_scale_axes;
    std::vector<std::vector<ir::Var>> read_tail_clipped_axes;
    // An opted-in write uses write_numel/write_scale and active microblocks,
    // independently of allocation capacity. Empty entries retain full writes.
    std::vector<std::vector<ir::Var>> write_tail_clipped_axes;
    // Explicit byte-equivalent transform work, independent of physical writes
    // and scratch capacity. Tail clipping counts active base microblocks.
    int64_t                           operation_bytes{ 0 };
    std::vector<ir::Var>              operation_scale_axes;
    std::vector<ir::Var>              operation_tail_clipped_axes;
};

/// Per-element cost weight of a gather/transform scratch write (im2col / pack /
/// tile_cpy) relative to a contiguous staging copy. Such a write reads its source
/// with stride + boundary checks and transposes it, touching far fewer useful
/// bytes per cache line than a memcpy; re-executing it is far more expensive than
/// re-executing an equal-sized memcpy, so the schedule cost model must not treat
/// the two as interchangeable by element count alone.
constexpr int64_t kGatherWriteCost = 8;

/// Historical copy-like cost assumption for existing convolution pack sites.
/// This is not a hardware guarantee: spe_pack also gathers and rearranges rows.
/// Constant MatMul uses kGatherWriteCost as a conservative transformation proxy
/// after real-TCM pack/copy measurements and full-block validation. Convolution
/// callers (including those sharing spe_pack) have not been recalibrated here.
constexpr int64_t kPackWriteCost = 1;

/// Per-call fixed cost of the compute kernel (the scratch consumer whose writes
/// are the group output, not a scratch buffer). Its execution count is
/// order-independent but macro-step-dependent (it drops as the M/N tiles grow),
/// so without this term the solver has no signal to enlarge the N tile: the
/// weight-copy write cost is N-invariant (numel ∝ N, exec ∝ 1/N) while the
/// compute call count shrinks as 1/(M*N). Scaling each compute call by a fixed
/// cost (in write-cost units) gives the N axis a real gradient, so the solver
/// enlarges both tiles until the scratch footprint hits the shared buffer.
constexpr int64_t kComputeCallCost = 128;

/// One loop axis of a tile body. `block == 0` is an element axis (step 1);
/// `block > 0` is a block axis stepped by `block` (its upper bound is
/// ceil(extent / block)). Every loop starts at ordinal zero. The lowering
/// maps the ordinal to the output's coordinates with MakeOutputAxisBlock;
/// a halo changes the logical beginning, never the ordinal's lower bound.
///
/// `max_scale` is the largest whole multiple of `block` the macro-step solver
/// may try (1 = the block axis is fixed at `block`). The solver walks every
/// multiple 1..max_scale, prunes those whose scratch footprint overflows the
/// shared buffer, and keeps the cheapest — the macro step (M/N tile) is thus a
/// cost-model decision, not a lowering-side constant.
struct LoopAxis {
    ir::Var  var;
    ir::Expr extent;
    int64_t  block;
    int64_t  max_scale{ 1 };
    // Whether this axis may leave its declared position during the solve. A block axis
    // marked true may cross element axes (its slot is free); element axes stay in their
    // declared relative order regardless. Default false, so only axes a builder
    // explicitly marks participate in crossing.
    bool     allow_interchange{ false };
    // When defined, this axis may only scale past 1 once the named block axis is
    // already at its max_scale. The mmt4d/direct conv H axis uses this: folding
    // rows into a flat M is only contiguous once the W macro step covers the
    // full row, so H may scale only after W is fully scaled.
    ir::Var  requires_full;
    // Output tensor axis this loop advances, or -1 when the loop does not
    // directly index an output dimension. Group halo analysis uses this
    // explicit mapping instead of knowing op-family loop variable names.
    int64_t  output_axis{ -1 };
    // Preserve the existing macro-step eligibility during the ordinal
    // migration. False pins a halo axis at base block 1; true keeps max_scale.
    // This is a schedule constraint, not a coordinate convention. Relaxing it
    // requires separate footprint and kernel validation.
    bool     allow_macro_steps_with_halo{ false };
};

/// Scratch-buffer footprint for the TCM capacity constraint. `base_bytes` is
/// the buffer's byte size at the base macro step (every block axis at `block`);
/// `scale_bytes` (aligned with `scale_axes`) is the extra bytes added per +1
/// macro-step multiple on the axis named by `scale_axes` (block-axis indices into
/// `axes`). A buffer whose size grows linearly from a non-zero base (e.g. the
/// direct-conv feature pack, whose mc = m_blocks - 1 + mc_window carries a
/// constant mc_window - 1 term) is expressed exactly as
///   footprint = base_bytes + sum(scale_bytes[i] * (scale[axis_i] - 1)).
/// The solver inflates each footprint by the chosen macro steps and requires
/// their sum to fit `shared_mem_size`, so a macro step that would overflow TCM is
/// never selected.
struct ScratchFootprint {
    std::string          buffer;
    int64_t              base_bytes;
    std::vector<int64_t> scale_bytes;
    std::vector<ir::Var> scale_axes;  // named block-axis references, aligned with scale_bytes
};

struct LoopScheduleProblem {
    std::vector<SpeCallDecl> calls;
    std::vector<LoopAxis> axes;
    std::vector<ScratchFootprint> footprints;
    std::vector<int64_t>          staged_read_operands;
};

LoopScheduleProblem DeclareLoopSchedule(std::vector<SpeCallDecl> calls,
                                        std::vector<LoopAxis> axes,
                                        std::vector<ScratchFootprint> footprints);

/// Widen a nominal-output problem by the materialized group-output halo.
/// Ordinals remain zero-based. Existing per-axis macro-step restrictions are
/// retained through allow_macro_steps_with_halo.
void WidenLoopScheduleForOutputHalo(LoopScheduleProblem *        problem,
                                    const std::vector<int64_t> & before,
                                    const std::vector<int64_t> & after);

/// Apply only the existing macro-step limit, without changing an extent or
/// coordinate. Shared by candidate widening and lower-time scratch replay.
void ConstrainLoopAxisForHalo(LoopAxis * axis);

/// Derive, from the declared access facts, which adjacent axis pairs may be
/// swapped without changing semantics. Returns one flag per adjacent axis pair
/// (`swappable[i]` covers axes i and i+1 in `axes` order) — element AND block
/// axes alike, so the solver can reorder a block axis across an element axis.
///
/// A pair is NOT swappable when any of these hold:
/// 1. Both are element axes — element axes keep their declared relative order.
/// 2. A block axis crosses an element axis without `LoopAxis::allow_interchange`.
/// 3. An axis is "locked": a compute call (writes the group output, no loop-local
///    scratch write) that did NOT declare `writes_disjoint_output` depends on it
///    — output aliasing is invisible to the RAW rule, so it is treated as
///    order-sensitive.
/// 4. RAW hazard: axis i (outer) and j (inner) where some scratch buffer X is
///    written by a call depending on i-but-not-j and read by a call depending on
///    j-but-not-i — swapping would move the write inside the read and the reader
///    would observe a stale/overwritten X.
std::vector<bool> DeriveSwappableAxes(const std::vector<SpeCallDecl> & calls,
                                      const std::vector<LoopAxis> &    axes);

/// One per-block-axis macro step (actual block size = `value`). Indexed by axis NAME,
/// not by declaration position, so the apply side reads the M/N steps by identity and
/// a reordered axis list cannot desynchronise them.
struct AxisStep {
    ir::Var axis;    // the block axis this step applies to
    int64_t value;   // actual block size (scale * LoopAxis::block)
};

/// The schedule applied to one lowered tile body. `axis_order` lists EVERY axis
/// (element + block) OUTER -> INNER; empty means "declaration order". `steps` lists
/// the chosen macro step per block axis, aligned by name; empty means "base block"
/// (every block axis at `block`).
struct LoopScheduleDecision {
    std::vector<ir::Var> axis_order;   // all axes, OUTER -> INNER (empty = declaration order)
    std::vector<AxisStep> steps;       // macro step per block axis, by name (empty = base)
    // Explicit operand residency selected with this problem, replayed by the
    // lowering. Empty preserves the historical direct-read contract.
    std::vector<int64_t>  staged_read_operands;
};

/// Scheduled nominal traffic. Permute uses a pre-coalescing block/cache upper
/// bound: stride-proven lower-time matrix coalescing may reduce call counts,
/// while its three fixed scratch footprints remain exact. DDR and TCM
/// stay separate because they have different bandwidths and scaling domains at
/// group level (system-total tiles vs slowest-worker tiles). Transform/gather
/// penalties are byte-equivalent operation work, not fabricated traffic.
struct LoopScheduleTraffic {
    int64_t ddr_read_bytes{ 0 };
    int64_t tcm_read_bytes{ 0 };
    int64_t tcm_write_bytes{ 0 };
    int64_t operation_cost_bytes{ 0 };
    int64_t compute_ops{ 0 };
};

struct LoopScheduleCostModel {
    double ddr_seconds_per_byte{ 1.0 };
    double tcm_seconds_per_byte{ 1.0 };
    double operation_seconds_per_byte{ 1.0 };
    double compute_seconds_per_op{ 1.0 };
};

/// Rule-derived cost model: pick the block-axis order AND the per-axis macro
/// step that minimise TCM traffic under the shared-buffer capacity.  Both
/// scratch writes and reads are charged at their actual placement/execution
/// count.  The footprint remains only a capacity fact; it is never used as a
/// one-shot proxy for the whole schedule's traffic.
///
///   cost(order, steps) = sum over write calls W of
///       write_numel(W, steps) * exec_count(W, order, steps)
///   exec_count(W) = product of iter(axis) over every axis at or above W's
///                   placement in `order` (element axes between two block axes
///                   are NOT a common factor and are counted)
///
/// The solver enumerates, for each block axis, the whole multiples 1..max_scale
/// (pruned by the footprint constraint: the sum of every `footprints` entry,
/// inflated by the chosen macro steps, must fit `shared_mem_size`), and for each
/// macro-step combination enumerates the full-axis orders reachable through
/// legal adjacent swaps (DeriveSwappableAxes — block axes may cross element axes
/// when marked `allow_interchange`). It returns the cheapest (order, steps) as
/// `axis_order`/`steps` (both name-indexed). It returns an EMPTY decision when it
/// cannot decide — any non-static or non-positive loop extent — which falls
/// back to the default order and base macro step. Static element-only problems
/// have one legal identity order and return its complete traffic and cost.
LoopScheduleDecision SolveLoopSchedule(const std::vector<SpeCallDecl> & calls,
                                       const std::vector<LoopAxis> &    axes,
                                       const std::vector<ScratchFootprint> & footprints,
                                       std::size_t                     shared_mem_size);
LoopScheduleDecision SolveLoopSchedule(const LoopScheduleProblem & problem,
                                       std::size_t shared_mem_size);

/// A solved schedule plus the cost that picked it — the handle for VARIANT
/// arbitration (e.g. the feature-staging variants of dwconv/pool): two
/// candidate problems are solved and the cheaper legal one wins. `solved ==
/// false` means no feasible decision was selected. An unknown loop extent has
/// infinite cost and no static ledger; a known base schedule that does not fit
/// still carries finite cost and complete traffic. Search must reject unknown
/// ledgers before suppressing ordinary operand reads.
struct SolvedSchedule {
    LoopScheduleDecision decision;
    LoopScheduleTraffic  traffic;
    double               cost{ 0.0 };
    bool                 solved{ false };
};

SolvedSchedule SolveLoopScheduleScored(const LoopScheduleProblem &   problem,
                                       std::size_t                   shared_mem_size,
                                       const LoopScheduleCostModel & cost_model = {});

struct SelectedLoopSchedule {
    std::size_t    problem_index{ 0 };
    SolvedSchedule result;
};

// Retain the first candidate on ties, or its explicit unsolved result when
// none fits. The index identifies the exact footprint/access declaration.
SelectedLoopSchedule SolveLoopScheduleCandidates(const std::vector<LoopScheduleProblem> & problems,
                                                 std::size_t                              shared_mem_size,
                                                 const LoopScheduleCostModel &            cost_model = {});

/// Evaluate the physical traffic of a concrete decision without applying a
/// capacity constraint. In particular, an empty decision is the default order
/// and base macro steps that lowering emits when the solver cannot find a
/// feasible macro schedule; its traffic must still be charged.
LoopScheduleTraffic EvaluateLoopScheduleTraffic(const LoopScheduleProblem &  problem,
                                                const LoopScheduleDecision & decision);

int64_t EvaluateScratchFootprint(const LoopScheduleProblem & problem,
                                 const LoopScheduleDecision & decision);

/// The same evaluation, split per declared scratch buffer. The fusion search
/// feeds ONE interval per buffer into the layout simulator so its packing view
/// matches the physical alloc pass's per-tensor intervals exactly — a bundled
/// per-op interval fits inside one large free slot while the same bytes split
/// into same-time per-tensor intervals cannot, which used to make the search's
/// estimate non-conservative against the dispatch-time layout.
std::vector<std::pair<std::string, int64_t>> EvaluateScratchFootprintByBuffer(
    const LoopScheduleProblem & problem, const LoopScheduleDecision & decision);

/// One op-local scratch buffer's byte size and phase interval within its op's
/// lowered statement sequence (`[0, phase_count - 1]`).
struct ScheduledScratchInterval {
    int64_t bytes{ 0 };
    int64_t birth_phase{ 0 };
    int64_t death_phase{ 0 };
};

/// Rule-derived multi-phase scratch structure of one scheduled operation,
/// mirroring ApplyLoopSchedule + SpmdAllocTempBuffersPass::WalkOps:
/// - Each call with empty `loop_deps` sits in `outermost` as its own sequential
///   top-level statement (its own epoch `0, 1, ..., P-1`).
/// - All calls with non-empty `loop_deps` sit inside one outermost compute `For`
///   nest, sharing one conservative epoch `P`.
/// `input_last_phase` is the last phase that reads an in-group TCM feature
/// tensor (operand 0), and `output_first_phase` is the first phase that writes
/// the op's output tensor.
struct ScheduledOpPhases {
    int64_t                               phase_count{ 1 };
    int64_t                               input_last_phase{ 0 };
    int64_t                               output_first_phase{ 0 };
    std::vector<ScheduledScratchInterval> buffers;
};

/// Derive an op's multi-phase scratch intervals and input/output phase anchors
/// directly from `problem.calls` and `EvaluateScratchFootprintByBuffer`.
ScheduledOpPhases EvaluateScratchPhases(const LoopScheduleProblem &  problem,
                                        const LoopScheduleDecision & decision);

/// Build the tile-body nest: wrap each `calls` entry in the loop layers derived
/// by the placement rule, outermost element axes to innermost block axes.
///
/// `axes` are the loop axes in DEFAULT order (OUTER -> INNER). The executor
/// nests each call at `max(index-of(v) for v in call.loop_deps)`, so calls that
/// share no dependency on an inner axis are automatically hoisted above it.
ir::stmt::BlockRef ApplyLoopSchedule(const std::vector<SpeCallDecl> &         calls,
                                     const std::vector<LoopAxis> &            axes,
                                     const LoopScheduleDecision &             decision);

}  // namespace cinn::hlir::spe
