// SPDX-License-Identifier: MIT
#pragma once

#include "spine_kernel_ext/inc/spine_kernel_artifacts.h"

#include <cstddef>
#include <optional>
#include <unordered_map>
#include <vector>

#include "paddle/cinn/hlir/framework/spine_operation_tile_plan.h"
#include "paddle/cinn/hlir/framework/spmd_temp_buffer_interface.h"
#include "paddle/cinn/hlir/spe/loop_schedule.h"
#include "paddle/cinn/hlir/spe/loop_schedule_declare.h"
#include "paddle/pir/include/core/builtin_attribute.h"

namespace pir {
class Operation;
}

namespace cinn::hlir::framework {

// Declare the schedule-visible loop-access facts for one op WITHOUT emitting
// IR. This is the search-side entry point into the shared single source of
// truth (spe::loop_schedule_declare.h): it dyn_cast's the op to its concrete
// dialect op and forwards the nominal-tile geometry to the SAME pure declarer
// the lowering (nn.cc) calls, so the search's SolveLoopSchedule sees exactly
// the macro-step / footprint facts the lowering will emit. Fixed algorithms
// without macro-loop decisions (LayerNorm and SE gating) declare their work
// directly here; lowering keeps the same fixed kernel algorithm. Permute retains
// exact fixed scratch, while original-axis nominal traffic bounds its proven
// lower-time matrix coalescing.
//
// prepare_capacity controls existing whole-weight staging. schedule_headroom
// is the independent post-residency Level-B budget; permute uses it to choose
// optional fixed workspace. target_arch is the same compiled-artifact mask
// used by lowering/codegen. Permute canonical traffic is a nominal upper bound
// after stride-proven lower-time matrix coalescing; its scratch is exact.
//
// Unsupported families (no concrete declarer) return nullopt so callers fall
// back to the static temp-buffer estimate.
//
// `feature_source` (design §8.2) is the RESIDENCY FACT of a window op's
// feature input (operand 0): kTcmScratch when its producer is inside the fused
// candidate (the lowering will read the producer's scratch in place), kDdr
// when it crosses the group boundary. LayerNorm uses the same residency fact
// for its complete-row feature reads. Both are read DIRECTLY (no staging —
// the frame/line-buffer variants are gone). Other unsupported families pass nullopt. The
// declarer is a PURE function — the fact comes in as an argument, never from
// group or global state.
struct DeclaredSchedule {
    spe::LoopScheduleProblem problem;  // the problem to solve and emit
    spe::ScheduledOpPlan     plan;     // source; `loop` stays default
    // Operand indices whose reads are fully described by `problem.calls`, in
    // either DDR or TCM. The group boundary/Level-C walks must skip their
    // one-shot traversal or they would double-count scheduled tensor reads.
    std::vector<std::size_t> scheduled_read_operands;
    // Per-worker group_prepare destination writes represented outside the tile
    // schedule. Source DDR reads remain ordinary replicated boundary reads.
    int64_t                  setup_tcm_write_bytes{ 0 };
    // Same operation and complete operand ledger, alternative local residency.
    // All candidates exist independently of the current solve budget.
    std::vector<spe::LoopScheduleProblem> alternatives;
};

/// `output_halo_before` / `output_halo_after` (per output axis, may be null)
/// carry the op's in-group consumer halo — the tile window the LOWERING will
/// actually materialize when the consumer's receptive field reaches past the
/// core tile. The four-axis problems widen through WidenLoopScheduleForOutputHalo
/// after this call; a 2D-materialized problem carries no oh/wi axis for that
/// widening to touch, so its declarer sizes the materialized window from
/// nominal ⊕ halo directly here. Direct permute similarly has no M/N loop axes:
/// the adapter passes their total halos to the shared read-volume declaration;
/// its outer axes (and all staged axes) are widened by the caller only once.
std::optional<DeclaredSchedule> DeclareLoopSchedule(const ::pir::Operation &          op,
                                                    const OperationTilePlan &         plan,
                                                    std::optional<spe::FeatureSource> feature_source,
                                                    std::size_t                       prepare_capacity,
                                                    std::size_t                       schedule_headroom,
                                                    backends::SpeKernelTarget                          target_arch,
                                                    const std::vector<int64_t> *      output_halo_before = nullptr,
                                                    const std::vector<int64_t> *      output_halo_after  = nullptr);

/// The group_prepare plan for one op: whether its per-worker prepare segment
/// exists, and WHICH operands (PIR indices, the level-A set) it stages.
///
/// The prepare switch is NOT a per-op name list — it is the SAME whole-weight
/// capacity rule the loop-schedule declarer owns (`weight_full_fits`, plus
/// `stage_rhs` for the im2col family), evaluated through the declarer here so
/// the search-side problem (DeclareLoopSchedule) and the execution-side staging
/// can never disagree. The candidate set (weight + bias) is the level-A operand
/// set exposed by SpmdTempBufferInterface::GetPrepareCandidates — the same
/// interface that prices level A, so budget and execution share one definition.
///
/// Ops with no prepare candidates return `prepared == false` with an empty list.
struct SpinePreparePlan {
    bool                                 prepared{ false };
    std::vector<SpmdPrepareCandidate>    candidates;
};
SpinePreparePlan DerivePreparePlan(const ::pir::Operation & op, const OperationTilePlan & plan,
                                   std::size_t             tcm_capacity);

// --- search -> lowering decision plumbing (§2.1: one decision source) -------
//
// The fusion search solves each op's loop schedule under its OWN budget
// (TCM - whole-group residents - this op's live C), or the complete uniform
// peak-C alternative. operation_schedule_budgets freezes the selected headroom;
// legacy dispatches without it retain their scalar schedule_budget. The lowering
// must REPLAY that decision, not re-solve it: the
// re-solve used to run under the stamped budget (which subtracted the solved
// level-B a second time), so the emitted tile body could drift from what the
// search priced. These helpers carry the per-op decisions through the
// parallel_dispatch op's attributes, keyed by group program order.
//
// Encoding: one string per op ("<order-csv>|<steps-csv>", e.g.
// "n,oh,wi,ocb|wi:32,ocb:64"); an empty string is the default decision
// (declaration order, base block). Axis identity is by NAME — the declarer's
// canonical names are the contract both sides share.
//
// A WINDOW op's entry carries its feature plan as one extra field
// ("<order>|<steps>|<source>", e.g. "n,h,wi,ci||tcm"): the source token is
// "ddr" or "tcm". The steps field keeps its SLOT when the solver chose no
// macro steps — a plan entry always has three fields, so the parser addresses
// source positionally and the plan never depends on the decision's shape.
// Entries without a plan keep the two-field form; the lowering treats a
// missing plan on a window op as "derive locally from the bound TileStorageView residency"
// (the pre-plan behavior — e.g. a lowering run without the search).

struct DecodedScheduleEntry {
    spe::LoopScheduleDecision               decision;
    std::optional<spe::ScheduledOpPlan> plan;  // window ops only
};

// The single entry codec both EncodeLoopSchedules and the decode side share.
// ONE writer and ONE parser: the old code parsed the same string twice with
// independent field-count assumptions, so a plan entry with empty steps (3
// fields) silently lost its plan and one with steps (4 fields) silently lost
// the steps. `plan == nullptr` encodes a decision-only entry.
std::string EncodeScheduleEntry(const spe::LoopScheduleDecision & decision, const spe::ScheduledOpPlan * plan);

// Decode one entry. A field count of 3 (the pre-plan ambiguous form) or > 4
// fails loudly instead of guessing where the plan starts.
DecodedScheduleEntry DecodeScheduleEntry(const std::string & encoded);

::pir::Attribute EncodeLoopSchedules(
    const std::vector<::pir::Operation *> &                                     ops,
    const std::unordered_map<const ::pir::Operation *, spe::LoopScheduleDecision> & schedules,
    const std::unordered_map<const ::pir::Operation *, spe::ScheduledOpPlan> &     feature_plans = {});

// Decode the attribute stamped by EncodeLoopSchedules. `ops` must be the same
// group operation list in the same (program) order the encode side used; a
// length mismatch or malformed entry fails loudly.
std::unordered_map<::pir::Operation *, spe::LoopScheduleDecision> DecodeLoopSchedules(
    const ::pir::Operation & dispatch, const std::vector<::pir::Operation *> & ops);

// Frozen Level-B budgets, aligned with the same program-order operations as
// external_loop_schedule. Present arrays must be complete, int64, nonnegative
// and no larger than the target capacity. Absence retains legacy scalar replay.
::pir::Attribute EncodeOperationScheduleBudgets(
    const std::vector<::pir::Operation *> & ops,
    const std::unordered_map<const ::pir::Operation *, int64_t> & budgets,
    int64_t capacity);
std::unordered_map<const ::pir::Operation *, int64_t> DecodeOperationScheduleBudgets(
    const ::pir::Operation & dispatch, const std::vector<::pir::Operation *> & ops,
    int64_t capacity);

// Decode the feature plans stamped alongside the decisions. Ops without a
// stamped plan (non-window ops, or a search run from before the plan existed)
// are simply absent from the map.
std::unordered_map<const ::pir::Operation *, spe::ScheduledOpPlan> DecodeFeaturePlans(
    const ::pir::Operation & dispatch, const std::vector<::pir::Operation *> & ops);

}  // namespace cinn::hlir::framework
