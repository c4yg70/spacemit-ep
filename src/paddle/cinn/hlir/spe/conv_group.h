// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

#include "paddle/cinn/ir/ir.h"
#include "paddle/pir/include/core/operation.h"

namespace cinn {
namespace hlir {
namespace spe {

// A grouped conv is `group` INDEPENDENT convolution problems sharing one
// feature tensor and one output tensor: group g reads input channels
// [g*icg, (g+1)*icg) and writes output channels [g*ocg, (g+1)*ocg).
//
// Every downstream mechanism -- the loop schedule, the schedule declarers, the
// packed weight, the TCM budget -- is written for ONE such problem, so the
// division happens exactly here and nowhere else. Two rules make it sound:
//
//   1. The channel tile ALIGNMENT is a multiple of every grouped member's ocg
//      (the cluster pass's GroupChannelTileAlignment), so a tile's channel
//      window is always a WHOLE number of groups.
//   2. The group is a LOOP the lowering emits inside the tile (`emit_group`),
//      one iteration per group the tile owns, because the tile domain is
//      `grid * parallel_loop_size` and a single worker has room for one tile.
//
// Together they are what keeps a single kernel call from spanning two groups'
// activations or weights, and what lets the schedule, the declarers and the
// TCM budget see an ordinary conv with `ocg` output channels.
struct ConvGroupGeometry {
    int64_t group{ 1 };
    int64_t output_channels{ 0 };  // ocg = OC / group
    int64_t input_channels{ 0 };   // icg = IC / group
};

// The per-group output channel count of an op carrying a `group` attribute and
// an `output_channels` one, or 0 for "the whole tensor" (no such attribute, or
// group == 1). This is the ONE place the two attributes become `ocg`, so a
// declarer, a budget or a lowering rule can never disagree about which channel
// count the problem it prices actually has.
int64_t ConvGroupProblemChannels(const ::pir::Operation * op);

// The per-group OUTPUT channel count `OC/group`, validating that the full count
// divides by the group count. The weight-side lowering sees a filter
// [oc, ic/group, kh, kw], so only the output side is resolvable from it.
int64_t ResolveConvGroupOutputChannels(int64_t output_channels, int64_t group, const char * who);

// Resolves the per-group geometry from the FEATURE and OUTPUT channel counts,
// validating that both divide by the group count (an indivisible one is a
// malformed op, never something to round). `who` names the op for the error
// message.
ConvGroupGeometry ResolveConvGroupGeometry(int64_t output_channels, int64_t input_channels, int64_t group,
                                           const char * who);

// The FIRST group a tile owns: the tile's channel origin over the per-group
// channel count. ZERO when ungrouped, so an ungrouped channel STRIP (a strip of
// a tiled channel axis, which also has a nonzero origin) keeps reading the
// whole weight instead of a group slice. A tile usually owns several groups;
// the lowering's group loop adds its own index to this base.
ir::Expr ConvGroupIndex(const ir::Expr & tile_channel_begin, const ConvGroupGeometry & geometry);

// The group's first output channel, i.e. `group_index * ocg`.
ir::Expr ConvGroupChannelBegin(const ir::Expr & group_index, const ConvGroupGeometry & geometry);

// `global_channel` measured from the group's first output channel. The
// kernel's epilogue indexes its per-channel vectors (bias/scale/correction) by
// this, because the operand it receives is the group's slice.
ir::Expr ConvGroupLocalChannel(const ir::Expr & global_channel, const ir::Expr & group_index,
                               const ConvGroupGeometry & geometry);

// The packed-weight block that holds `global_channel`: `g*nc + local` with
// nc = ceil(ocg/nb) when grouped, the global `global_channel/nb` otherwise.
// The two differ whenever ocg is not a multiple of nb -- precisely the case a
// global block index gets silently wrong.
ir::Expr ConvGroupWeightBlock(const ir::Expr & global_channel, const ir::Expr & group_index,
                              const ConvGroupGeometry & geometry, int64_t nb);

// The group's first CORRECTION block, in elements. The correction
// (col_sum/cols_sum) is stored BLOCKED as [g*nc, nb] -- unlike bias and scale,
// which are dense per output channel and use ConvGroupChannelBegin -- so its
// group stride is `nc*nb`, not `ocg`. The two differ whenever ocg is not a
// multiple of nb.
ir::Expr ConvGroupBlockBegin(const ir::Expr & group_index, const ConvGroupGeometry & geometry, int64_t nb);

// The feature window's channel origin for the group, in elements (NHWC keeps a
// group's channels contiguous).
ir::Expr ConvGroupFeatureOffset(const ir::Expr & group_index, const ConvGroupGeometry & geometry);

}  // namespace spe
}  // namespace hlir
}  // namespace cinn
