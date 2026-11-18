// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <string>

#include "paddle/cinn/hlir/spe/tile_tensor_view.h"
#include "paddle/cinn/ir/stmt.h"

namespace cinn::hlir::spe {


struct AxisBlock {
    ir::Expr logical_begin;
    ir::Expr active_count;
};

// Ordinals start at zero even when the logical output begins in a halo.
// Ordinals beyond the active tail return zero count, never a revived window.
// The schedule must bound symbolic ordinals so ordinal * step and the logical
// beginning fit signed 64-bit arithmetic; static overflow is rejected here.
// A pure Var is marked as an output ordinal with [0, ceil(size / step))
// bounds. Expressions involving a Var are not assigned inferred bounds.
AxisBlock MakeOutputAxisBlock(const framework::AxisInterval & output, const ir::Expr & ordinal, int64_t step);

// Only these explicitly declared bounds may be consumed as output-ordinal
// proof facts. Verification must run on the actual body before optimization.
bool IsTileOutputOrdinal(const ir::_Var_ & variable);

// Certifies `ordinal` as an output-space loop coordinate with the static range
// [0, ceil(size/step)) -- the same declaration every scheduled loop axis gets.
// A block coordinate that is not a certified ordinal cannot be proven, so any
// loop the lowering emits ITSELF (rather than through the schedule) must be
// declared here before its body is built.
void DeclareTileOutputOrdinal(ir::Expr ordinal, const ir::Expr & size, int64_t step);
// Complete function/group body: verify actual emitted int32 counter ranges
// using only enclosing lexical For ranges, and all ordinal use scopes.
void VerifyTileLoopBounds(const ir::stmt::BlockRef & body);
// Early per-op check before worker/tile loops exist. The complete body MUST
// subsequently pass VerifyTileLoopBounds; this proves ordinal scopes only.
void VerifyTileOrdinalScopes(const ir::stmt::BlockRef & body);

struct NormalizedWindow2D {
    ir::Expr                base;
    ir::Expr                base_offset_elements;
    ir::Expr                start_h;
    ir::Expr                start_w;
    ir::Expr                valid_h_begin;
    ir::Expr                valid_h_end;
    ir::Expr                valid_w_begin;
    ir::Expr                valid_w_end;
    ir::Expr                stride_h_elements;
    ir::Expr                stride_w_elements;
    ir::Expr                has_data;
    // Mandatory precondition: prove this with the group plan or emit a runtime
    // assertion before calling the kernel. Never use it as a padding mask.
    ir::Expr                required_guard;
    framework::TensorRegion requested_region;
    framework::TensorRegion semantic_valid_region;
};

// H/W are explicit INPUT axes; no rank or layout guessing. Other coordinates
// are input-axis aligned logical batch/channel (or analogous) coordinates.
// The requested first tap is frame zero. The base is the first valid H/W
// position; start_h/w are its negated requested-frame valid begins. Empty
// gathers return nullptr without constructing any pointer arithmetic.
NormalizedWindow2D NormalizeWindow2D(const TileStorageView &          input,
                                     const framework::OperandAccess & access,
                                     const framework::TensorRegion &  output_block,
                                     const std::vector<ir::Expr> &    fixed_coordinates,
                                     std::size_t                      input_h_axis,
                                     std::size_t                      input_w_axis);

struct NormalizedPointwiseSpan {
    ir::Expr element_offset;
    ir::Expr active_count;
    ir::Expr stride_elements;
    bool     broadcast{ false };
    // Same mandatory precondition as NormalizedWindow2D::required_guard.
    ir::Expr required_guard;
};

// A pointwise span covers a contiguous suffix beginning at vector_begin;
// earlier axes are single points. vector_begin == rank denotes one scalar,
// including rank-zero tensors. Non-contiguous views are legal scalar spans.
NormalizedPointwiseSpan NormalizePointwiseSpan(const TileStorageView &          input,
                                               const framework::OperandAccess & access,
                                               const framework::TensorRegion &  output_block,
                                               std::size_t                      vector_begin);
NormalizedPointwiseSpan NormalizePointwiseOutput(const TileOutput &              output,
                                                 const framework::TensorRegion & output_block,
                                                 std::size_t                     vector_begin);

struct PointwiseAccessView {
    const TileStorageView *          storage;
    const framework::OperandAccess * access;
};

// Shared unary/binary/cast/copy loop choice. Physical strides and explicit
// mappings decide coalescing; logical singleton axes decide broadcasting.
// A parameter axis remains outside the vector so each call uses one encoding.
struct PointwiseLoopNest {
    framework::TensorRegion iteration_region;
    framework::TensorRegion output_block;
    std::vector<ir::Var>    ordinals;
    std::size_t             vector_begin{ 0 };
    ir::Expr                vector_count;
};

PointwiseLoopNest  MakePointwiseLoopNest(const TileOutput &                       output,
                                         const std::vector<PointwiseAccessView> & inputs,
                                         const std::string &                      variable_prefix,
                                         int64_t                                  parameter_axis = -1);
ir::stmt::BlockRef WrapPointwiseLoopNest(const PointwiseLoopNest & loop, ir::stmt::BlockRef body);

// A 2D view retains element units until the ABI call is assembled. The
// anchor span supplies only its first address; required_guard covers ALL rows.
struct NormalizedPointwise2D {
    ir::Expr element_offset;
    ir::Expr rows;
    ir::Expr cols;
    ir::Expr row_stride_elements;
    ir::Expr required_guard;
};

struct Pointwise2DLoopNest {
    PointwiseLoopNest loop;  // vector_begin is the remaining outer-loop boundary
    std::size_t column_begin;
    framework::TensorRegion covered_block;
    NormalizedPointwise2D output;
    std::vector<NormalizedPointwise2D> inputs;
};

Pointwise2DLoopNest MakePointwise2DLoopNest(const TileOutput & output,
                                           const std::vector<PointwiseAccessView> & inputs,
                                           const std::string & variable_prefix);

// Complete region of an existing folded nest, independent of its first-row
// anchor. This also preserves the established requantize n/c partition.
framework::TensorRegion PointwiseCoveredBlock(const PointwiseLoopNest & loop,
                                               std::size_t column_begin);
ir::Expr PointwiseRectangleGuard(const TileOutput & output, const TileStorageView & input,
                                 const framework::OperandAccess & access,
                                 const framework::TensorRegion & covered_block);

// Outer axes folded into one 2D row count. Folding needs both operands to step
// outward by exactly the inner axis' extent times its stride, so one
// (rows, row_stride) pair then describes every folded axis.
struct PointwiseRowFold {
    ir::Expr rows;
    ir::Expr input_row_stride;   // element counts
    ir::Expr output_row_stride;  // element counts
};

// Folds `loop`'s uniform outer row axes: the folded axes stop emitting For
// statements and `loop.vector_begin` moves outward, so one call covers `rows`
// rows of `loop.vector_count` elements. Row strides are element counts and the
// caller picks the unit its kernel takes. A nest that cannot fold returns
// rows == 1 with inert strides, which reproduces the unfolded single call; an
// unmapped row axis of extent > 1 is rejected, because no row stride can
// express a broadcast that the kernel would then read as distinct rows.
PointwiseRowFold FoldPointwiseRows(PointwiseLoopNest *              loop,
                                   const TileStorageView &          input,
                                   const framework::OperandAccess & access,
                                   const TileOutput &               output);

// Conservative storage-only proof for adjacent-axis folding. Call this for
// each operand's MAPPED region and the output; access mappings and broadcast
// compatibility must also agree. Unknown symbolic proofs return false.
bool CanCoalesceAxes(const TileStorageView &         storage,
                     const framework::TensorRegion & region,
                     std::size_t                     outer_axis,
                     std::size_t                     inner_axis);

}  // namespace cinn::hlir::spe
