// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_compute_tile_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_tile.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

namespace {

void TileCopySegments(const uint8_t *                      input_data,
                      uint8_t *                            output_data,
                      int64_t                              outer_start,
                      int64_t                              outer_end,
                      const SpineTileImpl::RepeatSegment & segment,
                      bool                                 is_last_seg,
                      int64_t                              elem_bytes) {
    auto copy_bytes = segment.stage_input_elems * elem_bytes;
    for (int64_t outer = outer_start; outer < outer_end; ++outer) {
        int64_t outer_output_offset = 0;
        int64_t outer_index         = outer;
        for (int64_t axis = static_cast<int64_t>(segment.outer_shape.size()) - 1; axis >= 0; --axis) {
            auto coord = outer_index % segment.outer_shape[axis];
            outer_index /= segment.outer_shape[axis];
            outer_output_offset += coord * segment.outer_output_stride[axis];
        }

        auto stage_output_base = output_data + outer_output_offset * elem_bytes;

        if (is_last_seg) {
            auto input_stage_base = input_data + outer * segment.stage_input_elems * elem_bytes;
            spe_memcpy(stage_output_base, input_stage_base, copy_bytes);

            for (int64_t rep_idx = 1; rep_idx < segment.repeat; ++rep_idx) {
                auto dst = stage_output_base + rep_idx * copy_bytes;
                spe_memcpy(dst, input_stage_base, copy_bytes);
            }
            continue;
        }

        auto stage_input_base = stage_output_base;
        for (int64_t rep_idx = 1; rep_idx < segment.repeat; ++rep_idx) {
            auto dst = stage_output_base + rep_idx * copy_bytes;
            spe_memcpy(dst, stage_input_base, copy_bytes);
        }
    }
}

}  // namespace

void SpineTileImpl::operator()(SpineComputeContext *       context,
                               SpineOperatorPackedTensor * input_tensors,
                               int64_t                     input_tensor_size,
                               SpineOperatorPackedTensor * output_tensors,
                               int64_t                     output_tensor_size,
                               void *                      prologue_args,
                               void *                      epilogue_args) {
    auto * input_ptr   = input_tensors[0].tensor->GetBufferRaw();
    auto * output_ptr  = output_tensors[0].tensor->GetBufferRaw();
    auto   ith         = context->tid;
    auto   nth         = context->tnum;
    auto * input_data  = reinterpret_cast<const uint8_t *>(input_ptr);
    auto * output_data = reinterpret_cast<uint8_t *>(output_ptr);

    if (identity_tile) {
        auto input_numel = input_tensors[0].tensor->tensor_info.ElementCount();
        schedule::ParallelScheduleForRange<1>(
            ith, nth, { input_numel },
            [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_cur, void *) {
                auto start = std::get<0>(range_index_cur[0]);
                auto end   = std::get<1>(range_index_cur[0]);
                if (start >= end) {
                    return;
                }
                auto cur_size            = (end - start) * input_output_byte_size;
                auto input_output_offset = start * input_output_byte_size;
                spe_memcpy(output_data + input_output_offset, input_data + input_output_offset, cur_size);
            },
            nullptr);
        return;
    }

    for (int64_t seg_idx = static_cast<int64_t>(repeat_segments.size()) - 1; seg_idx >= 0; --seg_idx) {
        const auto & segment     = repeat_segments[seg_idx];
        const bool   is_last_seg = (seg_idx == static_cast<int64_t>(repeat_segments.size()) - 1);
        schedule::ParallelScheduleForRange<1>(
            ith, nth, { segment.outer },
            [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_cur, void *) {
                auto start = std::get<0>(range_index_cur[0]);
                auto end   = std::get<1>(range_index_cur[0]);
                if (start >= end) {
                    return;
                }
                TileCopySegments(input_data, output_data, start, end, segment, is_last_seg, input_output_byte_size);
            },
            nullptr);
    }
}

void SpineTileImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl_raw) {
    auto * tile_operator = static_cast<SpineTileOperator *>(operator_impl_raw);
    auto & input_tensor  = tile_operator->GetInputTensor(0);
    auto & output_tensor = tile_operator->GetOutputTensor(0);

    input_output_byte_size = ::spacemit::core::DTypeBytes(input_tensor.tensor->tensor_info.dtype);
    repeats.reserve(8);
    input_shape.reserve(8);
    output_shape.reserve(8);
    repeat_segments.reserve(8);
}

void SpineTileImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl_raw) {
    auto * tile_operator      = static_cast<SpineTileOperator *>(operator_impl_raw);
    auto & input_tensor_info  = tile_operator->GetInputTensor(0).tensor->tensor_info;
    auto & output_tensor_info = tile_operator->GetOutputTensor(0).tensor->tensor_info;

    input_shape    = input_tensor_info.shape;
    output_shape   = output_tensor_info.shape;
    auto op_repeat = tile_operator->Repeats();
    repeats        = op_repeat;

    // Expand may left-pad the input rank with 1s; layout is unchanged.
    if (input_shape.size() < output_shape.size()) {
        SpineDims padded(output_shape.size(), 1);
        std::copy(input_shape.begin(), input_shape.end(), padded.begin() + (output_shape.size() - input_shape.size()));
        input_shape = std::move(padded);
    }

    identity_tile = false;
    repeat_segments.clear();

    // Each RepeatSegment describes one effective tile axis whose repeat is not 1.
    // For a tile on axis k, we map the real tensor layout to:
    //   outer = d0 * d1 * ... * d(k-1)
    //   dim   = dk
    //   inner = d(k+1) * ... * d(n-1)
    // and one memcpy unit is exactly dim * inner elements on that axis.
    //
    // Example:
    //   input shape  = [2, 3, 4, 5]
    //   repeats      = [1, 7, 1, 9]
    // Then we build two segments:
    //   1) axis=1: outer=2, dim=3, inner=20, copy_elems=60
    //      meaning for every one of the 2 outer blocks, the contiguous tensor
    //      block [3 * 20] is copied 7 times.
    //   2) axis=3: outer=24, dim=5, inner=1, copy_elems=5
    //      meaning inside the already flattened prefix [2 * 3 * 4], each last-
    //      axis block [5] is copied 9 times.
    //
    // The segments are collected from left to right, but the real copy kernel
    // consumes them from the last repeated axis back to the first one, so later
    // segments describe the innermost repeat region and earlier segments expand
    // that staged result to larger outer regions.
    int64_t rank          = static_cast<int64_t>(input_shape.size());
    int64_t running_outer = 1;
    for (int64_t axis = 0; axis < rank; ++axis) {
        auto repeat = repeats[axis];
        if (repeat == 1) {
            running_outer *= input_shape[axis];
            continue;
        }

        int64_t inner = 1;
        for (int64_t inner_axis = axis + 1; inner_axis < rank; ++inner_axis) {
            inner *= input_shape[inner_axis];
        }

        RepeatSegment segment;
        segment.axis        = axis;
        segment.repeat      = repeat;
        segment.outer       = std::max<int64_t>(running_outer, 1);
        segment.dim         = input_shape[axis];
        segment.inner       = inner;
        segment.block_elems = input_shape[axis] * inner;
        segment.outer_shape.reserve(axis);
        segment.outer_output_stride.reserve(axis);
        int64_t output_stride = 1;
        for (int64_t output_axis = rank - 1; output_axis >= 0; --output_axis) {
            if (output_axis < axis) {
                segment.outer_shape.insert(segment.outer_shape.begin(), input_shape[output_axis]);
                segment.outer_output_stride.insert(segment.outer_output_stride.begin(), output_stride);
            }
            output_stride *= output_shape[output_axis];
        }
        repeat_segments.push_back(segment);

        running_outer *= input_shape[axis];
    }

    if (repeat_segments.empty()) {
        identity_tile = true;
        return;
    }

    int64_t inner_repeat = 1;
    for (int64_t seg_idx = static_cast<int64_t>(repeat_segments.size()) - 1; seg_idx >= 0; --seg_idx) {
        auto & segment             = repeat_segments[seg_idx];
        segment.stage_input_elems  = segment.block_elems * inner_repeat;
        segment.stage_output_elems = segment.stage_input_elems * segment.repeat;
        inner_repeat *= segment.repeat;
    }
}

bool SpineTileImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto input_type  = operator_impl->GetInputTensor(0).tensor->tensor_info.dtype;
    auto output_type = operator_impl->GetOutputTensor(0).tensor->tensor_info.dtype;
    if (input_type != output_type) {
        return false;
    }

    switch (core::DTypeKey(output_type)) {
        case core::DTypeKey(core::dtype::kFloat32):
        case core::DTypeKey(core::dtype::kFloat16):
        case core::DTypeKey(core::dtype::kInt32):
        case core::DTypeKey(core::dtype::kInt64):
        case core::DTypeKey(core::dtype::kInt8):
        case core::DTypeKey(core::dtype::kUInt8):
            return true;
        default:
            return false;
    }
}

}  // namespace spacemit::operators
