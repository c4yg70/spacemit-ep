// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "backend/default/impl/spine_compute_dense_schedule.h"

namespace spacemit::operator_impl::detail {
enum class ConvIm2colPlacement { None, InLoop, OutLoop };

inline ConvIm2colPlacement SelectConvIm2colPlacement(const DenseSchedule & schedule, bool with_im2col) {
    if (!with_im2col || !schedule.m) {
        return ConvIm2colPlacement::None;
    }
    // Outloop shares each transformed row between both active N teams and N loops.
    // The bounded packed-A cache is independent: a miss may repeat pack only.
    const auto n_blocks     = CeilDivide(schedule.n, schedule.nb);
    const auto per_n_blocks = CeilDivide(n_blocks, schedule.n_threads);
    const auto active_n     = CeilDivide(n_blocks, per_n_blocks);
    const auto n_loops      = CeilDivide(Multiply(per_n_blocks, schedule.nb), schedule.n_tile);
    return active_n > 1 || n_loops > 1 ? ConvIm2colPlacement::OutLoop : ConvIm2colPlacement::InLoop;
}

// Disjoint producers for the shared [G,M,K] matrix, independent of GEMM teams.
// Each callback stays within one group and one image, as required by im2col.
template <typename Function>
void ForEachConvIm2colSegment(int64_t     groups,
                              int64_t     rows_per_group,
                              int64_t     rows_per_image,
                              int64_t     worker,
                              int64_t     workers,
                              Function && function) {
    ValidateWorker(worker, workers, workers);
    const auto total = Multiply(groups, rows_per_group);
    if (!total) {
        return;
    }
    SPINE_EXPECT(rows_per_image > 0 && rows_per_group % rows_per_image == 0,
                 "im2col rows must contain complete images");
    const auto end = PartitionStart(total, worker + 1, workers);
    for (auto flat = PartitionStart(total, worker, workers); flat < end;) {
        const auto group = flat / rows_per_group;
        const auto image = (flat % rows_per_group) / rows_per_image;
        const auto row   = flat % rows_per_group % rows_per_image;
        const auto count = std::min(end - flat, rows_per_image - row);
        function(group, image, row, count);
        flat += count;
    }
}

DenseSchedule MakeConvExpandSchedule(int64_t                     batch,
                                     int64_t                     output_height,
                                     int64_t                     output_width,
                                     int64_t                     n,
                                     int64_t                     k,
                                     int64_t                     bias_bytes,
                                     bool                        compact_output,
                                     bool                        compact_input_channels,
                                     const ConvKernelConfig &    config,
                                     const NativeKernelOptions & options);
}  // namespace spacemit::operator_impl::detail
