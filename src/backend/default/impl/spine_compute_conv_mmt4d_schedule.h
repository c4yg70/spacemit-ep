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
    // Outloop shares each transformed row between both N threads and N loops.
    // The bounded packed-A cache is independent: a miss may repeat pack only.
    const auto n_loops = CeilDivide(schedule.n, Multiply(schedule.n_tile, schedule.n_threads));
    return schedule.n_threads > 1 || n_loops > 1 ? ConvIm2colPlacement::OutLoop : ConvIm2colPlacement::InLoop;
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
}  // namespace spacemit::operator_impl::detail
