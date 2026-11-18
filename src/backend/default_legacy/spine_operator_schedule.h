// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

namespace spacemit::operators {

namespace schedule {
template <int64_t rank>
void ParallelScheduleForRange(ptrdiff_t                         ith,
                              const std::array<ptrdiff_t, rank> loop_nth,
                              const std::array<int64_t, rank> & loop_range,
                              const std::function<void(std::array<std::tuple<int64_t, int64_t>, rank> &, void *)> & fn,
                              void * ctx) {
    std::array<std::tuple<int64_t, int64_t>, rank> range_index;
    ptrdiff_t                                      nth_used = 1;
    for (int64_t loop_index = 0; loop_index < rank; loop_index++) {
        auto cur_nth = loop_nth[loop_index];
        auto cur_ith = (ith / nth_used) % cur_nth;
        nth_used *= cur_nth;

        int64_t iter_task       = (loop_range[loop_index] + cur_nth - 1) / cur_nth;
        int64_t iter_start      = std::min(cur_ith * iter_task, loop_range[loop_index]);
        int64_t iter_end        = std::min(iter_start + iter_task, loop_range[loop_index]);
        range_index[loop_index] = std::move(std::make_tuple(iter_start, iter_end));
    }
    fn(range_index, ctx);
};

template <int64_t rank>
void ParallelScheduleForRange(ptrdiff_t                         ith,
                              ptrdiff_t                         nth,
                              const std::array<int64_t, rank> & loop_range,
                              const std::function<void(std::array<std::tuple<int64_t, int64_t>, rank> &, void *)> & fn,
                              void * ctx) {
    auto                                           left_nth = nth;
    std::array<std::tuple<int64_t, int64_t>, rank> range_index;
    ptrdiff_t                                      nth_used = 1;
    for (int64_t loop_index = 0; loop_index < rank; loop_index++) {
        auto cur_nth = std::min(loop_range[loop_index], left_nth);
        if (left_nth > 1 && cur_nth > 1) {
            while (left_nth % cur_nth != 0) {
                cur_nth += 1;
            }
            left_nth = left_nth / cur_nth;
        }

        auto cur_ith = (ith / nth_used) % cur_nth;
        nth_used *= cur_nth;

        int64_t iter_task = (loop_range[loop_index] + cur_nth - 1) / cur_nth;

        int64_t iter_start = std::min((cur_ith % cur_nth) * iter_task, loop_range[loop_index]);
        int64_t iter_end   = std::min(iter_start + iter_task, loop_range[loop_index]);

        range_index[loop_index] = std::move(std::make_tuple(iter_start, iter_end));
    }

    fn(range_index, ctx);
};

}  // namespace schedule

}  // namespace spacemit::operators
