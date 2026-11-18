// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "backend/default/impl/native_kernel_utils.h"

namespace spacemit::operator_impl::detail {

// Keep adjacent output rows together. Split width/channel blocks only when
// batch and height cannot occupy the workers; NB remains the kernel block.
struct Pool2DSchedule {
    int64_t height{}, width{}, channel_blocks{}, width_parts{ 1 }, channel_parts{ 1 }, tasks{}, max_height{};

    Pool2DSchedule() = default;

    Pool2DSchedule(const core::SpineDims & output, int64_t nb, int64_t workers) :
        height(output[1]),
        width(output[2]),
        channel_blocks(CeilDivide(output[3], nb)) {
        const auto rows = Multiply(output[0], height);
        if (!rows || !width || !channel_blocks) {
            return;
        }
        width_parts        = std::min(width, CeilDivide(workers, rows));
        const auto spatial = Multiply(rows, width_parts);
        channel_parts      = std::min(channel_blocks, CeilDivide(workers, spatial));
        tasks              = Multiply(spatial, channel_parts);
        max_height         = width_parts == 1 && channel_parts == 1 ? std::min(height, CeilDivide(rows, workers)) : 1;
    }

    template <typename Visit> void ForEach(int64_t worker, int64_t workers, Visit && visit) const {
        const auto end = PartitionStart(tasks, worker + 1, workers);
        for (auto task = PartitionStart(tasks, worker, workers); task < end;) {
            const auto c = task % channel_parts, spatial = task / channel_parts;
            const auto w = spatial % width_parts, row = spatial / width_parts;
            const auto y = row % height, batch = row / height;
            // Runtime may use fewer workers than ReDispatch. Never exceed the
            // prepared row-table capacity or cross an image boundary.
            const auto h =
                width_parts == 1 && channel_parts == 1 ? std::min({ max_height, height - y, end - task }) : 1;
            visit(batch, y, y + h, PartitionStart(width, w, width_parts), PartitionStart(width, w + 1, width_parts),
                  PartitionStart(channel_blocks, c, channel_parts),
                  PartitionStart(channel_blocks, c + 1, channel_parts));
            task += h;
        }
    }
};

// Output positions whose complete dilated window lies inside the input.
inline std::pair<int64_t, int64_t> PoolInterior(int64_t input,
                                                int64_t output,
                                                int64_t kernel,
                                                int64_t stride,
                                                int64_t dilation,
                                                int64_t pad) {
    const auto first     = std::min(output, CeilDivide(pad, stride));
    const auto span      = Add(Multiply(kernel - 1, dilation), 1);
    const auto available = Add(input, pad) - span;
    const auto last      = available < 0 ? 0 : std::min(output, Add(available / stride, 1));
    return { first, std::max(first, last) };
}
}  // namespace spacemit::operator_impl::detail
