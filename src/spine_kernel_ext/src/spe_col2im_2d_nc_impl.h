// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>

namespace mlir::speir::spekernel_ext::detail {

// Mathematical ceil division for a positive denominator, including cropped
// windows whose inverse output coordinate is negative.
inline int64_t Col2imCeilDiv(int64_t a, int64_t b) {
    return a / b + (a % b > 0);
}

// Visit only materialized input points whose scatter target belongs to this
// output owner. Taps are visited in increasing order, preserving the FP32
// addition order of the output-gather contract. For K=S the source intervals
// directly enumerate disjoint placements; single-tap calls never scan holes.
template <typename Add>
void Col2imContributions(std::array<int64_t, 2> input_size,
                         std::array<int64_t, 2> col_start,
                         std::array<int64_t, 2> col_size,
                         std::array<int64_t, 3> col_stride,
                         int64_t                tap_start,
                         int64_t                tap_count,
                         std::array<int64_t, 2> output_start,
                         std::array<int64_t, 2> output_size,
                         std::array<int64_t, 2> acc_stride,
                         int64_t                channels,
                         int64_t                kh,
                         int64_t                kw,
                         int64_t                sh,
                         int64_t                sw,
                         int64_t                dh,
                         int64_t                dw,
                         int64_t                pad_t,
                         int64_t                pad_l,
                         Add &&                 add) {
    if (channels <= 0 || tap_count <= 0 || input_size[0] <= 0 || input_size[1] <= 0 || col_size[0] <= 0 ||
        col_size[1] <= 0 || output_size[0] <= 0 || output_size[1] <= 0) {
        return;
    }
    assert(kh > 0 && kw > 0 && sh > 0 && sw > 0 && dh > 0 && dw > 0);
    assert(tap_start >= 0 && tap_start + tap_count <= kh * kw);
    for (int64_t tap = tap_start; tap < tap_start + tap_count; ++tap) {
        const int64_t th = (tap / kw) * dh - pad_t;
        const int64_t tw = (tap % kw) * dw - pad_l;
        const int64_t hb = std::max({ int64_t{ 0 }, col_start[0], Col2imCeilDiv(output_start[0] - th, sh) });
        const int64_t he = std::min(
            { input_size[0], col_start[0] + col_size[0], Col2imCeilDiv(output_start[0] + output_size[0] - th, sh) });
        const int64_t wb = std::max({ int64_t{ 0 }, col_start[1], Col2imCeilDiv(output_start[1] - tw, sw) });
        const int64_t we = std::min(
            { input_size[1], col_start[1] + col_size[1], Col2imCeilDiv(output_start[1] + output_size[1] - tw, sw) });
        for (int64_t h = hb; h < he; ++h) {
            const int64_t oh = h * sh + th - output_start[0];
            for (int64_t w = wb; w < we; ++w) {
                const int64_t ow  = w * sw + tw - output_start[1];
                const int64_t src = (h - col_start[0]) * col_stride[0] + (w - col_start[1]) * col_stride[1] +
                                    (tap - tap_start) * col_stride[2];
                add(src, oh * acc_stride[0] + ow * acc_stride[1]);
            }
        }
    }
}
}  // namespace mlir::speir::spekernel_ext::detail
