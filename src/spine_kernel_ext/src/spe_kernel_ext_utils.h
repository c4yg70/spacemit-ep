// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Shared implementation helpers; not part of the public kernel API.
#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext {

// Row offset (in elements) of window row `khi` within a staged receptive
// field: linear (`khi * ih_stride`) for a dense frame, or taken from the
// caller's per-row offset table when the field is a CIRCULAR line buffer
// (`row_offsets != nullptr`). The line-buffer mode computes one output row per
// call (`oh == 1`): the H loop lives in the generated code, which folds the
// rotation `((h*sh - pad + khi) mod kh) * row_stride` into the offsets.
inline int64_t WindowRowOffset(int64_t khi, int64_t ih_stride, const int64_t * row_offsets) {
    return row_offsets != nullptr ? row_offsets[khi] : khi * ih_stride;
}

// Floor division rounded toward negative infinity (den > 0). The resize
// coordinate math is exact int64 rational arithmetic; half_pixel produces
// negative numerators at the low edge, where truncation would round up.
inline int64_t ResizeFloorDiv(int64_t num, int64_t den) {
    return num >= 0 ? num / den : -((-num + den - 1) / den);
}

// Exact rational source coordinate of GLOBAL output index `dst` along one
// axis, in the full-image frame: num/den == src.
//   asymmetric : src = dst * i_full / o_full
//   half_pixel : src = ((2*dst + 1) * i_full - o_full) / (2 * o_full)
template <mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
inline void ResizeSrcCoord(int64_t dst, int64_t i_full, int64_t o_full, int64_t * num, int64_t * den) {
    if constexpr (coordinate_mode ==
                  mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC) {
        *num = dst * i_full;
        *den = o_full;
    } else {
        *num = (2 * dst + 1) * i_full - o_full;
        *den = 2 * o_full;
    }
}

// Nearest source index (global frame) under the rounding mode.
// round_prefer_floor == round half down: floor((2*num + den - 1) / (2*den)) —
// ties (frac == 0.5) round to floor, frac > 0.5 rounds up. Correct for
// negative coordinates too (dst=0 half_pixel upsample gives src < 0).
template <spe_resize2d_nearest_mode nearest_mode> inline int64_t ResizeNearestIndex(int64_t num, int64_t den) {
    if constexpr (nearest_mode == spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR) {
        return ResizeFloorDiv(num, den);
    } else {
        return ResizeFloorDiv(2 * num + den - 1, 2 * den);
    }
}

// Incremental exact-rational coordinate walker for the vectorized bodies.
// Walking consecutive output indices advances the source coordinate by an
// exact rational step (i_full per index, 2*i_full for half_pixel), so the
// per-pixel hardware division of ResizeFloorDiv becomes an add + carry —
// on the A100 the division dominates the resize loop (~30 cycles each).
// The scalar reference bodies intentionally keep the division form: they
// are the correctness oracle and stay obviously-matching to the formulas.
struct ResizeCoordStepper {
    int64_t quot;  // floor(num / den)
    int64_t rem;   // num - quot*den, always in [0, den)
    int64_t den;
    int64_t step;  // numerator increment per output index

    static ResizeCoordStepper Init(int64_t num, int64_t den, int64_t step) {
        const int64_t quot = ResizeFloorDiv(num, den);
        return { quot, num - quot * den, den, step };
    }

    void Step() {
        rem += step;
        while (rem >= den) {
            rem -= den;
            ++quot;
        }
    }
};

// Numerator increment per output index for a coordinate mode.
template <mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
constexpr int64_t ResizeCoordStep(int64_t i_full) {
    if constexpr (coordinate_mode ==
                  mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC) {
        return i_full;
    } else {
        return 2 * i_full;
    }
}

// Nearest index from a stepper's (quot, rem, den) decomposition — the
// round_prefer_floor form is floor + (frac > 0.5), ties stay on floor.
template <spe_resize2d_nearest_mode nearest_mode>
inline int64_t ResizeNearestIndexFromQuot(int64_t quot, int64_t rem, int64_t den) {
    if constexpr (nearest_mode == spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR) {
        return quot;
    } else {
        return quot + (2 * rem > den ? 1 : 0);
    }
}

// Clamp a GLOBAL source index into the input view
// [i_origin, i_origin + i_view). Caller contract: the view must cover this
// output block's gather range (linear includes the floor+1 tap); edge blocks
// clip the view origin at the image boundary so local clamp == global clamp.
inline int64_t ResizeClampView(int64_t global_src, int64_t i_origin, int64_t i_view) {
    int64_t local = global_src - i_origin;
    if (local < 0) {
        local = 0;
    }
    if (local >= i_view) {
        local = i_view - 1;
    }
    return local;
}

}  // namespace mlir::speir::spekernel_ext
