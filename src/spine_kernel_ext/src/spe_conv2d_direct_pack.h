// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

#include "spe_kernel_cxx.h"

namespace mlir::speir::spekernel_ext::detail {

// Each input [width, channel] slice produces one dense [mc, kc, mb, kb] row.
// The extension's H/W pitches count elements; the typed SPE views use byte pitches.
template <typename Src,
          typename Dst,
          spekernel::spe_pack_v2_function_def<Src, Dst> *       pack,
          spekernel::spe_pack_slide_v2_function_def<Src, Dst> * pack_slide,
          auto                                                  fill>
void PackDirectConvRows(void *                 data_im,
                        void *                 data_col,
                        std::array<int64_t, 2> i_size,
                        std::array<int64_t, 2> i_stride,
                        std::array<int64_t, 2> o_start,
                        std::array<int64_t, 3> o_size,
                        int64_t                pad_t,
                        int64_t                pad_l,
                        int64_t                input_channels,
                        void *                 pad) {
    using T                 = typename Dst::raw_elem_t;
    const auto [kh, mc, kc] = o_size;
    if (kh <= 0 || mc <= 0 || kc <= 0) {
        return;
    }

    T zero{ 0 };
    if (pad == nullptr) {
        pad = &zero;
    }
    constexpr int64_t bytes = sizeof(T), mb = Dst::tile_r, tile_elems = Dst::tile_elems;
    const int64_t     row_elems = mc * kc * tile_elems;
    const int64_t     width     = mc * mb;
    const int64_t     start_w   = o_start[1] - pad_l;
    if (i_size[0] <= 0 || i_size[1] <= 0 || input_channels <= 0 || start_w >= i_size[1] || start_w <= -width) {
        fill(data_col, kh * row_elems, pad);
        return;
    }
    const int64_t                src_w          = std::max<int64_t>(start_w, 0);
    const int64_t                left           = src_w - start_w;
    // Native slide handles a partial tile. Fill any whole leading M blocks separately.
    const int64_t                leading_blocks = left / mb;
    const int64_t                leading_elems  = leading_blocks * kc * tile_elems;
    const int64_t                slide          = left % mb;
    const std::array<int64_t, 2> in_size{ std::min(i_size[1] - src_w, width - left), input_channels };
    const std::array<int64_t, 2> in_stride{ i_stride[1] * bytes, bytes };
    const std::array<int64_t, 2> out_size{ mc - leading_blocks, kc };
    const std::array<int64_t, 2> out_stride{ kc * tile_elems * bytes, tile_elems * bytes };

    for (int64_t y = 0; y < kh; ++y) {
        const int64_t src_h = o_start[0] - pad_t + y;
        auto *        row   = static_cast<T *>(data_col) + y * row_elems;
        if (src_h < 0 || src_h >= i_size[0]) {
            fill(row, row_elems, pad);
            continue;
        }
        if (leading_blocks > 0) {
            fill(row, leading_elems, pad);
        }
        Src src{ static_cast<const T *>(data_im) + src_h * i_stride[0] + src_w * i_stride[1] };
        Dst dst{ row + leading_elems };
        if (slide > 0) {
            pack_slide(src, in_stride, dst, out_stride, in_size, out_size, { slide, 0 }, pad);
        } else {
            pack(src, in_stride, dst, out_stride, in_size, out_size, pad);
        }
    }
}

}  // namespace mlir::speir::spekernel_ext::detail
