// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// IME2 direct-conv feature pack. Each valid input row is exposed as a
// [width, channel] matrix and packed to [mc, kc, mb, kb], matching the
// DirectConv2D_CopyPackA schedule and spe_direct_conv2d's A layout.

#include <array>
#include <cstdint>
#include <vector>

#include "spe_kernel_cxx.h"
#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext::ime2 {

template <typename T, size_t mb, size_t kb>
inline void spe_conv2d_direct_pack(void *                 data_im,
                                   void *                 data_col,
                                   std::array<int64_t, 2> i_size,
                                   std::array<int64_t, 2> i_stride,
                                   std::array<int64_t, 2> o_start,
                                   std::array<int64_t, 3> o_size,
                                   int64_t                pad_t,
                                   int64_t                pad_l,
                                   int64_t                input_channels,
                                   void *                 pad) {
    const T *      im        = static_cast<const T *>(data_im);
    T *            col       = static_cast<T *>(data_col);
    const int64_t  ih        = i_size[0];
    const int64_t  iw        = i_size[1];
    const int64_t  ih_st     = i_stride[0];
    const int64_t  iw_st     = i_stride[1];
    const int64_t  kh        = o_size[0];
    const int64_t  mc        = o_size[1];
    const int64_t  kc        = o_size[2];
    const int64_t  ohi       = o_start[0];
    const int64_t  owi       = o_start[1];
    const int64_t  ic        = input_channels;
    const int64_t  elem_size = sizeof(T);
    // The public wrapper accepts a scalar pad (nullptr means zero), but the
    // wide IME2 pack/pack_slide M-tail path reads an entire channel row from
    // pad_raw. A stack scalar is insufficient even when the K tail is aligned.
    const T        pad_value = pad == nullptr ? T{ 0 } : *static_cast<const T *>(pad);
    std::vector<T> pad_row(static_cast<size_t>(ic > 0 ? ic : 1), pad_value);
    void *         pad_raw = pad_row.data();

    const int64_t                kh_stride  = mc * kc * mb * kb;
    const int64_t                mc_stride  = kc * mb * kb;
    const int64_t                kc_stride  = mb * kb;
    const std::array<int64_t, 2> out_stride = { mc_stride * elem_size, kc_stride * elem_size };
    const std::array<int64_t, 4> out_size   = { mc, kc, static_cast<int64_t>(mb), static_cast<int64_t>(kb) };

    for (int64_t khi = 0; khi < kh; ++khi) {
        const int64_t ih_i    = ohi + khi - pad_t;
        const bool    h_valid = ih_i >= 0 && ih_i < ih;
        T *           col_kh  = col + khi * kh_stride;
        if (!h_valid) {
            // Invalid (padding) row: fill the whole [mc,kc,mb,kb] slice with the
            // pad value via the RVV-vectorized fill. std::fill_n scalarizes here
            // and becomes a large per-tile cost on every padded border tile.
            ::mlir::speir::spekernel::rvv::spe_fill_n<sizeof(T)>(col_kh, kh_stride, pad_raw);
            continue;
        }

        const int64_t iw_base   = owi - pad_l;
        const int64_t src_w     = iw_base < 0 ? 0 : (iw_base < iw ? iw_base : iw);
        const T *     row       = im + ih_i * ih_st + src_w * iw_st;
        const auto    in_stride = std::array<int64_t, 2>{ iw_st * elem_size, elem_size };

        if (iw_base < 0) {
            ::mlir::speir::spekernel::ime2::spe_pack_slide<sizeof(T), sizeof(T), mb, kb, false, false>(
                const_cast<T *>(row), 0, in_stride, col_kh, 0, out_stride, { iw, ic }, out_size, { -iw_base, 0 },
                pad_raw);
        } else {
            const int64_t available_w = src_w < iw ? iw - src_w : 0;
            ::mlir::speir::spekernel::ime2::spe_pack<sizeof(T), sizeof(T), mb, kb, false, false>(
                const_cast<T *>(row), 0, in_stride, col_kh, 0, out_stride, { available_w, ic }, out_size, pad_raw);
        }
    }
}

}  // namespace mlir::speir::spekernel_ext::ime2

template void mlir::speir::spekernel_ext::ime2::spe_conv2d_direct_pack<_spe_fp16_, 16, 8>(void *,
                                                                                          void *,
                                                                                          std::array<int64_t, 2>,
                                                                                          std::array<int64_t, 2>,
                                                                                          std::array<int64_t, 2>,
                                                                                          std::array<int64_t, 3>,
                                                                                          int64_t,
                                                                                          int64_t,
                                                                                          int64_t,
                                                                                          void *);

template void mlir::speir::spekernel_ext::ime2::spe_conv2d_direct_pack<int8_t, 16, 16>(void *,
                                                                                       void *,
                                                                                       std::array<int64_t, 2>,
                                                                                       std::array<int64_t, 2>,
                                                                                       std::array<int64_t, 2>,
                                                                                       std::array<int64_t, 3>,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       void *);
