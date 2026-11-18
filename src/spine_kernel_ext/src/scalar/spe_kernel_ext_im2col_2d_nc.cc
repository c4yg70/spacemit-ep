// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// NHWC 2D im2col for pd_op.conv2d_im2col_mmt4d. Gathers the output tile
// `o_size` (starting at global output-plane coordinate `o_start`) into a
// contiguous `data_col`, one row of `kh*kw*group_channels` elements per output
// pixel. Zero-pads out-of-range window taps. The enclosing n-loop owns the
// batch plane; `i_stride` carries the input's physical H/W strides (elements)
// so the kernel never branches on boundary-vs-scratch — the upstream address
// proxy already picked the correct strides.
//
// Two forms:
//   - `spe_im2col_2d_nc<T, kh, kw, sh, sw>`: the specialized form with kh/kw/
//     sh/sw as template arguments and dilation fixed to 1 (the common conv
//     case); a dtype/target-specific specialization can vectorize later.
//   - `spe_im2col_2d_nc_common<T>`: the generic form with all geometry (incl.
//     dilation) as runtime arguments.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext {
namespace scalar {

template <typename T, size_t kh, size_t kw, size_t sh, size_t sw>
inline void spe_im2col_2d_nc(void *                 data_im,   // NHWC [N, ih, iw, input_channels]
                             void *                 data_col,  // contiguous [oh*ow, kh*kw*group_channels]
                             std::array<int64_t, 2> i_size,    // ih, iw
                             std::array<int64_t, 2> i_stride,  // ih_stride, iw_stride (elements)
                             std::array<int64_t, 2> o_start,   // ohi, owi (global output plane)
                             std::array<int64_t, 2> o_size,    // oh, ow (this tile)
                             int64_t                pad_t,
                             int64_t                pad_l,
                             int64_t                group_channels,
                             int64_t                input_channels,
                             void *                 pad) {
    const T *     im        = static_cast<const T *>(data_im);
    T *           col       = static_cast<T *>(data_col);
    const int64_t ih        = i_size[0];
    const int64_t iw        = i_size[1];
    const int64_t ih_st     = i_stride[0];
    const int64_t iw_st     = i_stride[1];
    const int64_t oh        = o_size[0];
    const int64_t ow        = o_size[1];
    const int64_t ohi       = o_start[0];
    const int64_t owi       = o_start[1];
    const T       pad_value = pad == nullptr ? T{ 0 } : *static_cast<const T *>(pad);

    for (int64_t lh = 0; lh < oh; ++lh) {
        const int64_t oh_i = (ohi + lh) * sh;      // input row of this output row
        for (int64_t lw = 0; lw < ow; ++lw) {
            const int64_t ow_i = (owi + lw) * sw;  // input col of this output col
            for (size_t khi = 0; khi < kh; ++khi) {
                const int64_t ih_i = oh_i + khi - pad_t;
                if (ih_i >= 0 && ih_i < ih) {
                    const int64_t iw_base = ow_i - pad_l;
                    if (group_channels == input_channels && iw_st == input_channels) {
                        // Adjacent pixels must also be physically contiguous. A
                        // split section has logical C smaller than its W stride.
                        int64_t kw_rem = kw;
                        int64_t iw_i   = iw_base;
                        while (kw_rem > 0) {
                            if (iw_i >= 0 && iw_i < iw) {
                                const int64_t batch = std::min(kw_rem, iw - iw_i);
                                std::memcpy(col, im + ih_i * ih_st + iw_i * iw_st, sizeof(T) * batch * input_channels);
                                col += batch * input_channels;
                                iw_i += batch;
                                kw_rem -= batch;
                            } else {
                                std::fill_n(col, input_channels, pad_value);
                                col += input_channels;
                                ++iw_i;
                                --kw_rem;
                            }
                        }
                    } else {
                        for (size_t kwi = 0; kwi < kw; ++kwi) {
                            const int64_t iw_i = iw_base + kwi;
                            if (iw_i >= 0 && iw_i < iw) {
                                std::memcpy(col, im + ih_i * ih_st + iw_i * iw_st, sizeof(T) * group_channels);
                            } else {
                                std::fill_n(col, group_channels, pad_value);
                            }
                            col += group_channels;
                        }
                    }
                } else {
                    std::fill_n(col, kw * group_channels, pad_value);
                    col += kw * group_channels;
                }
            }
        }
    }
}

template <typename T>
inline void spe_im2col_2d_nc_common(void *                 data_im,   // NHWC [N, ih, iw, input_channels]
                                    void *                 data_col,  // contiguous [oh*ow, kh*kw*group_channels]
                                    std::array<int64_t, 2> i_size,
                                    std::array<int64_t, 2> i_stride,
                                    std::array<int64_t, 2> o_start,
                                    std::array<int64_t, 2> o_size,
                                    int64_t                kh,
                                    int64_t                kw,
                                    int64_t                sh,
                                    int64_t                sw,
                                    int64_t                dh,
                                    int64_t                dw,
                                    int64_t                pad_t,
                                    int64_t                pad_l,
                                    int64_t                group_channels,
                                    int64_t                input_channels,
                                    void *                 pad) {
    const T *     im        = static_cast<const T *>(data_im);
    T *           col       = static_cast<T *>(data_col);
    const int64_t ih        = i_size[0];
    const int64_t iw        = i_size[1];
    const int64_t ih_st     = i_stride[0];
    const int64_t iw_st     = i_stride[1];
    const int64_t oh        = o_size[0];
    const int64_t ow        = o_size[1];
    const int64_t ohi       = o_start[0];
    const int64_t owi       = o_start[1];
    const T       pad_value = pad == nullptr ? T{ 0 } : *static_cast<const T *>(pad);

    for (int64_t lh = 0; lh < oh; ++lh) {
        const int64_t oh_i = (ohi + lh) * sh;
        for (int64_t lw = 0; lw < ow; ++lw) {
            const int64_t ow_i = (owi + lw) * sw;
            for (int64_t khi = 0; khi < kh; ++khi) {
                const int64_t ih_i = oh_i + khi * dh - pad_t;
                if (ih_i >= 0 && ih_i < ih) {
                    const int64_t iw_base = ow_i - pad_l;
                    if (dw == 1 && group_channels == input_channels && iw_st == input_channels) {
                        int64_t kw_rem = kw;
                        int64_t iw_i   = iw_base;
                        while (kw_rem > 0) {
                            if (iw_i >= 0 && iw_i < iw) {
                                const int64_t batch = std::min(kw_rem, iw - iw_i);
                                std::memcpy(col, im + ih_i * ih_st + iw_i * iw_st, sizeof(T) * batch * input_channels);
                                col += batch * input_channels;
                                iw_i += batch;
                                kw_rem -= batch;
                            } else {
                                std::fill_n(col, input_channels, pad_value);
                                col += input_channels;
                                ++iw_i;
                                --kw_rem;
                            }
                        }
                    } else {
                        for (int64_t kwi = 0; kwi < kw; ++kwi) {
                            const int64_t iw_i = iw_base + kwi * dw;
                            if (iw_i >= 0 && iw_i < iw) {
                                std::memcpy(col, im + ih_i * ih_st + iw_i * iw_st, sizeof(T) * group_channels);
                            } else {
                                std::fill_n(col, group_channels, pad_value);
                            }
                            col += group_channels;
                        }
                    }
                } else {
                    std::fill_n(col, kw * group_channels, pad_value);
                    col += kw * group_channels;
                }
            }
        }
    }
}

}  // namespace scalar
}  // namespace mlir::speir::spekernel_ext

// Explicit instantiations cover every geometry selected by the lowering path.
#define INSTANTIATE_IM2COL(T, KH, KW, SH, SW)                                                   \
    template void mlir::speir::spekernel_ext::scalar::spe_im2col_2d_nc<T, KH, KW, SH, SW>(      \
        void *, void *, std::array<int64_t, 2>, std::array<int64_t, 2>, std::array<int64_t, 2>, \
        std::array<int64_t, 2>, int64_t, int64_t, int64_t, int64_t, void *)

INSTANTIATE_IM2COL(float, 1, 7, 1, 1);
INSTANTIATE_IM2COL(_spe_fp16_, 1, 7, 1, 1);
INSTANTIATE_IM2COL(float, 7, 1, 1, 1);
INSTANTIATE_IM2COL(_spe_fp16_, 7, 1, 1, 1);
INSTANTIATE_IM2COL(float, 1, 3, 1, 1);
INSTANTIATE_IM2COL(_spe_fp16_, 1, 3, 1, 1);
INSTANTIATE_IM2COL(float, 3, 1, 1, 1);
INSTANTIATE_IM2COL(_spe_fp16_, 3, 1, 1, 1);
INSTANTIATE_IM2COL(float, 5, 5, 2, 2);
INSTANTIATE_IM2COL(_spe_fp16_, 5, 5, 2, 2);
INSTANTIATE_IM2COL(float, 5, 5, 1, 1);
INSTANTIATE_IM2COL(_spe_fp16_, 5, 5, 1, 1);
INSTANTIATE_IM2COL(float, 1, 1, 1, 1);
INSTANTIATE_IM2COL(_spe_fp16_, 1, 1, 1, 1);
INSTANTIATE_IM2COL(float, 1, 1, 2, 2);
INSTANTIATE_IM2COL(_spe_fp16_, 1, 1, 2, 2);
INSTANTIATE_IM2COL(float, 3, 3, 2, 2);
INSTANTIATE_IM2COL(_spe_fp16_, 3, 3, 2, 2);
INSTANTIATE_IM2COL(float, 3, 3, 1, 1);
INSTANTIATE_IM2COL(_spe_fp16_, 3, 3, 1, 1);
INSTANTIATE_IM2COL(float, 7, 7, 2, 2);
INSTANTIATE_IM2COL(_spe_fp16_, 7, 7, 2, 2);

INSTANTIATE_IM2COL(int8_t, 1, 1, 1, 1);
INSTANTIATE_IM2COL(int8_t, 1, 1, 2, 2);
INSTANTIATE_IM2COL(int8_t, 3, 3, 1, 1);
INSTANTIATE_IM2COL(int8_t, 3, 3, 2, 2);
INSTANTIATE_IM2COL(int8_t, 5, 5, 1, 1);
INSTANTIATE_IM2COL(int8_t, 5, 5, 2, 2);
INSTANTIATE_IM2COL(int8_t, 7, 7, 2, 2);
INSTANTIATE_IM2COL(int8_t, 1, 3, 1, 1);
INSTANTIATE_IM2COL(int8_t, 3, 1, 1, 1);
INSTANTIATE_IM2COL(int8_t, 1, 7, 1, 1);
INSTANTIATE_IM2COL(int8_t, 7, 1, 1, 1);
#undef INSTANTIATE_IM2COL
template void mlir::speir::spekernel_ext::scalar::spe_im2col_2d_nc_common<float>(void *,
                                                                                 void *,
                                                                                 std::array<int64_t, 2>,
                                                                                 std::array<int64_t, 2>,
                                                                                 std::array<int64_t, 2>,
                                                                                 std::array<int64_t, 2>,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 void *);
template void mlir::speir::spekernel_ext::scalar::spe_im2col_2d_nc_common<_spe_fp16_>(void *,
                                                                                      void *,
                                                                                      std::array<int64_t, 2>,
                                                                                      std::array<int64_t, 2>,
                                                                                      std::array<int64_t, 2>,
                                                                                      std::array<int64_t, 2>,
                                                                                      int64_t,
                                                                                      int64_t,
                                                                                      int64_t,
                                                                                      int64_t,
                                                                                      int64_t,
                                                                                      int64_t,
                                                                                      int64_t,
                                                                                      int64_t,
                                                                                      int64_t,
                                                                                      int64_t,
                                                                                      void *);

template void mlir::speir::spekernel_ext::scalar::spe_im2col_2d_nc_common<int8_t>(void *,
                                                                                  void *,
                                                                                  std::array<int64_t, 2>,
                                                                                  std::array<int64_t, 2>,
                                                                                  std::array<int64_t, 2>,
                                                                                  std::array<int64_t, 2>,
                                                                                  int64_t,
                                                                                  int64_t,
                                                                                  int64_t,
                                                                                  int64_t,
                                                                                  int64_t,
                                                                                  int64_t,
                                                                                  int64_t,
                                                                                  int64_t,
                                                                                  int64_t,
                                                                                  int64_t,
                                                                                  void *);
