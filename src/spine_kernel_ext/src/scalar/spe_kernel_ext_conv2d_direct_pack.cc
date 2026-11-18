// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// NHWC direct-conv feature pack for pd_op.conv2d_direct. Packs the receptive
// window of one output tile (a single output row `oh`, one `mb`-wide output-W
// block) into the direct-conv A layout [kh, mc, kc, mb, kb] that
// spe_direct_conv2d consumes:
//
//   A[hi, mi, ki] = feature[oh + hi - pad_t, ow - pad_l + mi, kc*kb + ki]
//
// where mi indexes the input-W window (mc = ceil((mb + kw - 1)/mb) blocks of
// `mb` taps each) and ki indexes the input channel (kc = ceil(ic/kb)). This is
// the pack_slide/pack hybrid of DirectConv2D_CopyPackA in the onnxruntime
// schedule (spine_compute_conv_2d_schedule_impl.h): an out-of-range window tap
// (h above/below the image, w left/right of it, or a channel past ic) reads as
// zero instead of branching on boundary-vs-scratch. The enclosing loops own the
// batch plane; `i_stride` carries the input's physical H/W strides (elements)
// so the kernel never branches on the upstream address proxy's stride choice.
//
// Specialized for the engine's fixed block: mb=16 (output-W / input-W block),
// kb=8 (input-channel block); a dtype/target specialization can vectorize the
// inner [mb, kb] tile later. stride_h / dilation are fixed to 1 by the op's
// routing condition (3x3 / s1 / d1), so they are not template parameters.

#include <array>
#include <cstdint>

#include "spe_kernel_cxx.h"
#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext {
namespace scalar {

template <typename T, size_t mb, size_t kb>
inline void spe_conv2d_direct_pack(void *                 data_im,   // NHWC [N, ih, iw, ic]
                                   void *                 data_col,  // [kh, mc, kc, mb, kb]
                                   std::array<int64_t, 2> i_size,    // ih, iw
                                   std::array<int64_t, 2> i_stride,  // ih_stride, iw_stride (elements)
                                   std::array<int64_t, 2> o_start,   // ohi, owi (global output plane)
                                   std::array<int64_t, 3> o_size,    // kh, mc, kc
                                   int64_t                pad_t,
                                   int64_t                pad_l,
                                   int64_t                input_channels,
                                   void *                 pad) {
    const T *     im        = static_cast<const T *>(data_im);
    T *           col       = static_cast<T *>(data_col);
    const int64_t ih        = i_size[0];
    const int64_t iw        = i_size[1];
    const int64_t ih_st     = i_stride[0];
    const int64_t iw_st     = i_stride[1];
    const int64_t kh        = o_size[0];
    const int64_t mc        = o_size[1];
    const int64_t kc        = o_size[2];
    const int64_t ohi       = o_start[0];
    const int64_t owi       = o_start[1];
    const int64_t ic        = input_channels;
    const int64_t elem_size = sizeof(T);
    T             zero_pad  = T{ 0 };
    void *        pad_raw   = pad == nullptr ? static_cast<void *>(&zero_pad) : pad;

    // Each height slice is a [width, channel] matrix packed to [mc, kc, mb, kb].
    // Strides are byte-based, matching spe_pack/spe_pack_slide's memref ABI.
    const int64_t                kh_stride  = mc * kc * mb * kb;
    const int64_t                mc_stride  = kc * mb * kb;
    const int64_t                kc_stride  = mb * kb;
    const std::array<int64_t, 2> out_stride = { mc_stride * elem_size, kc_stride * elem_size };
    const std::array<int64_t, 4> out_size   = { mc, kc, static_cast<int64_t>(mb), static_cast<int64_t>(kb) };

    for (int64_t khi = 0; khi < kh; ++khi) {
        const int64_t ih_i    = ohi + khi - pad_t;  // stride_h == 1, dilation_h == 1
        const bool    h_valid = ih_i >= 0 && ih_i < ih;
        T *           col_kh  = col + khi * kh_stride;
        if (!h_valid) {
            ::mlir::speir::spekernel::scalar::spe_fill_n<sizeof(T)>(col_kh, kh_stride, pad_raw);
            continue;
        }

        const int64_t iw_base   = owi - pad_l;
        const int64_t src_w     = iw_base < 0 ? 0 : (iw_base < iw ? iw_base : iw);
        const T *     row       = im + ih_i * ih_st + src_w * iw_st;
        const auto    in_stride = std::array<int64_t, 2>{ iw_st * elem_size, elem_size };

        if (iw_base < 0) {
            ::mlir::speir::spekernel::scalar::spe_pack_slide<sizeof(T), sizeof(T), mb, kb, false, false>(
                const_cast<T *>(row), 0, in_stride, col_kh, 0, out_stride, { iw, ic }, out_size, { -iw_base, 0 },
                pad_raw);
        } else {
            const int64_t available_w = src_w < iw ? iw - src_w : 0;
            ::mlir::speir::spekernel::scalar::spe_pack<sizeof(T), sizeof(T), mb, kb, false, false>(
                const_cast<T *>(row), 0, in_stride, col_kh, 0, out_stride, { available_w, ic }, out_size, pad_raw);
        }
    }
}

}  // namespace scalar
}  // namespace mlir::speir::spekernel_ext

template void mlir::speir::spekernel_ext::scalar::spe_conv2d_direct_pack<_spe_fp16_, 16, 8>(void *,
                                                                                            void *,
                                                                                            std::array<int64_t, 2>,
                                                                                            std::array<int64_t, 2>,
                                                                                            std::array<int64_t, 2>,
                                                                                            std::array<int64_t, 3>,
                                                                                            int64_t,
                                                                                            int64_t,
                                                                                            int64_t,
                                                                                            void *);

template void mlir::speir::spekernel_ext::scalar::spe_conv2d_direct_pack<int8_t, 16, 16>(void *,
                                                                                         void *,
                                                                                         std::array<int64_t, 2>,
                                                                                         std::array<int64_t, 2>,
                                                                                         std::array<int64_t, 2>,
                                                                                         std::array<int64_t, 3>,
                                                                                         int64_t,
                                                                                         int64_t,
                                                                                         int64_t,
                                                                                         void *);

template void mlir::speir::spekernel_ext::scalar::spe_conv2d_direct_pack<int8_t, 8, 8>(void *,
                                                                                       void *,
                                                                                       std::array<int64_t, 2>,
                                                                                       std::array<int64_t, 2>,
                                                                                       std::array<int64_t, 2>,
                                                                                       std::array<int64_t, 3>,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       void *);
