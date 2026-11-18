// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// NHWC tile copy with implicit padding. Copies a `tile_size` window (which may
// start before/after the input extent, i.e. a halo'd receptive field) out of an
// `in_size` input plane into a densely-packed `out` buffer, filling every
// out-of-range tap with the scalar `pad` value.
//
// This is the single data-movement primitive that separates "gather" from
// "compute" for the window kernels (dwconv / window pool): the caller stages a
// halo'd receptive field into a contiguous tile-local scratch buffer, so the
// compute kernel reads a dense, boundary-check-free window.
//
// `in` is the NHWC base already offset to the channel block start `ci` (the
// caller emits `input + ci`); `in_channel` is the tensor's FULL channel count,
// so the W stride (== in_channel) is still correct from that offset. The input
// buffer's physical layout (full boundary vs tile-local scratch) is carried by
// `in_size`/`in_stride` (the tensor's own physical shape) — the kernel never
// branches on local/global, the address proxy upstream already picked them.
//
//   out layout: [tile_size[0] * tile_size[1], out_channel] dense.

#include <array>
#include <cstdint>

#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext {
namespace scalar {

template <typename T, size_t rank>
inline void spe_tile_cpy_nc(void *                    in,           // NHWC base, offset to channel start ci
                            void *                    out,          // dense [tile_size..., out_channel]
                            void *                    pad,          // scalar pad value (null -> 0)
                            int64_t                   in_channel,   // full input channel count
                            int64_t                   out_channel,  // output channel count (== nb)
                            std::array<int64_t, rank> in_size,      // input spatial extents
                            std::array<int64_t, rank> in_stride,    // input spatial strides (elements)
                            std::array<int64_t, rank> tile_start,   // window start (may be negative)
                            std::array<int64_t, rank> tile_size) {  // window extents
    static_assert(rank == 2, "spe_tile_cpy_nc only supports rank == 2");
    const T * in_t    = static_cast<const T *>(in);
    const T * pad_t   = static_cast<const T *>(pad);
    T *       out_t   = static_cast<T *>(out);
    const T   pad_val = (pad_t != nullptr) ? pad_t[0] : T{ 0 };
    (void) in_channel;

    const int64_t th = tile_size[0];
    const int64_t tw = tile_size[1];
    for (int64_t h = 0; h < th; ++h) {
        const int64_t gh = tile_start[0] + h;
        for (int64_t w = 0; w < tw; ++w) {
            const int64_t gw  = tile_start[1] + w;
            const bool    ok  = gh >= 0 && gh < in_size[0] && gw >= 0 && gw < in_size[1];
            const T *     src = ok ? in_t + gh * in_stride[0] + gw * in_stride[1] : nullptr;
            T *           dst = out_t + (h * tw + w) * out_channel;
            for (int64_t c = 0; c < out_channel; ++c) {
                dst[c] = ok ? src[c] : pad_val;
            }
        }
    }
}

}  // namespace scalar
}  // namespace mlir::speir::spekernel_ext

template void mlir::speir::spekernel_ext::scalar::spe_tile_cpy_nc<float, 2>(void *,
                                                                            void *,
                                                                            void *,
                                                                            int64_t,
                                                                            int64_t,
                                                                            std::array<int64_t, 2>,
                                                                            std::array<int64_t, 2>,
                                                                            std::array<int64_t, 2>,
                                                                            std::array<int64_t, 2>);
template void mlir::speir::spekernel_ext::scalar::spe_tile_cpy_nc<_spe_fp16_, 2>(void *,
                                                                                 void *,
                                                                                 void *,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 std::array<int64_t, 2>,
                                                                                 std::array<int64_t, 2>,
                                                                                 std::array<int64_t, 2>,
                                                                                 std::array<int64_t, 2>);

template void mlir::speir::spekernel_ext::scalar::spe_tile_cpy_nc<int8_t, 2>(void *,
                                                                             void *,
                                                                             void *,
                                                                             int64_t,
                                                                             int64_t,
                                                                             std::array<int64_t, 2>,
                                                                             std::array<int64_t, 2>,
                                                                             std::array<int64_t, 2>,
                                                                             std::array<int64_t, 2>);
