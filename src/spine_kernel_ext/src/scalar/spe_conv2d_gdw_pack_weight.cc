// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Grouped depthwise conv weight pack: transpose [IC * M, KH, KW] (equivalent
// to [IC * M, 1, KH, KW] / [IC * M, 1, KW]) into blocked [NC, KH, KW, M, NB]
// consumed by spe_conv2d_gdw_nc. Each input-channel block b is a contiguous
// [KH, KW, M, NB] plane with tail lanes [IC, NC * NB) zero-padded.

#include <cstdint>
#include <stdexcept>

#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext {
namespace scalar {

template <typename T>
inline void spe_conv2d_gdw_pack_weight(void *  weight,
                                       void *  packed,
                                       int64_t ic,
                                       int64_t kh,
                                       int64_t kw,
                                       int64_t nb,
                                       int64_t multiplier) {
    if (ic <= 0 || kh <= 0 || kw <= 0 || nb <= 0 || (multiplier != 2 && multiplier != 4)) {
        throw std::invalid_argument("invalid grouped depthwise weight pack parameters");
    }
    const T *     w       = static_cast<const T *>(weight);
    T *           p       = static_cast<T *>(packed);
    const int64_t nc      = (ic + nb - 1) / nb;
    const int64_t spatial = kh * kw;
    for (int64_t b = 0; b < nc; ++b) {
        for (int64_t khi = 0; khi < kh; ++khi) {
            for (int64_t kwi = 0; kwi < kw; ++kwi) {
                const int64_t tap = khi * kw + kwi;
                for (int64_t m = 0; m < multiplier; ++m) {
                    T * dst = p + (((b * kh + khi) * kw + kwi) * multiplier + m) * nb;
                    for (int64_t c = 0; c < nb; ++c) {
                        const int64_t g = b * nb + c;
                        dst[c]          = g < ic ? w[(g * multiplier + m) * spatial + tap] : T(0);
                    }
                }
            }
        }
    }
}

}  // namespace scalar
}  // namespace mlir::speir::spekernel_ext

template void mlir::speir::spekernel_ext::scalar::spe_conv2d_gdw_pack_weight<float>(void *,
                                                                                    void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t);
template void mlir::speir::spekernel_ext::scalar::spe_conv2d_gdw_pack_weight<_spe_fp16_>(void *,
                                                                                         void *,
                                                                                         int64_t,
                                                                                         int64_t,
                                                                                         int64_t,
                                                                                         int64_t,
                                                                                         int64_t);
template void mlir::speir::spekernel_ext::scalar::spe_conv2d_gdw_pack_weight<int8_t>(void *,
                                                                                     void *,
                                                                                     int64_t,
                                                                                     int64_t,
                                                                                     int64_t,
                                                                                     int64_t,
                                                                                     int64_t);
