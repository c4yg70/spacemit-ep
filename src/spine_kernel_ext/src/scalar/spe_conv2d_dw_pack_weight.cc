// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Depthwise conv weight pack: transpose the native [IC, KH, KW] filter into the
// blocked [NC, KH, KW, NB] layout spe_conv2d_dw_nc consumes. Pure data
// movement — no mmt4d blocking (depthwise has no cross-channel reduction); each
// NC block is a contiguous [KH, KW, NB] plane so the conv body stages it with a
// plain memcpy. The tail NB block is zero-padded. Run once at dispatch time
// from the hoisted pd_op.conv2d_dw_pack_weight in spine_init.

#include <cstdint>

#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext {
namespace scalar {

template <typename T>
inline void spe_conv2d_dw_pack_weight(void *  weight,  // [ic, kh, kw]
                                      void *  packed,  // [nc, kh, kw, nb]
                                      int64_t ic,
                                      int64_t kh,
                                      int64_t kw,
                                      int64_t nb) {
    const T *     w  = static_cast<const T *>(weight);
    T *           p  = static_cast<T *>(packed);
    const int64_t nc = (ic + nb - 1) / nb;
    for (int64_t b = 0; b < nc; ++b) {
        for (int64_t khi = 0; khi < kh; ++khi) {
            for (int64_t kwi = 0; kwi < kw; ++kwi) {
                for (int64_t c = 0; c < nb; ++c) {
                    const int64_t cc                        = b * nb + c;
                    p[((b * kh + khi) * kw + kwi) * nb + c] = cc < ic ? w[cc * kh * kw + khi * kw + kwi] : T(0);
                }
            }
        }
    }
}

}  // namespace scalar
}  // namespace mlir::speir::spekernel_ext

template void mlir::speir::spekernel_ext::scalar::spe_conv2d_dw_pack_weight<float>(void *,
                                                                                   void *,
                                                                                   int64_t,
                                                                                   int64_t,
                                                                                   int64_t,
                                                                                   int64_t);
template void mlir::speir::spekernel_ext::scalar::spe_conv2d_dw_pack_weight<_spe_fp16_>(void *,
                                                                                        void *,
                                                                                        int64_t,
                                                                                        int64_t,
                                                                                        int64_t,
                                                                                        int64_t);

template void mlir::speir::spekernel_ext::scalar::spe_conv2d_dw_pack_weight<int8_t>(void *,
                                                                                    void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t);
