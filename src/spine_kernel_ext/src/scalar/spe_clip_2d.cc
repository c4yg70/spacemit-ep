// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace mlir::speir::spekernel_ext::scalar {

template <typename T>
void spe_clip_2d(void *  in,
                 int64_t in_offset,
                 int64_t in_stride,
                 void *  out,
                 int64_t out_offset,
                 int64_t out_stride,
                 int64_t x0,
                 int64_t x1,
                 T       minimum,
                 T       maximum) {
    if (pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        const auto * in_ptr  = pointwise_detail::Row<T>(in, in_offset, in_stride, row);
        auto *       out_ptr = pointwise_detail::Row<T>(out, out_offset, out_stride, row);
        for (int64_t col = 0; col < x1; ++col) {
            if constexpr (std::is_same_v<T, _spe_fp16_>) {
                const float x   = static_cast<float>(in_ptr[col]);
                const float lo  = static_cast<float>(minimum);
                const float hi  = static_cast<float>(maximum);
                float       val = x < lo ? lo : x;
                val             = val > hi ? hi : val;
                out_ptr[col]    = static_cast<_spe_fp16_>(val);
            } else {
                const T x    = in_ptr[col];
                T       val  = x < minimum ? minimum : x;
                val          = val > maximum ? maximum : val;
                out_ptr[col] = val;
            }
        }
    }
}

#define INSTANTIATE_CLIP_2D(T) \
    template void spe_clip_2d<T>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, T, T);

INSTANTIATE_CLIP_2D(int8_t)
INSTANTIATE_CLIP_2D(uint8_t)
INSTANTIATE_CLIP_2D(int16_t)
INSTANTIATE_CLIP_2D(uint16_t)
INSTANTIATE_CLIP_2D(int32_t)
INSTANTIATE_CLIP_2D(uint32_t)
INSTANTIATE_CLIP_2D(int64_t)
INSTANTIATE_CLIP_2D(uint64_t)
INSTANTIATE_CLIP_2D(_spe_fp16_)
INSTANTIATE_CLIP_2D(float)
INSTANTIATE_CLIP_2D(double)

#undef INSTANTIATE_CLIP_2D

}  // namespace mlir::speir::spekernel_ext::scalar
