// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Migrated from spine-kernel spe_cast.cc, with independent byte row pitches.

#include "asm/spe_cast_inner_kernel.h"
#include "pointwise_2d_geometry.h"
#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext::rvv {
using namespace pointwise_detail;

template <typename I, typename O>
void spe_cast_2d(void *  in,
                 int64_t in_offset,
                 int64_t in_stride,
                 void *  out,
                 int64_t out_offset,
                 int64_t out_stride,
                 int64_t x0,
                 int64_t x1) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * input  = reinterpret_cast<I *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * output = reinterpret_cast<O *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        if constexpr (std::is_same_v<I, float> && std::is_same_v<O, _spe_fp16_>) {
            _spe_cast_f32_f16(x1, input, output);
        } else if constexpr (std::is_same_v<I, _spe_fp16_> && std::is_same_v<O, float>) {
            _spe_cast_f16_f32(x1, input, output);
        } else {
            for (int64_t col = 0; col < x1; ++col) {
                output[col] = static_cast<O>(input[col]);
            }
        }
    }
}

#define INSTANTIATE_CAST(I, O) \
    template void spe_cast_2d<I, O>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);

INSTANTIATE_CAST(uint8_t, float)
INSTANTIATE_CAST(uint8_t, _spe_fp16_)
INSTANTIATE_CAST(uint8_t, int32_t)
INSTANTIATE_CAST(uint8_t, int64_t)
INSTANTIATE_CAST(int32_t, float)
INSTANTIATE_CAST(int32_t, _spe_fp16_)
INSTANTIATE_CAST(int32_t, uint8_t)
INSTANTIATE_CAST(int32_t, int64_t)
INSTANTIATE_CAST(int64_t, float)
INSTANTIATE_CAST(int64_t, uint8_t)
INSTANTIATE_CAST(int64_t, int32_t)
INSTANTIATE_CAST(float, _spe_fp16_)
INSTANTIATE_CAST(float, int32_t)
INSTANTIATE_CAST(float, int64_t)
INSTANTIATE_CAST(_spe_fp16_, float)
INSTANTIATE_CAST(_spe_fp16_, int32_t)
INSTANTIATE_CAST(_spe_fp16_, int64_t)

#undef INSTANTIATE_CAST

}  // namespace mlir::speir::spekernel_ext::rvv
