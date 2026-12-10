// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Migrated from spine-kernel spe_cast.cc, with independent byte row pitches.

#include "asm/spe_cast_inner_kernel.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"
#include <riscv_vector.h>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv {
namespace geometry = mlir::speir::spekernel_ext::pointwise_detail;

namespace {
template <typename I> void CastToBoolRow(const I * input, uint8_t * output, int64_t columns) {
    for (int64_t col = 0; col < columns;) {
        // e8/m1, e32/m4 and e64/m8 have the same number of lanes and mask type.
        const size_t vl = __riscv_vsetvl_e8m1(columns - col);
        vbool8_t     nonzero;
        if constexpr (std::is_same_v<I, int32_t>) {
            nonzero = __riscv_vmsne_vx_i32m4_b8(__riscv_vle32_v_i32m4(input + col, vl), 0, vl);
        } else {
            static_assert(std::is_same_v<I, int64_t>);
            nonzero = __riscv_vmsne_vx_i64m8_b8(__riscv_vle64_v_i64m8(input + col, vl), 0, vl);
        }
        const auto zero = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(output + col, __riscv_vmerge_vxm_u8m1(zero, 1, nonzero, vl), vl);
        col += vl;
    }
}
}  // namespace

template <typename I, typename O>
void spe_cast_2d(void *  in,
                 int64_t in_offset,
                 int64_t in_stride,
                 void *  out,
                 int64_t out_offset,
                 int64_t out_stride,
                 int64_t x0,
                 int64_t x1) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    using OutStorage = std::conditional_t<std::is_same_v<O, bool>, uint8_t, O>;
    for (int64_t row = 0; row < x0; ++row) {
        auto * input  = geometry::Row<I>(in, in_offset, in_stride, row);
        auto * output = geometry::Row<OutStorage>(out, out_offset, out_stride, row);
        if constexpr (std::is_same_v<O, bool>) {
            CastToBoolRow(input, output, x1);
        } else if constexpr (std::is_same_v<I, float> && std::is_same_v<O, _spe_fp16_>) {
            pointwise_detail::_spe_cast_f32_f16(x1, input, output);
        } else if constexpr (std::is_same_v<I, _spe_fp16_> && std::is_same_v<O, float>) {
            pointwise_detail::_spe_cast_f16_f32(x1, input, output);
        } else {
            for (int64_t col = 0; col < x1; ++col) {
                output[col] = static_cast<O>(input[col]);
            }
        }
    }
}

#define INSTANTIATE_CAST(I, O) \
    template void spe_cast_2d<I, O>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);

INSTANTIATE_CAST(int8_t, int32_t)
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
INSTANTIATE_CAST(int32_t, bool)
INSTANTIATE_CAST(int64_t, bool)
INSTANTIATE_CAST(float, _spe_fp16_)
INSTANTIATE_CAST(float, int32_t)
INSTANTIATE_CAST(float, int64_t)
INSTANTIATE_CAST(_spe_fp16_, float)
INSTANTIATE_CAST(_spe_fp16_, int32_t)
INSTANTIATE_CAST(_spe_fp16_, int64_t)

#undef INSTANTIATE_CAST

}  // namespace mlir::speir::spekernel_ext::rvv
