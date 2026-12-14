// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

#include <riscv_vector.h>

#include <cstdint>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv {
namespace {

template <typename T> void ClipRow(const T * input, T * output, int64_t cols, T minimum, T maximum) {
    if constexpr (std::is_same_v<T, int8_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e8m8(cols - col);
            auto         v  = __riscv_vle8_v_i8m8(input + col, vl);
            v               = __riscv_vmax_vx_i8m8(v, minimum, vl);
            v               = __riscv_vmin_vx_i8m8(v, maximum, vl);
            __riscv_vse8_v_i8m8(output + col, v, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e8m8(cols - col);
            auto         v  = __riscv_vle8_v_u8m8(input + col, vl);
            v               = __riscv_vmaxu_vx_u8m8(v, minimum, vl);
            v               = __riscv_vminu_vx_u8m8(v, maximum, vl);
            __riscv_vse8_v_u8m8(output + col, v, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, int16_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e16m8(cols - col);
            auto         v  = __riscv_vle16_v_i16m8(input + col, vl);
            v               = __riscv_vmax_vx_i16m8(v, minimum, vl);
            v               = __riscv_vmin_vx_i16m8(v, maximum, vl);
            __riscv_vse16_v_i16m8(output + col, v, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e16m8(cols - col);
            auto         v  = __riscv_vle16_v_u16m8(input + col, vl);
            v               = __riscv_vmaxu_vx_u16m8(v, minimum, vl);
            v               = __riscv_vminu_vx_u16m8(v, maximum, vl);
            __riscv_vse16_v_u16m8(output + col, v, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, int32_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e32m8(cols - col);
            auto         v  = __riscv_vle32_v_i32m8(input + col, vl);
            v               = __riscv_vmax_vx_i32m8(v, minimum, vl);
            v               = __riscv_vmin_vx_i32m8(v, maximum, vl);
            __riscv_vse32_v_i32m8(output + col, v, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, uint32_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e32m8(cols - col);
            auto         v  = __riscv_vle32_v_u32m8(input + col, vl);
            v               = __riscv_vmaxu_vx_u32m8(v, minimum, vl);
            v               = __riscv_vminu_vx_u32m8(v, maximum, vl);
            __riscv_vse32_v_u32m8(output + col, v, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, int64_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e64m8(cols - col);
            auto         v  = __riscv_vle64_v_i64m8(input + col, vl);
            v               = __riscv_vmax_vx_i64m8(v, minimum, vl);
            v               = __riscv_vmin_vx_i64m8(v, maximum, vl);
            __riscv_vse64_v_i64m8(output + col, v, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, uint64_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e64m8(cols - col);
            auto         v  = __riscv_vle64_v_u64m8(input + col, vl);
            v               = __riscv_vmaxu_vx_u64m8(v, minimum, vl);
            v               = __riscv_vminu_vx_u64m8(v, maximum, vl);
            __riscv_vse64_v_u64m8(output + col, v, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, _spe_fp16_>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl       = __riscv_vsetvl_e16m8(cols - col);
            const auto   original = __riscv_vle16_v_f16m8(input + col, vl);
            const auto   nan      = __riscv_vmfne_vv_f16m8_b2(original, original, vl);
            auto         v        = __riscv_vfmax_vf_f16m8(original, minimum, vl);
            v                     = __riscv_vfmin_vf_f16m8(v, maximum, vl);
            v                     = __riscv_vmerge_vvm_f16m8(v, original, nan, vl);
            __riscv_vse16_v_f16m8(output + col, v, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, float>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl       = __riscv_vsetvl_e32m8(cols - col);
            const auto   original = __riscv_vle32_v_f32m8(input + col, vl);
            const auto   nan      = __riscv_vmfne_vv_f32m8_b4(original, original, vl);
            auto         v        = __riscv_vfmax_vf_f32m8(original, minimum, vl);
            v                     = __riscv_vfmin_vf_f32m8(v, maximum, vl);
            v                     = __riscv_vmerge_vvm_f32m8(v, original, nan, vl);
            __riscv_vse32_v_f32m8(output + col, v, vl);
            col += static_cast<int64_t>(vl);
        }
    } else {
        static_assert(std::is_same_v<T, double>);
        for (int64_t col = 0; col < cols;) {
            const size_t vl       = __riscv_vsetvl_e64m8(cols - col);
            const auto   original = __riscv_vle64_v_f64m8(input + col, vl);
            const auto   nan      = __riscv_vmfne_vv_f64m8_b8(original, original, vl);
            auto         v        = __riscv_vfmax_vf_f64m8(original, minimum, vl);
            v                     = __riscv_vfmin_vf_f64m8(v, maximum, vl);
            v                     = __riscv_vmerge_vvm_f64m8(v, original, nan, vl);
            __riscv_vse64_v_f64m8(output + col, v, vl);
            col += static_cast<int64_t>(vl);
        }
    }
}

}  // namespace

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
        ClipRow(in_ptr, out_ptr, x1, minimum, maximum);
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

}  // namespace mlir::speir::spekernel_ext::rvv
