// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Migrated from spine-kernel spe_cast.cc, with independent byte row pitches.

#include "asm/spe_cast_inner_kernel.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

#include <riscv_vector.h>

#include <cstring>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv {
namespace geometry = mlir::speir::spekernel_ext::pointwise_detail;

namespace {

template <typename I>
void CastToBoolRow(const std::conditional_t<std::is_same_v<I, bool>, uint8_t, I> * input,
                   uint8_t *                                                       output,
                   int64_t                                                         columns) {
    for (int64_t col = 0; col < columns;) {
        // e8/m1, e16/m2, e32/m4 and e64/m8 have the same number of lanes and mask type.
        const size_t vl = __riscv_vsetvl_e8m1(columns - col);
        vbool8_t     nonzero;
        if constexpr (std::is_same_v<I, bool> || std::is_same_v<I, uint8_t>) {
            nonzero = __riscv_vmsne_vx_u8m1_b8(__riscv_vle8_v_u8m1(input + col, vl), 0, vl);
        } else if constexpr (std::is_same_v<I, int8_t>) {
            nonzero = __riscv_vmsne_vx_i8m1_b8(__riscv_vle8_v_i8m1(input + col, vl), 0, vl);
        } else if constexpr (std::is_same_v<I, int16_t>) {
            nonzero = __riscv_vmsne_vx_i16m2_b8(__riscv_vle16_v_i16m2(input + col, vl), 0, vl);
        } else if constexpr (std::is_same_v<I, uint16_t>) {
            nonzero = __riscv_vmsne_vx_u16m2_b8(__riscv_vle16_v_u16m2(input + col, vl), 0, vl);
        } else if constexpr (std::is_same_v<I, int32_t>) {
            nonzero = __riscv_vmsne_vx_i32m4_b8(__riscv_vle32_v_i32m4(input + col, vl), 0, vl);
        } else if constexpr (std::is_same_v<I, uint32_t>) {
            nonzero = __riscv_vmsne_vx_u32m4_b8(__riscv_vle32_v_u32m4(input + col, vl), 0, vl);
        } else if constexpr (std::is_same_v<I, int64_t>) {
            nonzero = __riscv_vmsne_vx_i64m8_b8(__riscv_vle64_v_i64m8(input + col, vl), 0, vl);
        } else if constexpr (std::is_same_v<I, uint64_t>) {
            nonzero = __riscv_vmsne_vx_u64m8_b8(__riscv_vle64_v_u64m8(input + col, vl), 0, vl);
        } else if constexpr (std::is_same_v<I, _spe_fp16_>) {
            nonzero =
                __riscv_vmfne_vf_f16m2_b8(__riscv_vle16_v_f16m2(input + col, vl), static_cast<_spe_fp16_>(0.0f), vl);
        } else if constexpr (std::is_same_v<I, float>) {
            nonzero = __riscv_vmfne_vf_f32m4_b8(__riscv_vle32_v_f32m4(input + col, vl), 0.0f, vl);
        } else {
            static_assert(std::is_same_v<I, double>);
            nonzero = __riscv_vmfne_vf_f64m8_b8(__riscv_vle64_v_f64m8(input + col, vl), 0.0, vl);
        }
        const auto zero = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(output + col, __riscv_vmerge_vxm_u8m1(zero, 1, nonzero, vl), vl);
        col += static_cast<int64_t>(vl);
    }
}

template <typename O> void CastFromBoolRow(const uint8_t * input, O * output, int64_t columns) {
    for (int64_t col = 0; col < columns;) {
        const size_t vl      = __riscv_vsetvl_e8m1(columns - col);
        const auto   nonzero = __riscv_vmsne_vx_u8m1_b8(__riscv_vle8_v_u8m1(input + col, vl), 0, vl);
        if constexpr (std::is_same_v<O, int8_t> || std::is_same_v<O, uint8_t>) {
            const auto zero = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vse8_v_u8m1(reinterpret_cast<uint8_t *>(output + col),
                                __riscv_vmerge_vxm_u8m1(zero, 1, nonzero, vl), vl);
        } else if constexpr (std::is_same_v<O, int16_t> || std::is_same_v<O, uint16_t>) {
            const auto zero = __riscv_vmv_v_x_u16m2(0, vl);
            __riscv_vse16_v_u16m2(reinterpret_cast<uint16_t *>(output + col),
                                  __riscv_vmerge_vxm_u16m2(zero, 1, nonzero, vl), vl);
        } else if constexpr (std::is_same_v<O, int32_t> || std::is_same_v<O, uint32_t>) {
            const auto zero = __riscv_vmv_v_x_u32m4(0, vl);
            __riscv_vse32_v_u32m4(reinterpret_cast<uint32_t *>(output + col),
                                  __riscv_vmerge_vxm_u32m4(zero, 1, nonzero, vl), vl);
        } else if constexpr (std::is_same_v<O, int64_t> || std::is_same_v<O, uint64_t>) {
            const auto zero = __riscv_vmv_v_x_u64m8(0, vl);
            __riscv_vse64_v_u64m8(reinterpret_cast<uint64_t *>(output + col),
                                  __riscv_vmerge_vxm_u64m8(zero, 1, nonzero, vl), vl);
        } else if constexpr (std::is_same_v<O, _spe_fp16_>) {
            const auto zero = __riscv_vfmv_v_f_f16m2(static_cast<_spe_fp16_>(0.0f), vl);
            __riscv_vse16_v_f16m2(output + col,
                                  __riscv_vfmerge_vfm_f16m2(zero, static_cast<_spe_fp16_>(1.0f), nonzero, vl), vl);
        } else if constexpr (std::is_same_v<O, float>) {
            const auto zero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            __riscv_vse32_v_f32m4(output + col, __riscv_vfmerge_vfm_f32m4(zero, 1.0f, nonzero, vl), vl);
        } else {
            static_assert(std::is_same_v<O, double>);
            const auto zero = __riscv_vfmv_v_f_f64m8(0.0, vl);
            __riscv_vse64_v_f64m8(output + col, __riscv_vfmerge_vfm_f64m8(zero, 1.0, nonzero, vl), vl);
        }
        col += static_cast<int64_t>(vl);
    }
}

template <typename I, typename O> inline O ScalarCastNonBool(I raw) {
    if constexpr (std::is_same_v<I, _spe_fp16_>) {
        if constexpr (std::is_same_v<O, _spe_fp16_>) {
            return raw;
        } else {
            return static_cast<O>(static_cast<float>(raw));
        }
    } else if constexpr (std::is_same_v<O, _spe_fp16_>) {
        return static_cast<_spe_fp16_>(static_cast<float>(raw));
    } else {
        return static_cast<O>(raw);
    }
}

template <typename I, typename O> void CastNumericRow(const I * input, O * output, int64_t columns) {
    if constexpr (std::is_same_v<I, float> && std::is_same_v<O, _spe_fp16_>) {
        pointwise_detail::_spe_cast_f32_f16(columns, const_cast<float *>(input), output);
    } else if constexpr (std::is_same_v<I, _spe_fp16_> && std::is_same_v<O, float>) {
        pointwise_detail::_spe_cast_f16_f32(columns, const_cast<_spe_fp16_ *>(input), output);
    } else if constexpr (std::is_same_v<I, O> ||
                         (std::is_integral_v<I> && std::is_integral_v<O> && sizeof(I) == sizeof(O))) {
        std::memcpy(output, input, static_cast<size_t>(columns) * sizeof(O));
    } else if constexpr (std::is_same_v<I, float> && std::is_same_v<O, double>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e32m4(columns - col);
            __riscv_vse64_v_f64m8(output + col, __riscv_vfwcvt_f_f_v_f64m8(__riscv_vle32_v_f32m4(input + col, vl), vl),
                                  vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, double> && std::is_same_v<O, float>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e32m4(columns - col);
            __riscv_vse32_v_f32m4(output + col, __riscv_vfncvt_f_f_w_f32m4(__riscv_vle64_v_f64m8(input + col, vl), vl),
                                  vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, float> && std::is_same_v<O, int32_t>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e32m4(columns - col);
            __riscv_vse32_v_i32m4(output + col,
                                  __riscv_vfcvt_rtz_x_f_v_i32m4(__riscv_vle32_v_f32m4(input + col, vl), vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, float> && std::is_same_v<O, uint32_t>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e32m4(columns - col);
            __riscv_vse32_v_u32m4(output + col,
                                  __riscv_vfcvt_rtz_xu_f_v_u32m4(__riscv_vle32_v_f32m4(input + col, vl), vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, float> && std::is_same_v<O, int64_t>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e32m4(columns - col);
            __riscv_vse64_v_i64m8(output + col,
                                  __riscv_vfwcvt_rtz_x_f_v_i64m8(__riscv_vle32_v_f32m4(input + col, vl), vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, float> && std::is_same_v<O, uint64_t>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e32m4(columns - col);
            __riscv_vse64_v_u64m8(output + col,
                                  __riscv_vfwcvt_rtz_xu_f_v_u64m8(__riscv_vle32_v_f32m4(input + col, vl), vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, int32_t> && std::is_same_v<O, float>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e32m4(columns - col);
            __riscv_vse32_v_f32m4(output + col, __riscv_vfcvt_f_x_v_f32m4(__riscv_vle32_v_i32m4(input + col, vl), vl),
                                  vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, uint32_t> && std::is_same_v<O, float>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e32m4(columns - col);
            __riscv_vse32_v_f32m4(output + col, __riscv_vfcvt_f_xu_v_f32m4(__riscv_vle32_v_u32m4(input + col, vl), vl),
                                  vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, int64_t> && std::is_same_v<O, float>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e32m4(columns - col);
            __riscv_vse32_v_f32m4(output + col, __riscv_vfncvt_f_x_w_f32m4(__riscv_vle64_v_i64m8(input + col, vl), vl),
                                  vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, uint64_t> && std::is_same_v<O, float>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e32m4(columns - col);
            __riscv_vse32_v_f32m4(output + col, __riscv_vfncvt_f_xu_w_f32m4(__riscv_vle64_v_u64m8(input + col, vl), vl),
                                  vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, int64_t> && std::is_same_v<O, _spe_fp16_>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e16m2(columns - col);
            const auto   f  = __riscv_vfncvt_f_x_w_f32m4(__riscv_vle64_v_i64m8(input + col, vl), vl);
            __riscv_vse16_v_f16m2(output + col, __riscv_vfncvt_f_f_w_f16m2(f, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, uint64_t> && std::is_same_v<O, _spe_fp16_>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e16m2(columns - col);
            const auto   f  = __riscv_vfncvt_f_xu_w_f32m4(__riscv_vle64_v_u64m8(input + col, vl), vl);
            __riscv_vse16_v_f16m2(output + col, __riscv_vfncvt_f_f_w_f16m2(f, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, _spe_fp16_> && std::is_same_v<O, int32_t>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e16m2(columns - col);
            __riscv_vse32_v_i32m4(output + col,
                                  __riscv_vfwcvt_rtz_x_f_v_i32m4(__riscv_vle16_v_f16m2(input + col, vl), vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, _spe_fp16_> && std::is_same_v<O, uint32_t>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e16m2(columns - col);
            __riscv_vse32_v_u32m4(output + col,
                                  __riscv_vfwcvt_rtz_xu_f_v_u32m4(__riscv_vle16_v_f16m2(input + col, vl), vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, _spe_fp16_> && std::is_same_v<O, int64_t>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e16m2(columns - col);
            const auto   f  = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(input + col, vl), vl);
            __riscv_vse64_v_i64m8(output + col, __riscv_vfwcvt_rtz_x_f_v_i64m8(f, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, _spe_fp16_> && std::is_same_v<O, uint64_t>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e16m2(columns - col);
            const auto   f  = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(input + col, vl), vl);
            __riscv_vse64_v_u64m8(output + col, __riscv_vfwcvt_rtz_xu_f_v_u64m8(f, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, int32_t> && std::is_same_v<O, _spe_fp16_>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e16m2(columns - col);
            __riscv_vse16_v_f16m2(output + col, __riscv_vfncvt_f_x_w_f16m2(__riscv_vle32_v_i32m4(input + col, vl), vl),
                                  vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, uint32_t> && std::is_same_v<O, _spe_fp16_>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e16m2(columns - col);
            __riscv_vse16_v_f16m2(output + col, __riscv_vfncvt_f_xu_w_f16m2(__riscv_vle32_v_u32m4(input + col, vl), vl),
                                  vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, uint8_t> && std::is_same_v<O, float>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e8m1(columns - col);
            const auto   u  = __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(input + col, vl), vl);
            __riscv_vse32_v_f32m4(output + col, __riscv_vfcvt_f_xu_v_f32m4(u, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, uint8_t> && std::is_same_v<O, _spe_fp16_>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e8m1(columns - col);
            const auto   u  = __riscv_vzext_vf2_u16m2(__riscv_vle8_v_u8m1(input + col, vl), vl);
            __riscv_vse16_v_f16m2(output + col, __riscv_vfcvt_f_xu_v_f16m2(u, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, int8_t> && std::is_same_v<O, float>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e8m1(columns - col);
            const auto   s  = __riscv_vsext_vf4_i32m4(__riscv_vle8_v_i8m1(input + col, vl), vl);
            __riscv_vse32_v_f32m4(output + col, __riscv_vfcvt_f_x_v_f32m4(s, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, int8_t> && std::is_same_v<O, _spe_fp16_>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e8m1(columns - col);
            const auto   s  = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(input + col, vl), vl);
            __riscv_vse16_v_f16m2(output + col, __riscv_vfcvt_f_x_v_f16m2(s, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, double> && std::is_same_v<O, int64_t>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e64m8(columns - col);
            __riscv_vse64_v_i64m8(output + col,
                                  __riscv_vfcvt_rtz_x_f_v_i64m8(__riscv_vle64_v_f64m8(input + col, vl), vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, double> && std::is_same_v<O, uint64_t>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e64m8(columns - col);
            __riscv_vse64_v_u64m8(output + col,
                                  __riscv_vfcvt_rtz_xu_f_v_u64m8(__riscv_vle64_v_f64m8(input + col, vl), vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, int64_t> && std::is_same_v<O, double>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e64m8(columns - col);
            __riscv_vse64_v_f64m8(output + col, __riscv_vfcvt_f_x_v_f64m8(__riscv_vle64_v_i64m8(input + col, vl), vl),
                                  vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, uint64_t> && std::is_same_v<O, double>) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e64m8(columns - col);
            __riscv_vse64_v_f64m8(output + col, __riscv_vfcvt_f_xu_v_f64m8(__riscv_vle64_v_u64m8(input + col, vl), vl),
                                  vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, int32_t> && (std::is_same_v<O, int64_t> || std::is_same_v<O, uint64_t>) ) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e32m4(columns - col);
            __riscv_vse64_v_i64m8(reinterpret_cast<int64_t *>(output + col),
                                  __riscv_vsext_vf2_i64m8(__riscv_vle32_v_i32m4(input + col, vl), vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, uint32_t> && (std::is_same_v<O, int64_t> || std::is_same_v<O, uint64_t>) ) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e32m4(columns - col);
            __riscv_vse64_v_u64m8(reinterpret_cast<uint64_t *>(output + col),
                                  __riscv_vzext_vf2_u64m8(__riscv_vle32_v_u32m4(input + col, vl), vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr ((std::is_same_v<I, int64_t> || std::is_same_v<I, uint64_t>) &&
                         (std::is_same_v<O, int32_t> || std::is_same_v<O, uint32_t>) ) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e32m4(columns - col);
            __riscv_vse32_v_u32m4(reinterpret_cast<uint32_t *>(output + col),
                                  __riscv_vncvt_x_x_w_u32m4(
                                      __riscv_vle64_v_u64m8(reinterpret_cast<const uint64_t *>(input + col), vl), vl),
                                  vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, int8_t> && (std::is_same_v<O, int32_t> || std::is_same_v<O, uint32_t>) ) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e8m1(columns - col);
            __riscv_vse32_v_i32m4(reinterpret_cast<int32_t *>(output + col),
                                  __riscv_vsext_vf4_i32m4(__riscv_vle8_v_i8m1(input + col, vl), vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, uint8_t> && (std::is_same_v<O, int32_t> || std::is_same_v<O, uint32_t>) ) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e8m1(columns - col);
            __riscv_vse32_v_u32m4(reinterpret_cast<uint32_t *>(output + col),
                                  __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(input + col, vl), vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, int8_t> && (std::is_same_v<O, int64_t> || std::is_same_v<O, uint64_t>) ) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e8m1(columns - col);
            __riscv_vse64_v_i64m8(reinterpret_cast<int64_t *>(output + col),
                                  __riscv_vsext_vf8_i64m8(__riscv_vle8_v_i8m1(input + col, vl), vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<I, uint8_t> && (std::is_same_v<O, int64_t> || std::is_same_v<O, uint64_t>) ) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl = __riscv_vsetvl_e8m1(columns - col);
            __riscv_vse64_v_u64m8(reinterpret_cast<uint64_t *>(output + col),
                                  __riscv_vzext_vf8_u64m8(__riscv_vle8_v_u8m1(input + col, vl), vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr ((std::is_same_v<I, int32_t> || std::is_same_v<I, uint32_t>) &&
                         (std::is_same_v<O, int8_t> || std::is_same_v<O, uint8_t>) ) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl  = __riscv_vsetvl_e8m1(columns - col);
            const auto   w16 = __riscv_vncvt_x_x_w_u16m2(
                __riscv_vle32_v_u32m4(reinterpret_cast<const uint32_t *>(input + col), vl), vl);
            __riscv_vse8_v_u8m1(reinterpret_cast<uint8_t *>(output + col), __riscv_vncvt_x_x_w_u8m1(w16, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr ((std::is_same_v<I, int64_t> || std::is_same_v<I, uint64_t>) &&
                         (std::is_same_v<O, int8_t> || std::is_same_v<O, uint8_t>) ) {
        for (int64_t col = 0; col < columns;) {
            const size_t vl  = __riscv_vsetvl_e8m1(columns - col);
            const auto   w32 = __riscv_vncvt_x_x_w_u32m4(
                __riscv_vle64_v_u64m8(reinterpret_cast<const uint64_t *>(input + col), vl), vl);
            const auto w16 = __riscv_vncvt_x_x_w_u16m2(w32, vl);
            __riscv_vse8_v_u8m1(reinterpret_cast<uint8_t *>(output + col), __riscv_vncvt_x_x_w_u8m1(w16, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else {
        for (int64_t col = 0; col < columns; ++col) {
            output[col] = ScalarCastNonBool<I, O>(input[col]);
        }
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
    using InStorage  = std::conditional_t<std::is_same_v<I, bool>, uint8_t, I>;
    using OutStorage = std::conditional_t<std::is_same_v<O, bool>, uint8_t, O>;
    for (int64_t row = 0; row < x0; ++row) {
        const auto * input  = geometry::Row<InStorage>(in, in_offset, in_stride, row);
        auto *       output = geometry::Row<OutStorage>(out, out_offset, out_stride, row);
        if constexpr (std::is_same_v<O, bool>) {
            CastToBoolRow<I>(input, output, x1);
        } else if constexpr (std::is_same_v<I, bool>) {
            CastFromBoolRow<O>(input, output, x1);
        } else {
            CastNumericRow<I, O>(input, output, x1);
        }
    }
}

#define INSTANTIATE_CAST_PAIR(I, O) \
    template void spe_cast_2d<I, O>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);

#define INSTANTIATE_CAST_FROM(I)         \
    INSTANTIATE_CAST_PAIR(I, bool)       \
    INSTANTIATE_CAST_PAIR(I, int8_t)     \
    INSTANTIATE_CAST_PAIR(I, uint8_t)    \
    INSTANTIATE_CAST_PAIR(I, int16_t)    \
    INSTANTIATE_CAST_PAIR(I, uint16_t)   \
    INSTANTIATE_CAST_PAIR(I, int32_t)    \
    INSTANTIATE_CAST_PAIR(I, uint32_t)   \
    INSTANTIATE_CAST_PAIR(I, int64_t)    \
    INSTANTIATE_CAST_PAIR(I, uint64_t)   \
    INSTANTIATE_CAST_PAIR(I, _spe_fp16_) \
    INSTANTIATE_CAST_PAIR(I, float)      \
    INSTANTIATE_CAST_PAIR(I, double)

INSTANTIATE_CAST_FROM(bool)
INSTANTIATE_CAST_FROM(int8_t)
INSTANTIATE_CAST_FROM(uint8_t)
INSTANTIATE_CAST_FROM(int16_t)
INSTANTIATE_CAST_FROM(uint16_t)
INSTANTIATE_CAST_FROM(int32_t)
INSTANTIATE_CAST_FROM(uint32_t)
INSTANTIATE_CAST_FROM(int64_t)
INSTANTIATE_CAST_FROM(uint64_t)
INSTANTIATE_CAST_FROM(_spe_fp16_)
INSTANTIATE_CAST_FROM(float)
INSTANTIATE_CAST_FROM(double)

#undef INSTANTIATE_CAST_FROM
#undef INSTANTIATE_CAST_PAIR

}  // namespace mlir::speir::spekernel_ext::rvv
