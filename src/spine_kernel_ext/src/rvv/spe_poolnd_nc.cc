// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "quantized_average.h"
#include "spe_kernel_ext.h"
#include "spe_quantization_utils.h"
#include <cassert>
#include <limits>
#include <riscv_vector.h>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv {
template <typename T>
void spe_poolnd_max_nc(const T * const * input_taps, T * output, int64_t valid_taps, int64_t channels) {
    for (int64_t c = 0; c < channels;) {
        if constexpr (std::is_same_v<T, int8_t>) {
            const auto vl      = __riscv_vsetvl_e8m1(channels - c);
            auto       maximum = __riscv_vmv_v_x_i8m1(INT8_MIN, vl);
            for (int64_t tap = 0; tap < valid_taps; ++tap) {
                maximum = __riscv_vmax_vv_i8m1(maximum, __riscv_vle8_v_i8m1(input_taps[tap] + c, vl), vl);
            }
            __riscv_vse8_v_i8m1(output + c, maximum, vl);
            c += vl;
        } else {
            const auto vl      = __riscv_vsetvl_e32m2(channels - c);
            auto       maximum = __riscv_vfmv_v_f_f32m2(-std::numeric_limits<float>::infinity(), vl);
            for (int64_t tap = 0; tap < valid_taps; ++tap) {
                if constexpr (std::is_same_v<T, float>) {
                    maximum = __riscv_vfmax_vv_f32m2(maximum, __riscv_vle32_v_f32m2(input_taps[tap] + c, vl), vl);
                } else {
                    maximum = __riscv_vfmax_vv_f32m2(
                        maximum, __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(input_taps[tap] + c, vl), vl), vl);
                }
            }
            if constexpr (std::is_same_v<T, float>) {
                __riscv_vse32_v_f32m2(output + c, maximum, vl);
            } else {
                __riscv_vse16_v_f16m1(output + c, __riscv_vfncvt_f_f_w_f16m1(maximum, vl), vl);
            }
            c += vl;
        }
    }
}

template <typename T>
void spe_poolnd_avg_nc(const T * const * input_taps,
                       T *               output,
                       int64_t           valid_taps,
                       int64_t           channels,
                       int64_t           divisor) {
    for (int64_t c = 0; c < channels;) {
        const auto vl  = __riscv_vsetvl_e32m2(channels - c);
        auto       sum = __riscv_vfmv_v_f_f32m2(0, vl);
        for (int64_t tap = 0; tap < valid_taps; ++tap) {
            if constexpr (std::is_same_v<T, float>) {
                sum = __riscv_vfadd_vv_f32m2(sum, __riscv_vle32_v_f32m2(input_taps[tap] + c, vl), vl);
            } else {
                sum = __riscv_vfadd_vv_f32m2(
                    sum, __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(input_taps[tap] + c, vl), vl), vl);
            }
        }
        sum = divisor ? __riscv_vfdiv_vf_f32m2(sum, float(divisor), vl) : __riscv_vfmv_v_f_f32m2(0, vl);
        if constexpr (std::is_same_v<T, float>) {
            __riscv_vse32_v_f32m2(output + c, sum, vl);
        } else {
            __riscv_vse16_v_f16m1(output + c, __riscv_vfncvt_f_f_w_f16m1(sum, vl), vl);
        }
        c += vl;
    }
}

template <typename T>
void spe_poolnd_avg_quantize_nc(const T * const * input_taps,
                                T *               output,
                                int64_t           valid_taps,
                                int64_t           channels,
                                int64_t           divisor,
                                float             input_scale,
                                int32_t           input_zero_point,
                                float             output_scale,
                                int32_t           output_zero_point) {
    static_assert(std::is_same_v<T, int8_t>);
    assert(valid_taps >= 0 && valid_taps <= std::numeric_limits<int64_t>::max() / 255);
    const auto params = PrepareQuantizedAverage(valid_taps, divisor, input_scale, input_zero_point, output_scale);
    for (int64_t c = 0; c < channels;) {
        const auto vl  = __riscv_vsetvl_e8m1(channels - c);
        auto       sum = __riscv_vmv_v_x_i64m8(-params.colsum, vl);
        for (int64_t tap = 0; tap < valid_taps; ++tap) {
            sum = __riscv_vadd_vv_i64m8(sum, __riscv_vsext_vf8_i64m8(__riscv_vle8_v_i8m1(input_taps[tap] + c, vl), vl),
                                        vl);
        }
        auto normalized = divisor ? __riscv_vfmul_vf_f32m4(__riscv_vfncvt_f_x_w_f32m4(sum, vl), params.scale, vl) :
                                    __riscv_vfmv_v_f_f32m4(0, vl);
        __riscv_vse8_v_i8m1(output + c, QuantizeAverage(normalized, output_zero_point, vl), vl);
        c += vl;
    }
}

#define MAX(T) template void spe_poolnd_max_nc<T>(const T * const *, T *, int64_t, int64_t)
#define AVG(T) template void spe_poolnd_avg_nc<T>(const T * const *, T *, int64_t, int64_t, int64_t)
MAX(float);
MAX(_spe_fp16_);
MAX(int8_t);
AVG(float);
AVG(_spe_fp16_);
template void spe_poolnd_avg_quantize_nc<int8_t>(const int8_t * const *,
                                                 int8_t *,
                                                 int64_t,
                                                 int64_t,
                                                 int64_t,
                                                 float,
                                                 int32_t,
                                                 float,
                                                 int32_t);
#undef AVG
#undef MAX
}  // namespace mlir::speir::spekernel_ext::rvv
