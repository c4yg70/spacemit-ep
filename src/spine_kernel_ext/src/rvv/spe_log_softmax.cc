// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_ext.h"

#include <riscv_vector.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv {
namespace {

template <typename T> inline vfloat32m2_t Load(const char * source, size_t vl) {
    if constexpr (std::is_same_v<T, float>) {
        return __riscv_vle32_v_f32m2(reinterpret_cast<const float *>(source), vl);
    } else {
        return __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(reinterpret_cast<const _spe_fp16_ *>(source), vl), vl);
    }
}

template <typename T> inline void Store(char * destination, vfloat32m2_t value, size_t vl) {
    if constexpr (std::is_same_v<T, float>) {
        __riscv_vse32_v_f32m2(reinterpret_cast<float *>(destination), value, vl);
    } else {
        __riscv_vse16_v_f16m1(reinterpret_cast<_spe_fp16_ *>(destination), __riscv_vfncvt_f_f_w_f16m1(value, vl), vl);
    }
}

// All finite arguments are nonpositive (the distribution maximum was removed).
// Range reduction gives |r| <= log(2)/2. Degree seven keeps the polynomial error
// below FP32 rounding error, unlike the cubic approximation in upstream softmax.
inline vfloat32m2_t ExpNonpositive(vfloat32m2_t x, size_t vl) {
    const auto original   = x;
    const auto nan        = __riscv_vmfne_vv_f32m2_b16(x, x, vl);
    const auto tiny       = __riscv_vmflt_vf_f32m2_b16(x, -87.0f, vl);
    x                     = __riscv_vfmax_vf_f32m2(x, -87.0f, vl);
    auto       scaled     = __riscv_vfsub_vf_f32m2(__riscv_vfmul_vf_f32m2(x, 1.4426950408889634f, vl), 0.5f, vl);
    const auto exponent   = __riscv_vfcvt_rtz_x_f_v_i32m2(scaled, vl);
    const auto exponent_f = __riscv_vfcvt_f_x_v_f32m2(exponent, vl);
    auto       r          = __riscv_vfmacc_vf_f32m2(x, -0.693145751953125f, exponent_f, vl);
    r                     = __riscv_vfmacc_vf_f32m2(r, -1.428606765330187e-6f, exponent_f, vl);
    auto p                = __riscv_vfmv_v_f_f32m2(1.0f / 5040.0f, vl);
    p                     = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(1.0f / 720.0f, vl), vl);
    p                     = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(1.0f / 120.0f, vl), vl);
    p                     = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(1.0f / 24.0f, vl), vl);
    p                     = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(1.0f / 6.0f, vl), vl);
    p                     = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(0.5f, vl), vl);
    p                     = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(1.0f, vl), vl);
    p                     = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(1.0f, vl), vl);
    auto power_bits       = __riscv_vsll_vx_i32m2(__riscv_vadd_vx_i32m2(exponent, 127, vl), 23, vl);
    p                     = __riscv_vfmul_vv_f32m2(p, __riscv_vreinterpret_v_i32m2_f32m2(power_bits), vl);
    // These terms are negligible in a sum that contains an exact exp(0) = 1.
    p                     = __riscv_vfmerge_vfm_f32m2(p, 0.0f, tiny, vl);
    return __riscv_vmerge_vvm_f32m2(p, original, nan, vl);
}

// The sum is in [1, C], or NaN. Normalize its mantissa to [sqrt(1/2), sqrt(2)]
// and evaluate log(m) = 2*z*(1 + z^2/3 + ... + z^10/11), z=(m-1)/(m+1).
inline vfloat32m2_t LogSum(vfloat32m2_t x, size_t vl) {
    const auto nan  = __riscv_vmfne_vv_f32m2_b16(x, x, vl);
    const auto bits = __riscv_vreinterpret_v_f32m2_u32m2(x);
    const auto exponents =
        __riscv_vsub_vx_i32m2(__riscv_vreinterpret_v_u32m2_i32m2(__riscv_vsrl_vx_u32m2(bits, 23, vl)), 127, vl);
    auto exponent = __riscv_vfcvt_f_x_v_f32m2(exponents, vl);
    auto mantissa = __riscv_vreinterpret_v_u32m2_f32m2(
        __riscv_vor_vx_u32m2(__riscv_vand_vx_u32m2(bits, 0x7fffff, vl), 0x3f800000, vl));
    const auto upper  = __riscv_vmfgt_vf_f32m2_b16(mantissa, 1.4142135623730951f, vl);
    mantissa          = __riscv_vmerge_vvm_f32m2(mantissa, __riscv_vfmul_vf_f32m2(mantissa, 0.5f, vl), upper, vl);
    exponent          = __riscv_vmerge_vvm_f32m2(exponent, __riscv_vfadd_vf_f32m2(exponent, 1.0f, vl), upper, vl);
    const auto z      = __riscv_vfdiv_vv_f32m2(__riscv_vfsub_vf_f32m2(mantissa, 1.0f, vl),
                                               __riscv_vfadd_vf_f32m2(mantissa, 1.0f, vl), vl);
    const auto square = __riscv_vfmul_vv_f32m2(z, z, vl);
    auto       p      = __riscv_vfmv_v_f_f32m2(1.0f / 11.0f, vl);
    p                 = __riscv_vfmadd_vv_f32m2(p, square, __riscv_vfmv_v_f_f32m2(1.0f / 9.0f, vl), vl);
    p                 = __riscv_vfmadd_vv_f32m2(p, square, __riscv_vfmv_v_f_f32m2(1.0f / 7.0f, vl), vl);
    p                 = __riscv_vfmadd_vv_f32m2(p, square, __riscv_vfmv_v_f_f32m2(1.0f / 5.0f, vl), vl);
    p                 = __riscv_vfmadd_vv_f32m2(p, square, __riscv_vfmv_v_f_f32m2(1.0f / 3.0f, vl), vl);
    p                 = __riscv_vfmadd_vv_f32m2(p, square, __riscv_vfmv_v_f_f32m2(1.0f, vl), vl);
    p                 = __riscv_vfmul_vv_f32m2(p, __riscv_vfmul_vf_f32m2(z, 2.0f, vl), vl);
    p                 = __riscv_vfmacc_vf_f32m2(p, 0.6931471805599453f, exponent, vl);
    return __riscv_vmerge_vvm_f32m2(p, x, nan, vl);
}

template <typename T>
void Rows(const char * input,
          int64_t      input_stride,
          char *       output,
          int64_t      output_stride,
          int64_t      n,
          int64_t      c,
          float *      workspace) {
    const auto negative_infinity = -std::numeric_limits<float>::infinity();
    for (int64_t row = 0; row < n; ++row) {
        const auto * in      = input + row * input_stride;
        auto *       out     = output + row * output_stride;
        auto         maximum = __riscv_vfmv_v_f_f32m1(negative_infinity, 1);
        for (int64_t column = 0; column < c;) {
            const size_t vl = __riscv_vsetvl_e32m2(c - column);
            maximum         = __riscv_vfredmax_vs_f32m2_f32m1(Load<T>(in + column * sizeof(T), vl), maximum, vl);
            column += vl;
        }
        const float max_value = __riscv_vfmv_f_s_f32m1_f32(maximum);
        double      sum       = 0;
        for (int64_t column = 0; column < c;) {
            const size_t vl = __riscv_vsetvl_e32m2(c - column);
            auto         x  = __riscv_vfsub_vf_f32m2(Load<T>(in + column * sizeof(T), vl), max_value, vl);
            if (workspace != nullptr) {
                __riscv_vse32_v_f32m2(workspace + column, x, vl);
            }
            const auto zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            sum += __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(ExpNonpositive(x, vl), zero, vl));
            column += vl;
        }
        const float log_sum = static_cast<float>(std::log(sum));
        for (int64_t column = 0; column < c;) {
            const size_t vl = __riscv_vsetvl_e32m2(c - column);
            auto         x  = workspace != nullptr ? __riscv_vle32_v_f32m2(workspace + column, vl) :
                                                     __riscv_vfsub_vf_f32m2(Load<T>(in + column * sizeof(T), vl), max_value, vl);
            Store<T>(out + column * sizeof(T), __riscv_vfsub_vf_f32m2(x, log_sum, vl), vl);
            column += vl;
        }
    }
}

template <typename T>
void Columns(const char * input,
             int64_t      input_stride,
             char *       output,
             int64_t      output_stride,
             int64_t      n,
             int64_t      c,
             float *      workspace) {
    for (int64_t column = 0; column < n;) {
        const size_t vl      = __riscv_vsetvl_e32m2(n - column);
        const auto * in      = input + column * sizeof(T);
        auto *       out     = output + column * sizeof(T);
        auto         maximum = __riscv_vfmv_v_f_f32m2(-std::numeric_limits<float>::infinity(), vl);
        for (int64_t row = 0; row < c; ++row) {
            maximum = __riscv_vfmax_vv_f32m2(maximum, Load<T>(in + row * input_stride, vl), vl);
        }
        auto sum        = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        auto correction = sum;
        for (int64_t row = 0; row < c; ++row) {
            const auto x = __riscv_vfsub_vv_f32m2(Load<T>(in + row * input_stride, vl), maximum, vl);
            if (workspace != nullptr) {
                __riscv_vse32_v_f32m2(workspace + n + row * n + column, x, vl);
            }
            const auto corrected = __riscv_vfsub_vv_f32m2(ExpNonpositive(x, vl), correction, vl);
            const auto next      = __riscv_vfadd_vv_f32m2(sum, corrected, vl);
            correction           = __riscv_vfsub_vv_f32m2(__riscv_vfsub_vv_f32m2(next, sum, vl), corrected, vl);
            sum                  = next;
        }
        const auto log_sum = LogSum(sum, vl);
        for (int64_t row = 0; row < c; ++row) {
            const auto x = workspace != nullptr ?
                               __riscv_vle32_v_f32m2(workspace + n + row * n + column, vl) :
                               __riscv_vfsub_vv_f32m2(Load<T>(in + row * input_stride, vl), maximum, vl);
            Store<T>(out + row * output_stride, __riscv_vfsub_vv_f32m2(x, log_sum, vl), vl);
        }
        column += vl;
    }
}

template <typename T, bool channel_last>
void Run(void *  input,
         int64_t input_offset,
         int64_t input_stride,
         void *  output,
         int64_t output_offset,
         int64_t output_stride,
         int64_t n,
         int64_t c,
         void *  workspace) {
    if (n <= 0 || c <= 0) {
        return;
    }
    const auto * source      = static_cast<const char *>(input) + input_offset;
    auto *       destination = static_cast<char *>(output) + output_offset;
    if (reinterpret_cast<uintptr_t>(source) % alignof(T) != 0 ||
        reinterpret_cast<uintptr_t>(destination) % alignof(T) != 0 || input_stride % alignof(T) != 0 ||
        output_stride % alignof(T) != 0) {
        if constexpr (channel_last) {
            scalar::spe_log_softmax_nc<T>(input, input_offset, input_stride, output, output_offset, output_stride, n, c,
                                          workspace);
        } else {
            scalar::spe_log_softmax_cn<T>(input, input_offset, input_stride, output, output_offset, output_stride, n, c,
                                          workspace);
        }
        return;
    }
    if constexpr (channel_last) {
        Rows<T>(source, input_stride, destination, output_stride, n, c, static_cast<float *>(workspace));
    } else {
        Columns<T>(source, input_stride, destination, output_stride, n, c, static_cast<float *>(workspace));
    }
}
}  // namespace

template <typename T>
void spe_log_softmax_nc(void *  input,
                        int64_t input_offset,
                        int64_t input_stride,
                        void *  output,
                        int64_t output_offset,
                        int64_t output_stride,
                        int64_t n,
                        int64_t c,
                        void *  workspace) {
    Run<T, true>(input, input_offset, input_stride, output, output_offset, output_stride, n, c, workspace);
}

template <typename T>
void spe_log_softmax_cn(void *  input,
                        int64_t input_offset,
                        int64_t input_stride,
                        void *  output,
                        int64_t output_offset,
                        int64_t output_stride,
                        int64_t n,
                        int64_t c,
                        void *  workspace) {
    Run<T, false>(input, input_offset, input_stride, output, output_offset, output_stride, n, c, workspace);
}

#define INSTANTIATE_LOG_SOFTMAX(T)                                                                                     \
    template void spe_log_softmax_nc<T>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, void *); \
    template void spe_log_softmax_cn<T>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, void *);
INSTANTIATE_LOG_SOFTMAX(float)
INSTANTIATE_LOG_SOFTMAX(_spe_fp16_)
#undef INSTANTIATE_LOG_SOFTMAX

}  // namespace mlir::speir::spekernel_ext::rvv
