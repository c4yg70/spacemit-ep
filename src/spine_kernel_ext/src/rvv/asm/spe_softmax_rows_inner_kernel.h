// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// Migrated from the spine-kernel RVV Softmax kernels.
#include "spe_kernel_common_inner.h"

namespace mlir::speir::spekernel_ext::rvv::softmax_detail {

SPINE_FORCE_INLINE void _spe_softmax_rows_f32(const void * input,
                                              int64_t      input_stride,
                                              void *       output,
                                              int64_t      output_stride,
                                              int64_t      c,
                                              int64_t      n,
                                              void *       softmax_buffer) {
    constexpr float   NegativeInfinity = -__builtin_inff();
    constexpr float   Zero             = 0.0f;
    constexpr float   One              = 1.0f;
    constexpr float   LowerRange       = -85.0f;
    constexpr float   UpperRange       = 85.0f;
    constexpr float   RoundingBias     = SPINE_ROUNDING_BIAS_MAGIC;
    constexpr float   Log2Reciprocal   = 1.44269504088896341f;
    constexpr float   Log2High         = -6.93145752e-1f;
    constexpr float   Log2Low          = -1.42860677e-6f;
    constexpr float   Poly3            = 0x1.555450p-3f;
    constexpr float   Poly4            = 0x1.fffff6p-2f;
    constexpr float   Poly56           = 0x1.000000p+0f;
    constexpr int32_t MinimumExponent  = static_cast<int32_t>(0xC1000000);
    constexpr int32_t MaximumExponent  = static_cast<int32_t>(0x3F800000);

    asm volatile(
        "beqz                   %[C], SOFTMAX_DONE%=               \n\t"

        "SOFTMAX_ROW_LOOP%=:                                       \n\t"
        // Reduce max over the current row of N elements.
        "mv                     t1, %[N]                           \n\t"
        "mv                     t3, %[IN]                          \n\t"
        "vsetvli                t0, zero, e32, m8, tu, mu          \n\t"
        "vfmv.v.f               v16, %[NEG_INF]                    \n\t"
        "vfmv.v.f               v8, %[NEG_INF]                     \n\t"

        "SOFTMAX_MAX_LOOP%=:                                       \n\t"
        "vsetvli                t0, t1, e32, m8, tu, mu            \n\t"
        "vle32.v                v0, (t3)                           \n\t"
        "sh2add                 t3, t0, t3                         \n\t"
        "sub                    t1, t1, t0                         \n\t"
        "vfmax.vv               v8, v0, v8                         \n\t"
        "bnez                   t1, SOFTMAX_MAX_LOOP%=             \n\t"

        "vsetvli                t0, zero, e32, m8, tu, mu          \n\t"
        "vfredmax.vs            v16, v8, v16                       \n\t"
        "vfmv.f.s               ft1, v16                           \n\t"

        // Subtract max, approximate exp, store exp, and accumulate sum.
        "mv                     t1, %[N]                           \n\t"
        "mv                     t3, %[IN]                          \n\t"
        "mv                     t5, %[BUFFER]                      \n\t"
        "vsetvli                t0, zero, e32, m4, tu, mu          \n\t"
        "vfmv.v.f               v24, %[ZERO]                       \n\t"

        "SOFTMAX_EXP_LOOP%=:                                       \n\t"
        "vsetvli                t0, t1, e32, m4, tu, mu            \n\t"
        "vle32.v                v8, (t3)                           \n\t"
        "vfsub.vf               v8, v8, ft1                        \n\t"
        "vfmv.v.f               v12, %[ROUNDING_BIAS]              \n\t"
        "vfmv.v.f               v20, %[POLY_3]                     \n\t"
        "sub                    t1, t1, t0                         \n\t"
        "vfmax.vf               v8, v8, %[LOWER_RANGE]             \n\t"
        "vfmin.vf               v8, v8, %[UPPER_RANGE]             \n\t"
        "vfmacc.vf              v12, %[LOG2_RECIPROCAL], v8        \n\t"
        "vfsub.vf               v16, v12, %[ROUNDING_BIAS]         \n\t"
        "vfmacc.vf              v8, %[LOG2_HIGH], v16              \n\t"
        "vfmacc.vf              v8, %[LOG2_LOW], v16               \n\t"
        "vfmv.v.f               v16, %[POLY_4]                     \n\t"
        "vfmadd.vv              v20, v8, v16                       \n\t"
        "vfmv.v.f               v16, %[POLY_56]                    \n\t"
        "vfmadd.vv              v20, v8, v16                       \n\t"
        "vsll.vi                v12, v12, 23                       \n\t"
        "vmin.vx                v16, v12, %[MAXIMUM_EXPONENT]      \n\t"
        "vmax.vx                v16, v16, %[MINIMUM_EXPONENT]      \n\t"
        "vsub.vv                v12, v12, v16                      \n\t"
        "vadd.vx                v12, v12, %[MAXIMUM_EXPONENT]      \n\t"
        "vadd.vx                v16, v16, %[MAXIMUM_EXPONENT]      \n\t"
        "vfmul.vv               v8, v8, v12                        \n\t"
        "vfmadd.vv              v20, v8, v12                       \n\t"
        "vfmul.vv               v20, v20, v16                      \n\t"
        "vfadd.vv               v24, v24, v20                      \n\t"
        "vse32.v                v20, (t5)                          \n\t"
        "sh2add                 t3, t0, t3                         \n\t"
        "sh2add                 t5, t0, t5                         \n\t"
        "bnez                   t1, SOFTMAX_EXP_LOOP%=             \n\t"

        "vsetvli                t0, zero, e32, m4, tu, mu          \n\t"
        "vfmv.v.f               v28, %[ZERO]                       \n\t"
        "vfredosum.vs           v28, v24, v28                      \n\t"
        "vfmv.f.s               ft2, v28                           \n\t"
        "fdiv.s                 ft2, %[ONE], ft2                   \n\t"

        // Normalize into the output row.
        "mv                     t1, %[N]                           \n\t"
        "mv                     t5, %[BUFFER]                      \n\t"
        "mv                     t6, %[OUT]                         \n\t"

        "SOFTMAX_NORM_LOOP%=:                                      \n\t"
        "vsetvli                t0, t1, e32, m4, tu, mu            \n\t"
        "vle32.v                v0, (t5)                           \n\t"
        "vfmul.vf               v0, v0, ft2                        \n\t"
        "vse32.v                v0, (t6)                           \n\t"
        "sh2add                 t5, t0, t5                         \n\t"
        "sh2add                 t6, t0, t6                         \n\t"
        "sub                    t1, t1, t0                         \n\t"
        "bnez                   t1, SOFTMAX_NORM_LOOP%=            \n\t"
        "add                    %[IN], %[IN], %[IN_STRIDE]         \n\t"
        "add                    %[OUT], %[OUT], %[OUT_STRIDE]      \n\t"
        "addi                   %[C], %[C], -1                     \n\t"
        "bnez                   %[C], SOFTMAX_ROW_LOOP%=           \n\t"

        "SOFTMAX_DONE%=:                                           \n\t"
        : [IN] "+&r"(input), [OUT] "+&r"(output), [C] "+&r"(c)
        : [IN_STRIDE] "r"(input_stride), [OUT_STRIDE] "r"(output_stride), [N] "r"(n), [BUFFER] "r"(softmax_buffer),
          [NEG_INF] "f"(NegativeInfinity), [ZERO] "f"(Zero), [ONE] "f"(One), [LOWER_RANGE] "f"(LowerRange),
          [UPPER_RANGE] "f"(UpperRange), [ROUNDING_BIAS] "f"(RoundingBias), [LOG2_RECIPROCAL] "f"(Log2Reciprocal),
          [LOG2_HIGH] "f"(Log2High), [LOG2_LOW] "f"(Log2Low), [POLY_3] "f"(Poly3), [POLY_4] "f"(Poly4),
          [POLY_56] "f"(Poly56), [MINIMUM_EXPONENT] "r"(MinimumExponent), [MAXIMUM_EXPONENT] "r"(MaximumExponent)
        : "cc", "memory", "t0", "t1", "t3", "t5", "t6", "ft1", "ft2");
}

SPINE_FORCE_INLINE void _spe_softmax_rows_f16(const void * input,
                                              int64_t      input_stride,
                                              void *       output,
                                              int64_t      output_stride,
                                              int64_t      c,
                                              int64_t      n,
                                              void *       softmax_buffer) {
    constexpr auto    LowestF16       = static_cast<_spe_fp16_>(-65504.0f);
    constexpr float   Zero            = 0.0f;
    constexpr float   One             = 1.0f;
    constexpr float   LowerRange      = -87.3365447506f;
    constexpr float   RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    constexpr float   Log2Reciprocal  = 1.44269504088896341f;
    constexpr float   Log2High        = -6.93145752e-1f;
    constexpr float   Log2Low         = -1.42860677e-6f;
    constexpr float   Poly3           = 0x1.555450p-3f;
    constexpr float   Poly4           = 0x1.fffff6p-2f;
    constexpr float   Poly56          = 0x1.000000p+0f;
    constexpr int32_t MaximumExponent = static_cast<int32_t>(0x3F800000);

    asm volatile(
        "beqz                   %[C], SOFTMAX_DONE%=               \n\t"

        "SOFTMAX_ROW_LOOP%=:                                       \n\t"
        // Reduce max over the current row of N elements in FP16.
        "mv                     t1, %[N]                           \n\t"
        "mv                     t3, %[IN]                          \n\t"
        "vsetvli                t0, zero, e16, m8, tu, mu          \n\t"
        "vfmv.v.f               v16, %[LOWEST_F16]                 \n\t"
        "vfmv.v.f               v8, %[LOWEST_F16]                  \n\t"

        "SOFTMAX_MAX_LOOP%=:                                       \n\t"
        "vsetvli                t0, t1, e16, m8, tu, mu            \n\t"
        "vle16.v                v0, (t3)                           \n\t"
        "sh1add                 t3, t0, t3                         \n\t"
        "sub                    t1, t1, t0                         \n\t"
        "vfmax.vv               v8, v0, v8                         \n\t"
        "bnez                   t1, SOFTMAX_MAX_LOOP%=             \n\t"

        "vsetvli                t0, zero, e16, m8, tu, mu          \n\t"
        "vfredmax.vs            v16, v8, v16                       \n\t"
        "vfmv.f.s               ft1, v16                           \n\t"

        // FP16 subtract, widen, approximate exp, store, and accumulate FP32 sum.
        "mv                     t1, %[N]                           \n\t"
        "mv                     t3, %[IN]                          \n\t"
        "mv                     t5, %[BUFFER]                      \n\t"
        "vsetvli                t0, zero, e32, m4, tu, mu          \n\t"
        "vfmv.v.f               v24, %[ZERO]                       \n\t"

        "SOFTMAX_EXP_LOOP%=:                                       \n\t"
        "vsetvli                t0, t1, e16, m2, tu, mu            \n\t"
        "vle16.v                v0, (t3)                           \n\t"
        "vfsub.vf               v0, v0, ft1                        \n\t"
        "vfwcvt.f.f.v           v8, v0                             \n\t"
        "vsetvli                t0, t1, e32, m4, tu, mu            \n\t"
        "vfmv.v.f               v12, %[ROUNDING_BIAS]              \n\t"
        "vfmv.v.f               v20, %[POLY_3]                     \n\t"
        "sub                    t1, t1, t0                         \n\t"
        "vfmax.vf               v8, v8, %[LOWER_RANGE]             \n\t"
        "vfmacc.vf              v12, %[LOG2_RECIPROCAL], v8        \n\t"
        "vfsub.vf               v16, v12, %[ROUNDING_BIAS]         \n\t"
        "vfmacc.vf              v8, %[LOG2_HIGH], v16              \n\t"
        "vfmacc.vf              v8, %[LOG2_LOW], v16               \n\t"
        "vfmv.v.f               v16, %[POLY_4]                     \n\t"
        "vfmadd.vv              v20, v8, v16                       \n\t"
        "vfmv.v.f               v16, %[POLY_56]                    \n\t"
        "vfmadd.vv              v20, v8, v16                       \n\t"
        "vsll.vi                v12, v12, 23                       \n\t"
        "vadd.vx                v12, v12, %[MAXIMUM_EXPONENT]      \n\t"
        "vfmul.vv               v8, v8, v12                        \n\t"
        "vfmadd.vv              v20, v8, v12                       \n\t"
        "vfadd.vv               v24, v24, v20                      \n\t"
        "vse32.v                v20, (t5)                          \n\t"
        "sh1add                 t3, t0, t3                         \n\t"
        "sh2add                 t5, t0, t5                         \n\t"
        "bnez                   t1, SOFTMAX_EXP_LOOP%=             \n\t"

        "vsetvli                t0, zero, e32, m4, tu, mu          \n\t"
        "vfmv.v.f               v28, %[ZERO]                       \n\t"
        "vfredusum.vs           v28, v24, v28                      \n\t"
        "vfmv.f.s               ft2, v28                           \n\t"
        "fdiv.s                 ft2, %[ONE], ft2                   \n\t"

        // Normalize in FP32, narrow, and store FP16 output.
        "mv                     t1, %[N]                           \n\t"
        "mv                     t5, %[BUFFER]                      \n\t"
        "mv                     t6, %[OUT]                         \n\t"

        "SOFTMAX_NORM_LOOP%=:                                      \n\t"
        "vsetvli                t0, t1, e32, m4, tu, mu            \n\t"
        "vle32.v                v0, (t5)                           \n\t"
        "vfmul.vf               v0, v0, ft2                        \n\t"
        "sh2add                 t5, t0, t5                         \n\t"
        "sub                    t1, t1, t0                         \n\t"
        "vsetvli                zero, t0, e16, m2, tu, mu          \n\t"
        "vfncvt.f.f.w           v0, v0                             \n\t"
        "vse16.v                v0, (t6)                           \n\t"
        "sh1add                 t6, t0, t6                         \n\t"
        "bnez                   t1, SOFTMAX_NORM_LOOP%=            \n\t"

        "add                    %[IN], %[IN], %[IN_STRIDE]         \n\t"
        "add                    %[OUT], %[OUT], %[OUT_STRIDE]      \n\t"
        "addi                   %[C], %[C], -1                     \n\t"
        "bnez                   %[C], SOFTMAX_ROW_LOOP%=           \n\t"

        "SOFTMAX_DONE%=:                                           \n\t"
        : [IN] "+&r"(input), [OUT] "+&r"(output), [C] "+&r"(c)
        : [IN_STRIDE] "r"(input_stride), [OUT_STRIDE] "r"(output_stride), [N] "r"(n), [BUFFER] "r"(softmax_buffer),
          [LOWEST_F16] "f"(LowestF16), [ZERO] "f"(Zero), [ONE] "f"(One), [LOWER_RANGE] "f"(LowerRange),
          [ROUNDING_BIAS] "f"(RoundingBias), [LOG2_RECIPROCAL] "f"(Log2Reciprocal), [LOG2_HIGH] "f"(Log2High),
          [LOG2_LOW] "f"(Log2Low), [POLY_3] "f"(Poly3), [POLY_4] "f"(Poly4), [POLY_56] "f"(Poly56),
          [MAXIMUM_EXPONENT] "r"(MaximumExponent)
        : "cc", "memory", "t0", "t1", "t3", "t5", "t6", "ft1", "ft2");
}

SPINE_FORCE_INLINE void _spe_softmax_rows_f16_reduce_max_8rows_m1(const void * input,
                                                                  int64_t      input_stride,
                                                                  int64_t      n,
                                                                  float *      row_max) {
    constexpr auto LowestF16 = static_cast<_spe_fp16_>(-65504.0f);

    asm volatile(
        "mv                     a0, %[IN]                          \n\t"
        "add                    a1, a0, %[IN_STRIDE]              \n\t"
        "add                    a2, a1, %[IN_STRIDE]              \n\t"
        "add                    a3, a2, %[IN_STRIDE]              \n\t"
        "add                    a4, a3, %[IN_STRIDE]              \n\t"
        "add                    a5, a4, %[IN_STRIDE]              \n\t"
        "add                    a6, a5, %[IN_STRIDE]              \n\t"
        "add                    a7, a6, %[IN_STRIDE]              \n\t"
        "mv                     t1, %[N]                           \n\t"
        "vsetvli                t0, zero, e16, m1, tu, mu          \n\t"
        "vfmv.v.f               v0, %[LOWEST_F16]                 \n\t"
        "vfmv.v.f               v1, %[LOWEST_F16]                 \n\t"
        "vfmv.v.f               v2, %[LOWEST_F16]                 \n\t"
        "vfmv.v.f               v3, %[LOWEST_F16]                 \n\t"
        "vfmv.v.f               v4, %[LOWEST_F16]                 \n\t"
        "vfmv.v.f               v5, %[LOWEST_F16]                 \n\t"
        "vfmv.v.f               v6, %[LOWEST_F16]                 \n\t"
        "vfmv.v.f               v7, %[LOWEST_F16]                 \n\t"
        "SOFTMAX_MAX_8ROWS_LOOP%=:                                \n\t"
        "vsetvli                t0, t1, e16, m1, tu, mu            \n\t"
        "vle16.v                v8, (a0)                           \n\t"
        "vle16.v                v9, (a1)                           \n\t"
        "vle16.v                v10, (a2)                          \n\t"
        "vle16.v                v11, (a3)                          \n\t"
        "vle16.v                v12, (a4)                          \n\t"
        "vle16.v                v13, (a5)                          \n\t"
        "vle16.v                v14, (a6)                          \n\t"
        "vle16.v                v15, (a7)                          \n\t"
        "vfmax.vv               v0, v8, v0                        \n\t"
        "vfmax.vv               v1, v9, v1                        \n\t"
        "vfmax.vv               v2, v10, v2                       \n\t"
        "vfmax.vv               v3, v11, v3                       \n\t"
        "vfmax.vv               v4, v12, v4                       \n\t"
        "vfmax.vv               v5, v13, v5                       \n\t"
        "vfmax.vv               v6, v14, v6                       \n\t"
        "vfmax.vv               v7, v15, v7                       \n\t"
        "sh1add                 a0, t0, a0                         \n\t"
        "sh1add                 a1, t0, a1                         \n\t"
        "sh1add                 a2, t0, a2                         \n\t"
        "sh1add                 a3, t0, a3                         \n\t"
        "sh1add                 a4, t0, a4                         \n\t"
        "sh1add                 a5, t0, a5                         \n\t"
        "sh1add                 a6, t0, a6                         \n\t"
        "sh1add                 a7, t0, a7                         \n\t"
        "sub                    t1, t1, t0                         \n\t"
        "bnez                   t1, SOFTMAX_MAX_8ROWS_LOOP%=       \n\t"
        "vsetvli                t0, zero, e16, m1, tu, mu          \n\t"
        "vfmv.v.f               v16, %[LOWEST_F16]                \n\t"
        "vfredmax.vs            v8, v0, v16                       \n\t"
        "vfmv.f.s               ft0, v8                            \n\t"
        "fsw                    ft0, 0(%[ROW_MAX])                  \n\t"
        "vfredmax.vs            v8, v1, v16                       \n\t"
        "vfmv.f.s               ft0, v8                            \n\t"
        "fsw                    ft0, 4(%[ROW_MAX])                  \n\t"
        "vfredmax.vs            v8, v2, v16                       \n\t"
        "vfmv.f.s               ft0, v8                            \n\t"
        "fsw                    ft0, 8(%[ROW_MAX])                  \n\t"
        "vfredmax.vs            v8, v3, v16                       \n\t"
        "vfmv.f.s               ft0, v8                            \n\t"
        "fsw                    ft0, 12(%[ROW_MAX])                 \n\t"
        "vfredmax.vs            v8, v4, v16                       \n\t"
        "vfmv.f.s               ft0, v8                            \n\t"
        "fsw                    ft0, 16(%[ROW_MAX])                 \n\t"
        "vfredmax.vs            v8, v5, v16                       \n\t"
        "vfmv.f.s               ft0, v8                            \n\t"
        "fsw                    ft0, 20(%[ROW_MAX])                 \n\t"
        "vfredmax.vs            v8, v6, v16                       \n\t"
        "vfmv.f.s               ft0, v8                            \n\t"
        "fsw                    ft0, 24(%[ROW_MAX])                 \n\t"
        "vfredmax.vs            v8, v7, v16                       \n\t"
        "vfmv.f.s               ft0, v8                            \n\t"
        "fsw                    ft0, 28(%[ROW_MAX])                 \n\t"
        :
        :
        [IN] "r"(input), [IN_STRIDE] "r"(input_stride), [N] "r"(n), [ROW_MAX] "r"(row_max), [LOWEST_F16] "f"(LowestF16)
        : "cc", "memory", "t0", "t1", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "ft0");
}

SPINE_FORCE_INLINE void _spe_softmax_rows_f16_with_max(const void * input,
                                                       void *       output,
                                                       int64_t      n,
                                                       void *       softmax_buffer,
                                                       float        row_max) {
    constexpr float   Zero            = 0.0f;
    constexpr float   One             = 1.0f;
    constexpr float   LowerRange      = -87.3365447506f;
    constexpr float   RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    constexpr float   Log2Reciprocal  = 1.44269504088896341f;
    constexpr float   Log2High        = -6.93145752e-1f;
    constexpr float   Log2Low         = -1.42860677e-6f;
    constexpr float   Poly3           = 0x1.555450p-3f;
    constexpr float   Poly4           = 0x1.fffff6p-2f;
    constexpr float   Poly56          = 0x1.000000p+0f;
    constexpr int32_t MaximumExponent = static_cast<int32_t>(0x3F800000);

    asm volatile(
        "mv                     t1, %[N]                           \n\t"
        "mv                     t3, %[IN]                          \n\t"
        "mv                     t5, %[BUFFER]                      \n\t"
        "vsetvli                t0, zero, e32, m4, tu, mu          \n\t"
        "vfmv.v.f               v24, %[ZERO]                       \n\t"

        "SOFTMAX_EXP_WITH_MAX_LOOP%=:                              \n\t"
        "vsetvli                t0, t1, e16, m2, tu, mu            \n\t"
        "vle16.v                v0, (t3)                           \n\t"
        "vfsub.vf               v0, v0, %[ROW_MAX]                 \n\t"
        "vfwcvt.f.f.v           v8, v0                             \n\t"
        "vsetvli                t0, t1, e32, m4, tu, mu            \n\t"
        "vfmv.v.f               v12, %[ROUNDING_BIAS]              \n\t"
        "vfmv.v.f               v20, %[POLY_3]                     \n\t"
        "sub                    t1, t1, t0                         \n\t"
        "vfmax.vf               v8, v8, %[LOWER_RANGE]             \n\t"
        "vfmacc.vf              v12, %[LOG2_RECIPROCAL], v8        \n\t"
        "vfsub.vf               v16, v12, %[ROUNDING_BIAS]         \n\t"
        "vfmacc.vf              v8, %[LOG2_HIGH], v16              \n\t"
        "vfmacc.vf              v8, %[LOG2_LOW], v16               \n\t"
        "vfmv.v.f               v16, %[POLY_4]                     \n\t"
        "vfmadd.vv              v20, v8, v16                       \n\t"
        "vfmv.v.f               v16, %[POLY_56]                    \n\t"
        "vfmadd.vv              v20, v8, v16                       \n\t"
        "vsll.vi                v12, v12, 23                       \n\t"
        "vadd.vx                v12, v12, %[MAXIMUM_EXPONENT]      \n\t"
        "vfmul.vv               v8, v8, v12                        \n\t"
        "vfmadd.vv              v20, v8, v12                       \n\t"
        "vfadd.vv               v24, v24, v20                      \n\t"
        "vse32.v                v20, (t5)                          \n\t"
        "sh1add                 t3, t0, t3                         \n\t"
        "sh2add                 t5, t0, t5                         \n\t"
        "bnez                   t1, SOFTMAX_EXP_WITH_MAX_LOOP%=    \n\t"

        "vsetvli                t0, zero, e32, m4, tu, mu          \n\t"
        "vfmv.v.f               v28, %[ZERO]                       \n\t"
        "vfredusum.vs           v28, v24, v28                      \n\t"
        "vfmv.f.s               ft2, v28                           \n\t"
        "fdiv.s                 ft2, %[ONE], ft2                   \n\t"
        "mv                     t1, %[N]                           \n\t"
        "mv                     t5, %[BUFFER]                      \n\t"
        "mv                     t6, %[OUT]                         \n\t"

        "SOFTMAX_NORM_WITH_MAX_LOOP%=:                             \n\t"
        "vsetvli                t0, t1, e32, m4, tu, mu            \n\t"
        "vle32.v                v0, (t5)                           \n\t"
        "vfmul.vf               v0, v0, ft2                        \n\t"
        "sh2add                 t5, t0, t5                         \n\t"
        "sub                    t1, t1, t0                         \n\t"
        "vsetvli                zero, t0, e16, m2, tu, mu          \n\t"
        "vfncvt.f.f.w           v0, v0                             \n\t"
        "vse16.v                v0, (t6)                           \n\t"
        "sh1add                 t6, t0, t6                         \n\t"
        "bnez                   t1, SOFTMAX_NORM_WITH_MAX_LOOP%=   \n\t"
        :
        : [IN] "r"(input), [OUT] "r"(output), [N] "r"(n), [BUFFER] "r"(softmax_buffer), [ROW_MAX] "f"(row_max),
          [ZERO] "f"(Zero), [ONE] "f"(One), [LOWER_RANGE] "f"(LowerRange), [ROUNDING_BIAS] "f"(RoundingBias),
          [LOG2_RECIPROCAL] "f"(Log2Reciprocal), [LOG2_HIGH] "f"(Log2High), [LOG2_LOW] "f"(Log2Low),
          [POLY_3] "f"(Poly3), [POLY_4] "f"(Poly4), [POLY_56] "f"(Poly56), [MAXIMUM_EXPONENT] "r"(MaximumExponent)
        : "cc", "memory", "t0", "t1", "t3", "t5", "t6", "ft2");
}

}  // namespace mlir::speir::spekernel_ext::rvv::softmax_detail
