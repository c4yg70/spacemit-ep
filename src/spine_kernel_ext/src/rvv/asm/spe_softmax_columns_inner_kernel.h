// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// Migrated from the spine-kernel RVV Softmax kernels.
#include "spe_kernel_common_inner.h"

namespace mlir::speir::spekernel_ext::rvv::softmax_detail {

SPINE_FORCE_INLINE void _spe_softmax_columns_f32(const void * input,
                                                 int64_t      input_stride,
                                                 void *       output,
                                                 int64_t      output_stride,
                                                 int64_t      c,
                                                 int64_t      n,
                                                 void *       temp) {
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
    constexpr int64_t FloatSize        = sizeof(float);
    const int64_t     TempStride       = c * FloatSize;

    asm volatile(
        "beqz                   %[C], SOFTMAX_NC_DONE%=             \n\t"

        "SOFTMAX_NC_C_LOOP%=:                                       \n\t"
        "vsetvli                t0, %[C], e32, m4, tu, mu           \n\t"
        "vfmv.v.f               v24, %[NEG_INF]                     \n\t"
        "mv                     a1, %[IN]                           \n\t"
        "mv                     t2, %[N]                            \n\t"

        // max[c] = max_n input[n, c].
        "SOFTMAX_NC_MAX_LOOP%=:                                     \n\t"
        "vle32.v                v0, (a1)                            \n\t"
        "add                    a1, a1, %[IN_STRIDE]                \n\t"
        "vfmax.vv               v24, v0, v24                        \n\t"
        "addi                   t2, t2, -1                          \n\t"
        "bnez                   t2, SOFTMAX_NC_MAX_LOOP%=           \n\t"

        "vfmv.v.f               v28, %[ZERO]                        \n\t"
        "mv                     a1, %[IN]                           \n\t"
        "mv                     a2, %[TMP]                          \n\t"
        "mv                     t2, %[N]                            \n\t"

        // temp[n, c] = exp(input[n, c] - max[c]), sum[c] += temp[n, c].
        "SOFTMAX_NC_EXP_LOOP%=:                                     \n\t"
        "vle32.v                v0, (a1)                            \n\t"
        "vfsub.vv               v0, v0, v24                         \n\t"
        "vfmv.v.f               v8, %[ROUNDING_BIAS]                \n\t"
        "vfmv.v.f               v20, %[POLY_3]                      \n\t"
        "vfmax.vf               v0, v0, %[LOWER_RANGE]              \n\t"
        "vfmin.vf               v0, v0, %[UPPER_RANGE]              \n\t"
        "vfmacc.vf              v8, %[LOG2_RECIPROCAL], v0          \n\t"
        "vfsub.vf               v16, v8, %[ROUNDING_BIAS]           \n\t"
        "vfmacc.vf              v0, %[LOG2_HIGH], v16               \n\t"
        "vfmacc.vf              v0, %[LOG2_LOW], v16                \n\t"
        "vfmv.v.f               v16, %[POLY_4]                      \n\t"
        "vfmadd.vv              v20, v0, v16                        \n\t"
        "vfmv.v.f               v16, %[POLY_56]                     \n\t"
        "vfmadd.vv              v20, v0, v16                        \n\t"
        "vsll.vi                v8, v8, 23                          \n\t"
        "vmin.vx                v16, v8, %[MAXIMUM_EXPONENT]        \n\t"
        "vmax.vx                v16, v16, %[MINIMUM_EXPONENT]       \n\t"
        "vsub.vv                v8, v8, v16                         \n\t"
        "vadd.vx                v8, v8, %[MAXIMUM_EXPONENT]         \n\t"
        "vadd.vx                v16, v16, %[MAXIMUM_EXPONENT]       \n\t"
        "vfmul.vv               v0, v0, v8                          \n\t"
        "vfmadd.vv              v20, v0, v8                         \n\t"
        "vfmul.vv               v20, v20, v16                       \n\t"
        "vfadd.vv               v28, v28, v20                       \n\t"
        "vse32.v                v20, (a2)                           \n\t"
        "add                    a1, a1, %[IN_STRIDE]                \n\t"
        "add                    a2, a2, %[TMP_STRIDE]               \n\t"
        "addi                   t2, t2, -1                          \n\t"
        "bnez                   t2, SOFTMAX_NC_EXP_LOOP%=           \n\t"

        "vfrdiv.vf              v28, v28, %[ONE]                    \n\t"
        "mv                     a2, %[TMP]                          \n\t"
        "mv                     a3, %[OUT]                          \n\t"
        "mv                     t2, %[N]                            \n\t"

        // output[n, c] = temp[n, c] / sum[c].
        "SOFTMAX_NC_NORM_LOOP%=:                                    \n\t"
        "vle32.v                v0, (a2)                            \n\t"
        "vfmul.vv               v0, v0, v28                         \n\t"
        "vse32.v                v0, (a3)                            \n\t"
        "add                    a2, a2, %[TMP_STRIDE]               \n\t"
        "add                    a3, a3, %[OUT_STRIDE]               \n\t"
        "addi                   t2, t2, -1                          \n\t"
        "bnez                   t2, SOFTMAX_NC_NORM_LOOP%=          \n\t"

        "sh2add                 %[IN], t0, %[IN]                    \n\t"
        "sh2add                 %[TMP], t0, %[TMP]                  \n\t"
        "sh2add                 %[OUT], t0, %[OUT]                  \n\t"
        "sub                    %[C], %[C], t0                      \n\t"
        "bnez                   %[C], SOFTMAX_NC_C_LOOP%=           \n\t"

        "SOFTMAX_NC_DONE%=:                                         \n\t"
        : [IN] "+&r"(input), [OUT] "+&r"(output), [TMP] "+&r"(temp), [C] "+&r"(c)
        : [N] "r"(n), [IN_STRIDE] "r"(input_stride), [OUT_STRIDE] "r"(output_stride), [TMP_STRIDE] "r"(TempStride),
          [NEG_INF] "f"(NegativeInfinity), [ZERO] "f"(Zero), [ONE] "f"(One), [LOWER_RANGE] "f"(LowerRange),
          [UPPER_RANGE] "f"(UpperRange), [ROUNDING_BIAS] "f"(RoundingBias), [LOG2_RECIPROCAL] "f"(Log2Reciprocal),
          [LOG2_HIGH] "f"(Log2High), [LOG2_LOW] "f"(Log2Low), [POLY_3] "f"(Poly3), [POLY_4] "f"(Poly4),
          [POLY_56] "f"(Poly56), [MINIMUM_EXPONENT] "r"(MinimumExponent), [MAXIMUM_EXPONENT] "r"(MaximumExponent)
        : "cc", "memory", "t0", "t2", "a1", "a2", "a3");
}

SPINE_FORCE_INLINE void _spe_softmax_columns_f16(const void * input,
                                                 int64_t      input_stride,
                                                 void *       output,
                                                 int64_t      output_stride,
                                                 int64_t      c,
                                                 int64_t      n,
                                                 void *       temp) {
    constexpr auto    LowestF16       = static_cast<_spe_fp16_>(-65504.0f);
    constexpr float   Zero            = 0.0f;
    constexpr float   One             = 1.0f;
    constexpr float   LowerRange      = -103.9720840454f;
    constexpr float   UpperRange      = 88.7762626647950f;
    constexpr float   RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    constexpr float   Log2Reciprocal  = 1.44269504088896341f;
    constexpr float   Log2High        = -6.93145752e-1f;
    constexpr float   Log2Low         = -1.42860677e-6f;
    constexpr float   Poly3           = 0x1.555450p-3f;
    constexpr float   Poly4           = 0x1.fffff6p-2f;
    constexpr float   Poly56          = 0x1.000000p+0f;
    constexpr int32_t MinimumExponent = static_cast<int32_t>(0xC1000000);
    constexpr int32_t MaximumExponent = static_cast<int32_t>(0x3F800000);
    constexpr int64_t FloatSize       = sizeof(float);
    const int64_t     TempStride      = c * FloatSize;

    asm volatile(
        "beqz                   %[C], SOFTMAX_NC_DONE%=             \n\t"

        "SOFTMAX_NC_C_LOOP%=:                                       \n\t"
        "vsetvli                t0, %[C], e16, m2, tu, mu           \n\t"
        "vfmv.v.f               v24, %[LOWEST_F16]                  \n\t"
        "mv                     a1, %[IN]                           \n\t"
        "mv                     t2, %[N]                            \n\t"

        // max[c] = max_n input[n, c].
        "SOFTMAX_NC_MAX_LOOP%=:                                     \n\t"
        "vle16.v                v0, (a1)                            \n\t"
        "add                    a1, a1, %[IN_STRIDE]                \n\t"
        "vfmax.vv               v24, v0, v24                        \n\t"
        "addi                   t2, t2, -1                          \n\t"
        "bnez                   t2, SOFTMAX_NC_MAX_LOOP%=           \n\t"

        "vsetvli                t0, %[C], e32, m4, tu, mu           \n\t"
        "vfmv.v.f               v28, %[ZERO]                        \n\t"
        "mv                     a1, %[IN]                           \n\t"
        "mv                     a2, %[TMP]                          \n\t"
        "mv                     t2, %[N]                            \n\t"

        // temp[n, c] = exp(input[n, c] - max[c]), sum[c] += temp[n, c].
        "SOFTMAX_NC_EXP_LOOP%=:                                     \n\t"
        "vsetvli                t0, %[C], e16, m2, tu, mu           \n\t"
        "vle16.v                v0, (a1)                            \n\t"
        "vfsub.vv               v0, v0, v24                         \n\t"
        "vfwcvt.f.f.v           v8, v0                              \n\t"
        "vsetvli                t0, %[C], e32, m4, tu, mu           \n\t"
        "vfmv.v.f               v12, %[ROUNDING_BIAS]               \n\t"
        "vfmv.v.f               v20, %[POLY_3]                      \n\t"
        "vfmax.vf               v8, v8, %[LOWER_RANGE]              \n\t"
        "vfmin.vf               v8, v8, %[UPPER_RANGE]              \n\t"
        "vfmacc.vf              v12, %[LOG2_RECIPROCAL], v8         \n\t"
        "vfsub.vf               v16, v12, %[ROUNDING_BIAS]          \n\t"
        "vfmacc.vf              v8, %[LOG2_HIGH], v16               \n\t"
        "vfmacc.vf              v8, %[LOG2_LOW], v16                \n\t"
        "vfmv.v.f               v16, %[POLY_4]                      \n\t"
        "vfmadd.vv              v20, v8, v16                        \n\t"
        "vfmv.v.f               v16, %[POLY_56]                     \n\t"
        "vfmadd.vv              v20, v8, v16                        \n\t"
        "vsll.vi                v12, v12, 23                        \n\t"
        "vmin.vx                v16, v12, %[MAXIMUM_EXPONENT]       \n\t"
        "vmax.vx                v16, v16, %[MINIMUM_EXPONENT]       \n\t"
        "vsub.vv                v12, v12, v16                       \n\t"
        "vadd.vx                v12, v12, %[MAXIMUM_EXPONENT]       \n\t"
        "vadd.vx                v16, v16, %[MAXIMUM_EXPONENT]       \n\t"
        "vfmul.vv               v8, v8, v12                         \n\t"
        "vfmadd.vv              v20, v8, v12                        \n\t"
        "vfmul.vv               v20, v20, v16                       \n\t"
        "vfadd.vv               v28, v28, v20                       \n\t"
        "vse32.v                v20, (a2)                           \n\t"
        "add                    a1, a1, %[IN_STRIDE]                \n\t"
        "add                    a2, a2, %[TMP_STRIDE]               \n\t"
        "addi                   t2, t2, -1                          \n\t"
        "bnez                   t2, SOFTMAX_NC_EXP_LOOP%=           \n\t"

        "vfrdiv.vf              v28, v28, %[ONE]                    \n\t"
        "mv                     a2, %[TMP]                          \n\t"
        "mv                     a3, %[OUT]                          \n\t"
        "mv                     t2, %[N]                            \n\t"

        // output[n, c] = temp[n, c] / sum[c].
        "SOFTMAX_NC_NORM_LOOP%=:                                    \n\t"
        "vsetvli                t0, %[C], e32, m4, tu, mu           \n\t"
        "vle32.v                v0, (a2)                            \n\t"
        "vfmul.vv               v0, v0, v28                         \n\t"
        "add                    a2, a2, %[TMP_STRIDE]               \n\t"
        "vsetvli                t0, %[C], e16, m2, tu, mu           \n\t"
        "vfncvt.f.f.w           v0, v0                              \n\t"
        "vse16.v                v0, (a3)                            \n\t"
        "add                    a3, a3, %[OUT_STRIDE]               \n\t"
        "addi                   t2, t2, -1                          \n\t"
        "bnez                   t2, SOFTMAX_NC_NORM_LOOP%=          \n\t"

        "sh1add                 %[IN], t0, %[IN]                    \n\t"
        "sh2add                 %[TMP], t0, %[TMP]                  \n\t"
        "sh1add                 %[OUT], t0, %[OUT]                  \n\t"
        "sub                    %[C], %[C], t0                      \n\t"
        "bnez                   %[C], SOFTMAX_NC_C_LOOP%=           \n\t"

        "SOFTMAX_NC_DONE%=:                                         \n\t"
        : [IN] "+&r"(input), [OUT] "+&r"(output), [TMP] "+&r"(temp), [C] "+&r"(c)
        : [N] "r"(n), [IN_STRIDE] "r"(input_stride), [OUT_STRIDE] "r"(output_stride), [TMP_STRIDE] "r"(TempStride),
          [LOWEST_F16] "f"(LowestF16), [ZERO] "f"(Zero), [ONE] "f"(One), [LOWER_RANGE] "f"(LowerRange),
          [UPPER_RANGE] "f"(UpperRange), [ROUNDING_BIAS] "f"(RoundingBias), [LOG2_RECIPROCAL] "f"(Log2Reciprocal),
          [LOG2_HIGH] "f"(Log2High), [LOG2_LOW] "f"(Log2Low), [POLY_3] "f"(Poly3), [POLY_4] "f"(Poly4),
          [POLY_56] "f"(Poly56), [MINIMUM_EXPONENT] "r"(MinimumExponent), [MAXIMUM_EXPONENT] "r"(MaximumExponent)
        : "cc", "memory", "t0", "t2", "a1", "a2", "a3");
}

}  // namespace mlir::speir::spekernel_ext::rvv::softmax_detail
