// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
#include "spe_kernel_common_inner.h"

namespace mlir::speir::spekernel_ext::rvv::pointwise_detail {
using namespace mlir::speir::spekernel;

// Float-to-I32 conversion may saturate before adding an asymmetric zero point.
// Saturate that integer addition too, so narrowing to I8 cannot wrap its sign.
SPINE_FORCE_INLINE void _spe_unary_quantize_s8s8_relu(const void * in,
                                                      void *       out,
                                                      int64_t      size,
                                                      int32_t      min,
                                                      int32_t      max,
                                                      float        in_scale,
                                                      float        out_scale,
                                                      int32_t      in_zp,
                                                      int32_t      out_zp,
                                                      int64_t      rows,
                                                      int64_t      in_stride,
                                                      int64_t      out_stride) {
    const float   minimum     = 0.0;
    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const void *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<void *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(
            //
            "mv                     t2, %[N]                    \n\t"
            "LOOP_N%=:                                          \n\t"
            "vsetvli                t0, t2, e8, m2, tu, mu      \n\t"
            "vle8.v                 v4, (%[SRC])                \n\t"
            "vwsub.vx               v0, v4, zero                \n\t"
            "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
            "vfwcvt.f.x.v           v8, v0                      \n\t"
            "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
            "vfsub.vf               v8, v8, %[in_zp]            \n\t"
            "vfmul.vf               v8, v8,%[in_scale]          \n\t"

            "vfmax.vf               v16, v8,  %[minimum]        \n\t"
            "vfmul.vf               v16, v16, %[out_scale_d]    \n\t"
            "vfadd.vf               v16, v16, %[out_zp]         \n\t"
            "vfcvt.x.f.v            v24, v16                    \n\t"
            "vmax.vx                v24, v24, %[min]            \n\t"
            "vmin.vx                v8, v24, %[max]             \n\t"
            "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
            "vnclip.wx              v8, v24, zero               \n\t"
            "vsetvli                t0, t2, e8, m2, tu, mu      \n\t"
            "vnclip.wx              v0, v8, zero                \n\t"

            "vse8.v                 v0, (%[DST])                \n\t"
            "add                    %[DST], %[DST], t0          \n\t"
            "add                    %[SRC], %[SRC], t0          \n\t"
            "sub                    t2, t2, t0                  \n\t"
            "bnez                   t2, LOOP_N%=                \n\t"

            : [SRC] "+&r"(in), [DST] "+&r"(out)
            : [N] "r"(size), [minimum] "f"(minimum), [in_zp] "f"((float) in_zp), [out_zp] "f"((float) out_zp),
              [in_scale] "f"(in_scale), [out_scale_d] "f"(out_scale), [min] "r"((int16_t) min), [max] "r"((int16_t) max)
            : "cc", "t0", "t1", "t2", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
              "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
              "v26", "v27", "v28", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_s8s8_leakyrelu(const void * in,
                                                           void *       out,
                                                           int64_t      size,
                                                           int8_t       min,
                                                           int8_t       max,
                                                           float        in_scale,
                                                           float        out_scale,
                                                           int32_t      in_zp,
                                                           int32_t      out_zp,
                                                           float        alpha,
                                                           int64_t      rows,
                                                           int64_t      in_stride,
                                                           int64_t      out_stride) {
    const float   relu_min    = 0.0f;
    // max(0, x) + a * min(0, x)
    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const void *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<void *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(
            //
            "LOOP%=:                                            \n\t"
            "vsetvli                t0, %[n], e8, m1, tu, mu    \n\t"
            "vle8.v                 v4, (%[x])                  \n\t"
            "add                    %[x], %[x],  t0             \n\t"
            "vwsub.vx               v0, v4, zero                \n\t"
            "vsetvli                t0, %[n], e16, m2, tu, mu   \n\t"
            "vfwcvt.f.x.v           v8, v0                      \n\t"
            "vsetvli                t0, %[n], e32, m4, tu, mu   \n\t"
            "vfsub.vf               v8, v8, %[in_zp]            \n\t"
            "vfmul.vf               v8, v8, %[in_scale]         \n\t"

            "vmfge.vf               v0, v8, %[relu_min]         \n\t"
            "vfmul.vf               v16, v8, %[relu_alpha]      \n\t"
            "vmerge.vvm             v16, v16,  v8, v0           \n\t"

            "vfmul.vf               v0, v16, %[out_scale_d]     \n\t"
            "vfcvt.x.f.v            v8, v0                      \n\t"
            "vsadd.vx               v8, v8, %[out_zp]           \n\t"
            "vsetvli                t0, %[n], e16, m2, tu, mu   \n\t"
            "vnclip.wx              v0, v8, zero                \n\t"
            "vsetvli                t0, %[n], e8, m1, tu, mu    \n\t"
            "vnclip.wx              v8, v0, zero                \n\t"
            "vmax.vx                v8, v8, %[min]              \n\t"
            "vmin.vx                v8, v8, %[max]              \n\t"
            "vse8.v                 v8,   (%[y])                \n\t"
            "add                    %[y], %[y],  t0             \n\t"
            "sub                    %[n], %[n],  t0             \n\t"
            "bnez                   %[n], LOOP%=                \n\t"
            : [n] "+&r"(size), [x] "+&r"(in), [y] "+&r"(out)
            : [relu_min] "f"(relu_min), [relu_alpha] "f"(alpha), [in_zp] "f"((float) in_zp), [out_zp] "r"(out_zp),
              [in_scale] "f"(in_scale), [out_scale_d] "f"(out_scale), [min] "r"(min), [max] "r"(max)
            : "cc", "t0", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
              "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_s8s8_tanh(const void * in,
                                                      void *       out,
                                                      int64_t      size,
                                                      float        in_scale,
                                                      float        out_scale,
                                                      int32_t      in_zp,
                                                      int32_t      out_zp,
                                                      int64_t      rows,
                                                      int64_t      in_stride,
                                                      int64_t      out_stride) {
    const int16_t MinimumValue = static_cast<int16_t>(numeric_limits_min<int8_t>());
    const int16_t MaximumValue = static_cast<int16_t>(numeric_limits_max<int8_t>());
    const float   alpha1       = 21.0 / 10395;  // v4
    const float   alpha2       = 1260.0 / 10395;
    const float   beta1        = 1.0 / 10395;
    const float   beta2        = 210.0 / 10395;
    const float   beta3        = 4725.0 / 10395;
    const float   cone         = 1.0;

    const float   min_val     = -3;
    const float   max_val     = 3;
    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const void *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<void *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(
            //
            "mv                     t3, %[LEN]                  \n\t"
            "mv                     s1, %[SRC]                  \n\t"
            "mv                     s2, %[DST]                  \n\t"

            ".align 4                                           \n\t"
            "_TANH_LEN_LPST_S8%=:                               \n\t"

            "vsetvli                t0, t3, e8, m2, tu, mu      \n\t"
            "vle8.v                 v12, (s1)                   \n\t"
            "vwsub.vx               v8, v12, zero               \n\t"
            "vsetvli                t0, t3, e16, m4, tu, mu     \n\t"
            "vfwcvt.f.x.v           v16, v8                     \n\t"
            "vsetvli                t0, t3, e32, m8, tu, mu     \n\t"
            "vfsub.vf               v16, v16, %[in_zp]          \n\t"
            "vfmul.vf               v0, v16, %[in_scale]        \n\t"

            "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
            "vfmin.vf               v0, v0, %[UpperRange]       \n\t"

            "vfmul.vv               v8, v0, v0                  \n\t"

            "vfmv.v.f               v16, %[alpha_13]            \n\t"
            "vfmv.v.f               v24, %[alpha_11]            \n\t"
            "vfmadd.vv              v16, v8, v24                \n\t"
            "vfmv.v.f               v24, %[alpha_9]             \n\t"
            "vfmadd.vv              v16, v8, v24                \n\t"
            "vfmv.v.f               v24, %[alpha_7]             \n\t"
            "vfmadd.vv              v16, v8, v24                \n\t"
            "vfmv.v.f               v24, %[alpha_5]             \n\t"
            "vfmadd.vv              v16, v8, v24                \n\t"
            "vfmv.v.f               v24, %[alpha_3]             \n\t"
            "vfmadd.vv              v16, v8, v24                \n\t"
            "vfmv.v.f               v24, %[alpha_1]             \n\t"
            "vfmadd.vv              v16, v8, v24                \n\t"
            "vfmul.vv               v16, v16, v0                \n\t"  // p = v16

            "vfmv.v.f               v0, %[beta_6]               \n\t"
            "vfmv.v.f               v24, %[beta_4]              \n\t"
            "vfmadd.vv              v0, v8, v24                 \n\t"
            "vfmv.v.f               v24, %[beta_2]              \n\t"
            "vfmadd.vv              v0, v8, v24                 \n\t"
            "vfmv.v.f               v24, %[beta_0]              \n\t"
            "vfmadd.vv              v0, v8, v24                 \n\t"

            // Softmax in ep has a div routine which might be better
            "vfdiv.vv               v16, v16, v0                  \n\t"  // v16=v16/v0

            "vfmul.vf               v16, v16, %[out_scale_d]      \n\t"
            "vfcvt.x.f.v            v24, v16                      \n\t"
            "vsadd.vx               v24, v24, %[out_zp]           \n\t"
            "vsetvli                t0, t3, e16, m4, tu, mu       \n\t"
            "vnclip.wx              v8, v24, zero                 \n\t"
            "vmax.vx                v8, v8, %[min]                \n\t"
            "vmin.vx                v8, v8, %[max]                \n\t"
            "vsetvli                t0, t3, e8, m2, tu, mu        \n\t"
            "vnclip.wx              v0, v8, zero                  \n\t"
            "vse8.v                 v0, (s2)                      \n\t"

            "sub                    t3, t3, t0                    \n\t"
            "add                    s1, s1, t0                    \n\t"
            "add                    s2, s2, t0                    \n\t"
            "bgtz                   t3, _TANH_LEN_LPST_S8%=       \n\t"

            :
            : [SRC] "r"(in), [DST] "r"(out), [LEN] "r"(size), [LowerRange] "f"(SpeTanhConstants_RVV.LowerRange),
              [UpperRange] "f"(SpeTanhConstants_RVV.UpperRange), [alpha_13] "f"(SpeTanhConstants_RVV.alpha_13),
              [alpha_11] "f"(SpeTanhConstants_RVV.alpha_11), [alpha_9] "f"(SpeTanhConstants_RVV.alpha_9),
              [alpha_7] "f"(SpeTanhConstants_RVV.alpha_7), [alpha_5] "f"(SpeTanhConstants_RVV.alpha_5),
              [alpha_3] "f"(SpeTanhConstants_RVV.alpha_3), [alpha_1] "f"(SpeTanhConstants_RVV.alpha_1),
              [beta_6] "f"(SpeTanhConstants_RVV.beta_6), [beta_4] "f"(SpeTanhConstants_RVV.beta_4),
              [beta_2] "f"(SpeTanhConstants_RVV.beta_2), [beta_0] "f"(SpeTanhConstants_RVV.beta_0),
              [in_zp] "f"((float) in_zp), [out_zp] "r"(out_zp), [in_scale] "f"(in_scale), [out_scale_d] "f"(out_scale),
              [min] "r"((int16_t) MinimumValue), [max] "r"((int16_t) MaximumValue)
            : "cc", "s1", "s2", "t0", "t3", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
              "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
              "v26", "v27", "v28", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_s8s8_sigmoid_table(const void * in,
                                                               void *       out,
                                                               int64_t      size,
                                                               float        in_scale,
                                                               float        out_scale,
                                                               int32_t      in_zp,
                                                               int32_t      out_zp,
                                                               int64_t      rows,
                                                               int64_t      in_stride,
                                                               int64_t      out_stride) {
    const int64_t width = size;

    const int16_t MinimumValue = static_cast<int16_t>(numeric_limits_min<int8_t>());
    const int16_t MaximumValue = static_cast<int16_t>(numeric_limits_max<int8_t>());

    __asm__ volatile(

        "li                     t1, 256                     \n\t"
        "li                     t2, 128                     \n\t"
        "vsetvli                t0, t1, e8, m2, ta, ma      \n\t"
        "vid.v                  v12                         \n\t"
        "vsub.vx                v14, v12, t2                \n\t"
        "vwsub.vx               v8, v14, zero               \n\t"
        "vsetvli                t0, x0, e16, m4, tu, mu     \n\t"
        "vfwcvt.f.x.v           v16, v8                     \n\t"
        "vsetvli                t0, x0, e32, m8, tu, mu     \n\t"
        "vfsub.vf               v16, v16, %[in_zp]          \n\t"
        "vfmul.vf               v0, v16, %[in_scale]        \n\t"

        "vfabs.v                v8, v0                      \n\t"
        "vfmul.vf               v16, v8, %[vminus_log2e]    \n\t"
        "vfadd.vf               v16, v16, %[vmagic_bias]    \n\t"
        "vsll.vi                v24, v16, 23                \n\t"
        "vfsub.vf               v16, v16, %[vmagic_bias]    \n\t"
        "vfmacc.vf              v8, %[vln2_hi], v16         \n\t"
        "vfmacc.vf              v8, %[vln2_lo], v16          \n\t"
        "vfmul.vf               v16, v8, %[vc5]             \n\t"
        "vfadd.vf               v16, v16, %[vc4]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc3]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc2]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc1]            \n\t"
        "vfmul.vv               v8, v24, v8                 \n\t"
        "vfmacc.vv              v24, v8, v16                \n\t"
        "vfadd.vf               v16, v24, %[vone]           \n\t"
        "vfrec7.v               v16, v16                    \n\t"
        // Match the F32 Sigmoid reciprocal before output-code rounding.
        "vfrsub.vf              v8, v16, %[vone]           \n\t"
        "vfnmsac.vv             v8, v24, v16               \n\t"
        "vfmacc.vv              v16, v8, v16               \n\t"
        "vfrsub.vf              v8, v16, %[vone]           \n\t"
        "vfnmsac.vv             v8, v24, v16               \n\t"
        "vfmacc.vv              v16, v8, v16               \n\t"
        "vfmul.vv               v24, v24, v16               \n\t"
        "vfabs.v                v8, v0                      \n\t"
        "vmfeq.vv               v0, v0, v8                  \n\t"
        "vfsub.vf               v8, v8, %[vdenorm_cutoff]   \n\t"
        "vsrl.vi                v8, v8, 31                  \n\t"
        "vmul.vv                v24, v24, v8                \n\t"
        "vfrsub.vf              v24, v24, %[vone], v0.t     \n\t"

        "vfmul.vf               v16, v24, %[out_scale_d]    \n\t"
        "vfcvt.x.f.v            v24, v16                    \n\t"
        "vsadd.vx               v24, v24, %[out_zp]         \n\t"
        "vsetvli                t0, x0, e16, m4, tu, mu     \n\t"
        "vnclip.wx              v8, v24, zero               \n\t"
        "vmax.vx                v8, v8, %[min]              \n\t"
        "vmin.vx                v8, v8, %[max]              \n\t"
        "vsetvli                t0, x0, e8, m2, tu, mu      \n\t"
        "vnclip.wx              v0, v8, zero                \n\t"

        "ROW%=: \n\t"
        "mv %[n], %[width] \n\t"
        "LOOP%=:                                            \n\t"
        "vsetvli                t0, %[n], e8, m2, tu, mu    \n\t"
        "vle8.v                 v12, (%[x])                 \n\t"
        "vadd.vx                v14, v12, t2                \n\t"
        "vrgather.vv            v2, v0, v14                 \n\t"
        "vse8.v                 v2, (%[y])                  \n\t"
        "sub                    %[n], %[n], t0              \n\t"
        "add                    %[x], %[x], t0              \n\t"
        "add                    %[y], %[y], t0              \n\t"
        "bgtz                   %[n], LOOP%=                \n\t"
        "add %[x], %[x], %[in_gap] \n\t"
        "add %[y], %[y], %[out_gap] \n\t"
        "addi %[rows], %[rows], -1 \n\t"
        "bnez %[rows], ROW%= \n\t"

        : [n] "+&r"(size), [x] "+&r"(in), [y] "+&r"(out), [rows] "+&r"(rows)
        : [width] "r"(width), [in_gap] "r"(in_stride - width), [out_gap] "r"(out_stride - width),
          [vmagic_bias] "f"(SpeSigmoidConstants.vmagic_bias), [vminus_log2e] "f"(SpeSigmoidConstants.vminus_log2e),
          [vln2_hi] "f"(SpeSigmoidConstants.vln2_hi), [vln2_lo] "f"(SpeSigmoidConstants.vln2_lo),
          [vc1] "f"(SpeSigmoidConstants.vc1), [vc2] "f"(SpeSigmoidConstants.vc2), [vc3] "f"(SpeSigmoidConstants.vc3),
          [vc4] "f"(SpeSigmoidConstants.vc4), [vc5] "f"(SpeSigmoidConstants.vc5), [vone] "f"(SpeSigmoidConstants.vone),
          [vdenorm_cutoff] "f"(SpeSigmoidConstants.vdenorm_cutoff), [in_zp] "f"((float) in_zp), [out_zp] "r"(out_zp),
          [in_scale] "f"(in_scale), [out_scale_d] "f"(out_scale), [min] "r"((int16_t) MinimumValue),
          [max] "r"((int16_t) MaximumValue)
        : "cc", "t0", "t1", "t2", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_quantize_s8s8_sigmoid(const void * in,
                                                         void *       out,
                                                         int64_t      size,
                                                         float        in_scale,
                                                         float        out_scale,
                                                         int32_t      in_zp,
                                                         int32_t      out_zp,
                                                         int64_t      rows,
                                                         int64_t      in_stride,
                                                         int64_t      out_stride) {
    const int16_t MinimumValue = static_cast<int16_t>(numeric_limits_min<int8_t>());
    const int16_t MaximumValue = static_cast<int16_t>(numeric_limits_max<int8_t>());

    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const void *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<void *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(
            //
            "LOOP%=:                                            \n\t"
            "vsetvli                t0, %[n], e8, m2, tu, mu    \n\t"
            "vle8.v                 v12, (%[x])                 \n\t"
            "vwsub.vx               v8, v12, zero               \n\t"
            "vsetvli                t0, %[n], e16, m4, tu, mu   \n\t"
            "vfwcvt.f.x.v           v16, v8                     \n\t"
            "vsetvli                t0, %[n], e32, m8, tu, mu   \n\t"
            "vfsub.vf               v16, v16, %[in_zp]          \n\t"
            "vfmul.vf               v0, v16, %[in_scale]        \n\t"

            "vfabs.v                v8, v0                      \n\t"
            "vfmul.vf               v16, v8, %[vminus_log2e]    \n\t"
            "vfadd.vf               v16, v16, %[vmagic_bias]    \n\t"
            "vsll.vi                v24, v16, 23                \n\t"
            "vfsub.vf               v16, v16, %[vmagic_bias]    \n\t"
            "vfmacc.vf              v8, %[vln2_hi], v16         \n\t"
            "vfmacc.vf              v8, %[vln2_lo], v16          \n\t"
            "vfmul.vf               v16, v8, %[vc5]             \n\t"
            "vfadd.vf               v16, v16, %[vc4]            \n\t"
            "vfmul.vv               v16, v8, v16                \n\t"
            "vfadd.vf               v16, v16, %[vc3]            \n\t"
            "vfmul.vv               v16, v8, v16                \n\t"
            "vfadd.vf               v16, v16, %[vc2]            \n\t"
            "vfmul.vv               v16, v8, v16                \n\t"
            "vfadd.vf               v16, v16, %[vc1]            \n\t"
            "vfmul.vv               v8, v24, v8                 \n\t"
            "vfmacc.vv              v24, v8, v16                \n\t"
            "vfadd.vf               v16, v24, %[vone]           \n\t"
            "vfrec7.v               v16, v16                    \n\t"
            // Match the F32 Sigmoid reciprocal before output-code rounding.
            "vfrsub.vf              v8, v16, %[vone]           \n\t"
            "vfnmsac.vv             v8, v24, v16               \n\t"
            "vfmacc.vv              v16, v8, v16               \n\t"
            "vfrsub.vf              v8, v16, %[vone]           \n\t"
            "vfnmsac.vv             v8, v24, v16               \n\t"
            "vfmacc.vv              v16, v8, v16               \n\t"
            "vfmul.vv               v24, v24, v16               \n\t"
            "vfabs.v                v8, v0                      \n\t"
            "vmfeq.vv               v0, v0, v8                  \n\t"
            "vfsub.vf               v8, v8, %[vdenorm_cutoff]   \n\t"
            "vsrl.vi                v8, v8, 31                  \n\t"
            "vmul.vv                v24, v24, v8                \n\t"
            "vfrsub.vf              v24, v24, %[vone], v0.t     \n\t"

            "vfmul.vf               v16, v24, %[out_scale_d]    \n\t"
            "vfcvt.x.f.v            v24, v16                    \n\t"
            "vsadd.vx               v24, v24, %[out_zp]         \n\t"
            "vsetvli                t0, %[n], e16, m4, tu, mu   \n\t"
            "vnclip.wx              v8, v24, zero               \n\t"
            "vmax.vx                v8, v8, %[min]              \n\t"
            "vmin.vx                v8, v8, %[max]              \n\t"
            "vsetvli                t0, %[n], e8, m2, tu, mu    \n\t"
            "vnclip.wx              v0, v8, zero                \n\t"

            "vse8.v                 v0, (%[y])                  \n\t"
            "add                    %[y], %[y], t0              \n\t"
            "add                    %[x], %[x], t0              \n\t"
            "sub                    %[n], %[n], t0              \n\t"
            "bnez                   %[n], LOOP%=                \n\t"

            : [n] "+&r"(size), [x] "+&r"(in), [y] "+&r"(out)
            : [vmagic_bias] "f"(SpeSigmoidConstants.vmagic_bias), [vminus_log2e] "f"(SpeSigmoidConstants.vminus_log2e),
              [vln2_hi] "f"(SpeSigmoidConstants.vln2_hi), [vln2_lo] "f"(SpeSigmoidConstants.vln2_lo),
              [vc1] "f"(SpeSigmoidConstants.vc1), [vc2] "f"(SpeSigmoidConstants.vc2),
              [vc3] "f"(SpeSigmoidConstants.vc3), [vc4] "f"(SpeSigmoidConstants.vc4),
              [vc5] "f"(SpeSigmoidConstants.vc5), [vone] "f"(SpeSigmoidConstants.vone),
              [vdenorm_cutoff] "f"(SpeSigmoidConstants.vdenorm_cutoff), [in_zp] "f"((float) in_zp),
              [out_zp] "r"(out_zp), [in_scale] "f"(in_scale), [out_scale_d] "f"(out_scale),
              [min] "r"((int16_t) MinimumValue), [max] "r"((int16_t) MaximumValue)
            : "cc", "t0", "t1", "t2", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
              "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
              "v26", "v27", "v28", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_s8s8_clip(const void * in,
                                                      void *       out,
                                                      int64_t      size,
                                                      float        in_scale,
                                                      float        out_scale,
                                                      int32_t      in_zp,
                                                      int32_t      out_zp,
                                                      float        min,
                                                      float        max,
                                                      int64_t      rows,
                                                      int64_t      in_stride,
                                                      int64_t      out_stride) {
    constexpr auto MinimumValue = static_cast<int16_t>(numeric_limits_min<int8_t>());
    constexpr auto MaximumValue = static_cast<int16_t>(numeric_limits_max<int8_t>());
    const auto *   input_base   = reinterpret_cast<const uint8_t *>(in);
    auto *         output_base  = reinterpret_cast<uint8_t *>(out);
    const int64_t  width        = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const void *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<void *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(
            //
            "mv                     t2, %[N]                    \n\t"
            "LOOP_N%=:                                          \n\t"
            "vsetvli                t0, t2, e8, m2, tu, mu      \n\t"
            "vle8.v                 v8, (%[SRC])                \n\t"
            "vwsub.vx               v0, v8, zero                \n\t"
            "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
            "vfwcvt.f.x.v           v8, v0                      \n\t"
            "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
            "vfsub.vf               v8, v8, %[in_zp]            \n\t"
            "vfmul.vf               v8, v8, %[in_scale]         \n\t"
            "vfmax.vf               v16, v8, %[minimum]         \n\t"
            "vfmin.vf               v24, v16, %[maximum]        \n\t"
            "vfmul.vf               v0, v24, %[out_scale_d]     \n\t"
            "vfcvt.x.f.v            v8, v0                      \n\t"
            "vsadd.vx               v8, v8, %[out_zp]           \n\t"
            "vsetvli                t0, t2, e16, m2, tu, mu     \n\t"
            "vnclip.wx              v0, v8, zero                \n\t"
            "vmax.vx                v0, v0, %[min]              \n\t"
            "vmin.vx                v0, v0, %[max]              \n\t"
            "vsetvli                t0, t2, e8, m1, tu, mu      \n\t"
            "vnclip.wx              v8, v0, zero                \n\t"
            "vse8.v                 v8, (%[DST])                \n\t"
            "add                    %[DST], %[DST], t0          \n\t"
            "add                    %[SRC], %[SRC], t0          \n\t"
            "sub                    t2, t2, t0                  \n\t"
            "bnez                   t2, LOOP_N%=                \n\t"

            : [SRC] "+&r"(in), [DST] "+&r"(out)
            : [N] "r"(size), [minimum] "f"(min), [maximum] "f"(max), [in_zp] "f"((float) in_zp), [out_zp] "r"(out_zp),
              [in_scale] "f"(in_scale), [out_scale_d] "f"(out_scale), [min] "r"(MinimumValue), [max] "r"(MaximumValue)
            : "cc", "t0", "t1", "t2", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
              "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
              "v26", "v27", "v28", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_s8s8_hardsigmoid(const void * in,
                                                             void *       out,
                                                             int64_t      size,
                                                             float        in_scale,
                                                             float        out_scale,
                                                             int32_t      in_zp,
                                                             int32_t      out_zp,
                                                             float        alpha,
                                                             float        beta,
                                                             int64_t      rows,
                                                             int64_t      in_stride,
                                                             int64_t      out_stride) {
    int32_t temp_min = lrintf(0.0f / out_scale + out_zp);
    int32_t temp_max = lrintf(1.0f / out_scale + out_zp);

    float         alpha_      = in_scale * alpha / out_scale;
    float         beta_       = -in_zp * alpha_ + out_zp + beta / out_scale;
    float         temp_       = 0.0f;
    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const void *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<void *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(
            //
            "mv                     t2, %[N]                    \n\t"
            "LOOP_N%=:                                          \n\t"
            "vsetvli                t0, t2, e8, m2, tu, mu      \n\t"
            "vle8.v                 v8, (%[SRC])                \n\t"
            "vwsub.vx               v0, v8, zero                \n\t"
            "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
            "vfwcvt.f.x.v           v8, v0                      \n\t"
            "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
            "vfmul.vf               v8, v8, %[alpha_]           \n\t"
            "vfadd.vf               v8, v8, %[beta_]            \n\t"
            "vfmax.vf               v16, v8, %[temp_min]        \n\t"
            "vfmin.vf               v8, v16, %[temp_max]        \n\t"
            "vsetvli                t0, t2, e16, m2, tu, mu     \n\t"
            "vfncvt.x.f.w           v0, v8                      \n\t"
            "vsetvli                t0, t2, e8, m1, tu, mu      \n\t"
            "vnclip.wx              v8, v0, zero                \n\t"
            "vse8.v                 v8, (%[DST])                \n\t"
            "add                    %[DST], %[DST], t0          \n\t"
            "add                    %[SRC], %[SRC], t0          \n\t"
            "sub                    t2, t2, t0                  \n\t"
            "bnez                   t2, LOOP_N%=                \n\t"

            : [SRC] "+&r"(in), [DST] "+&r"(out)
            : [N] "r"(size), [alpha_] "f"(alpha_), [beta_] "f"(beta_), [temp_min] "f"((float) temp_min),
              [temp_max] "f"((float) temp_max)
            : "cc", "t0", "t1", "t2", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
              "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
              "v26", "v27", "v28", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_s8s8_swish(const void * in,
                                                       void *       out,
                                                       int64_t      size,
                                                       float        in_scale,
                                                       float        out_scale,
                                                       int32_t      in_zp,
                                                       int32_t      out_zp,
                                                       float        alpha,
                                                       int64_t      rows,
                                                       int64_t      in_stride,
                                                       int64_t      out_stride) {
    constexpr auto MinimumValue = numeric_limits_min<int8_t>();
    constexpr auto MaximumValue = numeric_limits_max<int8_t>();

    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const void *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<void *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(
            //
            "LOOP%=:                                            \n\t"
            "vsetvli                t1, %[n], e8, m1, tu, mu    \n\t"
            "vle8.v                 v7, (%[x])                  \n\t"
            "add                    %[x], %[x], t1              \n\t"
            "sub                    %[n], %[n], t1              \n\t"
            "vwsub.vx               v6, v7, zero                \n\t"
            "vsetvli                t0, t1, e16, m2, tu, mu     \n\t"
            "vfwcvt.f.x.v           v4, v6                      \n\t"
            "vsetvli                t0, t1, e32, m4, tu, mu     \n\t"
            "vfsub.vf               v4, v4, %[in_zp]            \n\t"
            "vfmul.vf               v4, v4, %[in_scale]         \n\t"
            "vfmul.vf               v0, v4, %[alpha]            \n\t"
            "vfmul.vf               v4, v4, %[out_scale]        \n\t"
            "vfabs.v                v8, v0                      \n\t"
            "vfmul.vf               v16, v8, %[vminus_log2e]    \n\t"
            "vfadd.vf               v16, v16, %[vmagic_bias]    \n\t"
            "vsll.vi                v24, v16, 23                \n\t"
            "vfsub.vf               v16, v16, %[vmagic_bias]    \n\t"
            "vfmacc.vf              v8, %[vln2_hi], v16         \n\t"
            "vfmacc.vf              v8, %[vln2_lo], v8          \n\t"
            "vfmul.vf               v16, v8, %[vc5]             \n\t"
            "vfadd.vf               v16, v16, %[vc4]            \n\t"
            "vfmul.vv               v16, v8, v16                \n\t"
            "vfadd.vf               v16, v16, %[vc3]            \n\t"
            "vfmul.vv               v16, v8, v16                \n\t"
            "vfadd.vf               v16, v16, %[vc2]            \n\t"
            "vfmul.vv               v16, v8, v16                \n\t"
            "vfadd.vf               v16, v16, %[vc1]            \n\t"
            "vfmul.vv               v8, v24, v8                 \n\t"
            "vfmacc.vv              v24, v8, v16                \n\t"
            "vfadd.vf               v16, v24, %[vone]           \n\t"
            "vfrec7.v               v16, v16                    \n\t"
            "vfmul.vv               v24, v24, v16               \n\t"
            "vfabs.v                v8, v0                      \n\t"
            "vfsub.vf               v8, v8, %[vdenorm_cutoff]   \n\t"
            "vsrl.vi                v8, v8, 31                  \n\t"
            "vmul.vv                v24, v24, v8                \n\t"
            "vsrl.vi                v0, v0, 31                  \n\t"
            "vfrsub.vf              v16, v24, %[vone]           \n\t"
            "vmul.vv                v24, v24, v0                \n\t"
            "vxor.vi                v0, v0, 1                   \n\t"
            "vmul.vv                v16, v16, v0                \n\t"
            "vor.vv                 v24, v24, v16               \n\t"
            "vfmul.vv               v24, v24, v4                \n\t"
            "vfcvt.x.f.v            v24, v24                    \n\t"
            "vsadd.vx               v24, v24, %[out_zp]         \n\t"
            "vsetvli                t0, t1, e16, m2, tu, mu     \n\t"
            "vnclip.wx              v24, v24, zero              \n\t"
            "vsetvli                t0, t1, e8, m1, tu, mu      \n\t"
            "vnclip.wx              v24, v24, zero              \n\t"
            "vmax.vx                v24, v24, %[min]            \n\t"
            "vmin.vx                v24, v24, %[max]            \n\t"
            "vse8.v                 v24, (%[y])                 \n\t"
            "add                    %[y], %[y], t1              \n\t"
            "bnez                   %[n], LOOP%=                \n\t"

            : [n] "+&r"(size), [x] "+&r"(in), [y] "+&r"(out)
            : [alpha] "f"(alpha), [vmagic_bias] "f"(SpeSigmoidConstants.vmagic_bias),
              [vminus_log2e] "f"(SpeSigmoidConstants.vminus_log2e), [vln2_hi] "f"(SpeSigmoidConstants.vln2_hi),
              [vln2_lo] "f"(SpeSigmoidConstants.vln2_lo), [vc1] "f"(SpeSigmoidConstants.vc1),
              [vc2] "f"(SpeSigmoidConstants.vc2), [vc3] "f"(SpeSigmoidConstants.vc3),
              [vc4] "f"(SpeSigmoidConstants.vc4), [vc5] "f"(SpeSigmoidConstants.vc5),
              [vone] "f"(SpeSigmoidConstants.vone), [vdenorm_cutoff] "f"(SpeSigmoidConstants.vdenorm_cutoff),
              [in_zp] "f"((float) in_zp), [out_zp] "r"(out_zp), [in_scale] "f"(in_scale),
              [out_scale] "f"(1.0f / out_scale), [min] "r"(MinimumValue), [max] "r"(MaximumValue)
            : "cc", "t0", "t1", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
              "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
              "v27", "v28", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_s8s8_swish_table(const void * in,
                                                             void *       out,
                                                             int64_t      size,
                                                             float        in_scale,
                                                             float        out_scale,
                                                             int32_t      in_zp,
                                                             int32_t      out_zp,
                                                             float        alpha,
                                                             int64_t      rows,
                                                             int64_t      in_stride,
                                                             int64_t      out_stride) {
    const int64_t width = size;

    constexpr auto MinimumValue = numeric_limits_min<int8_t>();
    constexpr auto MaximumValue = numeric_limits_max<int8_t>();

    __asm__ volatile(
        //
        "vsetvli                t0, x0, e8, m1, tu, mu      \n\t"
        "vid.v                  v7                          \n\t"
        "vwsub.vx               v6, v7, zero                \n\t"
        "vsetvli                t0, x0, e16, m2, tu, mu     \n\t"
        "vfwcvt.f.x.v           v4, v6                      \n\t"
        "vsetvli                t0, x0, e32, m4, tu, mu     \n\t"
        "vfsub.vf               v4, v4, %[in_zp]            \n\t"
        "vfmul.vf               v4, v4, %[in_scale]         \n\t"
        "vfmul.vf               v0, v4, %[alpha]            \n\t"
        "vfmul.vf               v4, v4, %[out_scale]        \n\t"
        "vfabs.v                v8, v0                      \n\t"
        "vfmul.vf               v16, v8, %[vminus_log2e]    \n\t"
        "vfadd.vf               v16, v16, %[vmagic_bias]    \n\t"
        "vsll.vi                v24, v16, 23                \n\t"
        "vfsub.vf               v16, v16, %[vmagic_bias]    \n\t"
        "vfmacc.vf              v8, %[vln2_hi], v16         \n\t"
        "vfmacc.vf              v8, %[vln2_lo], v8          \n\t"
        "vfmul.vf               v16, v8, %[vc5]             \n\t"
        "vfadd.vf               v16, v16, %[vc4]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc3]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc2]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc1]            \n\t"
        "vfmul.vv               v8, v24, v8                 \n\t"
        "vfmacc.vv              v24, v8, v16                \n\t"
        "vfadd.vf               v16, v24, %[vone]           \n\t"
        "vfrec7.v               v16, v16                    \n\t"
        "vfmul.vv               v24, v24, v16               \n\t"
        "vfabs.v                v8, v0                      \n\t"
        "vfsub.vf               v8, v8, %[vdenorm_cutoff]   \n\t"
        "vsrl.vi                v8, v8, 31                  \n\t"
        "vmul.vv                v24, v24, v8                \n\t"
        "vsrl.vi                v0, v0, 31                  \n\t"
        "vfrsub.vf              v16, v24, %[vone]           \n\t"
        "vmul.vv                v24, v24, v0                \n\t"
        "vxor.vi                v0, v0, 1                   \n\t"
        "vmul.vv                v16, v16, v0                \n\t"
        "vor.vv                 v24, v24, v16               \n\t"
        "vfmul.vv               v24, v24, v4                \n\t"
        "vfcvt.x.f.v            v24, v24                    \n\t"
        "vsadd.vx               v24, v24, %[out_zp]         \n\t"
        "vsetvli                t0, x0, e16, m2, tu, mu     \n\t"
        "vnclip.wx              v24, v24, zero              \n\t"
        "vsetvli                t0, x0, e8, m1, tu, mu      \n\t"
        "vnclip.wx              v24, v24, zero              \n\t"
        "vmax.vx                v24, v24, %[min]            \n\t"
        "vmin.vx                v24, v24, %[max]            \n\t"
        "li                     t2, 128                     \n\t"
        "vsetvli                t0, x0, e8, m1, tu, mu      \n\t"
        "vmv.v.v                v29, v24                    \n\t"
        "vid.v                  v7                          \n\t"
        "vsub.vx                v8, v7, t2                  \n\t"
        "vwsub.vx               v6, v8, zero                \n\t"
        "vsetvli                t0, x0, e16, m2, tu, mu     \n\t"
        "vfwcvt.f.x.v           v4, v6                      \n\t"
        "vsetvli                t0, x0, e32, m4, tu, mu     \n\t"
        "vfsub.vf               v4, v4, %[in_zp]            \n\t"
        "vfmul.vf               v4, v4, %[in_scale]         \n\t"
        "vfmul.vf               v0, v4, %[alpha]            \n\t"
        "vfmul.vf               v4, v4, %[out_scale]        \n\t"
        "vfabs.v                v8, v0                      \n\t"
        "vfmul.vf               v16, v8, %[vminus_log2e]    \n\t"
        "vfadd.vf               v16, v16, %[vmagic_bias]    \n\t"
        "vsll.vi                v24, v16, 23                \n\t"
        "vfsub.vf               v16, v16, %[vmagic_bias]    \n\t"
        "vfmacc.vf              v8, %[vln2_hi], v16         \n\t"
        "vfmacc.vf              v8, %[vln2_lo], v8          \n\t"
        "vfmul.vf               v16, v8, %[vc5]             \n\t"
        "vfadd.vf               v16, v16, %[vc4]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc3]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc2]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc1]            \n\t"
        "vfmul.vv               v8, v24, v8                 \n\t"
        "vfmacc.vv              v24, v8, v16                \n\t"
        "vfadd.vf               v16, v24, %[vone]           \n\t"
        "vfrec7.v               v16, v16                    \n\t"
        "vfmul.vv               v24, v24, v16               \n\t"
        "vfabs.v                v8, v0                      \n\t"
        "vfsub.vf               v8, v8, %[vdenorm_cutoff]   \n\t"
        "vsrl.vi                v8, v8, 31                  \n\t"
        "vmul.vv                v24, v24, v8                \n\t"
        "vsrl.vi                v0, v0, 31                  \n\t"
        "vfrsub.vf              v16, v24, %[vone]           \n\t"
        "vmul.vv                v24, v24, v0                \n\t"
        "vxor.vi                v0, v0, 1                   \n\t"
        "vmul.vv                v16, v16, v0                \n\t"
        "vor.vv                 v24, v24, v16               \n\t"
        "vfmul.vv               v24, v24, v4                \n\t"
        "vfcvt.x.f.v            v24, v24                    \n\t"
        "vsadd.vx               v24, v24, %[out_zp]         \n\t"
        "vsetvli                t0, x0, e16, m2, tu, mu     \n\t"
        "vnclip.wx              v24, v24, zero              \n\t"
        "vsetvli                t0, x0, e8, m1, tu, mu      \n\t"
        "vnclip.wx              v24, v24, zero              \n\t"
        "vmax.vx                v24, v24, %[min]            \n\t"
        "vmin.vx                v24, v24, %[max]            \n\t"
        "vmv.v.v                v28, v24                    \n\t"

        "ROW%=: \n\t"
        "mv %[n], %[width] \n\t"
        "LOOP%=:                                            \n\t"
        "vsetvli                t1, %[n], e8, m2, tu, mu    \n\t"
        "vle8.v                 v12, (%[x])                 \n\t"
        "vadd.vx                v14, v12, t2                \n\t"
        "sub                    %[n], %[n], t1              \n\t"
        "vrgather.vv            v2, v28, v14                \n\t"
        "add                    %[x], %[x], t1              \n\t"
        "vse8.v                 v2, (%[y])                  \n\t"
        "add                    %[y], %[y], t1              \n\t"
        "bgtz                   %[n], LOOP%=                \n\t"
        "add %[x], %[x], %[in_gap] \n\t"
        "add %[y], %[y], %[out_gap] \n\t"
        "addi %[rows], %[rows], -1 \n\t"
        "bnez %[rows], ROW%= \n\t"

        : [n] "+&r"(size), [x] "+&r"(in), [y] "+&r"(out), [rows] "+&r"(rows)
        : [width] "r"(width), [in_gap] "r"(in_stride - width), [out_gap] "r"(out_stride - width), [alpha] "f"(alpha),
          [vmagic_bias] "f"(SpeSigmoidConstants.vmagic_bias), [vminus_log2e] "f"(SpeSigmoidConstants.vminus_log2e),
          [vln2_hi] "f"(SpeSigmoidConstants.vln2_hi), [vln2_lo] "f"(SpeSigmoidConstants.vln2_lo),
          [vc1] "f"(SpeSigmoidConstants.vc1), [vc2] "f"(SpeSigmoidConstants.vc2), [vc3] "f"(SpeSigmoidConstants.vc3),
          [vc4] "f"(SpeSigmoidConstants.vc4), [vc5] "f"(SpeSigmoidConstants.vc5), [vone] "f"(SpeSigmoidConstants.vone),
          [vdenorm_cutoff] "f"(SpeSigmoidConstants.vdenorm_cutoff), [in_zp] "f"((float) in_zp), [out_zp] "r"(out_zp),
          [in_scale] "f"(in_scale), [out_scale] "f"(1.0f / out_scale), [min] "r"(MinimumValue), [max] "r"(MaximumValue)
        : "cc", "t0", "t1", "t2", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_quantize_s8s8_hardswish(const int8_t * in,
                                                           int8_t *       out,
                                                           int64_t        size,
                                                           float          in_scale,
                                                           float          out_scale,
                                                           int32_t        in_zp,
                                                           int32_t        out_zp,
                                                           float          alpha,
                                                           float          beta,
                                                           int64_t        rows,
                                                           int64_t        in_stride,
                                                           int64_t        out_stride) {
    float act_min = 0.0f;
    float act_max = 1.0f / out_scale;

    // TODO 用移位代替
    float act_alpha_ = in_scale * alpha / out_scale;
    float act_beta_  = -in_zp * act_alpha_ + beta / out_scale;

    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const int8_t *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<int8_t *>(output_base + row * out_stride);
        auto size = width;
        for (size_t vl; size > 0; size -= vl, in += vl, out += vl) {
            vl                       = __riscv_vsetvl_e8m1(size);
            vint8m1_t    vec_s8      = __riscv_vle8_v_i8m1(in, vl);
            vfloat32m4_t vec_f32_src = __riscv_vfwcvt_f_x_v_f32m4(__riscv_vwcvt_x_x_v_i16m2(vec_s8, vl), vl);

            // hardsigmoid
            vfloat32m4_t vec_f32_act = __riscv_vfmul_vf_f32m4(vec_f32_src, act_alpha_, vl);
            vec_f32_act              = __riscv_vfadd_vf_f32m4(vec_f32_act, act_beta_, vl);
            vec_f32_act              = __riscv_vfmax_vf_f32m4(vec_f32_act, act_min, vl);
            vec_f32_act              = __riscv_vfmin_vf_f32m4(vec_f32_act, act_max, vl);

            // hardswish(x) = x * hardsigmoid(x)
            vfloat32m4_t vec_f32 = __riscv_vfadd_vf_f32m4(vec_f32_src, -in_zp, vl);
            vec_f32              = __riscv_vfmul_vf_f32m4(vec_f32, in_scale, vl);
            vec_f32              = __riscv_vfmul_vv_f32m4(vec_f32, vec_f32_act, vl);
            vec_f32              = __riscv_vfadd_vf_f32m4(vec_f32, static_cast<float>(out_zp), vl);
#if (__riscv_v_intrinsic > 11000)
            vint8m1_t vec_out =
                __riscv_vnclip_wx_i8m1(__riscv_vfncvt_x_f_w_i16m2(vec_f32, vl), 0, __RISCV_VXRM_RNU, vl);
#else
            vint8m1_t vec_out = __riscv_vnclip_wx_i8m1(__riscv_vfncvt_x_f_w_i16m2(vec_f32, vl), 0, vl);
#endif
            __riscv_vse8_v_i8m1(out, vec_out, vl);
        }
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_s8s8_elu(const int8_t * in,
                                                     int8_t *       out,
                                                     int64_t        size,
                                                     float          in_scale,
                                                     float          out_scale,
                                                     int32_t        in_zp,
                                                     int32_t        out_zp,
                                                     float          alpha,
                                                     int64_t        rows,
                                                     int64_t        in_stride,
                                                     int64_t        out_stride) {
    constexpr auto MinimumValue    = numeric_limits_min<int8_t>();
    constexpr auto MaximumValue    = numeric_limits_max<int8_t>();
    float          out_scale_d     = 1.0 / out_scale;
    float          LowerRange      = -103.9720840454f;
    float          UpperRange      = 88.7762626647950f;
    float          RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    float          Log2Reciprocal  = 1.44269504088896341f;
    float          Log2High        = -6.93145752e-1f;
    float          Log2Low         = -1.42860677e-6f;
    float          poly_0          = 0x1.694000p-10;
    float          poly_1          = 0x1.125edcp-7;
    float          poly_2          = 0x1.555b5ap-5;
    float          poly_3          = 0x1.555450p-3;
    float          poly_4          = 0x1.fffff6p-2;
    float          poly_56         = 0x1.000000p+0;
    int32_t        MinimumExponent = int32_t(0xC1000000);
    int32_t        MaximumExponent = int32_t(0x3F800000);

    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const int8_t *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<int8_t *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(
            //
            "mv                     t2, %[N]                    \n\t"
            "LOOP_N%=:                                          \n\t"
            "vsetvli                t0, t2, e8, m2, tu, mu      \n\t"
            "vle8.v                 v8, (%[SRC])                \n\t"
            "vwsub.vx               v0, v8, zero                \n\t"
            "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
            "vfwcvt.f.x.v           v8, v0                      \n\t"
            "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
            "vfsub.vf               v8, v8, %[in_zp]            \n\t"
            "vfmul.vf               v0, v8,%[in_scale]          \n\t"

            "vfmv.v.f               v8, %[RoundingBias]         \n\t"
            "vfmv.v.f               v24, %[poly_0]              \n\t"
            "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
            "vfmin.vf               v0, v0, %[UpperRange]       \n\t"
            "vfmacc.vf              v8, %[Log2Reciprocal], v0   \n\t"
            "vfsub.vf               v16, v8, %[RoundingBias]    \n\t"
            "vfmacc.vf              v0, %[Log2High], v16        \n\t"
            "vfmacc.vf              v0, %[Log2Low], v16         \n\t"

            "vfmv.v.f               v16, %[poly_1]              \n\t"
            "vfmadd.vv              v24, v0, v16                \n\t"
            "vfmv.v.f               v16, %[poly_2]              \n\t"
            "vfmadd.vv              v24, v0, v16                \n\t"
            "vfmv.v.f               v16, %[poly_3]              \n\t"
            "vfmadd.vv              v24, v0, v16                \n\t"
            "vfmv.v.f               v16, %[poly_4]              \n\t"
            "vfmadd.vv              v24, v0, v16                \n\t"
            "vfmv.v.f               v16, %[poly_56]             \n\t"
            "vfmadd.vv              v24, v0, v16                \n\t"

            "vsll.vi                v8, v8, 23                  \n\t"
            "vmin.vx                v16, v8, %[MaximumExponent] \n\t"
            "vmax.vx                v16, v16, %[MinimumExponent]\n\t"
            "vsub.vv                v8, v8, v16                 \n\t"
            "vadd.vx                v8, v8, %[MaximumExponent]  \n\t"
            "vadd.vx                v16, v16, %[MaximumExponent]\n\t"
            "vfmul.vv               v0, v0, v8                  \n\t"
            "vfmadd.vv              v24, v0, v8                 \n\t"
            "vfmul.vv               v24, v24, v16               \n\t"
            "vfsub.vf               v24, v24, %[poly_56]        \n\t"
            "vfmul.vf               v24, v24, %[alpha]          \n\t"

            "vmv.v.x                v8, zero                    \n\t"
            "vfcvt.f.x.v            v16, v8                     \n\t"
            "vsetvli                t0, t2, e8, m2, tu, mu      \n\t"
            "vle8.v                 v8, (%[SRC])                \n\t"
            "vwsub.vx               v0, v8, zero                \n\t"
            "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
            "vfwcvt.f.x.v           v8, v0                      \n\t"
            "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
            "vfsub.vf               v8, v8, %[in_zp]            \n\t"
            "vfmul.vf               v8, v8,%[in_scale]          \n\t"

            "vmflt.vv               v0, v8, v16                 \n\t"
            "vmerge.vvm             v16, v8, v24, v0            \n\t"

            "vfmul.vf               v16, v16, %[out_scale_d]    \n\t"
            "vfcvt.x.f.v            v24, v16                    \n\t"
            "vsadd.vx               v24, v24, %[out_zp]         \n\t"
            "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
            "vnclip.wx              v8, v24, zero               \n\t"
            "vmax.vx                v8, v8, %[min]              \n\t"
            "vmin.vx                v8, v8, %[max]              \n\t"
            "vsetvli                t0, t2, e8, m2, tu, mu      \n\t"
            "vnclip.wx              v0, v8, zero                \n\t"

            "vse8.v                 v0, (%[DST])                \n\t"
            "add                    %[SRC], %[SRC], t0          \n\t"
            "add                    %[DST], %[DST], t0          \n\t"
            "sub                    t2, t2, t0                  \n\t"
            "bnez                   t2, LOOP_N%=                \n\t"

            : [SRC] "+&r"(in), [DST] "+&r"(out)
            : [N] "r"(size), [LowerRange] "f"(LowerRange), [UpperRange] "f"(UpperRange),
              [RoundingBias] "f"(RoundingBias), [Log2Reciprocal] "f"(Log2Reciprocal), [Log2High] "f"(Log2High),
              [Log2Low] "f"(Log2Low), [MaximumExponent] "r"(MaximumExponent), [MinimumExponent] "r"(MinimumExponent),
              [poly_0] "f"(poly_0), [poly_1] "f"(poly_1), [poly_2] "f"(poly_2), [poly_3] "f"(poly_3),
              [poly_4] "f"(poly_4), [poly_56] "f"(poly_56), [alpha] "f"(alpha), [in_zp] "f"((float) in_zp),
              [out_zp] "r"(out_zp), [in_scale] "f"(in_scale), [out_scale_d] "f"(out_scale_d),
              [min] "r"((int16_t) MinimumValue), [max] "r"((int16_t) MaximumValue)
            : "cc", "t2", "t0", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
              "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
              "v27", "v28", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_s8s8_gelutanh(const int8_t * in,
                                                          int8_t *       out,
                                                          int64_t        size,
                                                          float          in_scale,
                                                          float          out_scale,
                                                          int32_t        in_zp,
                                                          int32_t        out_zp,
                                                          int64_t        rows,
                                                          int64_t        in_stride,
                                                          int64_t        out_stride) {
    int8_t output_min = numeric_limits_min<int8_t>();
    int8_t output_max = numeric_limits_max<int8_t>();
    float  tmp_min    = (output_min - out_zp) * out_scale;
    float  tmp_max    = (output_max - out_zp) * out_scale;

    float alpha_13        = SpeGeluTanhConstants.alpha_13;
    float alpha_11        = SpeGeluTanhConstants.alpha_11;
    float alpha_9         = SpeGeluTanhConstants.alpha_9;
    float alpha_7         = SpeGeluTanhConstants.alpha_7;
    float alpha_5         = SpeGeluTanhConstants.alpha_5;
    float alpha_3         = SpeGeluTanhConstants.alpha_3;
    float alpha_1         = SpeGeluTanhConstants.alpha_1;
    float beta_6          = SpeGeluTanhConstants.beta_6;
    float beta_4          = SpeGeluTanhConstants.beta_4;
    float beta_2          = SpeGeluTanhConstants.beta_2;
    float beta_0          = SpeGeluTanhConstants.beta_0;
    float GELU_COEF_A     = SpeGeluTanhConstants.GELU_COEF_A;
    float GELU_QUICK_COEF = SpeGeluTanhConstants.GELU_QUICK_COEF;
    float SQRT_2_OVER_PI  = SpeGeluTanhConstants.SQRT_2_OVER_PI;

    float re_out_scale = 1.0f / out_scale;
    float in_zp_f      = (float) in_zp;
    float out_zp_f     = (float) out_zp;

    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const int8_t *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<int8_t *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(
            "mv                     t2, %[N]                         \n\t"
            "LOOP_N%=:                                               \n\t"
            "vsetvli                t0, t2, e32, m4, tu, mu          \n\t"

            "vsetvli                t1, t0, e8,  m1, tu, mu          \n\t"
            "vle8.v                 v0, (%[SRC])                     \n\t"

            "vsetvli                t1, t0, e32, m4, tu, mu          \n\t"
            "vsext.vf4              v4, v0                           \n\t"
            "vfcvt.f.x.v            v8, v4                           \n\t"

            "vfsub.vf               v8, v8, %[in_zp_f]               \n\t"
            "vfmul.vf               v8, v8, %[in_scale]              \n\t"

            "vfmul.vv               v12, v8, v8                      \n\t"
            "vfmul.vf               v12, v12, %[gelu_coef_a]         \n\t"
            "vfadd.vf               v12, v12, %[one_f]               \n\t"
            "vfmul.vv               v12, v12, v8                     \n\t"
            "vfmul.vf               v12, v12, %[sqrt_2_over_pi]      \n\t"
            "vfmax.vf               v12, v12, %[neg_nine]            \n\t"
            "vfmin.vf               v12, v12, %[pos_nine]            \n\t"

            "vfmul.vv               v16, v12, v12                    \n\t"

            "vfmv.v.f               v20, %[alpha_13]                 \n\t"
            "vfmv.v.f               v28, %[alpha_11]                 \n\t"
            "vfmadd.vv              v20, v16, v28                    \n\t"
            "vfmv.v.f               v28, %[alpha_9]                  \n\t"
            "vfmadd.vv              v20, v16, v28                    \n\t"
            "vfmv.v.f               v28, %[alpha_7]                  \n\t"
            "vfmadd.vv              v20, v16, v28                    \n\t"
            "vfmv.v.f               v28, %[alpha_5]                  \n\t"
            "vfmadd.vv              v20, v16, v28                    \n\t"
            "vfmv.v.f               v28, %[alpha_3]                  \n\t"
            "vfmadd.vv              v20, v16, v28                    \n\t"
            "vfmv.v.f               v28, %[alpha_1]                  \n\t"
            "vfmadd.vv              v20, v16, v28                    \n\t"
            "vfmul.vv               v20, v20, v12                    \n\t"

            "vfmv.v.f               v24, %[beta_6]                   \n\t"
            "vfmv.v.f               v28, %[beta_4]                   \n\t"
            "vfmadd.vv              v24, v16, v28                    \n\t"
            "vfmv.v.f               v28, %[beta_2]                   \n\t"
            "vfmadd.vv              v24, v16, v28                    \n\t"
            "vfmv.v.f               v28, %[beta_0]                   \n\t"
            "vfmadd.vv              v24, v16, v28                    \n\t"

            "vfdiv.vv               v20, v20, v24                    \n\t"
            "vfadd.vf               v20, v20, %[one_f]               \n\t"
            "vfmul.vv               v20, v20, v8                     \n\t"
            "vfmul.vf               v20, v20, %[half_f]              \n\t"

            "vfmax.vf               v20, v20, %[tmp_min]             \n\t"
            "vfmin.vf               v20, v20, %[tmp_max]             \n\t"

            "vfmul.vf               v20, v20, %[re_out_scale]        \n\t"
            "vfadd.vf               v20, v20, %[out_zp_f]            \n\t"

            "vsetvli                t1, t0, e16, m2, tu, mu          \n\t"
            "vfncvt.x.f.w           v0, v20                          \n\t"

            "csrr                   t3, vxrm                         \n\t"
            "li                     t4, 1                            \n\t"
            "csrw                   vxrm, t4                         \n\t"

            "vsetvli                t1, t0, e8,  m1, tu, mu          \n\t"
            "vnclip.wi              v0, v0, 0                        \n\t"

            "csrw                   vxrm, t3                         \n\t"

            "vse8.v                 v0, (%[DST])                     \n\t"

            "sub                    t2, t2, t0                       \n\t"
            "add                    %[SRC], %[SRC], t0               \n\t"
            "add                    %[DST], %[DST], t0               \n\t"
            "bnez                   t2, LOOP_N%=                     \n\t"

            : [SRC] "+&r"(in), [DST] "+&r"(out)
            : [N] "r"(size), [in_scale] "f"(in_scale), [re_out_scale] "f"(re_out_scale), [in_zp_f] "f"(in_zp_f),
              [out_zp_f] "f"(out_zp_f), [tmp_min] "f"(tmp_min), [tmp_max] "f"(tmp_max), [alpha_13] "f"(alpha_13),
              [alpha_11] "f"(alpha_11), [alpha_9] "f"(alpha_9), [alpha_7] "f"(alpha_7), [alpha_5] "f"(alpha_5),
              [alpha_3] "f"(alpha_3), [alpha_1] "f"(alpha_1), [beta_6] "f"(beta_6), [beta_4] "f"(beta_4),
              [beta_2] "f"(beta_2), [beta_0] "f"(beta_0), [gelu_coef_a] "f"(GELU_COEF_A),
              [sqrt_2_over_pi] "f"(SQRT_2_OVER_PI), [one_f] "f"(1.0f), [half_f] "f"(0.5f), [neg_nine] "f"(-9.0f),
              [pos_nine] "f"(9.0f)
            : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "v0", "v4", "v8", "v12", "v16", "v20", "v24", "v28", "v1",
              "v2", "v3", "v5", "v6", "v7", "v9", "v10", "v11", "v13", "v14", "v15", "v17", "v18", "v19", "v21", "v22",
              "v23", "v25", "v26", "v27", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_s8s8_gelutanh_table(const void * in,
                                                                void *       out,
                                                                int64_t      size,
                                                                float        in_scale,
                                                                float        out_scale,
                                                                int32_t      in_zp,
                                                                int32_t      out_zp,
                                                                int64_t      rows,
                                                                int64_t      in_stride,
                                                                int64_t      out_stride) {
    const int64_t width      = size;
    const int64_t geometry[] = { width, in_stride - width, out_stride - width, rows };

    int8_t output_min = numeric_limits_min<int8_t>();
    int8_t output_max = numeric_limits_max<int8_t>();
    float  tmp_min    = (output_min - out_zp) * out_scale;
    float  tmp_max    = (output_max - out_zp) * out_scale;

    float alpha_13        = SpeGeluTanhConstants.alpha_13;
    float alpha_11        = SpeGeluTanhConstants.alpha_11;
    float alpha_9         = SpeGeluTanhConstants.alpha_9;
    float alpha_7         = SpeGeluTanhConstants.alpha_7;
    float alpha_5         = SpeGeluTanhConstants.alpha_5;
    float alpha_3         = SpeGeluTanhConstants.alpha_3;
    float alpha_1         = SpeGeluTanhConstants.alpha_1;
    float beta_6          = SpeGeluTanhConstants.beta_6;
    float beta_4          = SpeGeluTanhConstants.beta_4;
    float beta_2          = SpeGeluTanhConstants.beta_2;
    float beta_0          = SpeGeluTanhConstants.beta_0;
    float GELU_COEF_A     = SpeGeluTanhConstants.GELU_COEF_A;
    float GELU_QUICK_COEF = SpeGeluTanhConstants.GELU_QUICK_COEF;
    float SQRT_2_OVER_PI  = SpeGeluTanhConstants.SQRT_2_OVER_PI;

    float re_out_scale = 1.0f / out_scale;
    float in_zp_f      = (float) in_zp;
    float out_zp_f     = (float) out_zp;

    __asm__ volatile(
        "vsetvli                t0, zero, e8, m1, tu, mu         \n\t"
        "vid.v                  v7                               \n\t"
        "vwsub.vx               v6, v7, zero                     \n\t"
        "vsetvli                t0, zero, e16, m2, tu, mu        \n\t"
        "vfwcvt.f.x.v           v4, v6                           \n\t"
        "vsetvli                t0, zero, e32, m4, tu, mu        \n\t"
        "vfsub.vf               v0, v4, %[in_zp_f]               \n\t"
        "vfmul.vf               v0, v0, %[in_scale]              \n\t"

        "vfmul.vv               v4, v0, v0                       \n\t"
        "vfmul.vf               v4, v4, %[gelu_coef_a]           \n\t"
        "vfadd.vf               v4, v4, %[one_f]                 \n\t"
        "vfmul.vv               v4, v4, v0                       \n\t"
        "vfmul.vf               v4, v4, %[sqrt_2_over_pi]        \n\t"
        "vfmax.vf               v4, v4, %[neg_nine]              \n\t"
        "vfmin.vf               v4, v4, %[pos_nine]              \n\t"

        "vfmul.vv               v8, v4, v4                       \n\t"

        "vfmv.v.f               v12, %[alpha_13]                 \n\t"
        "vfmv.v.f               v24, %[alpha_11]                 \n\t"
        "vfmadd.vv              v12, v8, v24                     \n\t"
        "vfmv.v.f               v24, %[alpha_9]                  \n\t"
        "vfmadd.vv              v12, v8, v24                     \n\t"
        "vfmv.v.f               v24, %[alpha_7]                  \n\t"
        "vfmadd.vv              v12, v8, v24                     \n\t"
        "vfmv.v.f               v24, %[alpha_5]                  \n\t"
        "vfmadd.vv              v12, v8, v24                     \n\t"
        "vfmv.v.f               v24, %[alpha_3]                  \n\t"
        "vfmadd.vv              v12, v8, v24                     \n\t"
        "vfmv.v.f               v24, %[alpha_1]                  \n\t"
        "vfmadd.vv              v12, v8, v24                     \n\t"
        "vfmul.vv               v12, v12, v4                     \n\t"

        "vfmv.v.f               v16, %[beta_6]                   \n\t"
        "vfmv.v.f               v24, %[beta_4]                   \n\t"
        "vfmadd.vv              v16, v8, v24                     \n\t"
        "vfmv.v.f               v24, %[beta_2]                   \n\t"
        "vfmadd.vv              v16, v8, v24                     \n\t"
        "vfmv.v.f               v24, %[beta_0]                   \n\t"
        "vfmadd.vv              v16, v8, v24                     \n\t"

        "vfdiv.vv               v20, v12, v16                    \n\t"
        "vfadd.vf               v20, v20, %[one_f]               \n\t"
        "vfmul.vv               v20, v20, v0                     \n\t"
        "vfmul.vf               v20, v20, %[half_f]              \n\t"

        "vfmax.vf               v20, v20, %[tmp_min]             \n\t"
        "vfmin.vf               v20, v20, %[tmp_max]             \n\t"

        "vfmul.vf               v20, v20, %[re_out_scale]        \n\t"
        "vfadd.vf               v20, v20, %[out_zp_f]            \n\t"

        "vsetvli                t0, x0, e16, m2, tu, mu          \n\t"
        "vfncvt.x.f.w           v0, v20                          \n\t"

        "csrr                   t3, vxrm                         \n\t"
        "li                     t4, 1                            \n\t"
        "csrw                   vxrm, t4                         \n\t"

        "vsetvli                t0, x0, e8, m1, tu, mu           \n\t"
        "vnclip.wi              v0, v0, 0                        \n\t"

        "csrw                   vxrm, t3                         \n\t"

        "li                     t2, 128                          \n\t"
        "vmv.v.v                v29, v0                          \n\t"

        "vid.v                  v7                               \n\t"
        "vsub.vx                v6, v7, t2                       \n\t"
        "vwsub.vx               v8, v6, zero                     \n\t"
        "vsetvli                t0, x0, e16, m2, tu, mu          \n\t"
        "vfwcvt.f.x.v           v4, v8                           \n\t"
        "vsetvli                t0, x0, e32, m4, tu, mu          \n\t"
        "vfsub.vf               v0, v4, %[in_zp_f]               \n\t"
        "vfmul.vf               v0, v0, %[in_scale]              \n\t"

        "vfmul.vv               v4, v0, v0                       \n\t"
        "vfmul.vf               v4, v4, %[gelu_coef_a]           \n\t"
        "vfadd.vf               v4, v4, %[one_f]                 \n\t"
        "vfmul.vv               v4, v4, v0                       \n\t"
        "vfmul.vf               v4, v4, %[sqrt_2_over_pi]        \n\t"
        "vfmax.vf               v4, v4, %[neg_nine]              \n\t"
        "vfmin.vf               v4, v4, %[pos_nine]              \n\t"

        "vfmul.vv               v8, v4, v4                       \n\t"

        "vfmv.v.f               v12, %[alpha_13]                 \n\t"
        "vfmv.v.f               v24, %[alpha_11]                 \n\t"
        "vfmadd.vv              v12, v8, v24                     \n\t"
        "vfmv.v.f               v24, %[alpha_9]                  \n\t"
        "vfmadd.vv              v12, v8, v24                     \n\t"
        "vfmv.v.f               v24, %[alpha_7]                  \n\t"
        "vfmadd.vv              v12, v8, v24                     \n\t"
        "vfmv.v.f               v24, %[alpha_5]                  \n\t"
        "vfmadd.vv              v12, v8, v24                     \n\t"
        "vfmv.v.f               v24, %[alpha_3]                  \n\t"
        "vfmadd.vv              v12, v8, v24                     \n\t"
        "vfmv.v.f               v24, %[alpha_1]                  \n\t"
        "vfmadd.vv              v12, v8, v24                     \n\t"
        "vfmul.vv               v12, v12, v4                     \n\t"

        "vfmv.v.f               v16, %[beta_6]                   \n\t"
        "vfmv.v.f               v24, %[beta_4]                   \n\t"
        "vfmadd.vv              v16, v8, v24                     \n\t"
        "vfmv.v.f               v24, %[beta_2]                   \n\t"
        "vfmadd.vv              v16, v8, v24                     \n\t"
        "vfmv.v.f               v24, %[beta_0]                   \n\t"
        "vfmadd.vv              v16, v8, v24                     \n\t"

        "vfdiv.vv               v20, v12, v16                    \n\t"
        "vfadd.vf               v20, v20, %[one_f]               \n\t"
        "vfmul.vv               v20, v20, v0                     \n\t"
        "vfmul.vf               v20, v20, %[half_f]              \n\t"

        "vfmax.vf               v20, v20, %[tmp_min]             \n\t"
        "vfmin.vf               v20, v20, %[tmp_max]             \n\t"

        "vfmul.vf               v20, v20, %[re_out_scale]        \n\t"
        "vfadd.vf               v20, v20, %[out_zp_f]            \n\t"

        "vsetvli                t0, x0, e16, m2, tu, mu          \n\t"
        "vfncvt.x.f.w           v0, v20                          \n\t"

        "csrr                   t3, vxrm                         \n\t"
        "li                     t4, 1                            \n\t"
        "csrw                   vxrm, t4                         \n\t"

        "vsetvli                t0, x0, e8, m1, tu, mu           \n\t"
        "vnclip.wi              v0, v0, 0                        \n\t"

        "csrw                   vxrm, t3                         \n\t"

        "vmv.v.v                v28, v0                          \n\t"

        "ld t6, 24(%[geometry]) \n\t"
        "ROW%=: \n\t"
        "ld %[n], 0(%[geometry]) \n\t"
        "LOOP%=:                                                 \n\t"
        "vsetvli                t1, %[n], e8, m2, tu, mu         \n\t"
        "vle8.v                 v12, (%[x])                      \n\t"
        "vadd.vx                v14, v12, t2                     \n\t"
        "sub                    %[n], %[n], t1                   \n\t"
        "vrgather.vv            v2, v28, v14                     \n\t"
        "add                    %[x], %[x], t1                   \n\t"
        "vse8.v                 v2, (%[y])                       \n\t"
        "add                    %[y], %[y], t1                   \n\t"
        "bgtz                   %[n], LOOP%=                     \n\t"
        "ld t5, 8(%[geometry]) \n\t"
        "add %[x], %[x], t5 \n\t"
        "ld t5, 16(%[geometry]) \n\t"
        "add %[y], %[y], t5 \n\t"
        "addi t6, t6, -1 \n\t"
        "bnez t6, ROW%= \n\t"

        : [n] "+&r"(size), [x] "+&r"(in), [y] "+&r"(out)
        : [geometry] "r"(geometry), [in_scale] "f"(in_scale), [re_out_scale] "f"(re_out_scale), [in_zp_f] "f"(in_zp_f),
          [out_zp_f] "f"(out_zp_f), [tmp_min] "f"(tmp_min), [tmp_max] "f"(tmp_max), [alpha_13] "f"(alpha_13),
          [alpha_11] "f"(alpha_11), [alpha_9] "f"(alpha_9), [alpha_7] "f"(alpha_7), [alpha_5] "f"(alpha_5),
          [alpha_3] "f"(alpha_3), [alpha_1] "f"(alpha_1), [beta_6] "f"(beta_6), [beta_4] "f"(beta_4),
          [beta_2] "f"(beta_2), [beta_0] "f"(beta_0), [gelu_coef_a] "f"(GELU_COEF_A),
          [sqrt_2_over_pi] "f"(SQRT_2_OVER_PI), [one_f] "f"(1.0f), [half_f] "f"(0.5f), [neg_nine] "f"(-9.0f),
          [pos_nine] "f"(9.0f)
        : "cc", "t5", "t6", "memory", "t0", "t1", "t2", "t3", "t4", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_quantize_s8s8_geluerf(const int8_t * in,
                                                         int8_t *       out,
                                                         int64_t        size,
                                                         float          in_scale,
                                                         float          out_scale,
                                                         int32_t        in_zp,
                                                         int32_t        out_zp,
                                                         int64_t        rows,
                                                         int64_t        in_stride,
                                                         int64_t        out_stride) {
    constexpr int16_t MinimumValue = static_cast<int16_t>(numeric_limits_min<int8_t>());
    constexpr int16_t MaximumValue = static_cast<int16_t>(numeric_limits_max<int8_t>());

    const float  out_scale_d = 1.0f / out_scale;
    const float  sqrt2_recip = 1.0f / std::sqrt(2.0f);
    const float  half        = 0.5f;
    const float  one         = 1.0f;
    const float  neg_one     = -1.0f;
    const float  in_zp_f     = static_cast<float>(in_zp);
    const float  out_zp_f    = static_cast<float>(out_zp);
    const size_t const_127   = 127;

    const void * pConst = &SpeErfConstants_RVV;

    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const int8_t *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<int8_t *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(

            "mv                     t2, %[N]                        \n\t"
            "mv                     t3, %[SRC]                      \n\t"
            "mv                     t4, %[DST]                      \n\t"
            "mv                     t5, %[PCONST]                   \n\t"

            "fmv.s                  fs0, %[in_scale]                \n\t"
            "fmv.s                  fs1, %[out_scale_d]             \n\t"
            "fmv.s                  fs2, %[in_zp_f]                 \n\t"
            "fmv.s                  fs3, %[out_zp_f]                \n\t"
            "fmv.s                  fs4, %[sqrt2_recip]             \n\t"
            "fmv.s                  fs5, %[half]                    \n\t"
            "fmv.s                  fs6, %[neg_one]                 \n\t"
            "fmv.s                  fs7, %[one]                     \n\t"

            "flw                    fs8, 64(t5)                     \n\t"
            "flw                    fs9, 4(t5)                      \n\t"
            "flw                    fs10, 0(t5)                     \n\t"
            "flw                    fs11, 68(t5)                    \n\t"

            ".align 4                                               \n\t"
            "LPST%=:                                                \n\t"
            "beqz                   t2, LPND%=                      \n\t"

            "vsetvli                t0, t2, e8,  m1, tu, mu         \n\t"
            "vle8.v                 v0, (t3)                        \n\t"

            "flw                    ft0, 8(t5)                      \n\t"
            "flw                    ft1, 12(t5)                     \n\t"
            "vwsub.vx               v4, v0, zero                    \n\t"
            "flw                    ft2, 16(t5)                     \n\t"
            "flw                    ft3, 20(t5)                     \n\t"

            "vsetvli                t0, t2, e16, m2, tu, mu         \n\t"
            "vfwcvt.f.x.v           v8, v4                          \n\t"

            "flw                    ft4, 24(t5)                     \n\t"
            "flw                    ft5, 28(t5)                     \n\t"
            "flw                    ft6, 36(t5)                     \n\t"
            "flw                    ft7, 40(t5)                     \n\t"

            "vsetvli                t0, t2, e32, m4, tu, mu         \n\t"
            "vfsub.vf               v8, v8, fs2                     \n\t"
            "vfmul.vf               v4, v8, fs0                     \n\t"

            "vfmul.vf               v8, v4, fs4                     \n\t"
            "vfmul.vf               v4, v4, fs5                     \n\t"

            "vfmv.v.f               v28, fs8                        \n\t"
            "vand.vv                v24, v8, v28                    \n\t"

            "vfabs.v                v12, v8                         \n\t"
            "vfmul.vv               v16, v12, v12                   \n\t"

            "vfmv.v.f               v20, ft0                        \n\t"
            "vfmv.v.f               v28, ft1                        \n\t"
            "vfmadd.vv              v20, v16, v28                   \n\t"

            "vfmv.v.f               v28, ft2                        \n\t"
            "vfmadd.vv              v20, v16, v28                   \n\t"

            "vfmv.v.f               v28, ft3                        \n\t"
            "vfmadd.vv              v20, v16, v28                   \n\t"

            "vfmv.v.f               v28, ft4                        \n\t"
            "vfmadd.vv              v20, v16, v28                   \n\t"

            "vfmv.v.f               v28, ft5                        \n\t"
            "vfmadd.vv              v20, v16, v28                   \n\t"

            "vfmadd.vv              v20, v12, v12                   \n\t"

            "vmfgt.vf               v0, v12, fs9                    \n\t"
            "vfmin.vf               v12, v12, fs10                  \n\t"

            "flw                    ft0, 44(t5)                     \n\t"
            "flw                    ft1, 48(t5)                     \n\t"
            "flw                    ft2, 52(t5)                     \n\t"
            "flw                    ft3, 56(t5)                     \n\t"
            "flw                    ft4, 60(t5)                     \n\t"

            "vfmv.v.f               v16, ft6                        \n\t"
            "vfmv.v.f               v28, ft7                        \n\t"
            "vfmadd.vv              v16, v12, v28                   \n\t"

            "vfmv.v.f               v28, ft0                        \n\t"
            "vfmadd.vv              v16, v12, v28                   \n\t"

            "vfmv.v.f               v28, ft1                        \n\t"
            "vfmadd.vv              v16, v12, v28                   \n\t"

            "vfmv.v.f               v28, ft2                        \n\t"
            "vfmadd.vv              v16, v12, v28                   \n\t"

            "vfmv.v.f               v28, ft3                        \n\t"
            "vfmadd.vv              v16, v12, v28                   \n\t"

            "vfmv.v.f               v28, ft4                        \n\t"
            "vfmadd.vv              v16, v12, v28                   \n\t"

            "vfmadd.vv              v16, v12, v12                   \n\t"

            "vfmul.vf               v16, v16, fs6                   \n\t"

            "flw                    ft0, 76(t5)                     \n\t"
            "flw                    ft1, 80(t5)                     \n\t"
            "flw                    ft2, 120(t5)                    \n\t"
            "flw                    ft3, 84(t5)                     \n\t"
            "flw                    ft4, 88(t5)                     \n\t"

            "vfmax.vf               v16, v16, ft0                   \n\t"

            "vfmv.v.f               v8, ft1                         \n\t"
            "vfmv.v.f               v28, ft2                        \n\t"
            "vfmadd.vv              v8, v16, v28                    \n\t"
            "vfsub.vv               v8, v8, v28                     \n\t"

            "flw                    ft5, 92(t5)                     \n\t"
            "flw                    ft6, 96(t5)                     \n\t"
            "flw                    ft7, 100(t5)                    \n\t"

            "vfmv.v.f               v12, ft3                        \n\t"
            "vfmul.vv               v12, v8, v12                    \n\t"
            "vfadd.vv               v12, v16, v12                   \n\t"

            "vfmv.v.f               v28, ft4                        \n\t"
            "vfmul.vv               v28, v8, v28                    \n\t"
            "vfadd.vv               v12, v12, v28                   \n\t"

            "flw                    ft0, 104(t5)                    \n\t"
            "flw                    ft1, 108(t5)                    \n\t"
            "flw                    ft2, 112(t5)                    \n\t"
            "flw                    ft3, 116(t5)                    \n\t"

            "vfmv.v.f               v16, ft5                        \n\t"
            "vfmv.v.f               v28, ft6                        \n\t"
            "vfmadd.vv              v16, v12, v28                   \n\t"

            "vfmv.v.f               v28, ft7                        \n\t"
            "vfmadd.vv              v16, v12, v28                   \n\t"

            "vfmv.v.f               v28, ft0                        \n\t"
            "vfmadd.vv              v16, v12, v28                   \n\t"

            "vfmv.v.f               v28, ft1                        \n\t"
            "vfmadd.vv              v16, v12, v28                   \n\t"

            "vfmv.v.f               v28, ft2                        \n\t"
            "vfmadd.vv              v16, v12, v28                   \n\t"

            "vfmv.v.f               v28, ft3                        \n\t"
            "vfmadd.vv              v16, v12, v28                   \n\t"

            "vfcvt.x.f.v            v12, v8                         \n\t"
            "vadd.vx                v12, v12, %[c127]               \n\t"
            "vsll.vi                v12, v12, 23                    \n\t"
            "vfmul.vv               v16, v16, v12                   \n\t"

            "vfrsub.vf              v16, v16, fs11                  \n\t"

            "vmerge.vvm             v16, v20, v16, v0               \n\t"

            "vor.vv                 v16, v16, v24                   \n\t"

            "vfadd.vf               v16, v16, fs7                   \n\t"
            "vfmul.vv               v16, v16, v4                    \n\t"

            "vfmul.vf               v16, v16, fs1                   \n\t"
            "vfadd.vf               v16, v16, fs3                   \n\t"

            "vsetvli                t0, t2, e16, m2, tu, mu         \n\t"
            "vfncvt.x.f.w           v4, v16                         \n\t"

            "vsetvli                t0, t2, e8,  m1, tu, mu         \n\t"
            "vnclip.wx              v0, v4, zero                    \n\t"
            "vse8.v                 v0, (t4)                        \n\t"

            "add                    t3, t3, t0                      \n\t"
            "add                    t4, t4, t0                      \n\t"
            "sub                    t2, t2, t0                      \n\t"
            "j                      LPST%=                          \n\t"

            "LPND%=:                                                \n\t"
            :
            : [SRC] "r"(in), [DST] "r"(out), [N] "r"(size), [PCONST] "r"(pConst), [in_scale] "f"(in_scale),
              [out_scale_d] "f"(out_scale_d), [in_zp_f] "f"(in_zp_f), [out_zp_f] "f"(out_zp_f),
              [sqrt2_recip] "f"(sqrt2_recip), [half] "f"(half), [neg_one] "f"(neg_one), [one] "f"(one),
              [c127] "r"(const_127)
            : "cc", "memory", "t0", "t2", "t3", "t4", "t5", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7",
              "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7", "fs8", "fs9", "fs10", "fs11", "v0", "v4", "v8",
              "v12", "v16", "v20", "v24", "v28", "v1", "v2", "v3", "v5", "v6", "v7", "v9", "v10", "v11", "v13", "v14",
              "v15", "v17", "v18", "v19", "v21", "v22", "v23", "v25", "v26", "v27", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_s8s8_geluerf_table(const int8_t * in,
                                                               int8_t *       out,
                                                               int64_t        size,
                                                               float          in_scale,
                                                               float          out_scale,
                                                               int32_t        in_zp,
                                                               int32_t        out_zp,
                                                               int64_t        rows,
                                                               int64_t        in_stride,
                                                               int64_t        out_stride) {
    const int64_t width = size;

    constexpr int16_t MinimumValue = static_cast<int16_t>(numeric_limits_min<int8_t>());
    constexpr int16_t MaximumValue = static_cast<int16_t>(numeric_limits_max<int8_t>());

    const float  out_scale_d = 1.0f / out_scale;
    const float  sqrt2_recip = 1.0f / std::sqrt(2.0f);
    const float  half        = 0.5f;
    const float  one         = 1.0f;
    const float  neg_one     = -1.0f;
    const float  in_zp_f     = static_cast<float>(in_zp);
    const float  out_zp_f    = static_cast<float>(out_zp);
    const size_t const_127   = 127;

    const void * pConst = &SpeErfConstants_RVV;

    __asm__ volatile(

        "mv                     t2, %[N]                        \n\t"
        "mv                     t3, %[SRC]                      \n\t"
        "mv                     t4, %[DST]                      \n\t"
        "mv                     t5, %[PCONST]                   \n\t"

        "fmv.s                  fs0, %[in_scale]                \n\t"
        "fmv.s                  fs1, %[out_scale_d]             \n\t"
        "fmv.s                  fs2, %[in_zp_f]                 \n\t"
        "fmv.s                  fs3, %[out_zp_f]                \n\t"
        "fmv.s                  fs4, %[sqrt2_recip]             \n\t"
        "fmv.s                  fs5, %[half]                    \n\t"
        "fmv.s                  fs6, %[neg_one]                 \n\t"
        "fmv.s                  fs7, %[one]                     \n\t"

        "flw                    fs8, 64(t5)                     \n\t"
        "flw                    fs9, 4(t5)                      \n\t"
        "flw                    fs10, 0(t5)                     \n\t"
        "flw                    fs11, 68(t5)                    \n\t"

        "li                     t1, 128                         \n\t"

        "vsetvli                t0, x0, e8,  m1, tu, mu         \n\t"
        "vid.v                  v0                              \n\t"

        "flw                    ft0, 8(t5)                      \n\t"
        "flw                    ft1, 12(t5)                     \n\t"
        "vwsub.vx               v4, v0, zero                    \n\t"
        "flw                    ft2, 16(t5)                     \n\t"
        "flw                    ft3, 20(t5)                     \n\t"

        "vsetvli                t0, x0, e16, m2, tu, mu         \n\t"
        "vfwcvt.f.x.v           v8, v4                          \n\t"

        "flw                    ft4, 24(t5)                     \n\t"
        "flw                    ft5, 28(t5)                     \n\t"
        "flw                    ft6, 36(t5)                     \n\t"
        "flw                    ft7, 40(t5)                     \n\t"

        "vsetvli                t0, x0, e32, m4, tu, mu         \n\t"
        "vfsub.vf               v8, v8, fs2                     \n\t"
        "vfmul.vf               v4, v8, fs0                     \n\t"

        "vfmul.vf               v8, v4, fs4                     \n\t"
        "vfmul.vf               v4, v4, fs5                     \n\t"

        "vfmv.v.f               v24, fs8                        \n\t"
        "vand.vv                v24, v8, v24                    \n\t"

        "vfabs.v                v12, v8                         \n\t"
        "vfmul.vv               v16, v12, v12                   \n\t"

        "vfmv.v.f               v20, ft0                        \n\t"
        "vfmv.v.f               v0, ft1                         \n\t"
        "vfmadd.vv              v20, v16, v0                    \n\t"

        "vfmv.v.f               v0, ft2                         \n\t"
        "vfmadd.vv              v20, v16, v0                    \n\t"

        "vfmv.v.f               v0, ft3                         \n\t"
        "vfmadd.vv              v20, v16, v0                    \n\t"

        "vfmv.v.f               v0, ft4                         \n\t"
        "vfmadd.vv              v20, v16, v0                    \n\t"

        "vfmv.v.f               v0, ft5                         \n\t"
        "vfmadd.vv              v20, v16, v0                    \n\t"

        "vfmadd.vv              v20, v12, v12                   \n\t"

        "vmfgt.vf               v0, v12, fs9                    \n\t"
        "vfmin.vf               v12, v12, fs10                  \n\t"

        "flw                    ft0, 44(t5)                     \n\t"
        "flw                    ft1, 48(t5)                     \n\t"
        "flw                    ft2, 52(t5)                     \n\t"
        "flw                    ft3, 56(t5)                     \n\t"
        "flw                    ft4, 60(t5)                     \n\t"

        "vfmv.v.f               v16, ft6                        \n\t"
        "vfmv.v.f               v8, ft7                         \n\t"
        "vfmadd.vv              v16, v12, v8                    \n\t"

        "vfmv.v.f               v8, ft0                         \n\t"
        "vfmadd.vv              v16, v12, v8                    \n\t"

        "vfmv.v.f               v8, ft1                         \n\t"
        "vfmadd.vv              v16, v12, v8                    \n\t"

        "vfmv.v.f               v8, ft2                         \n\t"
        "vfmadd.vv              v16, v12, v8                    \n\t"

        "vfmv.v.f               v8, ft3                         \n\t"
        "vfmadd.vv              v16, v12, v8                    \n\t"

        "vfmv.v.f               v8, ft4                         \n\t"
        "vfmadd.vv              v16, v12, v8                    \n\t"

        "vfmadd.vv              v16, v12, v12                   \n\t"

        "vfmul.vf               v16, v16, fs6                   \n\t"

        "flw                    ft0, 76(t5)                     \n\t"
        "flw                    ft1, 80(t5)                     \n\t"
        "flw                    ft2, 120(t5)                    \n\t"
        "flw                    ft3, 84(t5)                     \n\t"
        "flw                    ft4, 88(t5)                     \n\t"

        "vfmax.vf               v16, v16, ft0                   \n\t"

        "vfmv.v.f               v8, ft1                         \n\t"
        "vfmv.v.f               v12, ft2                        \n\t"
        "vfmadd.vv              v8, v16, v12                    \n\t"
        "vfsub.vv               v8, v8, v12                     \n\t"

        "flw                    ft5, 92(t5)                     \n\t"
        "flw                    ft6, 96(t5)                     \n\t"
        "flw                    ft7, 100(t5)                    \n\t"

        "vfmul.vf               v12, v8, ft3                    \n\t"
        "vfadd.vv               v12, v16, v12                   \n\t"
        "vfmul.vf               v16, v8, ft4                    \n\t"
        "vfadd.vv               v12, v12, v16                   \n\t"

        "flw                    ft0, 104(t5)                    \n\t"
        "flw                    ft1, 108(t5)                    \n\t"
        "flw                    ft2, 112(t5)                    \n\t"
        "flw                    ft3, 116(t5)                    \n\t"

        "vfmv.v.f               v16, ft5                        \n\t"
        "vfmul.vv               v16, v16, v12                   \n\t"
        "vfadd.vf               v16, v16, ft6                   \n\t"

        "vfmul.vv               v16, v16, v12                   \n\t"
        "vfadd.vf               v16, v16, ft7                   \n\t"

        "vfmul.vv               v16, v16, v12                   \n\t"
        "vfadd.vf               v16, v16, ft0                   \n\t"

        "vfmul.vv               v16, v16, v12                   \n\t"
        "vfadd.vf               v16, v16, ft1                   \n\t"

        "vfmul.vv               v16, v16, v12                   \n\t"
        "vfadd.vf               v16, v16, ft2                   \n\t"

        "vfmul.vv               v16, v16, v12                   \n\t"
        "vfadd.vf               v16, v16, ft3                   \n\t"

        "vfcvt.x.f.v            v12, v8                         \n\t"
        "vadd.vx                v12, v12, %[c127]               \n\t"
        "vsll.vi                v12, v12, 23                    \n\t"
        "vfmul.vv               v16, v16, v12                   \n\t"

        "vfrsub.vf              v16, v16, fs11                  \n\t"

        "vmerge.vvm             v16, v20, v16, v0               \n\t"

        "vor.vv                 v16, v16, v24                   \n\t"

        "vfadd.vf               v16, v16, fs7                   \n\t"
        "vfmul.vv               v16, v16, v4                    \n\t"

        "vfmul.vf               v16, v16, fs1                   \n\t"
        "vfadd.vf               v16, v16, fs3                   \n\t"

        "vsetvli                t0, x0, e16, m2, tu, mu         \n\t"
        "vfncvt.x.f.w           v4, v16                         \n\t"

        "vsetvli                t0, x0, e8,  m1, tu, mu         \n\t"
        "vnclip.wx              v29, v4, zero                   \n\t"

        "vsetvli                t0, x0, e8, m1, ta, ma          \n\t"
        "vid.v                  v8                              \n\t"
        "vsub.vx                v0, v8, t1                      \n\t"

        "flw                    ft0, 8(t5)                      \n\t"
        "flw                    ft1, 12(t5)                     \n\t"
        "vwsub.vx               v4, v0, zero                    \n\t"
        "flw                    ft2, 16(t5)                     \n\t"
        "flw                    ft3, 20(t5)                     \n\t"

        "vsetvli                t0, x0, e16, m2, tu, mu         \n\t"
        "vfwcvt.f.x.v           v8, v4                          \n\t"

        "flw                    ft4, 24(t5)                     \n\t"
        "flw                    ft5, 28(t5)                     \n\t"
        "flw                    ft6, 36(t5)                     \n\t"
        "flw                    ft7, 40(t5)                     \n\t"

        "vsetvli                t0, x0, e32, m4, tu, mu         \n\t"
        "vfsub.vf               v8, v8, fs2                     \n\t"
        "vfmul.vf               v4, v8, fs0                     \n\t"

        "vfmul.vf               v8, v4, fs4                     \n\t"
        "vfmul.vf               v4, v4, fs5                     \n\t"

        "vfmv.v.f               v24, fs8                        \n\t"
        "vand.vv                v24, v8, v24                    \n\t"

        "vfabs.v                v12, v8                         \n\t"
        "vfmul.vv               v16, v12, v12                   \n\t"

        "vfmv.v.f               v20, ft0                        \n\t"
        "vfmv.v.f               v0, ft1                         \n\t"
        "vfmadd.vv              v20, v16, v0                    \n\t"

        "vfmv.v.f               v0, ft2                         \n\t"
        "vfmadd.vv              v20, v16, v0                    \n\t"

        "vfmv.v.f               v0, ft3                         \n\t"
        "vfmadd.vv              v20, v16, v0                    \n\t"

        "vfmv.v.f               v0, ft4                         \n\t"
        "vfmadd.vv              v20, v16, v0                    \n\t"

        "vfmv.v.f               v0, ft5                         \n\t"
        "vfmadd.vv              v20, v16, v0                    \n\t"

        "vfmadd.vv              v20, v12, v12                   \n\t"

        "vmfgt.vf               v0, v12, fs9                    \n\t"
        "vfmin.vf               v12, v12, fs10                  \n\t"

        "flw                    ft0, 44(t5)                     \n\t"
        "flw                    ft1, 48(t5)                     \n\t"
        "flw                    ft2, 52(t5)                     \n\t"
        "flw                    ft3, 56(t5)                     \n\t"
        "flw                    ft4, 60(t5)                     \n\t"

        "vfmv.v.f               v16, ft6                        \n\t"
        "vfmv.v.f               v8, ft7                         \n\t"
        "vfmadd.vv              v16, v12, v8                    \n\t"

        "vfmv.v.f               v8, ft0                         \n\t"
        "vfmadd.vv              v16, v12, v8                    \n\t"

        "vfmv.v.f               v8, ft1                         \n\t"
        "vfmadd.vv              v16, v12, v8                    \n\t"

        "vfmv.v.f               v8, ft2                         \n\t"
        "vfmadd.vv              v16, v12, v8                    \n\t"

        "vfmv.v.f               v8, ft3                         \n\t"
        "vfmadd.vv              v16, v12, v8                    \n\t"

        "vfmv.v.f               v8, ft4                         \n\t"
        "vfmadd.vv              v16, v12, v8                    \n\t"
        "vfmadd.vv              v16, v12, v12                   \n\t"

        "vfmul.vf               v16, v16, fs6                   \n\t"
        "flw                    ft0, 76(t5)                     \n\t"
        "flw                    ft1, 80(t5)                     \n\t"
        "flw                    ft2, 120(t5)                    \n\t"
        "flw                    ft3, 84(t5)                     \n\t"
        "flw                    ft4, 88(t5)                     \n\t"

        "vfmax.vf               v16, v16, ft0                   \n\t"

        "vfmv.v.f               v8, ft1                         \n\t"
        "vfmv.v.f               v12, ft2                        \n\t"
        "vfmadd.vv              v8, v16, v12                    \n\t"
        "vfsub.vv               v8, v8, v12                     \n\t"

        "flw                    ft5, 92(t5)                     \n\t"
        "flw                    ft6, 96(t5)                     \n\t"
        "flw                    ft7, 100(t5)                    \n\t"

        "vfmul.vf               v12, v8, ft3                    \n\t"
        "vfadd.vv               v12, v16, v12                   \n\t"
        "vfmul.vf               v16, v8, ft4                    \n\t"
        "vfadd.vv               v12, v12, v16                   \n\t"

        "flw                    ft0, 104(t5)                    \n\t"
        "flw                    ft1, 108(t5)                    \n\t"
        "flw                    ft2, 112(t5)                    \n\t"
        "flw                    ft3, 116(t5)                    \n\t"

        "vfmv.v.f               v16, ft5                        \n\t"
        "vfmul.vv               v16, v16, v12                   \n\t"
        "vfadd.vf               v16, v16, ft6                   \n\t"

        "vfmul.vv               v16, v16, v12                   \n\t"
        "vfadd.vf               v16, v16, ft7                   \n\t"

        "vfmul.vv               v16, v16, v12                   \n\t"
        "vfadd.vf               v16, v16, ft0                   \n\t"

        "vfmul.vv               v16, v16, v12                   \n\t"
        "vfadd.vf               v16, v16, ft1                   \n\t"

        "vfmul.vv               v16, v16, v12                   \n\t"
        "vfadd.vf               v16, v16, ft2                   \n\t"

        "vfmul.vv               v16, v16, v12                   \n\t"
        "vfadd.vf               v16, v16, ft3                   \n\t"

        "vfcvt.x.f.v            v12, v8                         \n\t"
        "vadd.vx                v12, v12, %[c127]               \n\t"
        "vsll.vi                v12, v12, 23                    \n\t"
        "vfmul.vv               v16, v16, v12                   \n\t"
        "vfrsub.vf              v16, v16, fs11                  \n\t"
        "vmerge.vvm             v16, v20, v16, v0               \n\t"
        "vor.vv                 v16, v16, v24                   \n\t"

        "vfadd.vf               v16, v16, fs7                   \n\t"
        "vfmul.vv               v16, v16, v4                    \n\t"

        "vfmul.vf               v16, v16, fs1                   \n\t"
        "vfadd.vf               v16, v16, fs3                   \n\t"

        "vsetvli                t0, x0, e16, m2, tu, mu         \n\t"
        "vfncvt.x.f.w           v4, v16                         \n\t"

        "vsetvli                t0, x0, e8,  m1, tu, mu         \n\t"
        "vnclip.wx              v28, v4, zero                   \n\t"

        "mv                     t2, %[N]                        \n\t"
        "mv                     t3, %[SRC]                      \n\t"
        "mv                     t4, %[DST]                      \n\t"

        "ROW%=: \n\t"
        "mv t2, %[N] \n\t"
        "LOOP%=:                                                \n\t"
        "vsetvli                t0, t2, e8, m2, tu, mu          \n\t"
        "vle8.v                 v12, (t3)                       \n\t"
        "vadd.vx                v14, v12, t1                    \n\t"
        "vrgather.vv            v2, v28, v14                    \n\t"
        "vse8.v                 v2, (t4)                        \n\t"
        "sub                    t2, t2, t0                      \n\t"
        "add                    t3, t3, t0                      \n\t"
        "add                    t4, t4, t0                      \n\t"
        "bgtz                   t2, LOOP%=                      \n\t"
        "add t3, t3, %[in_gap] \n\t"
        "add t4, t4, %[out_gap] \n\t"
        "addi %[rows], %[rows], -1 \n\t"
        "bnez %[rows], ROW%= \n\t"

        : [rows] "+&r"(rows)
        : [in_gap] "r"(in_stride - width), [out_gap] "r"(out_stride - width), [SRC] "r"(in), [DST] "r"(out),
          [N] "r"(size), [PCONST] "r"(pConst), [in_scale] "f"(in_scale), [out_scale_d] "f"(out_scale_d),
          [in_zp_f] "f"(in_zp_f), [out_zp_f] "f"(out_zp_f), [sqrt2_recip] "f"(sqrt2_recip), [half] "f"(half),
          [neg_one] "f"(neg_one), [one] "f"(one), [c127] "r"(const_127)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7",
          "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7", "fs8", "fs9", "fs10", "fs11", "v0", "v2", "v4", "v8",
          "v12", "v14", "v16", "v20", "v24", "v28", "v29", "v1", "v3", "v5", "v6", "v7", "v9", "v10", "v11", "v13",
          "v15", "v17", "v18", "v19", "v21", "v22", "v23", "v25", "v26", "v27", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_quantize_u8u8_relu(const void * in,
                                                      void *       out,
                                                      int64_t      size,
                                                      float        in_scale,
                                                      float        out_scale,
                                                      int32_t      in_zp,
                                                      int32_t      out_zp,
                                                      int64_t      rows,
                                                      int64_t      in_stride,
                                                      int64_t      out_stride) {
    constexpr auto MinimumValue = numeric_limits_min<uint8_t>();
    constexpr auto MaximumValue = numeric_limits_max<uint8_t>();

    float         out_scale_d = 1.0 / out_scale;
    float         minimum     = 0.0;
    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const void *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<void *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(
            //
            "mv                     t2, %[N]                    \n\t"
            "LOOP_N%=:                                          \n\t"
            "vsetvli                t0, t2, e8, m2, tu, mu      \n\t"
            "vle8.v                 v4, (%[SRC])                \n\t"
            "vwsubu.vx              v0, v4, zero                \n\t"
            "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
            "vfwcvt.f.xu.v          v8, v0                      \n\t"
            "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
            "vfsub.vf               v8, v8, %[in_zp]            \n\t"
            "vfmul.vf               v8, v8,%[in_scale]          \n\t"

            "vfmax.vf               v16, v8, %[minimum]         \n\t"
            "vfmul.vf               v16, v16, %[out_scale_d]    \n\t"
            "vfadd.vf               v16, v16, %[out_zp]         \n\t"
            "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
            "vfncvt.xu.f.w          v8, v16                     \n\t"
            "vmaxu.vx               v8, v8, %[min]              \n\t"
            "vminu.vx               v8, v8, %[max]              \n\t"
            "vsetvli                t0, t2, e8, m2, tu, mu      \n\t"
            "vnclipu.wx             v0, v8, zero                \n\t"

            "vse8.v                 v0, (%[DST])                \n\t"
            "add                    %[DST], %[DST], t0          \n\t"
            "add                    %[SRC], %[SRC], t0          \n\t"
            "sub                    t2, t2, t0                  \n\t"
            "bnez                   t2, LOOP_N%=                \n\t"

            : [SRC] "+&r"(in), [DST] "+&r"(out)
            : [N] "r"(size), [minimum] "f"(minimum), [in_zp] "f"((float) in_zp), [out_zp] "f"((float) out_zp),
              [in_scale] "f"(in_scale), [out_scale_d] "f"(out_scale_d), [min] "r"((uint16_t) MinimumValue),
              [max] "r"((uint16_t) MaximumValue)
            : "cc", "t0", "t1", "t2", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
              "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
              "v26", "v27", "v28", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_u8u8_leakyrelu(const void * in,
                                                           void *       out,
                                                           int64_t      size,
                                                           float        in_scale,
                                                           float        out_scale,
                                                           int32_t      in_zp,
                                                           int32_t      out_zp,
                                                           float        alpha,
                                                           int64_t      rows,
                                                           int64_t      in_stride,
                                                           int64_t      out_stride) {
    constexpr auto MinimumValue = numeric_limits_min<uint8_t>();
    constexpr auto MaximumValue = numeric_limits_max<uint8_t>();

    const float   relu_min    = 0.0f;
    // max(0, x) + a * min(0, x)
    float         out_scale_d = 1.0 / out_scale;
    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const void *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<void *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(
            //
            "LOOP%=:                                            \n\t"
            "vsetvli                t0, %[n], e8, m1, tu, mu    \n\t"
            "vle8.v                 v4, (%[x])                  \n\t"
            "add                    %[x], %[x],  t0             \n\t"
            "vwsubu.vx              v0, v4, zero                \n\t"
            "vsetvli                t0, %[n], e16, m2, tu, mu   \n\t"
            "vfwcvt.f.x.v           v8, v0                      \n\t"
            "vsetvli                t0, %[n], e32, m4, tu, mu   \n\t"
            "vfsub.vf               v8, v8, %[in_zp]            \n\t"
            "vfmul.vf               v8, v8, %[in_scale]         \n\t"

            "vmfge.vf               v0, v8, %[relu_min]         \n\t"
            "vfmul.vf               v16, v8, %[relu_alpha]      \n\t"
            "vmerge.vvm             v16, v16,  v8, v0           \n\t"

            "vfmul.vf               v0, v16, %[out_scale_d]     \n\t"
            "vfadd.vf               v0, v0, %[out_zp]           \n\t"
            "vsetvli                t0, %[n], e16, m2, tu, mu   \n\t"
            "vfncvt.xu.f.w          v8, v0                      \n\t"
            "vmaxu.vx               v0, v8, %[min]              \n\t"
            "vminu.vx               v0, v0, %[max]              \n\t"
            "vsetvli                t0, %[n], e8, m1, tu, mu    \n\t"
            "vnclipu.wx             v8, v0, zero                \n\t"
            "vse8.v                 v8,   (%[y])                \n\t"
            "add                    %[y], %[y],  t0             \n\t"
            "sub                    %[n], %[n],  t0             \n\t"
            "bnez                   %[n], LOOP%=                \n\t"
            : [n] "+&r"(size), [x] "+&r"(in), [y] "+&r"(out)
            : [relu_min] "f"(relu_min), [relu_alpha] "f"(alpha), [in_zp] "f"((float) in_zp),
              [out_zp] "f"((float) out_zp), [in_scale] "f"(in_scale), [out_scale_d] "f"(out_scale_d),
              [min] "r"((uint16_t) MinimumValue), [max] "r"((uint16_t) MaximumValue)
            : "cc", "t0", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
              "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_u8u8_tanh(const void * in,
                                                      void *       out,
                                                      int64_t      size,
                                                      float        in_scale,
                                                      float        out_scale,
                                                      int32_t      in_zp,
                                                      int32_t      out_zp,
                                                      int64_t      rows,
                                                      int64_t      in_stride,
                                                      int64_t      out_stride) {
    const uint16_t MinimumValue = static_cast<uint16_t>(numeric_limits_min<uint8_t>());  // -
        // static_cast<uint16_t>(out_zero_point);
    const uint16_t MaximumValue = static_cast<uint16_t>(numeric_limits_max<uint8_t>());  // -
        // static_cast<uint16_t>(out_zero_point);

    float         out_scale_d = 1.0 / out_scale;
    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const void *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<void *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(
            //
            "mv                     t3, %[LEN]                  \n\t"
            "mv                     s1, %[SRC]                  \n\t"
            "mv                     s2, %[DST]                  \n\t"

            ".align 4                                           \n\t"
            "_TANH_LEN_LPST%=:                                  \n\t"

            "vsetvli                t0, t3, e8, m2, tu, mu      \n\t"
            "vle8.v                 v12, (s1)                   \n\t"
            "vwsubu.vx              v8, v12, zero               \n\t"
            "vsetvli                t0, t3, e16, m4, tu, mu     \n\t"
            "vfwcvt.f.xu.v          v16, v8                     \n\t"
            "vsetvli                t0, t3, e32, m8, tu, mu     \n\t"
            "vfsub.vf               v16, v16, %[in_zp]          \n\t"
            "vfmul.vf               v0, v16, %[in_scale]        \n\t"

            "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
            "vfmin.vf               v0, v0, %[UpperRange]       \n\t"

            "vfmul.vv               v8, v0, v0                  \n\t"

            "vfmv.v.f               v16, %[alpha_13]            \n\t"
            "vfmv.v.f               v24, %[alpha_11]            \n\t"
            "vfmadd.vv              v16, v8, v24                \n\t"
            "vfmv.v.f               v24, %[alpha_9]             \n\t"
            "vfmadd.vv              v16, v8, v24                \n\t"
            "vfmv.v.f               v24, %[alpha_7]             \n\t"
            "vfmadd.vv              v16, v8, v24                \n\t"
            "vfmv.v.f               v24, %[alpha_5]             \n\t"
            "vfmadd.vv              v16, v8, v24                \n\t"
            "vfmv.v.f               v24, %[alpha_3]             \n\t"
            "vfmadd.vv              v16, v8, v24                \n\t"
            "vfmv.v.f               v24, %[alpha_1]             \n\t"
            "vfmadd.vv              v16, v8, v24                \n\t"
            "vfmul.vv               v16, v16, v0                \n\t"  // p = v16

            "vfmv.v.f               v0, %[beta_6]               \n\t"
            "vfmv.v.f               v24, %[beta_4]              \n\t"
            "vfmadd.vv              v0, v8, v24                 \n\t"
            "vfmv.v.f               v24, %[beta_2]              \n\t"
            "vfmadd.vv              v0, v8, v24                 \n\t"
            "vfmv.v.f               v24, %[beta_0]              \n\t"
            "vfmadd.vv              v0, v8, v24                 \n\t"

            // Softmax in ep has a div routine which might be better
            "vfdiv.vv               v16, v16, v0                \n\t"  // v16=v16/v0

            "vfmul.vf               v16, v16, %[out_scale_d]    \n\t"
            "vfadd.vf               v16, v16, %[out_zp]         \n\t"
            "vsetvli                t0, t3, e16, m4, tu, mu     \n\t"
            "vfncvt.xu.f.w          v8, v16                     \n\t"
            "vmaxu.vx               v8, v8, %[min]              \n\t"
            "vminu.vx               v8, v8, %[max]              \n\t"
            "vsetvli                t0, t3, e8, m2, tu, mu      \n\t"
            "vnclipu.wx             v0, v8, zero                \n\t"
            "vse8.v                 v0, (s2)                    \n\t"

            "sub                    t3, t3, t0                  \n\t"
            "add                    s1, s1, t0                  \n\t"
            "add                    s2, s2, t0                  \n\t"
            "bgtz                   t3, _TANH_LEN_LPST%=        \n\t"

            "_TANH_LEN_LPND%=:                                  \n\t"

            :
            : [SRC] "r"(in), [DST] "r"(out), [LEN] "r"(size), [LowerRange] "f"(SpeTanhConstants_RVV.LowerRange),
              [UpperRange] "f"(SpeTanhConstants_RVV.UpperRange), [alpha_13] "f"(SpeTanhConstants_RVV.alpha_13),
              [alpha_11] "f"(SpeTanhConstants_RVV.alpha_11), [alpha_9] "f"(SpeTanhConstants_RVV.alpha_9),
              [alpha_7] "f"(SpeTanhConstants_RVV.alpha_7), [alpha_5] "f"(SpeTanhConstants_RVV.alpha_5),
              [alpha_3] "f"(SpeTanhConstants_RVV.alpha_3), [alpha_1] "f"(SpeTanhConstants_RVV.alpha_1),
              [beta_6] "f"(SpeTanhConstants_RVV.beta_6), [beta_4] "f"(SpeTanhConstants_RVV.beta_4),
              [beta_2] "f"(SpeTanhConstants_RVV.beta_2), [beta_0] "f"(SpeTanhConstants_RVV.beta_0),
              [in_zp] "f"((float) in_zp), [out_zp] "f"((float) out_zp), [in_scale] "f"(in_scale),
              [out_scale_d] "f"(out_scale_d), [min] "r"((uint16_t) MinimumValue), [max] "r"((uint16_t) MaximumValue)
            : "cc", "s1", "s2", "t0", "t3", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
              "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
              "v26", "v27", "v28", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_u8u8_sigmoid(const void * in,
                                                         void *       out,
                                                         int64_t      size,
                                                         float        in_scale,
                                                         float        out_scale,
                                                         int32_t      in_zp,
                                                         int32_t      out_zp,
                                                         int64_t      rows,
                                                         int64_t      in_stride,
                                                         int64_t      out_stride) {
    const uint16_t MinimumValue =
        static_cast<uint16_t>(numeric_limits_min<uint8_t>());  // - static_cast<uint16_t>(out_zero_point);
    const uint16_t MaximumValue =
        static_cast<uint16_t>(numeric_limits_max<uint8_t>());  // - static_cast<uint16_t>(out_zero_point);

    float         out_scale_d = 1.0 / out_scale;
    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const void *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<void *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(
            //
            "LOOP%=:                                            \n\t"
            "vsetvli                t0, %[n], e8, m2, tu, mu    \n\t"
            "vle8.v                 v12, (%[x])                 \n\t"
            "vwsubu.vx              v8, v12, zero               \n\t"
            "vsetvli                t0, %[n], e16, m4, tu, mu   \n\t"
            "vfwcvt.f.x.v           v16, v8                     \n\t"
            "vsetvli                t0, %[n], e32, m8, tu, mu   \n\t"
            "vfsub.vf               v16, v16, %[in_zp]          \n\t"
            "vfmul.vf               v0, v16, %[in_scale]        \n\t"

            "vfabs.v                v8, v0                      \n\t"
            "vfmul.vf               v16, v8, %[vminus_log2e]    \n\t"
            "vfadd.vf               v16, v16, %[vmagic_bias]    \n\t"
            "vsll.vi                v24, v16, 23                \n\t"
            "vfsub.vf               v16, v16, %[vmagic_bias]    \n\t"
            "vfmacc.vf              v8, %[vln2_hi], v16         \n\t"
            "vfmacc.vf              v8, %[vln2_lo], v8          \n\t"
            "vfmul.vf               v16, v8, %[vc5]             \n\t"
            "vfadd.vf               v16, v16, %[vc4]            \n\t"
            "vfmul.vv               v16, v8, v16                \n\t"
            "vfadd.vf               v16, v16, %[vc3]            \n\t"
            "vfmul.vv               v16, v8, v16                \n\t"
            "vfadd.vf               v16, v16, %[vc2]            \n\t"
            "vfmul.vv               v16, v8, v16                \n\t"
            "vfadd.vf               v16, v16, %[vc1]            \n\t"
            "vfmul.vv               v8, v24, v8                 \n\t"
            "vfmacc.vv              v24, v8, v16                \n\t"
            "vfadd.vf               v16, v24, %[vone]           \n\t"
            "vfrec7.v               v16, v16                    \n\t"
            "vfmul.vv               v24, v24, v16               \n\t"
            "vfabs.v                v8, v0                      \n\t"
            "vmfeq.vv               v0, v0, v8                  \n\t"
            "vfsub.vf               v8, v8, %[vdenorm_cutoff]   \n\t"
            "vsrl.vi                v8, v8, 31                  \n\t"
            "vmul.vv                v24, v24, v8                \n\t"
            "vfrsub.vf              v24, v24, %[vone], v0.t     \n\t"

            "vfmul.vf               v16, v24, %[out_scale_d]    \n\t"
            "vfadd.vf               v16, v16, %[out_zp]         \n\t"
            "vsetvli                t0, %[n], e16, m4, tu, mu   \n\t"
            "vfncvt.xu.f.w          v8, v16                     \n\t"
            "vmaxu.vx               v8, v8, %[min]              \n\t"
            "vminu.vx               v8, v8, %[max]              \n\t"
            "vsetvli                t0, %[n], e8, m2, tu, mu    \n\t"
            "vnclipu.wx             v0, v8, zero                \n\t"

            "vse8.v                 v0, (%[y])                  \n\t"
            "add                    %[y], %[y], t0              \n\t"
            "add                    %[x], %[x], t0              \n\t"
            "sub                    %[n], %[n], t0              \n\t"
            "bnez                   %[n], LOOP%=                \n\t"

            : [n] "+&r"(size), [x] "+&r"(in), [y] "+&r"(out)
            : [vmagic_bias] "f"(SpeSigmoidConstants.vmagic_bias), [vminus_log2e] "f"(SpeSigmoidConstants.vminus_log2e),
              [vln2_hi] "f"(SpeSigmoidConstants.vln2_hi), [vln2_lo] "f"(SpeSigmoidConstants.vln2_lo),
              [vc1] "f"(SpeSigmoidConstants.vc1), [vc2] "f"(SpeSigmoidConstants.vc2),
              [vc3] "f"(SpeSigmoidConstants.vc3), [vc4] "f"(SpeSigmoidConstants.vc4),
              [vc5] "f"(SpeSigmoidConstants.vc5), [vone] "f"(SpeSigmoidConstants.vone),
              [vdenorm_cutoff] "f"(SpeSigmoidConstants.vdenorm_cutoff), [in_zp] "f"((float) in_zp),
              [out_zp] "f"((float) out_zp), [in_scale] "f"(in_scale), [out_scale_d] "f"(out_scale_d),
              [min] "r"((uint16_t) MinimumValue), [max] "r"((uint16_t) MaximumValue)
            : "cc", "t0", "t1", "t2", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
              "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
              "v26", "v27", "v28", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_u8u8_clip(const void * in,
                                                      void *       out,
                                                      int64_t      size,
                                                      float        in_scale,
                                                      float        out_scale,
                                                      int32_t      in_zp,
                                                      int32_t      out_zp,
                                                      float        min,
                                                      float        max,
                                                      int64_t      rows,
                                                      int64_t      in_stride,
                                                      int64_t      out_stride) {
    constexpr auto MinimumValue = static_cast<int16_t>(numeric_limits_min<uint8_t>());
    constexpr auto MaximumValue = static_cast<int16_t>(numeric_limits_max<uint8_t>());

    float         out_scale_d = 1.0 / out_scale;
    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const void *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<void *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(
            //
            "mv                     t2, %[N]                    \n\t"
            "LOOP_N%=:                                          \n\t"
            "vsetvli                t0, t2, e8, m2, tu, mu      \n\t"
            "vle8.v                 v8, (%[SRC])                \n\t"
            "vwsubu.vx              v0, v8, zero                \n\t"
            "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
            "vfwcvt.f.x.v           v8, v0                      \n\t"

            "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
            "vfsub.vf               v8, v8, %[in_zp]            \n\t"
            "vfmul.vf               v8, v8, %[in_scale]         \n\t"
            "vfmax.vf               v16, v8, %[minimum]         \n\t"
            "vfmin.vf               v24, v16, %[maximum]        \n\t"

            "vfmul.vf               v0, v24, %[out_scale_d]     \n\t"
            "vfadd.vf               v0, v0, %[out_zp]           \n\t"
            "vsetvli                t0, t2, e16, m2, tu, mu     \n\t"
            "vfncvt.x.f.w           v8, v0                      \n\t"
            "vmax.vx                v0, v8, %[min]              \n\t"
            "vmin.vx                v0, v0, %[max]              \n\t"
            "vsetvli                t0, t2, e8, m1, tu, mu      \n\t"
            "vnclipu.wx             v8, v0, zero                \n\t"
            "vse8.v                 v8, (%[DST])                \n\t"
            "add                    %[DST], %[DST], t0          \n\t"
            "add                    %[SRC], %[SRC], t0          \n\t"
            "sub                    t2, t2, t0                  \n\t"
            "bnez                   t2, LOOP_N%=                \n\t"

            : [SRC] "+&r"(in), [DST] "+&r"(out)
            : [N] "r"(size), [minimum] "f"(min), [maximum] "f"(max), [in_zp] "f"((float) in_zp),
              [out_zp] "f"((float) out_zp), [in_scale] "f"(in_scale), [out_scale_d] "f"(out_scale_d),
              [min] "r"((uint16_t) MinimumValue), [max] "r"((uint16_t) MaximumValue)
            : "cc", "t0", "t1", "t2", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
              "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
              "v26", "v27", "v28", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_u8u8_hardsigmoid(const void * in,
                                                             void *       out,
                                                             int64_t      size,
                                                             float        in_scale,
                                                             float        out_scale,
                                                             int32_t      in_zp,
                                                             int32_t      out_zp,
                                                             float        alpha,
                                                             float        beta,
                                                             int64_t      rows,
                                                             int64_t      in_stride,
                                                             int64_t      out_stride) {
    float temp_min = lrintf(0.0f / out_scale + out_zp);
    float temp_max = lrintf(1.0f / out_scale + out_zp);

    float         alpha_      = in_scale * alpha / out_scale;
    float         beta_       = -in_zp * alpha_ + out_zp + beta / out_scale;
    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const void *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<void *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(
            //
            "mv                     t2, %[N]                    \n\t"
            "LOOP_N%=:                                          \n\t"
            "vsetvli                t0, t2, e8, m2, tu, mu      \n\t"
            "vle8.v                 v8, (%[SRC])                \n\t"
            "vwsubu.vx              v0, v8, zero                \n\t"
            "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
            "vfwcvt.f.xu.v          v8, v0                      \n\t"

            "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
            "vfmul.vf               v8, v8, %[alpha_]           \n\t"
            "vfadd.vf               v8, v8, %[beta_]            \n\t"

            "vfmax.vf               v16, v8, %[temp_min]        \n\t"
            "vfmin.vf               v8, v16, %[temp_max]        \n\t"

            "vsetvli                t0, t2, e16, m2, tu, mu     \n\t"
            "vfncvt.xu.f.w          v0, v8                      \n\t"
            "vsetvli                t0, t2, e8, m1, tu, mu      \n\t"
            "vnclipu.wx             v8, v0, zero                \n\t"
            "vse8.v                 v8, (%[DST])                \n\t"
            "add                    %[DST], %[DST], t0          \n\t"
            "add                    %[SRC], %[SRC], t0          \n\t"
            "sub                    t2, t2, t0                  \n\t"
            "bnez                   t2, LOOP_N%=                \n\t"

            : [SRC] "+&r"(in), [DST] "+&r"(out)
            : [N] "r"(size), [alpha_] "f"(alpha_), [beta_] "f"(beta_), [temp_min] "f"((float) temp_min),
              [temp_max] "f"((float) temp_max)
            : "cc", "t0", "t1", "t2", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
              "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
              "v26", "v27", "v28", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_u8u8_swish(const void * in,
                                                       void *       out,
                                                       int64_t      size,
                                                       float        in_scale,
                                                       float        out_scale,
                                                       int32_t      in_zp,
                                                       int32_t      out_zp,
                                                       float        alpha,
                                                       int64_t      rows,
                                                       int64_t      in_stride,
                                                       int64_t      out_stride) {
    constexpr auto MinimumValue = numeric_limits_min<uint8_t>();
    constexpr auto MaximumValue = numeric_limits_max<uint8_t>();

    float         d_out_scale = 1.0 / out_scale;
    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const void *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<void *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(
            //
            "LOOP%=:                                            \n\t"
            "vsetvli                t1, zero, e32, m1, tu, mu   \n\t"
            "vmv.v.i                v12, 0                      \n\t"
            "vsetvli                t0, %[n], e8, mf4, tu, mu   \n\t"
            "sub                    %[n], %[n], t0              \n\t"

            "vle8.v                 v0, (%[x])                  \n\t"
            "add                    %[x], %[x], t0              \n\t"

            "vwsubu.vx              v8, v0, zero                \n\t"
            "vsetvli                t1, t0, e16, mf2, tu, mu    \n\t"

            "vwsubu.vx              v0, v8, zero                \n\t"
            "vsetvli                t1, t0, e32, m1, tu, mu     \n\t"

            "vfmv.v.f               v20, %[b0]                  \n\t"
            "vfmv.v.f               v21, %[a1]                  \n\t"
            "vfmv.v.f               v22, %[b2]                  \n\t"
            "vfmv.v.f               v23, %[a3]                  \n\t"
            "vfmv.v.f               v24, %[b4]                  \n\t"
            "vfmv.v.f               v25, %[a5]                  \n\t"
            "vfmv.v.f               v26, %[b6]                  \n\t"
            "vfmv.v.f               v27, %[a7]                  \n\t"
            "vfmv.v.f               v28, %[b8]                  \n\t"

            "vsub.vx                v0, v0, %[in_zp]            \n\t"
            "vfcvt.f.x.v            v0, v0                      \n\t"
            "vfmul.vf               v0, v0, %[in_scale]         \n\t"

            "vfmul.vf               v1, v0, %[alpha]            \n\t"

            "vfmax.vf               v1, v1, %[lr]               \n\t"
            "vfmin.vf               v1, v1, %[ur]               \n\t"  // v

            "vfmul.vv               v4, v1, v1                  \n\t"  // sq

            "vmv.v.v                v8, v4                      \n\t"
            "vfmadd.vf              v8, %[a9], v27              \n\t"  // p

            "vfmadd.vv              v8, v4, v25                 \n\t"  // p

            "vfmadd.vv              v8, v4, v23                 \n\t"  // p

            "vfmadd.vv              v8, v4, v21                 \n\t"  // p

            "vfmul.vv               v8, v8, v1                  \n\t"

            "vmv.v.v                v12, v4                     \n\t"
            "vfmadd.vf              v12, %[b10], v28            \n\t"  // q

            "vfmadd.vv              v12, v4, v26                \n\t"  // q

            "vfmadd.vv              v12, v4, v24                \n\t"  // q

            "vfmadd.vv              v12, v4, v22                \n\t"  // q

            "vfmadd.vv              v12, v4, v20                \n\t"  // q

            "vfdiv.vv               v12, v8, v12                \n\t"

            "vfadd.vf               v12, v12, %[onehalf]        \n\t"

            "vfmul.vv               v12, v12, v0                \n\t"  // sigmoid(x) * x

            "vfmul.vf               v12, v12, %[d_out_scale]    \n\t"
            "vfadd.vf               v12, v12, %[out_zp]         \n\t"

            "vfcvt.x.f.v            v12, v12                    \n\t"
            "vmin.vx                v12, v12, %[i_max]          \n\t"
            "vmax.vx                v12, v12, %[i_min]          \n\t"

            "vsetvli                t1, t0, e16, mf2, tu, mu    \n\t"
            "vnclipu.wx             v0, v12, zero               \n\t"
            "vsetvli                t1, t0, e8, mf4, tu, mu     \n\t"
            "vnclipu.wx             v12, v0, zero               \n\t"
            "vse8.v                 v12, (%[y])                 \n\t"
            "add                    %[y], %[y], t0              \n\t"
            "bnez                   %[n], LOOP%=                \n\t"
            : [n] "+&r"(size), [x] "+&r"(in), [y] "+&r"(out)
            : [in_scale] "f"(in_scale), [in_zp] "r"((int32_t) in_zp), [d_out_scale] "f"(d_out_scale),
              [out_zp] "f"((float) out_zp), [i_max] "r"((int32_t) MaximumValue), [i_min] "r"((int32_t) MinimumValue),
              [lr] "f"(SpeLogisticConstants.LowerRange), [ur] "f"(SpeLogisticConstants.UpperRange),
              [a1] "f"(SpeLogisticConstants.alpha_1), [a3] "f"(SpeLogisticConstants.alpha_3),
              [a5] "f"(SpeLogisticConstants.alpha_5), [a7] "f"(SpeLogisticConstants.alpha_7),
              [a9] "f"(SpeLogisticConstants.alpha_9), [b0] "f"(SpeLogisticConstants.beta_0),
              [b2] "f"(SpeLogisticConstants.beta_2), [b4] "f"(SpeLogisticConstants.beta_4),
              [b6] "f"(SpeLogisticConstants.beta_6), [b8] "f"(SpeLogisticConstants.beta_8),
              [b10] "f"(SpeLogisticConstants.beta_10), [onehalf] "f"(SpeLogisticConstants.one_half), [alpha] "f"(alpha)
            : "cc", "t0", "t1", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
              "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
              "v27", "v28", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_u8u8_hardswish(const uint8_t * in,
                                                           uint8_t *       out,
                                                           int64_t         size,
                                                           float           in_scale,
                                                           float           out_scale,
                                                           int32_t         in_zp,
                                                           int32_t         out_zp,
                                                           float           alpha,
                                                           float           beta,
                                                           int64_t         rows,
                                                           int64_t         in_stride,
                                                           int64_t         out_stride) {
    float act_min = 0.0f;
    float act_max = 1.0f / out_scale;

    // TODO 用移位代替
    float act_alpha_ = in_scale * alpha / out_scale;
    float act_beta_  = -in_zp * act_alpha_ + beta / out_scale;

    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const uint8_t *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<uint8_t *>(output_base + row * out_stride);
        auto size = width;
        for (size_t vl; size > 0; size -= vl, in += vl, out += vl) {
            vl                       = __riscv_vsetvl_e8m1(size);
            vuint8m1_t   vec_u8      = __riscv_vle8_v_u8m1(in, vl);
            vfloat32m4_t vec_f32_src = __riscv_vfwcvt_f_xu_v_f32m4(__riscv_vwcvtu_x_x_v_u16m2(vec_u8, vl), vl);

            vl                       = __riscv_vsetvl_e32m4(size);
            // hardsigmoid
            vfloat32m4_t vec_f32_act = __riscv_vfmul_vf_f32m4(vec_f32_src, act_alpha_, vl);
            vec_f32_act              = __riscv_vfadd_vf_f32m4(vec_f32_act, act_beta_, vl);
            vec_f32_act              = __riscv_vfmin_vf_f32m4(vec_f32_act, act_max, vl);
            vec_f32_act              = __riscv_vfmax_vf_f32m4(vec_f32_act, act_min, vl);

            // hardswish(x) = x * hardsigmoid(x)
            vfloat32m4_t vec_f32 = __riscv_vfadd_vf_f32m4(vec_f32_src, -in_zp, vl);
            vec_f32              = __riscv_vfmul_vf_f32m4(vec_f32, in_scale, vl);
            vec_f32              = __riscv_vfmul_vv_f32m4(vec_f32, vec_f32_act, vl);
            vec_f32              = __riscv_vfadd_vf_f32m4(vec_f32, static_cast<float>(out_zp), vl);

            vl               = __riscv_vsetvl_e16m2(size);
            vuint16m2_t temp = __riscv_vfncvt_xu_f_w_u16m2(vec_f32, vl);
            vl               = __riscv_vsetvl_e8m1(size);
#if (__riscv_v_intrinsic > 11000)
            vuint8m1_t vec_out =
                __riscv_vnclipu_wv_u8m1(temp, __riscv_vmv_v_x_u8m1_tu(vec_u8, 0, vl), __RISCV_VXRM_RNU, vl);
#else
            vuint8m1_t vec_out = __riscv_vnclipu_wv_u8m1(temp, __riscv_vmv_v_x_u8m1_tu(vec_u8, 0, vl), vl);
#endif
            __riscv_vse8_v_u8m1(out, vec_out, vl);
        }
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_u8u8_elu(const uint8_t * in,
                                                     uint8_t *       out,
                                                     int64_t         size,
                                                     float           in_scale,
                                                     float           out_scale,
                                                     int32_t         in_zp,
                                                     int32_t         out_zp,
                                                     float           alpha,
                                                     int64_t         rows,
                                                     int64_t         in_stride,
                                                     int64_t         out_stride) {
    constexpr auto MinimumValue = numeric_limits_min<uint8_t>();
    constexpr auto MaximumValue = numeric_limits_max<uint8_t>();

    const float   out_scale_d     = 1.0 / out_scale;
    const float   LowerRange      = -103.9720840454f;
    const float   UpperRange      = 88.7762626647950f;
    const float   RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    const float   Log2Reciprocal  = 1.44269504088896341f;
    const float   Log2High        = -6.93145752e-1f;
    const float   Log2Low         = -1.42860677e-6f;
    const float   poly_0          = 0x1.694000p-10;
    const float   poly_1          = 0x1.125edcp-7;
    const float   poly_2          = 0x1.555b5ap-5;
    const float   poly_3          = 0x1.555450p-3;
    const float   poly_4          = 0x1.fffff6p-2;
    const float   poly_56         = 0x1.000000p+0;
    const int32_t MinimumExponent = int32_t(0xC1000000);
    const int32_t MaximumExponent = int32_t(0x3F800000);

    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const uint8_t *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<uint8_t *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(
            //
            "mv                     t2, %[N]                    \n\t"
            "LOOP_N%=:                                          \n\t"
            "vsetvli                t0, t2, e8, m2, tu, mu      \n\t"
            "vle8.v                 v8, (%[SRC])                \n\t"
            "vwsubu.vx              v0, v8, zero                \n\t"
            "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
            "vfwcvt.f.xu.v          v8, v0                      \n\t"
            "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
            "vfsub.vf               v8, v8, %[in_zp]            \n\t"
            "vfmul.vf               v0, v8,%[in_scale]          \n\t"

            "vfmv.v.f               v8, %[RoundingBias]         \n\t"
            "vfmv.v.f               v24, %[poly_0]              \n\t"
            "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
            "vfmin.vf               v0, v0, %[UpperRange]       \n\t"
            "vfmacc.vf              v8, %[Log2Reciprocal], v0   \n\t"
            "vfsub.vf               v16, v8, %[RoundingBias]    \n\t"
            "vfmacc.vf              v0, %[Log2High], v16        \n\t"
            "vfmacc.vf              v0, %[Log2Low], v16         \n\t"

            "vfmv.v.f               v16, %[poly_1]              \n\t"
            "vfmadd.vv              v24, v0, v16                \n\t"
            "vfmv.v.f               v16, %[poly_2]              \n\t"
            "vfmadd.vv              v24, v0, v16                \n\t"
            "vfmv.v.f               v16, %[poly_3]              \n\t"
            "vfmadd.vv              v24, v0, v16                \n\t"
            "vfmv.v.f               v16, %[poly_4]              \n\t"
            "vfmadd.vv              v24, v0, v16                \n\t"
            "vfmv.v.f               v16, %[poly_56]             \n\t"
            "vfmadd.vv              v24, v0, v16                \n\t"

            "vsll.vi                v8, v8, 23                  \n\t"
            "vmin.vx                v16, v8, %[MaximumExponent] \n\t"
            "vmax.vx                v16, v16, %[MinimumExponent]\n\t"
            "vsub.vv                v8, v8, v16                 \n\t"
            "vadd.vx                v8, v8, %[MaximumExponent]  \n\t"
            "vadd.vx                v16, v16, %[MaximumExponent]\n\t"
            "vfmul.vv               v0, v0, v8                  \n\t"
            "vfmadd.vv              v24, v0, v8                 \n\t"
            "vfmul.vv               v24, v24, v16               \n\t"
            "vfsub.vf               v24, v24, %[poly_56]        \n\t"
            "vfmul.vf               v24, v24, %[alpha]          \n\t"

            "vmv.v.x                v8, zero                    \n\t"
            "vfcvt.f.xu.v           v16, v8                     \n\t"
            "vsetvli                t0, t2, e8, m2, tu, mu      \n\t"
            "vle8.v                 v8, (%[SRC])                \n\t"
            "vwsubu.vx              v0, v8, zero                \n\t"
            "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
            "vfwcvt.f.xu.v          v8, v0                      \n\t"
            "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
            "vfsub.vf               v8, v8, %[in_zp]            \n\t"
            "vfmul.vf               v8, v8,%[in_scale]          \n\t"

            "vmflt.vv               v0, v8, v16                 \n\t"
            "vmerge.vvm             v16, v8, v24, v0            \n\t"

            "vfmul.vf               v16, v16, %[out_scale_d]    \n\t"
            "vfadd.vf               v16, v16, %[out_zp]         \n\t"
            "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
            "vfncvt.xu.f.w          v8, v16                     \n\t"
            "vmaxu.vx               v8, v8, %[min]              \n\t"
            "vminu.vx               v8, v8, %[max]              \n\t"
            "vsetvli                t0, t2, e8, m2, tu, mu      \n\t"
            "vnclipu.wx             v0, v8, zero                \n\t"

            "vse8.v                 v0, (%[DST])                \n\t"
            "add                    %[SRC], %[SRC], t0          \n\t"
            "add                    %[DST], %[DST], t0          \n\t"
            "sub                    t2, t2, t0                  \n\t"
            "bnez                   t2, LOOP_N%=                \n\t"

            : [SRC] "+&r"(in), [DST] "+&r"(out)
            : [N] "r"(size), [LowerRange] "f"(LowerRange), [UpperRange] "f"(UpperRange),
              [RoundingBias] "f"(RoundingBias), [Log2Reciprocal] "f"(Log2Reciprocal), [Log2High] "f"(Log2High),
              [Log2Low] "f"(Log2Low), [MaximumExponent] "r"(MaximumExponent), [MinimumExponent] "r"(MinimumExponent),
              [poly_0] "f"(poly_0), [poly_1] "f"(poly_1), [poly_2] "f"(poly_2), [poly_3] "f"(poly_3),
              [poly_4] "f"(poly_4), [poly_56] "f"(poly_56), [alpha] "f"(alpha), [in_zp] "f"((float) in_zp),
              [out_zp] "f"((float) out_zp), [in_scale] "f"(in_scale), [out_scale_d] "f"(out_scale_d),
              [min] "r"((uint16_t) MinimumValue), [max] "r"((uint16_t) MaximumValue)
            : "cc", "t2", "t0", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
              "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
              "v27", "v28", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_u8u8_gelutanh(const uint8_t * in,
                                                          uint8_t *       out,
                                                          int64_t         size,
                                                          float           in_scale,
                                                          float           out_scale,
                                                          int32_t         in_zp,
                                                          int32_t         out_zp,
                                                          int64_t         rows,
                                                          int64_t         in_stride,
                                                          int64_t         out_stride) {
    const float   alpha_13        = SpeGeluTanhConstants.alpha_13;
    const float   alpha_11        = SpeGeluTanhConstants.alpha_11;
    const float   alpha_9         = SpeGeluTanhConstants.alpha_9;
    const float   alpha_7         = SpeGeluTanhConstants.alpha_7;
    const float   alpha_5         = SpeGeluTanhConstants.alpha_5;
    const float   alpha_3         = SpeGeluTanhConstants.alpha_3;
    const float   alpha_1         = SpeGeluTanhConstants.alpha_1;
    const float   beta_6          = SpeGeluTanhConstants.beta_6;
    const float   beta_4          = SpeGeluTanhConstants.beta_4;
    const float   beta_2          = SpeGeluTanhConstants.beta_2;
    const float   beta_0          = SpeGeluTanhConstants.beta_0;
    const float   GELU_COEF_A     = SpeGeluTanhConstants.GELU_COEF_A;
    const float   GELU_QUICK_COEF = SpeGeluTanhConstants.GELU_QUICK_COEF;
    const float   SQRT_2_OVER_PI  = SpeGeluTanhConstants.SQRT_2_OVER_PI;
    const uint8_t output_min      = numeric_limits_min<uint8_t>();
    const uint8_t output_max      = numeric_limits_max<uint8_t>();
    float         tmp_min         = (output_min - out_zp) * out_scale;
    float         tmp_max         = (output_max - out_zp) * out_scale;

    float  re_out_scale = 1.0f / out_scale;
    size_t length       = size;

    size_t       gvl        = __riscv_vsetvlmax_e32m1();
    // vfloat32m1_t v_alpha_13 = vfmv_v_f_f32m1(alpha_13, gvl);
    vfloat32m1_t v_alpha_11 = __riscv_vfmv_v_f_f32m1(alpha_11, gvl);
    vfloat32m1_t v_alpha_9  = __riscv_vfmv_v_f_f32m1(alpha_9, gvl);
    vfloat32m1_t v_alpha_7  = __riscv_vfmv_v_f_f32m1(alpha_7, gvl);
    vfloat32m1_t v_alpha_5  = __riscv_vfmv_v_f_f32m1(alpha_5, gvl);
    vfloat32m1_t v_alpha_3  = __riscv_vfmv_v_f_f32m1(alpha_3, gvl);
    vfloat32m1_t v_alpha_1  = __riscv_vfmv_v_f_f32m1(alpha_1, gvl);

    // vfloat32m1_t v_beta_6  = vfmv_v_f_f32m1(beta_6, gvl);
    vfloat32m1_t v_beta_4 = __riscv_vfmv_v_f_f32m1(beta_4, gvl);
    vfloat32m1_t v_beta_2 = __riscv_vfmv_v_f_f32m1(beta_2, gvl);
    vfloat32m1_t v_beta_0 = __riscv_vfmv_v_f_f32m1(beta_0, gvl);

    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in     = reinterpret_cast<const uint8_t *>(input_base + row * in_stride);
        auto out    = reinterpret_cast<uint8_t *>(output_base + row * out_stride);
        auto size   = width;
        auto length = static_cast<size_t>(width);
        while (length > 0) {
            gvl = __riscv_vsetvl_e8mf4(length);

            // SQRT_2_OVER_PI*x*(1.0f + GELU_COEF_A*x*x
            vuint8mf4_t  src_data_u8  = __riscv_vle8_v_u8mf4(in, gvl);
            vuint16mf2_t src_data_u16 = __riscv_vwsubu_vx_u16mf2(src_data_u8, 0, gvl);

            gvl                   = __riscv_vsetvl_e16mf2(length);
            vfloat32m1_t src_data = __riscv_vfwcvt_f_xu_v_f32m1(src_data_u16, gvl);
            gvl                   = __riscv_vsetvl_e32m1(length);
            src_data              = __riscv_vfsub_vf_f32m1(src_data, (float) in_zp, gvl);
            src_data              = __riscv_vfmul_vf_f32m1(src_data, in_scale, gvl);
            // vfloat32m1_t src_data = __riscv_vle32_v_f32m1(in, gvl);

            vfloat32m1_t src_tmp = __riscv_vfmul_vv_f32m1(src_data, src_data, gvl);
            src_tmp              = __riscv_vfmul_vf_f32m1(src_tmp, GELU_COEF_A, gvl);
            src_tmp              = __riscv_vfadd_vf_f32m1(src_tmp, 1.0f, gvl);
            src_tmp              = __riscv_vfmul_vv_f32m1(src_tmp, src_data, gvl);
            src_tmp              = __riscv_vfmul_vf_f32m1(src_tmp, SQRT_2_OVER_PI, gvl);

            // Clamp the inputs to the range [-9, 9] since anything outside
            // this range is -/+1.0f in single-precision.

            src_tmp = __riscv_vfmax_vf_f32m1(src_tmp, -9.0f, gvl);
            src_tmp = __riscv_vfmin_vf_f32m1(src_tmp, 9.0f, gvl);

            vfloat32m1_t square_src = __riscv_vfmul_vv_f32m1(src_tmp, src_tmp, gvl);

            vfloat32m1_t p = square_src;

            p = __riscv_vfmadd_vf_f32m1(p, alpha_13, v_alpha_11, gvl);
            p = __riscv_vfmadd_vv_f32m1(p, square_src, v_alpha_9, gvl);
            p = __riscv_vfmadd_vv_f32m1(p, square_src, v_alpha_7, gvl);
            p = __riscv_vfmadd_vv_f32m1(p, square_src, v_alpha_5, gvl);
            p = __riscv_vfmadd_vv_f32m1(p, square_src, v_alpha_3, gvl);
            p = __riscv_vfmadd_vv_f32m1(p, square_src, v_alpha_1, gvl);

            p = __riscv_vfmul_vv_f32m1(p, src_tmp, gvl);

            vfloat32m1_t q = square_src;
            q              = __riscv_vfmadd_vf_f32m1(q, beta_6, v_beta_4, gvl);
            q              = __riscv_vfmadd_vv_f32m1(q, square_src, v_beta_2, gvl);
            q              = __riscv_vfmadd_vv_f32m1(q, square_src, v_beta_0, gvl);

            vfloat32m1_t result = __riscv_vfdiv_vv_f32m1(p, q, gvl);

            result = __riscv_vfadd_vf_f32m1(result, 1.0f, gvl);
            result = __riscv_vfmul_vv_f32m1(result, src_data, gvl);
            result = __riscv_vfmul_vf_f32m1(result, 0.5f, gvl);

            result = __riscv_vfmax_vf_f32m1(result, tmp_min, gvl);
            result = __riscv_vfmin_vf_f32m1(result, tmp_max, gvl);

            result = __riscv_vfmul_vf_f32m1(result, re_out_scale, gvl);

            result = __riscv_vfadd_vf_f32m1(result, (float) out_zp, gvl);

            gvl                     = __riscv_vsetvl_e16mf2(length);
            vuint16mf2_t result_u16 = __riscv_vfncvt_xu_f_w_u16mf2(result, gvl);

            gvl = __riscv_vsetvl_e8mf4(length);
#if (__riscv_v_intrinsic > 11000)
            vuint8mf4_t dstdata = __riscv_vnclipu_wx_u8mf4(result_u16, 0, __RISCV_VXRM_RNU, gvl);
#else
            vuint8mf4_t dstdata = __riscv_vnclipu_wx_u8mf4(result_u16, 0, gvl);
#endif
            __riscv_vse8_v_u8mf4(out, dstdata, gvl);

            in += gvl;
            out += gvl;
            length -= gvl;
        }
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_u8u8_geluerf(const uint8_t * in,
                                                         uint8_t *       out,
                                                         int64_t         size,
                                                         float           in_scale,
                                                         float           out_scale,
                                                         int32_t         in_zp,
                                                         int32_t         out_zp,
                                                         int64_t         rows,
                                                         int64_t         in_stride,
                                                         int64_t         out_stride) {
    const float    sqrt_2       = std::sqrt(2.0);
    constexpr auto MinimumValue = numeric_limits_min<uint8_t>();
    constexpr auto MaximumValue = numeric_limits_max<uint8_t>();

    const float SQRT_2_d    = 1.0 / std::sqrt(2.0);
    float       out_scale_d = 1.0 / out_scale;

    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const uint8_t *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<uint8_t *>(output_base + row * out_stride);
        auto size = width;
        for (size_t vl; size > 0; size -= vl, in += vl, out += vl) {
            vl                    = __riscv_vsetvl_e8m1(size);
            vuint8m1_t vec_u8_src = __riscv_vle8_v_u8m1(in, vl);

            vuint16m2_t vec_u16_src  = __riscv_vwsubu_vx_u16m2(vec_u8_src, 0, vl);
            vl                       = __riscv_vsetvl_e16m2(size);
            vfloat32m4_t vec_f32_src = __riscv_vfwcvt_f_xu_v_f32m4(vec_u16_src, vl);
            vl                       = __riscv_vsetvl_e32m4(size);
            vec_f32_src              = __riscv_vfsub_vf_f32m4(vec_f32_src, (float) in_zp, vl);
            vec_f32_src              = __riscv_vfmul_vf_f32m4(vec_f32_src, in_scale, vl);

            vfloat32m4_t vec_f32_src_erf = __riscv_vfmul_vf_f32m4(vec_f32_src, SQRT_2_d, vl);
            vec_f32_src                  = __riscv_vfmul_vf_f32m4(vec_f32_src, 0.5, vl);
            vfloat32m4_t fNegZero        = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.ErfNegZero, vl);

            // float to int
            vint32m4_t   dNegZero    = __riscv_vreinterpret_v_f32m4_i32m4(fNegZero);
            vint32m4_t   vec_i32_src = __riscv_vreinterpret_v_f32m4_i32m4(vec_f32_src_erf);
            vint32m4_t   SignMask    = __riscv_vand_vv_i32m4(vec_i32_src, dNegZero, vl);
            vfloat32m4_t AbsValue    = __riscv_vfabs_v_f32m4(vec_f32_src_erf, vl);
            vfloat32m4_t SquareValue = __riscv_vfmul_vv_f32m4(AbsValue, AbsValue, vl);
            vfloat32m4_t r_small     = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.ErfSMALL_P0, vl);
            vfloat32m4_t para        = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.ErfSMALL_P1, vl);
            r_small                  = __riscv_vfmadd_vv_f32m4(r_small, SquareValue, para, vl);
            para                     = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.ErfSMALL_P2, vl);
            r_small                  = __riscv_vfmadd_vv_f32m4(r_small, SquareValue, para, vl);
            para                     = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.ErfSMALL_P3, vl);
            r_small                  = __riscv_vfmadd_vv_f32m4(r_small, SquareValue, para, vl);
            para                     = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.ErfSMALL_P4, vl);
            r_small                  = __riscv_vfmadd_vv_f32m4(r_small, SquareValue, para, vl);
            para                     = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.ErfSMALL_P5_Minus_One, vl);
            r_small                  = __riscv_vfmadd_vv_f32m4(r_small, SquareValue, para, vl);
            r_small                  = __riscv_vfmadd_vv_f32m4(r_small, AbsValue, AbsValue, vl);
            vbool8_t split_mask      = __riscv_vmfgt_vf_f32m4_b8(AbsValue, SpeErfConstants_RVV.ErfSplitBoundary, vl);
            AbsValue                 = __riscv_vfmin_vf_f32m4(AbsValue, SpeErfConstants_RVV.ErfUpperAbsRange, vl);
            vfloat32m4_t r_big       = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.ErfBIG_P0, vl);
            para                     = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.ErfBIG_P1, vl);
            r_big                    = __riscv_vfmadd_vv_f32m4(r_big, AbsValue, para, vl);
            para                     = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.ErfBIG_P2, vl);
            r_big                    = __riscv_vfmadd_vv_f32m4(r_big, AbsValue, para, vl);
            para                     = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.ErfBIG_P3, vl);
            r_big                    = __riscv_vfmadd_vv_f32m4(r_big, AbsValue, para, vl);
            para                     = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.ErfBIG_P4, vl);
            r_big                    = __riscv_vfmadd_vv_f32m4(r_big, AbsValue, para, vl);
            para                     = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.ErfBIG_P5, vl);
            r_big                    = __riscv_vfmadd_vv_f32m4(r_big, AbsValue, para, vl);
            para                     = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.ErfBIG_P6_Minus_One, vl);
            r_big                    = __riscv_vfmadd_vv_f32m4(r_big, AbsValue, para, vl);
            r_big                    = __riscv_vfmadd_vv_f32m4(r_big, AbsValue, AbsValue, vl);

            // 1.0 - exp(-r_big), no need to do min()
            float_t      Const_M1  = -1.0f;
            vfloat32m4_t NEG_r_big = __riscv_vfmul_vf_f32m4(r_big, Const_M1, vl);
            r_big                  = __riscv_vfmax_vf_f32m4(NEG_r_big, SpeErfConstants_RVV.Exp_LowerRange, vl);
            vfloat32m4_t para_ExpC = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.Exp_C, vl);
            vfloat32m4_t r         = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.Exp_Log2Reciprocal, vl);
            r                      = __riscv_vfmadd_vv_f32m4(r, r_big, para_ExpC, vl);
            r                      = __riscv_vfsub_vv_f32m4(r, para_ExpC, vl);
            para                   = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.Exp_log2_hi, vl);
            vfloat32m4_t fx        = __riscv_vfmadd_vv_f32m4(r, para, r_big, vl);
            para                   = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.Exp_log2_lo, vl);
            fx                     = __riscv_vfmadd_vv_f32m4(r, para, fx, vl);

            // y = exp(fx)
            vfloat32m4_t y = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.Exp_P0, vl);
            para           = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.Exp_P1, vl);
            y              = __riscv_vfmadd_vv_f32m4(y, fx, para, vl);
            para           = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.Exp_P2, vl);
            y              = __riscv_vfmadd_vv_f32m4(y, fx, para, vl);
            para           = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.Exp_P3, vl);
            y              = __riscv_vfmadd_vv_f32m4(y, fx, para, vl);
            para           = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.Exp_P4, vl);
            y              = __riscv_vfmadd_vv_f32m4(y, fx, para, vl);
            para           = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.Exp_P5, vl);
            y              = __riscv_vfmadd_vv_f32m4(y, fx, para, vl);
            para           = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.Exp_P6, vl);
            y              = __riscv_vfmadd_vv_f32m4(y, fx, para, vl);

            // 1.0 - exp(fx) * 2^INT(r)
            vint32m4_t emm0         = __riscv_vfcvt_x_f_v_i32m4(r, vl);
            size_t     const_127    = 127;
            emm0                    = __riscv_vadd_vx_i32m4(emm0, const_127, vl);
            size_t const_23         = 23;
            emm0                    = __riscv_vsll_vx_i32m4(emm0, const_23, vl);
            vfloat32m4_t r_PowerOf2 = __riscv_vreinterpret_v_i32m4_f32m4(emm0);
            y                       = __riscv_vfmul_vv_f32m4(y, r_PowerOf2, vl);
            para                    = __riscv_vfmv_v_f_f32m4(SpeErfConstants_RVV.ErfOne, vl);
            y                       = __riscv_vfsub_vv_f32m4(para, y, vl);

            // merge r_small and r_big
            y                  = __riscv_vmerge_vvm_f32m4(r_small, y, split_mask, vl);
            vint32m4_t int32_y = __riscv_vreinterpret_v_f32m4_i32m4(y);
            int32_y            = __riscv_vor_vv_i32m4(int32_y, SignMask, vl);
            y                  = __riscv_vreinterpret_v_i32m4_f32m4(int32_y);

            y           = __riscv_vfadd_vf_f32m4(y, 1.0, vl);
            vec_f32_src = __riscv_vfmul_vv_f32m4(vec_f32_src, y, vl);

            vec_f32_src = __riscv_vfmul_vf_f32m4(vec_f32_src, (float) out_scale_d, vl);
            vec_f32_src = __riscv_vfadd_vf_f32m4(vec_f32_src, (float) out_zp, vl);

            vl                     = __riscv_vsetvl_e16m2(size);
            vuint16m2_t result_u16 = __riscv_vfncvt_xu_f_w_u16m2(vec_f32_src, vl);

            vl = __riscv_vsetvl_e8m1(size);
#if (__riscv_v_intrinsic > 11000)
            vuint8m1_t dstdata = __riscv_vnclipu_wx_u8m1(result_u16, 0, __RISCV_VXRM_RNU, vl);
#else
            vuint8m1_t dstdata = __riscv_vnclipu_wx_u8m1(result_u16, 0, vl);
#endif
            __riscv_vse8_v_u8m1(out, dstdata, vl);
        }  // End of For
    }
}

SPINE_FORCE_INLINE void _spe_unary_quantize_s8f32_exp(const int8_t * in,
                                                      float *        out,
                                                      int64_t        size,
                                                      float          in_scale,
                                                      float          out_scale,
                                                      int32_t        in_zp,
                                                      int64_t        rows,
                                                      int64_t        in_stride,
                                                      int64_t        out_stride) {
    const float   LowerRange      = -85.0f;
    const float   UpperRange      = 85.0f;
    const float   RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    const float   Log2Reciprocal  = 1.44269504088896341f;
    const float   Log2High        = -6.93145752e-1f;
    const float   Log2Low         = -1.42860677e-6f;
    const float   poly_0          = 0x1.694000p-10;
    const float   poly_1          = 0x1.125edcp-7;
    const float   poly_2          = 0x1.555b5ap-5;
    const float   poly_3          = 0x1.555450p-3;
    const float   poly_4          = 0x1.fffff6p-2;
    const float   poly_56         = 0x1.000000p+0;
    const int32_t MinimumExponent = int32_t(0xC1000000);
    const int32_t MaximumExponent = int32_t(0x3F800000);

    const auto *  input_base  = reinterpret_cast<const uint8_t *>(in);
    auto *        output_base = reinterpret_cast<uint8_t *>(out);
    const int64_t width       = size;
    for (int64_t row = 0; row < rows; ++row) {
        auto in   = reinterpret_cast<const int8_t *>(input_base + row * in_stride);
        auto out  = reinterpret_cast<float *>(output_base + row * out_stride);
        auto size = width;
        __asm__ volatile(
            //
            "mv                     t2, %[N]                    \n\t"
            "LOOP_N%=:                                          \n\t"
            "vsetvli                t0, t2, e8, m2, tu, mu      \n\t"
            "vle8.v                 v6, (%[SRC])                \n\t"

            "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
            "vsext.vf4              v0, v6                      \n\t"
            "vsub.vx                v0, v0, %[zp]               \n\t"
            "vfcvt.f.x.v            v0, v0                      \n\t"
            "vfmul.vf               v0, v0, %[scale]            \n\t"

            "vfmv.v.f               v8, %[RoundingBias]         \n\t"
            "vfmv.v.f               v24, %[poly_0]              \n\t"
            "sub                    t2, t2, t0                  \n\t"
            "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
            "vfmin.vf               v0, v0, %[UpperRange]       \n\t"
            "vfmacc.vf              v8, %[Log2Reciprocal], v0   \n\t"
            "vfsub.vf               v16, v8, %[RoundingBias]    \n\t"
            "vfmacc.vf              v0, %[Log2High], v16        \n\t"
            "vfmacc.vf              v0, %[Log2Low], v16         \n\t"
            "vfmv.v.f               v16, %[poly_1]              \n\t"
            "vfmadd.vv              v24, v0, v16                \n\t"
            "vfmv.v.f               v16, %[poly_2]              \n\t"
            "vfmadd.vv              v24, v0, v16                \n\t"
            "vfmv.v.f               v16, %[poly_3]              \n\t"
            "vfmadd.vv              v24, v0, v16                \n\t"
            "vfmv.v.f               v16, %[poly_4]              \n\t"
            "vfmadd.vv              v24, v0, v16                \n\t"
            "vfmv.v.f               v16, %[poly_56]             \n\t"
            "vfmadd.vv              v24, v0, v16                \n\t"
            "vsll.vi                v8, v8, 23                  \n\t"
            "vmin.vx                v16, v8, %[MaximumExponent] \n\t"
            "vmax.vx                v16, v16, %[MinimumExponent]\n\t"
            "vsub.vv                v8, v8, v16                 \n\t"
            "vadd.vx                v8, v8, %[MaximumExponent]  \n\t"
            "vadd.vx                v16, v16, %[MaximumExponent]\n\t"
            "vfmul.vv               v0, v0, v8                  \n\t"
            "vfmadd.vv              v24, v0, v8                 \n\t"
            "vfmul.vv               v24, v24, v16               \n\t"
            "vse32.v                v24, (%[DST])               \n\t"
            "sh2add                 %[DST], t0, %[DST]          \n\t"
            "add                    %[SRC], t0, %[SRC]          \n\t"
            "bnez                   t2, LOOP_N%=                \n\t"

            : [SRC] "+&r"(in), [DST] "+&r"(out)
            : [N] "r"(size), [LowerRange] "f"(LowerRange), [UpperRange] "f"(UpperRange),
              [RoundingBias] "f"(RoundingBias), [Log2Reciprocal] "f"(Log2Reciprocal), [Log2High] "f"(Log2High),
              [Log2Low] "f"(Log2Low), [MaximumExponent] "r"(MaximumExponent), [MinimumExponent] "r"(MinimumExponent),
              [poly_0] "f"(poly_0), [poly_1] "f"(poly_1), [poly_2] "f"(poly_2), [poly_3] "f"(poly_3),
              [poly_4] "f"(poly_4), [poly_56] "f"(poly_56), [zp] "r"(in_zp), [scale] "f"(in_scale)
            : "cc", "t2", "t0", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
              "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
              "v27", "v28", "v29", "v30", "v31");
    }
}

}  // namespace mlir::speir::spekernel_ext::rvv::pointwise_detail
