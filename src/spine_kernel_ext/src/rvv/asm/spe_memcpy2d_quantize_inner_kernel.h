// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
#include "spe_kernel_common_inner.h"

namespace mlir::speir::spekernel_ext::rvv::pointwise_detail {
using namespace mlir::speir::spekernel;

SPINE_FORCE_INLINE void _spe_memcpy2d_quantize_s8_row(const int8_t * in,
                                                      int8_t *       out,
                                                      int64_t        c,
                                                      int64_t        vl,
                                                      float          scale,
                                                      int8_t         in_zp,
                                                      int8_t         out_zp) {
    vint8m1_t    vec_in_s8  = __riscv_vle8_v_i8m1(in, vl);
    vint16m2_t   vec_in_s16 = __riscv_vwsub_vx_i16m2(vec_in_s8, static_cast<int16_t>(in_zp), vl);
    vfloat32m4_t vec_in_f32 = __riscv_vfmul_vf_f32m4(__riscv_vfwcvt_f_x_v_f32m4(vec_in_s16, vl), scale, vl);

    vec_in_f32 = __riscv_vfadd_vf_f32m4(vec_in_f32, static_cast<float>(out_zp), vl);
#if (__riscv_v_intrinsic > 11000)
    vint8m1_t vec_out = __riscv_vnclip_wx_i8m1(__riscv_vfncvt_x_f_w_i16m2(vec_in_f32, vl), 0, __RISCV_VXRM_RNU, vl);
#else
    vint8m1_t vec_out = __riscv_vnclip_wx_i8m1(__riscv_vfncvt_x_f_w_i16m2(vec_in_f32, vl), 0, vl);
#endif
    __riscv_vse8_v_i8m1(out, vec_out, vl);
}

SPINE_FORCE_INLINE void _spe_memcpy2d_quantize_s8(const int8_t * in,
                                                  int64_t        in_stride,
                                                  int8_t *       out,
                                                  int64_t        out_stride,
                                                  int64_t        n,
                                                  int64_t        c,
                                                  float          scale,
                                                  int8_t         in_zp,
                                                  int8_t         out_zp) {
    int64_t n_4   = n / 4;
    int64_t n_rem = n % 4;
#if 0
    if (n_4 != 0) {
        __asm__ volatile(
            "mv                    t2, %[c]                               \n\t"
            "mv                    a5, %[in]                              \n\t"
            "mv                    s5, %[out]                             \n\t"

            "LOOP_C%=:                                                    \n\t"
            "mv                    t1, %[n_4]                             \n\t"
            "vsetvli              t0, t2, e8, m1, tu, mu                  \n\t"
            "sub                  t2, t2, t0                              \n\t"

            "add                  a1, a5, zero                            \n\t"
            "add                  a2, a5, %[in_stride]                    \n\t"
            "add                  a3, a2, %[in_stride]                    \n\t"
            "add                  a4, a3, %[in_stride]                    \n\t"

            "add                  s1, s5, zero                            \n\t"
            "add                  s2, s5, %[out_stride]                   \n\t"
            "add                  s3, s2, %[out_stride]                   \n\t"
            "add                  s4, s3, %[out_stride]                   \n\t"

            "add                  a5, a5, t0                              \n\t"
            "add                  s5, s5, t0                              \n\t"

            "LOOP_N%=:                                                    \n\t"
            "addi                  t1, t1, -1                             \n\t"

            "vsetvli              t0, t0, e8, m1, tu, mu                  \n\t"
            "vle8.v                v28, (a1)                              \n\t"
            "sh2add                a1, %[in_stride], a1                   \n\t"
            "vle8.v                v29, (a2)                              \n\t"
            "sh2add                a2, %[in_stride], a2                   \n\t"
            "vle8.v                v30, (a3)                              \n\t"
            "sh2add                a3, %[in_stride], a3                   \n\t"
            "vle8.v                v31, (a4)                              \n\t"
            "sh2add                a4, %[in_stride], a4                   \n\t"

            "vwsub.vx              v16, v28, %[in_zp]                     \n\t"
            "vwsub.vx              v18, v29, %[in_zp]                     \n\t"
            "vwsub.vx              v20, v30, %[in_zp]                     \n\t"
            "vwsub.vx              v22, v31, %[in_zp]                     \n\t"

            "vsetvli              x0, t0, e16, m2, tu, mu                 \n\t"
            "vfwcvt.f.x.v         v0, v16                                 \n\t"
            "vfwcvt.f.x.v         v4, v18                                 \n\t"
            "vfwcvt.f.x.v         v8, v20                                 \n\t"
            "vfwcvt.f.x.v         v12, v22                                \n\t"

            "vsetvli              t3, t0, e32, m4, tu, mu                 \n\t"
            "vfmul.vf             v0, v0, %[scale]                        \n\t"
            "vfmul.vf             v4, v4, %[scale]                        \n\t"
            "vfmul.vf             v8, v8, %[scale]                        \n\t"
            "vfmul.vf             v12, v12, %[scale]                      \n\t"

            "vsetvli              t3, t0, e16, m2, tu, mu                 \n\t"
            "vfncvt.x.f.w         v0, v0                                  \n\t"
            "vfncvt.x.f.w         v4, v4                                  \n\t"
            "vfncvt.x.f.w         v8, v8                                  \n\t"
            "vfncvt.x.f.w         v12, v12                                \n\t"

            "vsadd.vx             v0, v0, %[out_zp]                       \n\t"
            "vsadd.vx             v4, v4, %[out_zp]                       \n\t"
            "vsadd.vx             v8, v8, %[out_zp]                       \n\t"
            "vsadd.vx             v12, v12, %[out_zp]                     \n\t"

            "vsetvli              t3, t0, e8, m1, tu, mu                  \n\t"
            "vnclip.wx            v24, v0, zero                           \n\t"
            "vnclip.wx            v25, v4, zero                           \n\t"
            "vnclip.wx            v26, v8, zero                           \n\t"
            "vnclip.wx            v27, v12, zero                          \n\t"

            "vsetvli              t0, t0, e8, m1, tu, mu                  \n\t"
            "vse8.v                v24, (s1)                              \n\t"
            "sh2add                s1, %[out_stride], s1                  \n\t"
            "vse8.v                v25, (s2)                              \n\t"
            "sh2add                s2, %[out_stride], s2                  \n\t"
            "vse8.v                v26, (s3)                              \n\t"
            "sh2add                s3, %[out_stride], s3                  \n\t"
            "vse8.v                v27, (s4)                              \n\t"
            "sh2add                s4, %[out_stride], s4                  \n\t"

            "bnez                  t1, LOOP_N%=                           \n\t"
            "bnez                  t2, LOOP_C%=                           \n\t"

            :
            : [in] "r"(in), [out] "r"(out),
              [in_stride] "r"(in_stride), [out_stride] "r"(out_stride),
              [n_4] "r"(n_4), [c] "r"(c),
              [scale] "f"(scale), [in_zp] "r"(in_zp), [out_zp] "r"(out_zp)
            : "memory", "cc", "t0", "t1", "t2","t3",
              "a1", "a2", "a3", "a4","a5",
              "s1", "s2", "s3", "s4", "s5", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    }
#else
    _spe_fp16_ merged_zp  = static_cast<_spe_fp16_>(static_cast<float>(out_zp) - static_cast<float>(in_zp) * scale);
    _spe_fp16_ scale_fp16 = static_cast<_spe_fp16_>(scale);
    if (n_4 != 0) {
        __asm__ volatile(
            "mv                    t2, %[c]                               \n\t"
            "mv                    a5, %[in]                              \n\t"
            "mv                    s5, %[out]                             \n\t"
            "vsetvli              t0, zero, e16, m2, tu, mu               \n\t"
            "vfmv.v.f             v0, %[merged_zp]                        \n\t"

            "LOOP_C%=:                                                    \n\t"
            "mv                    t1, %[n_4]                             \n\t"
            "vsetvli              t0, t2, e8, m1, tu, mu                  \n\t"
            "sub                  t2, t2, t0                              \n\t"

            "add                  a1, a5, zero                            \n\t"
            "add                  a2, a5, %[in_stride]                    \n\t"
            "add                  a3, a2, %[in_stride]                    \n\t"
            "add                  a4, a3, %[in_stride]                    \n\t"

            "add                  s1, s5, zero                            \n\t"
            "add                  s2, s5, %[out_stride]                   \n\t"
            "add                  s3, s2, %[out_stride]                   \n\t"
            "add                  s4, s3, %[out_stride]                   \n\t"
            "add                  a5, a5, t0                              \n\t"
            "add                  s5, s5, t0                              \n\t"

            "LOOP_N%=:                                                    \n\t"
            "addi                 t1, t1, -1                              \n\t"

            "vsetvli              t0, t0, e8, m1, tu, mu                  \n\t"
            "vle8.v               v28, (a1)                               \n\t"
            "sh2add               a1, %[in_stride], a1                    \n\t"
            "vle8.v               v29, (a2)                               \n\t"
            "sh2add               a2, %[in_stride], a2                    \n\t"
            "vle8.v               v30, (a3)                               \n\t"
            "sh2add               a3, %[in_stride], a3                    \n\t"
            "vle8.v               v31, (a4)                               \n\t"
            "sh2add               a4, %[in_stride], a4                    \n\t"

            "vfwcvt.f.x.v         v16, v28                                \n\t"
            "vfwcvt.f.x.v         v18, v29                                \n\t"
            "vfwcvt.f.x.v         v20, v30                                \n\t"
            "vfwcvt.f.x.v         v22, v31                                \n\t"

            "vsetvli              t0, t0, e16, m2, tu, mu                 \n\t"
            "vfmadd.vf             v16, %[scale], v0                      \n\t"
            "vfmadd.vf             v18, %[scale], v0                      \n\t"
            "vfmadd.vf             v20, %[scale], v0                      \n\t"
            "vfmadd.vf             v22, %[scale], v0                      \n\t"

            "vsetvli              t0, t0, e8, m1, tu, mu                  \n\t"
            "vfncvt.x.f.w         v24, v16                                \n\t"
            "vfncvt.x.f.w         v25, v18                                \n\t"
            "vfncvt.x.f.w         v26, v20                                \n\t"
            "vfncvt.x.f.w         v27, v22                                \n\t"

            "vse8.v                v24, (s1)                              \n\t"
            "sh2add                s1, %[out_stride], s1                  \n\t"
            "vse8.v                v25, (s2)                              \n\t"
            "sh2add                s2, %[out_stride], s2                  \n\t"
            "vse8.v                v26, (s3)                              \n\t"
            "sh2add                s3, %[out_stride], s3                  \n\t"
            "vse8.v                v27, (s4)                              \n\t"
            "sh2add                s4, %[out_stride], s4                  \n\t"

            "bnez                  t1, LOOP_N%=                           \n\t"
            "bnez                  t2, LOOP_C%=                           \n\t"

            :
            : [in] "r"(in), [out] "r"(out), [in_stride] "r"(in_stride), [out_stride] "r"(out_stride), [n_4] "r"(n_4),
              [c] "r"(c), [scale] "f"(scale_fp16), [merged_zp] "f"(merged_zp)
            : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "a3", "a4", "a5", "s1", "s2", "s3", "s4", "s5", "v0", "v1",
              "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17",
              "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    }
#endif

    in += n_4 * 4 * in_stride;
    out += n_4 * 4 * out_stride;
    for (; n_rem > 0; n_rem--, in += in_stride, out += out_stride) {
        auto * in_ptr  = in;
        auto * out_ptr = out;
        auto   c_rem   = c;
        for (int64_t vl; c_rem > 0; c_rem -= vl, in_ptr += vl, out_ptr += vl) {
            vl = __riscv_vsetvl_e8m1(c_rem);
            _spe_memcpy2d_quantize_s8_row(in_ptr, out_ptr, c_rem, vl, scale, in_zp, out_zp);
        }
    }
}

SPINE_FORCE_INLINE void _spe_memcpy2d_quantize_u8(const uint8_t * in,
                                                  uint8_t *       out,
                                                  int64_t         cblock,
                                                  int64_t &       vl,
                                                  float           io_scale,
                                                  float           io_zp) {
    vl                      = __riscv_vsetvl_e8m1(cblock);
    vuint8m1_t   vec_in_u8  = __riscv_vle8_v_u8m1(in, vl);
    vuint16m2_t  vec_in_u16 = __riscv_vwaddu_vx_u16m2(vec_in_u8, 0, vl);
    vfloat32m4_t vec_in_f32 = __riscv_vfmul_vf_f32m4(__riscv_vfwcvt_f_xu_v_f32m4(vec_in_u16, vl), io_scale, vl);

    vec_in_f32 = __riscv_vfadd_vf_f32m4(vec_in_f32, io_zp, vl);
#if (__riscv_v_intrinsic > 11000)
    vuint8m1_t vec_out = __riscv_vnclipu_wx_u8m1(__riscv_vfncvt_xu_f_w_u16m2(vec_in_f32, vl), 0, __RISCV_VXRM_RNU, vl);
#else
    vuint8m1_t vec_out = __riscv_vnclipu_wx_u8m1(__riscv_vfncvt_xu_f_w_u16m2(vec_in_f32, vl), 0, vl);
#endif
    __riscv_vse8_v_u8m1(out, vec_out, vl);
}

}  // namespace mlir::speir::spekernel_ext::rvv::pointwise_detail
