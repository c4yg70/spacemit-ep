// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
#include "spe_kernel_common_inner.h"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace mlir::speir::spekernel_ext::rvv::pointwise_detail {
using namespace mlir::speir::spekernel;

// Returns only complete reused batches; the caller keeps its original row
// loop for ineligible geometry and a final singleton row. All offsets/pitches
// are bytes, as in the public pointwise 2D ABI.
SPINE_FORCE_INLINE int64_t _spe_dequantize_s8_to_f32_rows(void *  in,
                                                          int64_t in_offset,
                                                          int64_t in_pitch,
                                                          void *  out,
                                                          int64_t out_offset,
                                                          int64_t out_pitch,
                                                          int64_t rows,
                                                          int64_t cols,
                                                          float   scale,
                                                          int8_t  zero_point) {
    if (rows < 2 || cols <= 0 || in_pitch != cols ||
        static_cast<__int128>(out_pitch) <= static_cast<__int128>(cols) * sizeof(float)) {
        return 0;
    }
    int64_t capacity;
    // VLMAX(e8,m1) = VLEN/8. Query the executing worker without changing vtype
    // on a wide-row fallback or caching one worker's capacity for another.
    asm volatile("csrr %0, vlenb" : "=r"(capacity));
    if (cols > capacity / 2) {
        return 0;
    }
    const auto check_span = [](int64_t offset, int64_t pitch, int64_t count, __int128 width) {
        const __int128 last = static_cast<__int128>(offset) + static_cast<__int128>(count - 1) * pitch;
        if (std::min(static_cast<__int128>(offset), last) < std::numeric_limits<int64_t>::min() ||
            std::max(static_cast<__int128>(offset), last) + width - 1 > std::numeric_limits<int64_t>::max()) {
            throw std::overflow_error("dequantize row batch byte span overflow");
        }
    };
    // Caller owns actual allocation bounds. These checks only prevent the new
    // batching address arithmetic from overflowing before any pointer is made.
    check_span(in_offset, in_pitch, rows, cols);
    check_span(out_offset, out_pitch, rows, static_cast<__int128>(cols) * sizeof(float));
    const int64_t rows_per_batch = capacity / cols;
    auto *        src            = static_cast<const int8_t *>(in) + in_offset;
    auto *        dst            = static_cast<uint8_t *>(out) + out_offset;
    int64_t       row            = 0;
    while (rows - row >= 2) {
        const int64_t batch_rows     = std::min(rows - row, rows_per_batch);
        const int64_t count          = batch_rows * cols;  // bounded by capacity
        // Generate all count lanes before reducing VL. v0-v3 remain immutable;
        // separate v4-v7 receive each row, including lanes above the row VL.
        auto *        row_dst        = dst;
        int64_t       remaining_rows = batch_rows, shift;
        asm volatile(
            "vsetvli zero, %[count], e8, m1, ta, ma\n\t"
            "vle8.v v8, (%[src])\n\t"
            "vwsub.vx v10, v8, %[zp]\n\t"
            "vsetvli zero, %[count], e16, m2, ta, ma\n\t"
            "vfwcvt.f.x.v v0, v10\n\t"
            "vsetvli zero, %[count], e32, m4, ta, ma\n\t"
            "vfmul.vf v0, v0, %[scale]\n\t"
            "vsetvli zero, %[cols], e32, m4, ta, ma\n\t"
            "li %[shift], 0\n\t"
            ".Lslide_row%=:\n\t"
            "vslidedown.vx v4, v0, %[shift]\n\t"
            "vse32.v v4, (%[dst])\n\t"
            "add %[shift], %[shift], %[cols]\n\t"
            "add %[dst], %[dst], %[pitch]\n\t"
            "addi %[rows], %[rows], -1\n\t"
            "bnez %[rows], .Lslide_row%=\n\t"
            : [dst] "+&r"(row_dst), [rows] "+&r"(remaining_rows), [shift] "=&r"(shift)
            : [src] "r"(src), [count] "r"(count), [cols] "r"(cols), [pitch] "r"(out_pitch),
              [zp] "r"(static_cast<int64_t>(zero_point)), [scale] "f"(scale)
            : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v10", "v11");
        row += batch_rows;
        if (rows - row >= 2) {
            src += count;
            dst += batch_rows * out_pitch;
        }
    }
    return row;
}

SPINE_FORCE_INLINE void _spe_dequantize_s8_to_f32(int64_t &      vl,
                                                  int64_t        cblock,
                                                  const int8_t * in,
                                                  float *        out,
                                                  float          scale,
                                                  int8_t         zero_point) {
    vl                   = __riscv_vsetvl_e8m1(cblock);
    vint8m1_t  vec_s8    = __riscv_vle8_v_i8m1(in, vl);
    vint16m2_t vec_s16   = __riscv_vwsub_vx_i16m2(vec_s8, zero_point, vl);
    vl                   = __riscv_vsetvl_e32m4(cblock);
    vfloat32m4_t vec_f32 = __riscv_vfmul_vf_f32m4(__riscv_vfwcvt_f_x_v_f32m4(vec_s16, vl), scale, vl);
    __riscv_vse32_v_f32m4(out, vec_f32, vl);
}

SPINE_FORCE_INLINE void _spe_dequantize_u8_to_f32(int64_t &       vl,
                                                  int64_t         cblock,
                                                  const uint8_t * in,
                                                  float *         out,
                                                  float           scale,
                                                  uint8_t         zero_point) {
    vl                   = __riscv_vsetvl_e8m1(cblock);
    vuint8m1_t  vec_s8   = __riscv_vle8_v_u8m1(in, vl);
    vuint16m2_t vec_s16  = __riscv_vwcvtu_x_x_v_u16m2(vec_s8, vl);
    vl                   = __riscv_vsetvl_e16m2(cblock);
    vfloat32m4_t vec_f32 = __riscv_vfwcvt_f_xu_v_f32m4(vec_s16, vl);
    vl                   = __riscv_vsetvl_e32m4(cblock);
    vec_f32              = __riscv_vfsub_vf_f32m4(vec_f32, zero_point, vl);
    vec_f32              = __riscv_vfmul_vf_f32m4(vec_f32, scale, vl);
    __riscv_vse32_v_f32m4(out, vec_f32, vl);
}

SPINE_FORCE_INLINE void _spe_dequantize_s16_to_f32(int64_t &       vl,
                                                   int64_t         cblock,
                                                   const int16_t * in,
                                                   float *         out,
                                                   float           scale,
                                                   float           zero_point) {
    vl                   = __riscv_vsetvl_e16m2(cblock);
    vint16m2_t   vec_s16 = __riscv_vle16_v_i16m2(in, vl);
    vfloat32m4_t vec_f32 = __riscv_vfwcvt_f_x_v_f32m4(vec_s16, vl);
    vl                   = __riscv_vsetvl_e32m4(cblock);
    vec_f32              = __riscv_vfmul_vf_f32m4(vec_f32, scale, vl);
    vec_f32              = __riscv_vfsub_vf_f32m4(vec_f32, zero_point, vl);
    __riscv_vse32_v_f32m4(out, vec_f32, vl);
}

SPINE_FORCE_INLINE void _spe_dequantize_s32_to_f32(int64_t &       vl,
                                                   int64_t         cblock,
                                                   const int32_t * in,
                                                   float *         out,
                                                   float           scale,
                                                   float           zero_point) {
    vl                   = __riscv_vsetvl_e32m4(cblock);
    vint32m4_t   vec_s32 = __riscv_vle32_v_i32m4(in, vl);
    vfloat32m4_t vec_f32 = __riscv_vfmul_vf_f32m4(__riscv_vfcvt_f_x_v_f32m4(vec_s32, vl), scale, vl);
    vec_f32              = __riscv_vfsub_vf_f32m4(vec_f32, zero_point, vl);
    __riscv_vse32_v_f32m4(out, vec_f32, vl);
}

SPINE_FORCE_INLINE void _spe_dequantize_s8_to_f16(int64_t        n,
                                                  int64_t        c,
                                                  const int8_t * in,
                                                  _spe_fp16_ *   out,
                                                  const int8_t * scale,
                                                  const int8_t * zero_point) {
    __asm__ volatile(
        ".align               4                               \n\t"
        "LOOPN%=:                                             \n\t"
        "mv                   t3, %[len]                      \n\t"
        "flh                  fa5, 0(%[scale_ptr])            \n\t"
        "fcvt.s.h             fa4,fa5                         \n\t"
        "addi                 %[scale_ptr], %[scale_ptr], 2   \n\t"
        "mv                   t4, zero                        \n\t"
        "fcvt.s.w             fa5, t4                         \n\t"
        "beqz                 %[zp_ptr], mark1%=              \n\t"
        "lb                   t4, 0(%[zp_ptr])                \n\t"
        "addi                 %[zp_ptr], %[zp_ptr], 1         \n\t"
        "sext.b               t4,t4                           \n\t"
        "fcvt.s.w             fa5, t4                         \n\t"
        "mark1%=:                                             \n\t"
        "vsetvli              t1, x0, e32, m8, tu, mu         \n\t"
        "vfmv.v.f             v24, fa5                        \n\t"
        "LOOPC%=:                                             \n\t"
        "vsetvli              t0, t3, e8, m2, tu, mu          \n\t"
        "sub                  t3, t3, t0                      \n\t"
        "vle8.v               v0, (%[in])                     \n\t"
        "add                  %[in], %[in], t0                \n\t"
        "vwcvt.x.x.v          v8, v0                          \n\t"
        "vsetvli              t1, t0, e16, m4, tu, mu         \n\t"
        "vfwcvt.f.x.v         v0, v8                          \n\t"
        "vsetvli              t1, t0, e32, m8, tu, mu         \n\t"
        "vfsub.vv             v0, v0, v24                     \n\t"
        "vfmul.vf             v0, v0, fa4                     \n\t"
        "vsetvli              t1, t0, e16, m4, tu, mu         \n\t"
        "vfncvt.f.f.w         v8, v0                          \n\t"
        "vse16.v              v8, (%[out])                    \n\t"
        "slli                 t2, t1, 1                       \n\t"
        "add                  %[out], %[out], t2              \n\t"
        "bnez                 t3, LOOPC%=                     \n\t"
        "addi                 %[nn], %[nn], -1                \n\t"
        "bnez                 %[nn], LOOPN%=                  \n\t"
        : [in] "+&r"(in), [out] "+&r"(out), [scale_ptr] "+&r"(scale), [zp_ptr] "+&r"(zero_point), [nn] "+&r"(n)
        : [len] "r"(c)
        : "cc", "t0", "t1", "t2", "t3", "t4", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9",
          "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24",
          "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_dequantize_u8_to_f16(int64_t         n,
                                                  int64_t         c,
                                                  const uint8_t * in,
                                                  _spe_fp16_ *    out,
                                                  const int8_t *  scale,
                                                  const int8_t *  zero_point) {
    __asm__ volatile(
        ".align               4                               \n\t"
        "LOOPN%=:                                             \n\t"
        "mv                   t3, %[len]                      \n\t"
        "flh                  fa5, 0(%[scale_ptr])            \n\t"
        "fcvt.s.h             fa4,fa5                         \n\t"
        "addi                 %[scale_ptr], %[scale_ptr], 2   \n\t"
        "mv                   t4, zero                        \n\t"
        "fcvt.s.w             fa5, t4                         \n\t"
        "beqz                 %[zp_ptr], mark1%=              \n\t"
        "lb                   t4, 0(%[zp_ptr])                \n\t"
        "addi                 %[zp_ptr], %[zp_ptr], 1         \n\t"
        "zext.b               t4,t4                           \n\t"
        "fcvt.s.w             fa5, t4                         \n\t"
        "mark1%=:                                             \n\t"
        "vsetvli              t1, x0, e32, m8, tu, mu         \n\t"
        "vfmv.v.f             v24, fa5                        \n\t"
        "LOOPC%=:                                             \n\t"
        "vsetvli              t0, t3, e8, m2, tu, mu          \n\t"
        "sub                  t3, t3, t0                      \n\t"
        "vle8.v               v0, (%[in])                     \n\t"
        "add                  %[in], %[in], t0                \n\t"
        "vwcvtu.x.x.v         v8, v0                          \n\t"
        "vsetvli              t1, t0, e16, m4, tu, mu         \n\t"
        "vfwcvt.f.xu.v        v0, v8                          \n\t"
        "vsetvli              t1, t0, e32, m8, tu, mu         \n\t"
        "vfsub.vv             v0, v0, v24                     \n\t"
        "vfmul.vf             v0, v0, fa4                     \n\t"
        "vsetvli              t1, t0, e16, m4, tu, mu         \n\t"
        "vfncvt.f.f.w         v8, v0                          \n\t"
        "vse16.v              v8, (%[out])                    \n\t"
        "slli                 t2, t1, 1                       \n\t"
        "add                  %[out], %[out], t2              \n\t"
        "bnez                 t3, LOOPC%=                     \n\t"
        "addi                 %[nn], %[nn], -1                \n\t"
        "bnez                 %[nn], LOOPN%=                  \n\t"
        : [in] "+&r"(in), [out] "+&r"(out), [scale_ptr] "+&r"(scale), [zp_ptr] "+&r"(zero_point), [nn] "+&r"(n)
        : [len] "r"(c)
        : "cc", "t0", "t1", "t2", "t3", "t4", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9",
          "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24",
          "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}
}  // namespace mlir::speir::spekernel_ext::rvv::pointwise_detail
