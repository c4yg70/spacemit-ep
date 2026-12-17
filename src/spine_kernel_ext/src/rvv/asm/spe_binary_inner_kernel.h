// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// Migrated from spine-kernel RVV asm; retain its numerical algorithms.
#include <riscv_vector.h>

#include "spe_kernel_common_inner.h"

namespace mlir::speir::spekernel_ext::rvv::pointwise_detail {
using namespace mlir::speir::spekernel;

// _spe_fp16_
SPINE_FORCE_INLINE void _spe_binary_f16f16f16_add_vf(int64_t          n,
                                                     const void *     lhs,
                                                     const _spe_fp16_ rhs_val,
                                                     void *           out) {
    __asm__ volatile(
        //
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e16, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle16.v              v0, (%[lhs])                \n\t"
        "sh1add               %[lhs], t0, %[lhs]          \n\t"
        "vfadd.vf             v0, v0, %[rhs]              \n\t"
        "vse16.v              v0, (%[y])                  \n\t"
        "sh1add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [y] "+&r"(out)
        : [rhs] "f"(rhs_val)
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f16f16f16_add_vv(int64_t n, const void * lhs, const void * rhs, void * out) {
    __asm__ volatile(
        //
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e16, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle16.v              v0, (%[lhs])                \n\t"
        "sh1add               %[lhs], t0, %[lhs]          \n\t"
        "vle16.v              v8, (%[rhs])                \n\t"
        "sh1add               %[rhs], t0, %[rhs]          \n\t"
        "vfadd.vv             v0, v0, v8                  \n\t"
        "vse16.v              v0, (%[y])                  \n\t"
        "sh1add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [rhs] "+&r"(rhs), [y] "+&r"(out)
        :
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f16f16f16_sub_fv(int64_t          n,
                                                     const _spe_fp16_ lhs_val,
                                                     const void *     rhs,
                                                     void *           out) {
    __asm__ volatile(
        //
        "vsetvli              t0, %[n], e16, m4, tu, mu   \n\t"
        "vfmv.v.f             v16, %[val]                 \n\t"
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e16, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle16.v              v8, (%[rhs])                \n\t"
        "sh1add               %[rhs], t0, %[rhs]          \n\t"
        "vfsub.vv             v0, v16, v8                 \n\t"
        "vse16.v              v0, (%[y])                  \n\t"
        "sh1add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [rhs] "+&r"(rhs), [y] "+&r"(out)
        : [val] "f"(lhs_val)
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f16f16f16_sub_vf(int64_t          n,
                                                     const void *     lhs,
                                                     const _spe_fp16_ rhs_val,
                                                     void *           out) {
    __asm__ volatile(
        //
        "vsetvli              t0, %[n], e16, m4, tu, mu   \n\t"
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e16, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle16.v              v8, (%[lhs])                \n\t"
        "sh1add               %[lhs], t0, %[lhs]          \n\t"
        "vfsub.vf             v0, v8, %[val]              \n\t"
        "vse16.v              v0, (%[y])                  \n\t"
        "sh1add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [y] "+&r"(out)
        : [val] "f"(rhs_val)
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f16f16f16_sub_vv(int64_t n, const void * lhs, const void * rhs, void * out) {
    __asm__ volatile(
        //
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e16, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle16.v              v0, (%[lhs])                \n\t"
        "sh1add               %[lhs], t0, %[lhs]          \n\t"
        "vle16.v              v8, (%[rhs])                \n\t"
        "sh1add               %[rhs], t0, %[rhs]          \n\t"
        "vfsub.vv             v0, v0, v8                  \n\t"
        "vse16.v              v0, (%[y])                  \n\t"
        "sh1add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [rhs] "+&r"(rhs), [y] "+&r"(out)
        :
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f16f16f16_mul_vf(int64_t          n,
                                                     const void *     lhs,
                                                     const _spe_fp16_ rhs_val,
                                                     void *           out) {
    __asm__ volatile(
        //
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e16, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle16.v              v0, (%[lhs])                \n\t"
        "sh1add               %[lhs], t0, %[lhs]          \n\t"
        "vfmul.vf             v0, v0, %[rhs]              \n\t"
        "vse16.v              v0, (%[y])                  \n\t"
        "sh1add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [y] "+&r"(out)
        : [rhs] "f"(rhs_val)
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f16f16f16_mul_vv(int64_t n, const void * lhs, const void * rhs, void * out) {
    __asm__ volatile(
        //
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e16, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle16.v              v0, (%[lhs])                \n\t"
        "sh1add               %[lhs], t0, %[lhs]          \n\t"
        "vle16.v              v8, (%[rhs])                \n\t"
        "sh1add               %[rhs], t0, %[rhs]          \n\t"
        "vfmul.vv             v0, v0, v8                  \n\t"
        "vse16.v              v0, (%[y])                  \n\t"
        "sh1add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [rhs] "+&r"(rhs), [y] "+&r"(out)
        :
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f16f16f16_div_fv(int64_t          n,
                                                     const _spe_fp16_ lhs_val,
                                                     const void *     rhs,
                                                     void *           out) {
    __asm__ volatile(
        //
        "vsetvli              t0, %[n], e16, m4, tu, mu   \n\t"
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e16, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle16.v              v8, (%[rhs])                \n\t"
        "sh1add               %[rhs], t0, %[rhs]          \n\t"
        "vfrdiv.vf            v16, v8, %[val]             \n\t"
        "vse16.v              v16, (%[y])                 \n\t"
        "sh1add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [rhs] "+&r"(rhs), [y] "+&r"(out)
        : [val] "f"(lhs_val)
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f16f16f16_div_vf(int64_t          n,
                                                     const void *     lhs,
                                                     const _spe_fp16_ rhs_val,
                                                     void *           out) {
    __asm__ volatile(
        //
        "LOOP%=:                                        \n\t"
        "vsetvli              t0, %[n], e16, m4, tu, mu \n\t"
        "sub                  %[n], %[n], t0            \n\t"
        "vle16.v              v0, (%[lhs])              \n\t"
        "sh1add               %[lhs], t0, %[lhs]        \n\t"
        "vfmul.vf             v0, v0, %[val]            \n\t"
        "vse16.v              v0, (%[y])                \n\t"
        "sh1add               %[y], t0, %[y]            \n\t"
        "bnez                 %[n], LOOP%=              \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [y] "+&r"(out)
        : [val] "f"(rhs_val)
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f16f16f16_div_vv(int64_t n, const void * lhs, const void * rhs, void * out) {
    __asm__ volatile(
        //
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e16, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle16.v              v0, (%[lhs])                \n\t"
        "sh1add               %[lhs], t0, %[lhs]          \n\t"
        "vle16.v              v8, (%[rhs])                \n\t"
        "sh1add               %[rhs], t0, %[rhs]          \n\t"
        "vfdiv.vv             v0, v0, v8                  \n\t"
        "vse16.v              v0, (%[y])                  \n\t"
        "sh1add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [rhs] "+&r"(rhs), [y] "+&r"(out)
        :
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f16f16f16_muladd_vf(int64_t          n,
                                                        const void *     lhs,
                                                        const _spe_fp16_ rhs_val,
                                                        void *           out) {
    __asm__ volatile(
        //
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e16, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle16.v              v0, (%[lhs])                \n\t"
        "vle16.v              v4, (%[y])                  \n\t"
        "sh1add               %[lhs], t0, %[lhs]          \n\t"
        "vfmacc.vf            v4, %[rhs], v0              \n\t"
        "vse16.v              v4, (%[y])                  \n\t"
        "sh1add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [y] "+&r"(out)
        : [rhs] "f"(rhs_val)
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f16f16f16_muladd_vv(int64_t n, const void * lhs, const void * rhs, void * out) {
    __asm__ volatile(
        //
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e16, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle16.v              v0, (%[lhs])                \n\t"
        "vle16.v              v4, (%[y])                  \n\t"
        "sh1add               %[lhs], t0, %[lhs]          \n\t"
        "vle16.v              v8, (%[rhs])                \n\t"
        "sh1add               %[rhs], t0, %[rhs]          \n\t"
        "vfmacc.vv            v4, v0, v8                  \n\t"
        "vse16.v              v4, (%[y])                  \n\t"
        "sh1add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [rhs] "+&r"(rhs), [y] "+&r"(out)
        :
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

// float

SPINE_FORCE_INLINE void _spe_binary_f32f32f32_add_vf(int64_t n, const void * lhs, const float rhs_val, void * out) {
    __asm__ volatile(
        //
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e32, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle32.v              v0, (%[lhs])                \n\t"
        "sh2add               %[lhs], t0, %[lhs]          \n\t"
        "vfadd.vf             v0, v0, %[rhs]              \n\t"
        "vse32.v              v0, (%[y])                  \n\t"
        "sh2add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [y] "+&r"(out)
        : [rhs] "f"(rhs_val)
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f32f32f32_add_vv(int64_t n, const void * lhs, const void * rhs, void * out) {
    __asm__ volatile(
        //
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e32, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle32.v              v0, (%[lhs])                \n\t"
        "sh2add               %[lhs], t0, %[lhs]          \n\t"
        "vle32.v              v8, (%[rhs])                \n\t"
        "sh2add               %[rhs], t0, %[rhs]          \n\t"
        "vfadd.vv             v0, v0, v8                  \n\t"
        "vse32.v              v0, (%[y])                  \n\t"
        "sh2add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [rhs] "+&r"(rhs), [y] "+&r"(out)
        :
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f32f32f32_sub_fv(int64_t n, const float lhs_val, const void * rhs, void * out) {
    __asm__ volatile(
        //
        "vsetvli              t0, %[n], e32, m4, tu, mu   \n\t"
        "vfmv.v.f             v16, %[val]                 \n\t"
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e32, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle32.v              v8, (%[rhs])                \n\t"
        "sh2add               %[rhs], t0, %[rhs]          \n\t"
        "vfsub.vv             v0, v16, v8                 \n\t"
        "vse32.v              v0, (%[y])                  \n\t"
        "sh2add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [rhs] "+&r"(rhs), [y] "+&r"(out)
        : [val] "f"(lhs_val)
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f32f32f32_sub_vf(int64_t n, const void * lhs, const float rhs_val, void * out) {
    __asm__ volatile(
        //
        "vsetvli              t0, %[n], e32, m4, tu, mu   \n\t"
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e32, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle32.v              v8, (%[lhs])                \n\t"
        "sh2add               %[lhs], t0, %[lhs]          \n\t"
        "vfsub.vf             v0, v8, %[val]              \n\t"
        "vse32.v              v0, (%[y])                  \n\t"
        "sh2add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [y] "+&r"(out)
        : [val] "f"(rhs_val)
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f32f32f32_sub_vv(int64_t n, const void * lhs, const void * rhs, void * out) {
    __asm__ volatile(
        //
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e32, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle32.v              v0, (%[lhs])                \n\t"
        "sh2add               %[lhs], t0, %[lhs]          \n\t"
        "vle32.v              v8, (%[rhs])                \n\t"
        "sh2add               %[rhs], t0, %[rhs]          \n\t"
        "vfsub.vv             v0, v0, v8                  \n\t"
        "vse32.v              v0, (%[y])                  \n\t"
        "sh2add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [rhs] "+&r"(rhs), [y] "+&r"(out)
        :
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f32f32f32_mul_vf(int64_t n, const void * lhs, const float rhs_val, void * out) {
    __asm__ volatile(
        //
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e32, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle32.v              v0, (%[lhs])                \n\t"
        "sh2add               %[lhs], t0, %[lhs]          \n\t"
        "vfmul.vf             v0, v0, %[rhs]              \n\t"
        "vse32.v              v0, (%[y])                  \n\t"
        "sh2add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [y] "+&r"(out)
        : [rhs] "f"(rhs_val)
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f32f32f32_mul_vv(int64_t n, const void * lhs, const void * rhs, void * out) {
    __asm__ volatile(
        //
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e32, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle32.v              v0, (%[lhs])                \n\t"
        "sh2add               %[lhs], t0, %[lhs]          \n\t"
        "vle32.v              v8, (%[rhs])                \n\t"
        "sh2add               %[rhs], t0, %[rhs]          \n\t"
        "vfmul.vv             v0, v0, v8                  \n\t"
        "vse32.v              v0, (%[y])                  \n\t"
        "sh2add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [rhs] "+&r"(rhs), [y] "+&r"(out)
        :
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f32f32f32_div_fv(int64_t n, const float rhs_val, const void * lhs, void * out) {
    __asm__ volatile(
        //
        "LOOP%=:                                        \n\t"
        "vsetvli              t0, %[n], e32, m4, tu, mu \n\t"
        "sub                  %[n], %[n], t0            \n\t"
        "vle32.v              v0, (%[lhs])              \n\t"
        "sh2add               %[lhs], t0, %[lhs]        \n\t"
        "vfrdiv.vf            v0, v0, %[rhs]            \n\t"
        "vse32.v              v0, (%[y])                \n\t"
        "sh2add               %[y], t0, %[y]            \n\t"
        "bnez                 %[n], LOOP%=              \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [y] "+&r"(out)
        : [rhs] "f"(rhs_val)
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f32f32f32_div_vf(int64_t n, const void * lhs, const float rhs_val, void * out) {
    __asm__ volatile(
        //
        "LOOP%=:                                        \n\t"
        "vsetvli              t0, %[n], e32, m4, tu, mu \n\t"
        "sub                  %[n], %[n], t0            \n\t"
        "vle32.v              v0, (%[lhs])              \n\t"
        "sh2add               %[lhs], t0, %[lhs]        \n\t"
        "vfmul.vf             v0, v0, %[rhs]            \n\t"
        "vse32.v              v0, (%[y])                \n\t"
        "sh2add               %[y], t0, %[y]            \n\t"
        "bnez                 %[n], LOOP%=              \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [y] "+&r"(out)
        : [rhs] "f"(rhs_val)
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f32f32f32_div_vv(int64_t n, const void * lhs, const void * rhs, void * out) {
    __asm__ volatile(
        //
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e32, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle32.v              v0, (%[lhs])                \n\t"
        "sh2add               %[lhs], t0, %[lhs]          \n\t"
        "vle32.v              v8, (%[rhs])                \n\t"
        "sh2add               %[rhs], t0, %[rhs]          \n\t"
        "vfdiv.vv             v0, v0, v8                  \n\t"
        "vse32.v              v0, (%[y])                  \n\t"
        "sh2add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [rhs] "+&r"(rhs), [y] "+&r"(out)
        :
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f32f32f32_muladd_vf(int64_t n, const void * lhs, const float rhs_val, void * out) {
    __asm__ volatile(
        //
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e32, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle32.v              v0, (%[lhs])                \n\t"
        "vle32.v              v4, (%[y])                  \n\t"
        "sh2add               %[lhs], t0, %[lhs]          \n\t"
        "vfmacc.vf            v4, %[rhs], v0              \n\t"
        "vse32.v              v4, (%[y])                  \n\t"
        "sh2add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [y] "+&r"(out)
        : [rhs] "f"(rhs_val)
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f32f32f32_muladd_vv(int64_t n, const void * lhs, const void * rhs, void * out) {
    __asm__ volatile(
        //
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e32, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle32.v              v0, (%[lhs])                \n\t"
        "vle32.v              v4, (%[y])                  \n\t"
        "sh2add               %[lhs], t0, %[lhs]          \n\t"
        "vle32.v              v8, (%[rhs])                \n\t"
        "sh2add               %[rhs], t0, %[rhs]          \n\t"
        "vfmacc.vv            v4, v0, v8                  \n\t"
        "vse32.v              v4, (%[y])                  \n\t"
        "sh2add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [rhs] "+&r"(rhs), [y] "+&r"(out)
        :
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f32f32f16_mul_vf(int64_t n, const void * lhs, const float rhs_val, void * out) {
    __asm__ volatile(
        //
        "LOOP%=:                                      \n\t"
        "vsetvli              t0, %[n], e32, m4, tu, mu   \n\t"
        "sub                  %[n], %[n], t0          \n\t"
        "vle32.v              v0, (%[lhs])            \n\t"
        "sh2add               %[lhs], t0, %[lhs]      \n\t"
        "vfmul.vf             v0, v0, %[rhs]          \n\t"
        "vsetvli              t0, t0, e16, m2, tu, mu \n\t"
        "vfncvt.f.f.w         v0, v0                  \n\t"
        "vse16.v              v0, (%[y])              \n\t"
        "sh1add               %[y], t0, %[y]          \n\t"
        "bnez                 %[n], LOOP%=            \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [y] "+&r"(out)
        : [rhs] "f"(rhs_val)
        : "memory", "cc",
          "t0"
          //
          ,
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

// pow

#define PI    3.14159265359
#define _PI   -3.14159265359
#define PI_2  1.570796326795
#define _PI_2 -1.570796326795
const int pow_nan   = 0xffffffff;
const int sign_mask = 0x80000000;

SPINE_FORCE_INLINE void vec_vec_ln(int64_t n, const float * src1, const float * src2, float * dst) {}

SPINE_FORCE_INLINE void scl_vec_ln_for_pow(int64_t n, const float * src, float * dst, const float s_value) {
    // LN(abs_a) * s_value
    const float        SQRTHF   = 0.707106781186547524;
    const float        log_p0   = 7.0376836292E-2;
    const float        log_p1   = -1.1514610310E-1;
    const float        log_p2   = 1.1676998740E-1;
    const float        log_p3   = -1.2420140846E-1;
    const float        log_p4   = +1.4249322787E-1;
    const float        log_p5   = -1.6668057665E-1;
    const float        log_p6   = +2.0000714765E-1;
    const float        log_p7   = -2.4999993993E-1;
    const float        log_p8   = +3.3333331174E-1;
    const float        log_q1   = -2.12194440e-4;
    const float        log_q2   = 0.693359375;
    const unsigned int log_0x7f = 0x7f;

    const int min_norm_pos  = 0x00800000;
    const int inv_mant_mask = ~0xff800000;
    const int lns_inv_inf   = 0xff800000;

    __asm__ volatile(
        "LOOP_K%=:                                          \n\t"
        "vsetvli              t2, %[N], e32, m4, tu, mu     \n\t"
        "vle32.v              v4, (%[SRC])                  \n\t"
        "sh2add               %[SRC], t2, %[SRC]            \n\t"
        "vfabs.v              v4, v4                        \n\t"
        "vmv.v.x              v8, %[min_norm_pos]           \n\t"
        "vfmv.v.f             v16, %[fhalf]                 \n\t"
        "sub                  %[N], %[N], t2                \n\t"
        "vfmax.vv             v8, v4, v8                    \n\t"
        "vsrl.vi              v12, v8, 23                   \n\t"
        "vand.vx              v8, v8, %[inv_mant_mask]      \n\t"
        "vor.vv               v8, v8, v16                   \n\t"
        "vsub.vx              v12, v12, %[log_0x7f]         \n\t"
        "vfcvt.f.x.v          v12, v12                      \n\t"
        "vmflt.vf             v0, v8, %[SQRTHF]             \n\t"
        "vfadd.vf             v12, v12, %[fone]             \n\t"
        "vfadd.vv             v8, v8, v8, v0.t              \n\t"
        "vfsub.vf             v8, v8, %[fone]               \n\t"
        "vfsub.vf             v12, v12, %[fone], v0.t       \n\t"
        "vfmul.vv             v20, v8, v8                   \n\t"
        "vfmv.v.f             v28, %[log_p0]                \n\t"
        "vfmul.vv             v24, v28, v8                  \n\t"
        "vfadd.vf             v24, v24, %[log_p1]           \n\t"
        "vfmul.vv             v28, v24, v8                  \n\t"
        "vfadd.vf             v28, v28, %[log_p2]           \n\t"
        "vfmul.vv             v24, v28, v8                  \n\t"
        "vfadd.vf             v24, v24, %[log_p3]           \n\t"
        "vfmul.vv             v28, v24, v8                  \n\t"
        "vfadd.vf             v28, v28, %[log_p4]           \n\t"
        "vfmul.vv             v24, v28, v8                  \n\t"
        "vfadd.vf             v24, v24, %[log_p5]           \n\t"
        "vfmul.vv             v28, v24, v8                  \n\t"
        "vfadd.vf             v28, v28, %[log_p6]           \n\t"
        "vfmul.vv             v24, v28, v8                  \n\t"
        "vfadd.vf             v24, v24, %[log_p7]           \n\t"
        "vfmul.vv             v28, v24, v8                  \n\t"
        "vfadd.vf             v28, v28, %[log_p8]           \n\t"
        "vfmul.vv             v24, v28, v8                  \n\t"
        "vfmul.vv             v28, v24, v20                 \n\t"
        "vfmacc.vf            v28, %[log_q1], v12           \n\t"
        "vfmul.vf             v24, v20, %[fhalf]            \n\t"
        "vfsub.vv             v28, v28, v24                 \n\t"
        "vfadd.vv             v28, v28, v8                  \n\t"
        "vfmacc.vf            v28, %[log_q2], v12           \n\t"
        "vmfeq.vf             v0, v4, %[fzero]              \n\t"
        "vmerge.vxm           v24, v28, %[lns_inv_inf], v0  \n\t"
        "vfmul.vf             v28, v24, %[s_value]          \n\t"
        "vse32.v              v28, (%[DST])                 \n\t"
        "sh2add               %[DST], t2, %[DST]            \n\t"
        "bnez                 %[N], LOOP_K%=                \n\t"

        : [SRC] "+&r"(src), [DST] "+&r"(dst), [N] "+&r"(n)
        : [SQRTHF] "f"(SQRTHF), [fhalf] "f"(0.5f), [fone] "f"(1.0f), [fzero] "f"(0.0f), [log_p0] "f"(log_p0),
          [log_p1] "f"(log_p1), [log_p2] "f"(log_p2), [log_p3] "f"(log_p3), [log_p4] "f"(log_p4), [log_p5] "f"(log_p5),
          [log_p6] "f"(log_p6), [log_p7] "f"(log_p7), [log_p8] "f"(log_p8), [log_q1] "f"(log_q1), [log_q2] "f"(log_q2),
          [log_0x7f] "r"(log_0x7f), [min_norm_pos] "r"(min_norm_pos), [inv_mant_mask] "r"(inv_mant_mask),
          [lns_inv_inf] "r"(lns_inv_inf), [s_value] "f"(s_value)
        : "memory", "cc", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
          "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void scl_vec_exp(int64_t n, const float * src, float * dst) {
    float LowerRange      = -103.9720840454f;
    float UpperRange      = 88.7762626647950f;
    float RoundingBias    = 12582912.f;
    float Log2Reciprocal  = 1.44269504088896341f;
    float Log2High        = -6.93145752e-1f;
    float Log2Low         = -1.42860677e-6f;
    float poly_0          = 0x1.694000p-10;
    float poly_1          = 0x1.125edcp-7;
    float poly_2          = 0x1.555b5ap-5;
    float poly_3          = 0x1.555450p-3;
    float poly_4          = 0x1.fffff6p-2;
    float poly_56         = 0x1.000000p+0;
    int   MinimumExponent = 0xC1000000;
    int   MaximumExponent = 0x3F800000;

    __asm__ volatile(
        "addi                 t2, %[N], 0                   \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli              t0, t2, e32, m8, tu, mu       \n\t"
        "vle32.v              v0, (%[SRC])                  \n\t"
        "sh2add               %[SRC], t0, %[SRC]            \n\t"
        "vfmv.v.f             v8, %[RoundingBias]           \n\t"
        "vfmv.v.f             v24, %[poly_0]                \n\t"
        "sub                  t2, t2, t0                    \n\t"
        "vfmax.vf             v0, v0, %[LowerRange]         \n\t"
        "vfmin.vf             v0, v0, %[UpperRange]         \n\t"
        "vfmacc.vf            v8, %[Log2Reciprocal], v0     \n\t"
        "vfsub.vf             v16, v8, %[RoundingBias]      \n\t"
        "vfmacc.vf            v0, %[Log2High], v16          \n\t"
        "vfmacc.vf            v0, %[Log2Low], v16           \n\t"
        "vfmv.v.f             v16, %[poly_1]                \n\t"
        "vfmadd.vv            v24, v0, v16                  \n\t"
        "vfmv.v.f             v16, %[poly_2]                \n\t"
        "vfmadd.vv            v24, v0, v16                  \n\t"
        "vfmv.v.f             v16, %[poly_3]                \n\t"
        "vfmadd.vv            v24, v0, v16                  \n\t"
        "vfmv.v.f             v16, %[poly_4]                \n\t"
        "vfmadd.vv            v24, v0, v16                  \n\t"
        "vfmv.v.f             v16, %[poly_56]               \n\t"
        "vfmadd.vv            v24, v0, v16                  \n\t"
        "vsll.vi              v8, v8, 23                    \n\t"
        "vmin.vx              v16, v8, %[MaximumExponent]   \n\t"
        "vmax.vx              v16, v16, %[MinimumExponent]  \n\t"
        "vsub.vv              v8, v8, v16                   \n\t"
        "vadd.vx              v8, v8, %[MaximumExponent]    \n\t"
        "vadd.vx              v16, v16, %[MaximumExponent]  \n\t"
        "vfmul.vv             v0, v0, v8                    \n\t"
        "vfmadd.vv            v24, v0, v8                   \n\t"
        "vfmul.vv             v24, v24, v16                 \n\t"
        "vse32.v              v24, (%[DST])                 \n\t"
        "sh2add               %[DST], t0, %[DST]            \n\t"
        "bnez                 t2, LOOP_N%=                  \n\t"

        : [SRC] "+&r"(src), [DST] "+&r"(dst)
        : [N] "r"(n), [LowerRange] "f"(LowerRange), [UpperRange] "f"(UpperRange), [RoundingBias] "f"(RoundingBias),
          [Log2Reciprocal] "f"(Log2Reciprocal), [Log2High] "f"(Log2High), [Log2Low] "f"(Log2Low),
          [MaximumExponent] "r"(MaximumExponent), [MinimumExponent] "r"(MinimumExponent), [poly_0] "f"(poly_0),
          [poly_1] "f"(poly_1), [poly_2] "f"(poly_2), [poly_3] "f"(poly_3), [poly_4] "f"(poly_4), [poly_56] "f"(poly_56)
        : "memory", "cc", "t2", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f32f32f32_pow_vv(int64_t n, const void * lhs, const void * rhs, void * out) {
    // params for ln(x)
    const float        SQRTHF   = 0.707106781186547524;
    const float        log_p0   = 7.0376836292E-2;
    const float        log_p1   = -1.1514610310E-1;
    const float        log_p2   = 1.1676998740E-1;
    const float        log_p3   = -1.2420140846E-1;
    const float        log_p4   = +1.4249322787E-1;
    const float        log_p5   = -1.6668057665E-1;
    const float        log_p6   = +2.0000714765E-1;
    const float        log_p7   = -2.4999993993E-1;
    const float        log_p8   = +3.3333331174E-1;
    const float        log_q1   = -2.12194440e-4;
    const float        log_q2   = 0.693359375;
    const unsigned int log_0x7f = 0x7f;

    const int min_norm_pos  = 0x00800000;
    const int inv_mant_mask = ~0xff800000;
    const int lns_inv_inf   = 0xef800000;  // inf = 0xef800000, -inf=0xff800000
    const int lns_nan       = 0xffffffff;

// params for exp(x)
#define SPINE_ROUNDING_BIAS_MAGIC 12582912.f
    float   LowerRange      = -103.9720840454f;
    float   UpperRange      = 88.7762626647950f;
    float   RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    float   Log2Reciprocal  = 1.44269504088896341f;
    float   Log2High        = -6.93145752e-1f;
    float   Log2Low         = -1.42860677e-6f;
    float   poly_0          = 0x1.694000p-10;  // ≈ 0.0013771
    float   poly_1          = 0x1.125edcp-7;   // ≈ 0.00837735
    float   poly_2          = 0x1.555b5ap-5;   // ≈ 0.0416695
    float   poly_3          = 0x1.555450p-3;   // ≈ 0.166665
    float   poly_4          = 0x1.fffff6p-2;   // ≈ 0.49999985
    float   poly_56         = 0x1.000000p+0;   // ≈ 1.0
    int32_t MinimumExponent = int32_t(0xC1000000);
    int32_t MaximumExponent = int32_t(0x3F800000);
    __asm__ volatile(
        "LOOP_K%=:                                            \n\t"

        "vsetvli              t2, %[N], e32, m4, tu, mu       \n\t"
        "vle32.v              v4, (%[SRC1])                   \n\t"
        "sh2add               %[SRC1], t2, %[SRC1]            \n\t"
        "vmv.v.x              v8, %[min_norm_pos]             \n\t"
        "vfmv.v.f             v16, %[fhalf]                   \n\t"
        "sub                  %[N], %[N], t2                  \n\t"

        "vfmax.vv             v8, v4, v8                      \n\t"
        "vsrl.vi              v12, v8, 23                     \n\t"
        "vand.vx              v8, v8, %[inv_mant_mask]        \n\t"
        "vor.vv               v8, v8, v16                     \n\t"
        "vle32.v              v16, (%[SRC2])                  \n\t"
        "sh2add               %[SRC2], t2, %[SRC2]            \n\t"
        "vsub.vx              v12, v12, %[log_0x7f]           \n\t"
        "vfcvt.f.x.v          v12, v12                        \n\t"
        "vmflt.vf             v0, v8, %[SQRTHF]               \n\t"
        "vfadd.vf             v12, v12, %[fone]               \n\t"
        "vfadd.vv             v8, v8, v8, v0.t                \n\t"
        "vfsub.vf             v8, v8, %[fone]                 \n\t"
        "vfsub.vf             v12, v12, %[fone], v0.t         \n\t"

        "vfmul.vv             v20, v8, v8                     \n\t"
        "vfmv.v.f             v28, %[log_p0]                  \n\t"
        "vfmul.vv             v24, v28, v8                    \n\t"
        "vfadd.vf             v24, v24, %[log_p1]             \n\t"
        "vfmul.vv             v28, v24, v8                    \n\t"
        "vfadd.vf             v28, v28, %[log_p2]             \n\t"
        "vfmul.vv             v24, v28, v8                    \n\t"
        "vfadd.vf             v24, v24, %[log_p3]             \n\t"
        "vfmul.vv             v28, v24, v8                    \n\t"
        "vfadd.vf             v28, v28, %[log_p4]             \n\t"
        "vfmul.vv             v24, v28, v8                    \n\t"
        "vfadd.vf             v24, v24, %[log_p5]             \n\t"
        "vfmul.vv             v28, v24, v8                    \n\t"
        "vfadd.vf             v28, v28, %[log_p6]             \n\t"
        "vfmul.vv             v24, v28, v8                    \n\t"
        "vfadd.vf             v24, v24, %[log_p7]             \n\t"
        "vfmul.vv             v28, v24, v8                    \n\t"
        "vfadd.vf             v28, v28, %[log_p8]             \n\t"
        "vfmul.vv             v24, v28, v8                    \n\t"
        "vfmul.vv             v28, v24, v20                   \n\t"

        "vfmacc.vf            v28, %[log_q1], v12             \n\t"
        "vfmul.vf             v24, v20, %[fhalf]              \n\t"
        "vfsub.vv             v28, v28, v24                   \n\t"
        "vfadd.vv             v28, v28, v8                    \n\t"
        "vfmacc.vf            v28, %[log_q2], v12             \n\t"

        "vmfeq.vf             v0, v4, %[fzero]                \n\t"
        "vmerge.vxm           v24, v28, %[lns_inv_inf], v0    \n\t"
        "vmflt.vf             v0, v4, %[fzero]                \n\t"
        "vmerge.vxm           v28, v24, %[lns_nan], v0        \n\t"  // v28 = ln(x)
        // v0 = y *  ln(x)
        "vfmul.vv             v0, v16, v28                    \n\t"

        // start calculate out = e ^ (y * ln(x))
        // v8 = RoundingBias = 12582912.f = 0x4B400000
        "li                   t0, 0x4B400000                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmv.v.f             v8, ft0                         \n\t"
        // v24 = poly_0 = 0x1.694000p-10 ≈ 0.0013771 = 0x3AB47FCF
        "li                   t0, 0x3AB47FCF                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmv.v.f             v24, ft0                        \n\t"
        // ft0 = LowerRange = -103.9720840454  = 0xC2CFF1B5
        "li                   t0, 0xC2CFF1B5                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmax.vf             v0, v0, ft0                     \n\t"
        // ft0 = UpperRange = 88.7762626647950  = 0x42B18D72
        "li                   t0, 0x42B18D72                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmin.vf             v0, v0, ft0                     \n\t"
        // ft0 = Log2Reciprocal = 1.44269504088896341  = 0x3FB8AA3B
        "li                   t0, 0x3FB8AA3B                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmacc.vf            v8, ft0, v0                     \n\t"
        // ft0 = RoundingBias = 12582912.f = 0x4B400000
        "li                   t0, 0x4B400000                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfsub.vf             v20, v8, ft0                    \n\t"
        // ft0 = Log2High = -0.693145752 = 0xBF317200
        "li                   t0, 0xBF317200                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmacc.vf            v0, ft0, v20                    \n\t"
        // ft0 = Log2Low = -0.00000142860677 = 0xB5BFBE8E
        "li                   t0, 0xB5BFBE8E                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmacc.vf            v0, ft0, v20                    \n\t"
        // ft0 = poly_1 = 0x1.125edcp-7 ≈ 0.00837735 = 0x3C094127
        "li                   t0, 0x3C094127                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmv.v.f             v20, ft0                        \n\t"
        "vfmadd.vv            v24, v0, v20                    \n\t"
        // ft0 = poly_2 = = 0x1.555b5ap-5 ≈ 0.0416695 = 0x3D2AADA3
        "li                   t0, 0x3D2AADA3                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmv.v.f             v20, ft0                        \n\t"
        "vfmadd.vv            v24, v0, v20                    \n\t"
        // ft0 = poly_3 = = 0x1.555450p-3 ≈ 0.166665 = 0x3E2AAA3B
        "li                   t0, 0x3E2AAA3B                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmv.v.f             v20, ft0                        \n\t"
        "vfmadd.vv            v24, v0, v20                    \n\t"
        // ft0 = poly_4 = 0x1.fffff6p-2 ≈ 0.49999985 = 0x3EFFFFFB
        "li                   t0, 0x3EFFFFFB                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmv.v.f             v20, ft0                        \n\t"
        "vfmadd.vv            v24, v0, v20                    \n\t"
        // ft0 = poly_56 = 0x1.000000p+0 ≈ 1.0 = 0x3F800000
        "li                   t0, 0x3F800000                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmv.v.f             v20, ft0                        \n\t"
        "vfmadd.vv            v24, v0, v20                    \n\t"
        "vsll.vi              v8, v8, 23                      \n\t"
        "vmin.vx              v20, v8, %[MaximumExponent]     \n\t"
        "vmax.vx              v20, v20, %[MinimumExponent]    \n\t"
        "vsub.vv              v8, v8, v20                     \n\t"
        "vadd.vx              v8, v8, %[MaximumExponent]      \n\t"
        "vadd.vx              v20, v20, %[MaximumExponent]    \n\t"
        "vfmul.vv             v0, v0, v8                      \n\t"
        "vfmadd.vv            v24, v0, v8                     \n\t"
        "vfmul.vv             v24, v24, v20                   \n\t"

        // case 1 : base = 0, if exp < 0, return INF
        "vmfeq.vf             v20, v4, %[fzero]               \n\t"
        "vmflt.vf             v28, v16, %[fzero]              \n\t"
        "vmand.mm             v0, v20, v28                    \n\t"
        "vmerge.vxm           v24, v24, %[lns_inv_inf], v0    \n\t"

        // case 2 : base < 0 and exp is not a integer, return NaN
        "vfcvt.x.f.v          v20, v16                        \n\t"
        "vfcvt.f.x.v          v28, v20                        \n\t"
        "vmfne.vv             v20, v28, v16                   \n\t"
        "vmflt.vf             v28, v4, %[fzero]               \n\t"
        "vmand.mm             v0, v20, v28                    \n\t"
        "vmerge.vxm           v24, v24, %[lns_nan], v0        \n\t"

        "vse32.v              v24, (%[DST])                   \n\t"
        "sh2add               %[DST], t2, %[DST]              \n\t"
        "bnez                 %[N], LOOP_K%=                  \n\t"

        : [SRC1] "+&r"(lhs), [SRC2] "+&r"(rhs), [DST] "+&r"(out), [N] "+&r"(n)
        : [SQRTHF] "f"(SQRTHF), [fhalf] "f"(0.5f), [fone] "f"(1.0f), [fzero] "f"(0.0f), [log_p0] "f"(log_p0),
          [log_p1] "f"(log_p1), [log_p2] "f"(log_p2), [log_p3] "f"(log_p3), [log_p4] "f"(log_p4), [log_p5] "f"(log_p5),
          [log_p6] "f"(log_p6), [log_p7] "f"(log_p7), [log_p8] "f"(log_p8), [log_q1] "f"(log_q1), [log_q2] "f"(log_q2),
          [log_0x7f] "r"(log_0x7f), [min_norm_pos] "r"(min_norm_pos), [inv_mant_mask] "r"(inv_mant_mask),
          [lns_inv_inf] "r"(lns_inv_inf), [lns_nan] "r"(lns_nan), [MaximumExponent] "r"(MaximumExponent),
          [MinimumExponent] "r"(MinimumExponent)
        : "memory", "cc", "t0", "t2", "ft0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f32f32f32_pow_vf(int64_t n, const void * lhs, const float rhs_val, void * out) {
    float       abs_b   = rhs_val < 0.0f ? -rhs_val : rhs_val;
    float       floor_b = (float) ((int) rhs_val);
    int         exp1    = (int) rhs_val;
    const float nan     = *((float *) &pow_nan);

    if (abs_b == 0.0f) {
        /* y = 0 then 1.0f */
        __asm__ volatile(

            "vsetvli            t0, zero, e32, m8, tu, mu   \n\t"
            "vfmv.v.f           v0, %[fone]                 \n\t"
            "LOOP_N%=:                                      \n\t"
            "vsetvli            t0, %[N], e32, m8, tu, mu   \n\t"
            "sub                %[N], %[N], t0              \n\t"
            "vse32.v            v0, (%[DST])                \n\t"
            "sh2add             %[DST], t0, %[DST]          \n\t"
            "bnez               %[N], LOOP_N%=              \n\t"

            : [DST] "+&r"(out), [N] "+&r"(n)
            : [fone] "f"(1.0f)
            : "memory", "cc", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
              "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "v30", "v31");
        return;
    }

    scl_vec_ln_for_pow(n, (const float *) lhs, (float *) out, rhs_val);

    scl_vec_exp(n, (float *) out, (float *) out);

    if (rhs_val == floor_b) {
        if (exp1 % 2 == 0) {
            return;
        }
        __asm__ volatile(

            "LOOP_N%=:                                      \n\t"
            "vsetvli            t0, %[N], e32, m4, tu, mu   \n\t"
            "sub                %[N], %[N], t0              \n\t"
            "vle32.v            v0, (%[A])                  \n\t"
            "sh2add             %[A], t0, %[A]              \n\t"
            "vle32.v            v4, (%[C])                  \n\t"
            "vand.vx            v8, v0, %[sign_mask]        \n\t"
            "vor.vv             v12, v8, v4                 \n\t"
            "vse32.v            v12, (%[C])                 \n\t"
            "sh2add             %[C], t0, %[C]              \n\t"
            "bnez               %[N], LOOP_N%=              \n\t"

            : [A] "+&r"(lhs), [C] "+&r"(out), [N] "+&r"(n)
            : [sign_mask] "r"(sign_mask)
            : "memory", "cc", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
              "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "v30", "v31");
        return;
    }
    if (exp1 % 2 == 0) {
        __asm__ volatile(
            "LOOP_N%=:                                      \n\t"
            "vsetvli            t0, %[N], e32, m4, tu, mu   \n\t"
            "sub                %[N], %[N], t0              \n\t"
            "vle32.v            v4, (%[A])                  \n\t"
            "sh2add             %[A], t0, %[A]              \n\t"
            "vle32.v            v8, (%[C])                  \n\t"
            "vmflt.vf           v0, v4, %[fzero]            \n\t"
            "vfmerge.vfm        v16, v8, %[nan], v0         \n\t"
            "vse32.v            v16, (%[C])                 \n\t"
            "sh2add             %[C], t0, %[C]              \n\t"
            "bnez               %[N], LOOP_N%=              \n\t"

            : [A] "+&r"(lhs), [C] "+&r"(out), [N] "+&r"(n)
            : [sign_mask] "r"(sign_mask), [fzero] "f"(0.0f), [nan] "f"(nan)
            : "memory", "cc", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
              "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "v30", "v31");
    } else {
        __asm__ volatile(

            "LOOP_N%=:                                      \n\t"
            "vsetvli            t0, %[N], e32, m4, tu, mu   \n\t"
            "sub                %[N], %[N], t0              \n\t"
            "vle32.v            v4, (%[A])                  \n\t"
            "sh2add             %[A], t0, %[A]              \n\t"
            "vle32.v            v8, (%[C])                  \n\t"
            "vand.vx            v12, v4, %[sign_mask]       \n\t"
            "vor.vv             v16, v12, v8                \n\t"
            "vmflt.vf           v0, v4, %[fzero]            \n\t"
            "vfmerge.vfm        v20, v16, %[nan], v0        \n\t"
            "vse32.v            v20, (%[C])                 \n\t"
            "sh2add             %[C], t0, %[C]              \n\t"
            "bnez               %[N], LOOP_N%=              \n\t"

            : [A] "+&r"(lhs), [C] "+&r"(out), [N] "+&r"(n)
            : [sign_mask] "r"(sign_mask), [fzero] "f"(0.0f), [nan] "f"(nan)
            : "memory", "cc", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
              "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "v30", "v31");
    }
}

SPINE_FORCE_INLINE void _spe_binary_f32f32f32_pow_fv(int64_t n, const float lhs_val, const void * rhs, void * out) {
    // params for ln(x)
    const float        SQRTHF   = 0.707106781186547524;
    const float        log_p0   = 7.0376836292E-2;
    const float        log_p1   = -1.1514610310E-1;
    const float        log_p2   = 1.1676998740E-1;
    const float        log_p3   = -1.2420140846E-1;
    const float        log_p4   = +1.4249322787E-1;
    const float        log_p5   = -1.6668057665E-1;
    const float        log_p6   = +2.0000714765E-1;
    const float        log_p7   = -2.4999993993E-1;
    const float        log_p8   = +3.3333331174E-1;
    const float        log_q1   = -2.12194440e-4;
    const float        log_q2   = 0.693359375;
    const unsigned int log_0x7f = 0x7f;

    const int min_norm_pos  = 0x00800000;
    const int inv_mant_mask = ~0xff800000;
    const int lns_inv_inf   = 0xef800000;  // inf = 0xef800000, -inf=0xff800000
    const int lns_nan       = 0xffffffff;

// params for exp(x)
#define SPINE_ROUNDING_BIAS_MAGIC 12582912.f
    float   LowerRange      = -103.9720840454f;
    float   UpperRange      = 88.7762626647950f;
    float   RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    float   Log2Reciprocal  = 1.44269504088896341f;
    float   Log2High        = -6.93145752e-1f;
    float   Log2Low         = -1.42860677e-6f;
    float   poly_0          = 0x1.694000p-10;  // ≈ 0.0013771
    float   poly_1          = 0x1.125edcp-7;   // ≈ 0.00837735
    float   poly_2          = 0x1.555b5ap-5;   // ≈ 0.0416695
    float   poly_3          = 0x1.555450p-3;   // ≈ 0.166665
    float   poly_4          = 0x1.fffff6p-2;   // ≈ 0.49999985
    float   poly_56         = 0x1.000000p+0;   // ≈ 1.0
    int32_t MinimumExponent = int32_t(0xC1000000);
    int32_t MaximumExponent = int32_t(0x3F800000);
    __asm__ volatile(
        "LOOP_K%=:                                            \n\t"

        "vsetvli              t2, %[N], e32, m4, tu, mu       \n\t"
        "vfmv.v.f             v4, %[lhs_val]                  \n\t"
        "vmv.v.x              v8, %[min_norm_pos]             \n\t"
        "vfmv.v.f             v16, %[fhalf]                   \n\t"
        "sub                  %[N], %[N], t2                  \n\t"

        "vfmax.vv             v8, v4, v8                      \n\t"
        "vsrl.vi              v12, v8, 23                     \n\t"
        "vand.vx              v8, v8, %[inv_mant_mask]        \n\t"
        "vor.vv               v8, v8, v16                     \n\t"
        "vle32.v              v16, (%[SRC2])                  \n\t"
        "sh2add               %[SRC2], t2, %[SRC2]            \n\t"
        "vsub.vx              v12, v12, %[log_0x7f]           \n\t"
        "vfcvt.f.x.v          v12, v12                        \n\t"
        "vmflt.vf             v0, v8, %[SQRTHF]               \n\t"
        "vfadd.vf             v12, v12, %[fone]               \n\t"
        "vfadd.vv             v8, v8, v8, v0.t                \n\t"
        "vfsub.vf             v8, v8, %[fone]                 \n\t"
        "vfsub.vf             v12, v12, %[fone], v0.t         \n\t"

        "vfmul.vv             v20, v8, v8                     \n\t"
        "vfmv.v.f             v28, %[log_p0]                  \n\t"
        "vfmul.vv             v24, v28, v8                    \n\t"
        "vfadd.vf             v24, v24, %[log_p1]             \n\t"
        "vfmul.vv             v28, v24, v8                    \n\t"
        "vfadd.vf             v28, v28, %[log_p2]             \n\t"
        "vfmul.vv             v24, v28, v8                    \n\t"
        "vfadd.vf             v24, v24, %[log_p3]             \n\t"
        "vfmul.vv             v28, v24, v8                    \n\t"
        "vfadd.vf             v28, v28, %[log_p4]             \n\t"
        "vfmul.vv             v24, v28, v8                    \n\t"
        "vfadd.vf             v24, v24, %[log_p5]             \n\t"
        "vfmul.vv             v28, v24, v8                    \n\t"
        "vfadd.vf             v28, v28, %[log_p6]             \n\t"
        "vfmul.vv             v24, v28, v8                    \n\t"
        "vfadd.vf             v24, v24, %[log_p7]             \n\t"
        "vfmul.vv             v28, v24, v8                    \n\t"
        "vfadd.vf             v28, v28, %[log_p8]             \n\t"
        "vfmul.vv             v24, v28, v8                    \n\t"
        "vfmul.vv             v28, v24, v20                   \n\t"

        "vfmacc.vf            v28, %[log_q1], v12             \n\t"
        "vfmul.vf             v24, v20, %[fhalf]              \n\t"
        "vfsub.vv             v28, v28, v24                   \n\t"
        "vfadd.vv             v28, v28, v8                    \n\t"
        "vfmacc.vf            v28, %[log_q2], v12             \n\t"

        "vmfeq.vf             v0, v4, %[fzero]                \n\t"
        "vmerge.vxm           v24, v28, %[lns_inv_inf], v0    \n\t"
        "vmflt.vf             v0, v4, %[fzero]                \n\t"
        "vmerge.vxm           v28, v24, %[lns_nan], v0        \n\t"  // v28 =
                                                                     // ln(x)
        // v0 = y *  ln(x)
        "vfmul.vv             v0, v16, v28                    \n\t"

        // start calculate out = e ^ (y * ln(x))
        // v8 = RoundingBias = 12582912.f = 0x4B400000
        "li                   t0, 0x4B400000                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmv.v.f             v8, ft0                         \n\t"
        // v24 = poly_0 = 0x1.694000p-10 ≈ 0.0013771 = 0x3AB47FCF
        "li                   t0, 0x3AB47FCF                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmv.v.f             v24, ft0                        \n\t"
        // ft0 = LowerRange = -103.9720840454  = 0xC2CFF1B5
        "li                   t0, 0xC2CFF1B5                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmax.vf             v0, v0, ft0                     \n\t"
        // ft0 = UpperRange = 88.7762626647950  = 0x42B18D72
        "li                   t0, 0x42B18D72                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmin.vf             v0, v0, ft0                     \n\t"
        // ft0 = Log2Reciprocal = 1.44269504088896341  = 0x3FB8AA3B
        "li                   t0, 0x3FB8AA3B                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmacc.vf            v8, ft0, v0                     \n\t"
        // ft0 = RoundingBias = 12582912.f = 0x4B400000
        "li                   t0, 0x4B400000                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfsub.vf             v20, v8, ft0                    \n\t"
        // ft0 = Log2High = -0.693145752 = 0xBF317200
        "li                   t0, 0xBF317200                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmacc.vf            v0, ft0, v20                    \n\t"
        // ft0 = Log2Low = -0.00000142860677 = 0xB5BFBE8E
        "li                   t0, 0xB5BFBE8E                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmacc.vf            v0, ft0, v20                    \n\t"
        // ft0 = poly_1 = 0x1.125edcp-7 ≈ 0.00837735 = 0x3C094127
        "li                   t0, 0x3C094127                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmv.v.f             v20, ft0                        \n\t"
        "vfmadd.vv            v24, v0, v20                    \n\t"
        // ft0 = poly_2 = = 0x1.555b5ap-5 ≈ 0.0416695 = 0x3D2AADA3
        "li                   t0, 0x3D2AADA3                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmv.v.f             v20, ft0                        \n\t"
        "vfmadd.vv            v24, v0, v20                    \n\t"
        // ft0 = poly_3 = = 0x1.555450p-3 ≈ 0.166665 = 0x3E2AAA3B
        "li                   t0, 0x3E2AAA3B                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmv.v.f             v20, ft0                        \n\t"
        "vfmadd.vv            v24, v0, v20                    \n\t"
        // ft0 = poly_4 = 0x1.fffff6p-2 ≈ 0.49999985 = 0x3EFFFFFB
        "li                   t0, 0x3EFFFFFB                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmv.v.f             v20, ft0                        \n\t"
        "vfmadd.vv            v24, v0, v20                    \n\t"
        // ft0 = poly_56 = 0x1.000000p+0 ≈ 1.0 = 0x3F800000
        "li                   t0, 0x3F800000                  \n\t"
        "fmv.w.x              ft0, t0                         \n\t"
        "vfmv.v.f             v20, ft0                        \n\t"
        "vfmadd.vv            v24, v0, v20                    \n\t"
        "vsll.vi              v8, v8, 23                      \n\t"
        "vmin.vx              v20, v8, %[MaximumExponent]     \n\t"
        "vmax.vx              v20, v20, %[MinimumExponent]    \n\t"
        "vsub.vv              v8, v8, v20                     \n\t"
        "vadd.vx              v8, v8, %[MaximumExponent]      \n\t"
        "vadd.vx              v20, v20, %[MaximumExponent]    \n\t"
        "vfmul.vv             v0, v0, v8                      \n\t"
        "vfmadd.vv            v24, v0, v8                     \n\t"
        "vfmul.vv             v24, v24, v20                   \n\t"

        // case 1 : base = 0, if exp < 0, return INF
        "vmfeq.vf             v20, v4, %[fzero]               \n\t"
        "vmflt.vf             v28, v16, %[fzero]              \n\t"
        "vmand.mm             v0, v20, v28                    \n\t"
        "vmerge.vxm           v24, v24, %[lns_inv_inf], v0    \n\t"

        // case 2 : base < 0 and exp is not a integer, return NaN
        "vfcvt.x.f.v          v20, v16                        \n\t"
        "vfcvt.f.x.v          v28, v20                        \n\t"
        "vmfne.vv             v20, v28, v16                   \n\t"
        "vmflt.vf             v28, v4, %[fzero]               \n\t"
        "vmand.mm             v0, v20, v28                    \n\t"
        "vmerge.vxm           v24, v24, %[lns_nan], v0        \n\t"

        "vse32.v              v24, (%[DST])                   \n\t"
        "sh2add               %[DST], t2, %[DST]              \n\t"
        "bnez                 %[N], LOOP_K%=                  \n\t"

        : [SRC2] "+&r"(rhs), [DST] "+&r"(out), [N] "+&r"(n)
        : [lhs_val] "f"(lhs_val), [SQRTHF] "f"(SQRTHF), [fhalf] "f"(0.5f), [fone] "f"(1.0f), [fzero] "f"(0.0f),
          [log_p0] "f"(log_p0), [log_p1] "f"(log_p1), [log_p2] "f"(log_p2), [log_p3] "f"(log_p3), [log_p4] "f"(log_p4),
          [log_p5] "f"(log_p5), [log_p6] "f"(log_p6), [log_p7] "f"(log_p7), [log_p8] "f"(log_p8), [log_q1] "f"(log_q1),
          [log_q2] "f"(log_q2), [log_0x7f] "r"(log_0x7f), [min_norm_pos] "r"(min_norm_pos),
          [inv_mant_mask] "r"(inv_mant_mask), [lns_inv_inf] "r"(lns_inv_inf), [lns_nan] "r"(lns_nan),
          [MaximumExponent] "r"(MaximumExponent), [MinimumExponent] "r"(MinimumExponent)
        : "memory", "cc", "t0", "t2", "ft0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v29", "v30", "v31");
}

// PReLU: out[i] = lhs[i] > 0 ? lhs[i] : rhs * lhs[i].
// lhs is the data; rhs is the per-channel slope (vv: a vector aligned 1:1 with lhs;
// vf: a single scalar slope). Implemented as masked multiply (vmflt + vfmul ...,v0.t),
// so lanes with lhs >= 0 keep lhs unchanged.

SPINE_FORCE_INLINE void _spe_binary_f32f32f32_prelu_vv(int64_t n, const void * lhs, const void * rhs, void * out) {
    __asm__ volatile(
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e32, m8, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle32.v              v8, (%[lhs])                \n\t"
        "sh2add               %[lhs], t0, %[lhs]          \n\t"
        "vle32.v              v16, (%[rhs])               \n\t"
        "sh2add               %[rhs], t0, %[rhs]          \n\t"
        "vmflt.vf             v0, v8, %[zero]             \n\t"  // mask: lhs < 0
        "vfmul.vv             v8, v8, v16, v0.t           \n\t"  // lhs *= rhs where lhs < 0
        "vse32.v              v8, (%[y])                  \n\t"
        "sh2add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [rhs] "+&r"(rhs), [y] "+&r"(out)
        : [zero] "f"(0.0f)
        : "memory", "cc", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
          "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f32f32f32_prelu_vf(int64_t n, const void * lhs, const float rhs_val, void * out) {
    __asm__ volatile(
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e32, m8, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle32.v              v8, (%[lhs])                \n\t"
        "sh2add               %[lhs], t0, %[lhs]          \n\t"
        "vmflt.vf             v0, v8, %[zero]             \n\t"  // mask: lhs < 0
        "vfmul.vf             v8, v8, %[rhs], v0.t        \n\t"  // lhs *= alpha where lhs < 0
        "vse32.v              v8, (%[y])                  \n\t"
        "sh2add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [y] "+&r"(out)
        : [rhs] "f"(rhs_val), [zero] "f"(0.0f)
        : "memory", "cc", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
          "v29", "v30", "v31");
}

// fp16 variants compute natively in fp16 at e16/m8 (Zvfh). PReLU is a single multiply,
// so an fp32 intermediate gives no accuracy benefit; staying in fp16 doubles the effective
// LMUL and avoids widen/narrow, which is markedly faster (esp. at large VLEN).
SPINE_FORCE_INLINE void _spe_binary_f16f16f16_prelu_vv(int64_t n, const void * lhs, const void * rhs, void * out) {
    __asm__ volatile(
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e16, m8, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle16.v              v8, (%[lhs])                \n\t"
        "sh1add               %[lhs], t0, %[lhs]          \n\t"
        "vle16.v              v16, (%[rhs])               \n\t"
        "sh1add               %[rhs], t0, %[rhs]          \n\t"
        "vmflt.vf             v0, v8, %[zero]             \n\t"  // mask: lhs < 0
        "vfmul.vv             v8, v8, v16, v0.t           \n\t"  // lhs *= rhs where lhs < 0
        "vse16.v              v8, (%[y])                  \n\t"
        "sh1add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [rhs] "+&r"(rhs), [y] "+&r"(out)
        : [zero] "f"((_spe_fp16_) 0.0f)
        : "memory", "cc", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
          "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f16f16f16_prelu_vf(int64_t          n,
                                                       const void *     lhs,
                                                       const _spe_fp16_ rhs_val,
                                                       void *           out) {
    __asm__ volatile(
        "LOOP%=:                                          \n\t"
        "vsetvli              t0, %[n], e16, m8, tu, mu   \n\t"
        "sub                  %[n], %[n], t0              \n\t"
        "vle16.v              v8, (%[lhs])                \n\t"
        "sh1add               %[lhs], t0, %[lhs]          \n\t"
        "vmflt.vf             v0, v8, %[zero]             \n\t"  // mask: lhs < 0
        "vfmul.vf             v8, v8, %[rhs], v0.t        \n\t"  // lhs *= alpha where lhs < 0
        "vse16.v              v8, (%[y])                  \n\t"
        "sh1add               %[y], t0, %[y]              \n\t"
        "bnez                 %[n], LOOP%=                \n\t"
        : [n] "+&r"(n), [lhs] "+&r"(lhs), [y] "+&r"(out)
        : [rhs] "f"(rhs_val), [zero] "f"((_spe_fp16_) 0.0f)
        : "memory", "cc", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
          "v29", "v30", "v31");
}

// Scalar data with vector slopes: preserve operand order and the legacy
// masked multiply, including signed zero and unordered lanes.
SPINE_FORCE_INLINE void _spe_binary_f32f32f32_prelu_fv(int64_t n, float lhs_val, const void * rhs, void * out) {
    __asm__ volatile(
        "LOOP%=:                                     \n\t"
        "vsetvli t0, %[n], e32, m8, tu, mu         \n\t"
        "sub %[n], %[n], t0                         \n\t"
        "vfmv.v.f v8, %[lhs]                        \n\t"
        "vle32.v v16, (%[rhs])                   \n\t"
        "sh2add %[rhs], t0, %[rhs]             \n\t"
        "vmflt.vf v0, v8, %[zero]                   \n\t"
        "vfmul.vv v8, v8, v16, v0.t                 \n\t"
        "vse32.v v8, (%[out])                   \n\t"
        "sh2add %[out], t0, %[out]             \n\t"
        "bnez %[n], LOOP%=                         \n\t"
        : [n] "+&r"(n), [rhs] "+&r"(rhs), [out] "+&r"(out)
        : [lhs] "f"(lhs_val), [zero] "f"(0.0f)
        : "memory", "cc", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
          "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_binary_f16f16f16_prelu_fv(int64_t n, _spe_fp16_ lhs_val, const void * rhs, void * out) {
    __asm__ volatile(
        "LOOP%=:                                     \n\t"
        "vsetvli t0, %[n], e16, m8, tu, mu         \n\t"
        "sub %[n], %[n], t0                         \n\t"
        "vfmv.v.f v8, %[lhs]                        \n\t"
        "vle16.v v16, (%[rhs])                   \n\t"
        "sh1add %[rhs], t0, %[rhs]             \n\t"
        "vmflt.vf v0, v8, %[zero]                   \n\t"
        "vfmul.vv v8, v8, v16, v0.t                 \n\t"
        "vse16.v v8, (%[out])                   \n\t"
        "sh1add %[out], t0, %[out]             \n\t"
        "bnez %[n], LOOP%=                         \n\t"
        : [n] "+&r"(n), [rhs] "+&r"(rhs), [out] "+&r"(out)
        : [lhs] "f"(lhs_val), [zero] "f"((_spe_fp16_) 0.0f)
        : "memory", "cc", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
          "v29", "v30", "v31");
}

// Compile-time constant tables in .rodata for zero-spill RVV GeGLU 2D kernels.
// Values match SpeErfConstants_RVV and SpeGeluTanhConstants in spine-kernel
// (spe_kernel_common_inner.h) verbatim; using constexpr literals keeps both
// tables in read-only memory with zero dynamic initialization / ODR hazard.
// Layout byte offsets are referenced directly from inline assembly below.
alignas(64) inline constexpr float kGegluErfConsts[28] = {
    0.70710678118654752440f,  // [0]   0:   1 / sqrt(2)
    0.5f,                     // [1]   4:   0.5
    -5.99104969e-4f,          // [2]   8:   ErfSMALL_P0
    4.99339588e-3f,           // [3]   12:  ErfSMALL_P1
    -2.67667342e-2f,          // [4]   16:  ErfSMALL_P2
    1.12818025e-1f,           // [5]   20:  ErfSMALL_P3
    -3.76124859e-1f,          // [6]   24:  ErfSMALL_P4
    1.28379151e-1f,           // [7]   28:  ErfSMALL_P5_Minus_One
    0.921875f,                // [8]   32:  ErfSplitBoundary
    3.925f,                   // [9]   36:  ErfUpperAbsRange
    1.72948930e-5f,           // [10]  40:  ErfBIG_P0
    -3.83208680e-4f,          // [11]  44:  ErfBIG_P1
    3.88393435e-3f,           // [12]  48:  ErfBIG_P2
    -2.42545605e-2f,          // [13]  52:  ErfBIG_P3
    1.06777847e-1f,           // [14]  56:  ErfBIG_P4
    6.34846687e-1f,           // [15]  60:  ErfBIG_P5
    1.28717512e-1f,           // [16]  64:  ErfBIG_P6_Minus_One
    -88.3762626647949f,       // [17]  68:  Exp_LowerRange
    1.25829120e+7f,           // [18]  72:  Exp_C
    1.44269504088896341f,     // [19]  76:  Exp_Log2Reciprocal
    -6.93145752e-1f,          // [20]  80:  Exp_log2_hi
    -1.42860677e-6f,          // [21]  84:  Exp_log2_lo
    1.38319808e-3f,           // [22]  88:  Exp_P0
    8.37550033e-3f,           // [23]  92:  Exp_P1
    4.16689515e-2f,           // [24]  96:  Exp_P2
    1.66664466e-1f,           // [25]  100: Exp_P3
    4.99999851e-1f,           // [26]  104: Exp_P4
    1.0f,                     // [27]  108: ErfOne = Exp_P5 = Exp_P6
};

alignas(64) inline constexpr float kGegluTanhConsts[17] = {
    0.044715f,                            // [0]  0:  GELU_COEF_A
    1.0f,                                 // [1]  4:  1.0f
    0.79788456080286535587989211986876f,  // [2]  8:  SQRT_2_OVER_PI
    -9.0f,                                // [3]  12: -9.0f
    9.0f,                                 // [4]  16:  9.0f
    -2.76076847742355e-16f,               // [5]  20: alpha_13
    2.00018790482477e-13f,                // [6]  24: alpha_11
    -8.60467152213735e-11f,               // [7]  28: alpha_9
    5.12229709037114e-08f,                // [8]  32: alpha_7
    1.48572235717979e-05f,                // [9]  36: alpha_5
    6.37261928875436e-04f,                // [10] 40: alpha_3
    4.89352455891786e-03f,                // [11] 44: alpha_1
    1.19825839466702e-06f,                // [12] 48: beta_6
    1.18534705686654e-04f,                // [13] 52: beta_4
    2.26843463243900e-03f,                // [14] 56: beta_2
    4.89352518554385e-03f,                // [15] 60: beta_0
    0.5f,                                 // [16] 64: 0.5f
};

// Zero-spill e32m4 2D RVV GeGLU (erf): loads scalar constants once per 2D call
// (not per row) and loads gate late once fx is dead so all 8 m4 register groups
// stay resident without stack spills.
SPINE_FORCE_INLINE void _spe_binary_f32f32f32_geglu_erf_2d(int64_t      rows,
                                                           int64_t      cols,
                                                           const void * lhs,
                                                           int64_t      lhs_stride,
                                                           const void * rhs,
                                                           int64_t      rhs_stride,
                                                           void *       out,
                                                           int64_t      out_stride) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    const float * const c = kGegluErfConsts;
    __asm__ volatile(
        "flw       ft0,  0(%[c])                     \n\t"  // kInvSqrt2
        "flw       ft1,  4(%[c])                     \n\t"  // 0.5
        "flw       ft2,  8(%[c])                     \n\t"  // ErfSMALL_P0
        "flw       ft3,  12(%[c])                    \n\t"  // ErfSMALL_P1
        "flw       ft4,  16(%[c])                    \n\t"  // ErfSMALL_P2
        "flw       ft5,  20(%[c])                    \n\t"  // ErfSMALL_P3
        "flw       ft6,  24(%[c])                    \n\t"  // ErfSMALL_P4
        "flw       ft7,  28(%[c])                    \n\t"  // ErfSMALL_P5_Minus_One
        "flw       ft8,  32(%[c])                    \n\t"  // ErfSplitBoundary
        "flw       ft9,  36(%[c])                    \n\t"  // ErfUpperAbsRange
        "flw       ft10, 40(%[c])                    \n\t"  // ErfBIG_P0
        "flw       ft11, 44(%[c])                    \n\t"  // ErfBIG_P1
        "flw       fa0,  68(%[c])                    \n\t"  // Exp_LowerRange
        "flw       fa1,  72(%[c])                    \n\t"  // Exp_C
        "flw       fa2,  76(%[c])                    \n\t"  // Exp_Log2Reciprocal
        "flw       fa3,  80(%[c])                    \n\t"  // Exp_log2_hi
        "flw       fa4,  84(%[c])                    \n\t"  // Exp_log2_lo
        "flw       fa5,  108(%[c])                   \n\t"  // 1.0f
        "li        t1,   127                         \n\t"
        "lui       t2,   0x80000                     \n\t"  // sign-bit mask (low 32 bits = 0x80000000)

        "ROW_LOOP%=:                                 \n\t"
        "mv        t3, %[cols]                       \n\t"
        "mv        t4, %[lhs_row]                    \n\t"
        "mv        t5, %[rhs_row]                    \n\t"
        "mv        t6, %[out_row]                    \n\t"

        "COL_LOOP%=:                                 \n\t"
        "vsetvli   t0, t3, e32, m4, ta, ma           \n\t"
        "vle32.v   v4, (t4)                          \n\t"  // x
        "vfmul.vf  v8,  v4,  ft0                     \n\t"  // vec_erf = x / sqrt(2)
        "vfmul.vf  v4,  v4,  ft1                     \n\t"  // half_x = 0.5 * x
        "vfabs.v   v16, v8                           \n\t"  // abs_val
        "vand.vx   v8,  v8,  t2                      \n\t"  // sign_mask
        "vfmul.vv  v20, v16, v16                     \n\t"  // sq_val

        "vfmv.v.f  v12, ft2                          \n\t"  // r_small = S0
        "vfmv.v.f  v24, ft3                          \n\t"
        "vfmv.v.f  v28, ft4                          \n\t"
        "vfmadd.vv v12, v20, v24                     \n\t"
        "vfmv.v.f  v24, ft5                          \n\t"
        "vfmadd.vv v12, v20, v28                     \n\t"
        "vfmv.v.f  v28, ft6                          \n\t"
        "vfmadd.vv v12, v20, v24                     \n\t"
        "vfmv.v.f  v24, ft7                          \n\t"
        "vfmadd.vv v12, v20, v28                     \n\t"
        "vfmadd.vv v12, v20, v24                     \n\t"
        "vfmadd.vv v12, v16, v16                     \n\t"  // r_small complete

        "vmfgt.vf  v0,  v16, ft8                     \n\t"  // split_mask
        "vfmin.vf  v16, v16, ft9                     \n\t"  // clamped
        "vfmv.v.f  v20, ft10                         \n\t"  // r_big = B0
        "vfmv.v.f  v24, ft11                         \n\t"  // B1
        "flw       fa6, 48(%[c])                     \n\t"  // B2
        "vfmadd.vv v20, v16, v24                     \n\t"
        "vfmv.v.f  v28, fa6                          \n\t"
        "flw       fa7, 52(%[c])                     \n\t"  // B3
        "vfmadd.vv v20, v16, v28                     \n\t"
        "vfmv.v.f  v24, fa7                          \n\t"
        "flw       fa6, 56(%[c])                     \n\t"  // B4
        "vfmadd.vv v20, v16, v24                     \n\t"
        "vfmv.v.f  v28, fa6                          \n\t"
        "flw       fa7, 60(%[c])                     \n\t"  // B5
        "vfmadd.vv v20, v16, v28                     \n\t"
        "vfmv.v.f  v24, fa7                          \n\t"
        "flw       fa6, 64(%[c])                     \n\t"  // B6_Minus_One
        "vfmadd.vv v20, v16, v24                     \n\t"
        "vfmv.v.f  v28, fa6                          \n\t"
        "vfmadd.vv v20, v16, v28                     \n\t"
        "vfmadd.vv v20, v16, v16                     \n\t"  // r_big complete

        "vfneg.v   v16, v20                          \n\t"  // -r_big
        "vfmax.vf  v16, v16, fa0                     \n\t"  // clamp >= Exp_LowerRange
        "vfmv.v.f  v20, fa1                          \n\t"  // Exp_C
        "vfmacc.vf v20, fa2, v16                     \n\t"  // Exp_C + Log2Recip * r_big
        "vfsub.vf  v20, v20, fa1                     \n\t"  // r
        "vfmacc.vf v16, fa3, v20                     \n\t"  // r_big + log2_hi * r
        "vfmacc.vf v16, fa4, v20                     \n\t"  // fx

        "flw       fa6, 88(%[c])                     \n\t"  // Exp_P0
        "flw       fa7, 92(%[c])                     \n\t"  // Exp_P1
        "vfmv.v.f  v24, fa6                          \n\t"  // y = Exp_P0
        "vfmv.v.f  v28, fa7                          \n\t"
        "vfcvt.x.f.v v20, v20                        \n\t"  // int(r)
        "flw       fa6, 96(%[c])                     \n\t"  // Exp_P2
        "vfmadd.vv v24, v16, v28                     \n\t"
        "vfmv.v.f  v28, fa6                          \n\t"
        "vadd.vx   v20, v20, t1                      \n\t"  // int(r) + 127
        "flw       fa7, 100(%[c])                    \n\t"  // Exp_P3
        "vfmadd.vv v24, v16, v28                     \n\t"
        "vfmv.v.f  v28, fa7                          \n\t"
        "vsll.vi   v20, v20, 23                      \n\t"  // 2^int(r)
        "flw       fa6, 104(%[c])                    \n\t"  // Exp_P4
        "vfmadd.vv v24, v16, v28                     \n\t"
        "vfmv.v.f  v28, fa6                          \n\t"
        "vfmadd.vv v24, v16, v28                     \n\t"
        "vfmv.v.f  v28, fa5                          \n\t"  // Exp_P5 = Exp_P6 = 1.0f
        "vfmadd.vv v24, v16, v28                     \n\t"
        "vfmadd.vv v24, v16, v28                     \n\t"

        "vle32.v   v16, (t5)                         \n\t"  // load gate early while finishing erf
        "vfmul.vv  v24, v24, v20                     \n\t"  // exp(-r_big)
        "vfrsub.vf v24, v24, fa5                     \n\t"  // 1.0 - exp(-r_big)
        "vmerge.vvm v12, v12, v24, v0                \n\t"  // select small/big
        "vor.vv    v12, v12, v8                      \n\t"  // restore sign
        "vfadd.vf  v12, v12, fa5                     \n\t"  // 1.0 + erf
        "vfmul.vv  v4,  v4,  v12                     \n\t"  // gelu(x)
        "vfmul.vv  v4,  v4,  v16                     \n\t"  // gelu(x) * gate
        "vse32.v   v4,  (t6)                         \n\t"
        "sh2add    t4,  t0,  t4                      \n\t"
        "sh2add    t5,  t0,  t5                      \n\t"
        "sh2add    t6,  t0,  t6                      \n\t"
        "sub       t3,  t3,  t0                      \n\t"
        "bnez      t3,  COL_LOOP%=                   \n\t"

        "add       %[lhs_row], %[lhs_row], %[lhs_st] \n\t"
        "add       %[rhs_row], %[rhs_row], %[rhs_st] \n\t"
        "add       %[out_row], %[out_row], %[out_st] \n\t"
        "addi      %[rows],    %[rows],    -1        \n\t"
        "bnez      %[rows],    ROW_LOOP%=            \n\t"
        : [rows] "+&r"(rows), [lhs_row] "+&r"(lhs), [rhs_row] "+&r"(rhs), [out_row] "+&r"(out)
        : [cols] "r"(cols), [lhs_st] "r"(lhs_stride), [rhs_st] "r"(rhs_stride), [out_st] "r"(out_stride), [c] "r"(c)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6",
          "ft7", "ft8", "ft9", "ft10", "ft11", "fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7", "v0", "v1", "v2",
          "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
          "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

// Zero-spill e32m2 2D RVV GeGLU (tanh): hoists all 9 Pade polynomial constants
// into v14..v30 once per 2D call. Scales (1 + tanh(t)) by 0.5 before
// multiplying by x to avoid spurious FP32 overflow for x > FLT_MAX / 2.
SPINE_FORCE_INLINE void _spe_binary_f32f32f32_geglu_tanh_2d(int64_t      rows,
                                                            int64_t      cols,
                                                            const void * lhs,
                                                            int64_t      lhs_stride,
                                                            const void * rhs,
                                                            int64_t      rhs_stride,
                                                            void *       out,
                                                            int64_t      out_stride) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    const float * const c = kGegluTanhConsts;
    __asm__ volatile(
        "vsetvli   t0, zero, e32, m2, ta, ma         \n\t"  // VLMAX for hoisted constants
        "flw       ft0, 24(%[c])                     \n\t"
        "flw       ft1, 28(%[c])                     \n\t"
        "flw       ft2, 32(%[c])                     \n\t"
        "flw       ft3, 36(%[c])                     \n\t"
        "flw       ft4, 40(%[c])                     \n\t"
        "flw       ft5, 44(%[c])                     \n\t"
        "flw       ft6, 52(%[c])                     \n\t"
        "flw       ft7, 56(%[c])                     \n\t"
        "flw       ft8, 60(%[c])                     \n\t"
        "vfmv.v.f  v14, ft0                          \n\t"  // alpha_11
        "vfmv.v.f  v16, ft1                          \n\t"  // alpha_9
        "vfmv.v.f  v18, ft2                          \n\t"  // alpha_7
        "vfmv.v.f  v20, ft3                          \n\t"  // alpha_5
        "vfmv.v.f  v22, ft4                          \n\t"  // alpha_3
        "vfmv.v.f  v24, ft5                          \n\t"  // alpha_1
        "vfmv.v.f  v26, ft6                          \n\t"  // beta_4
        "vfmv.v.f  v28, ft7                          \n\t"  // beta_2
        "vfmv.v.f  v30, ft8                          \n\t"  // beta_0
        "flw       ft0, 0(%[c])                      \n\t"  // GELU_COEF_A
        "flw       ft1, 4(%[c])                      \n\t"  // 1.0f
        "flw       ft2, 8(%[c])                      \n\t"  // SQRT_2_OVER_PI
        "flw       ft3, 12(%[c])                     \n\t"  // -9.0f
        "flw       ft4, 16(%[c])                     \n\t"  // 9.0f
        "flw       ft5, 20(%[c])                     \n\t"  // alpha_13
        "flw       ft6, 48(%[c])                     \n\t"  // beta_6
        "flw       ft7, 64(%[c])                     \n\t"  // 0.5f

        "ROW_LOOP%=:                                 \n\t"
        "mv        t3, %[cols]                       \n\t"
        "mv        t4, %[lhs_row]                    \n\t"
        "mv        t5, %[rhs_row]                    \n\t"
        "mv        t6, %[out_row]                    \n\t"

        "COL_LOOP%=:                                 \n\t"
        "vsetvli   t0, t3, e32, m2, ta, ma           \n\t"
        "vle32.v   v2, (t4)                          \n\t"  // x
        "vle32.v   v4, (t5)                          \n\t"  // gate
        "vfmul.vv  v6,  v2,  v2                      \n\t"  // x^2
        "vfmul.vf  v6,  v6,  ft0                     \n\t"  // * 0.044715
        "vfadd.vf  v6,  v6,  ft1                     \n\t"  // + 1.0
        "vfmul.vv  v6,  v6,  v2                      \n\t"  // * x
        "vfmul.vf  v6,  v6,  ft2                     \n\t"  // * sqrt(2/pi)
        "vfmax.vf  v6,  v6,  ft3                     \n\t"  // clamp >= -9.0
        "vfmin.vf  v6,  v6,  ft4                     \n\t"  // clamp <=  9.0
        "vfmul.vv  v8,  v6,  v6                      \n\t"  // sq = t^2
        "vmv.v.v   v10, v8                           \n\t"
        "vfmadd.vf v10, ft5, v14                     \n\t"  // p = alpha_13 * sq + alpha_11
        "vmv.v.v   v12, v8                           \n\t"
        "vfmadd.vf v12, ft6, v26                     \n\t"  // q = beta_6 * sq + beta_4
        "vfmadd.vv v10, v8,  v16                     \n\t"
        "vfmadd.vv v12, v8,  v28                     \n\t"
        "vfmadd.vv v10, v8,  v18                     \n\t"
        "vfmadd.vv v12, v8,  v30                     \n\t"
        "vfmadd.vv v10, v8,  v20                     \n\t"
        "vfmadd.vv v10, v8,  v22                     \n\t"
        "vfmadd.vv v10, v8,  v24                     \n\t"
        "vfmul.vv  v10, v10, v6                      \n\t"  // p * t
        "vfdiv.vv  v10, v10, v12                     \n\t"  // tanh(t) = p / q
        "vfadd.vf  v10, v10, ft1                     \n\t"  // 1 + tanh(t) in [0, 2]
        "vfmul.vf  v10, v10, ft7                     \n\t"  // 0.5 * (1 + tanh(t)) in [0, 1]
        "vfmul.vv  v10, v10, v2                      \n\t"  // x * 0.5 * (1 + tanh(t))
        "vfmul.vv  v10, v10, v4                      \n\t"  // gelu(x) * gate
        "vse32.v   v10, (t6)                         \n\t"
        "sh2add    t4,  t0,  t4                      \n\t"
        "sh2add    t5,  t0,  t5                      \n\t"
        "sh2add    t6,  t0,  t6                      \n\t"
        "sub       t3,  t3,  t0                      \n\t"
        "bnez      t3,  COL_LOOP%=                   \n\t"

        "add       %[lhs_row], %[lhs_row], %[lhs_st] \n\t"
        "add       %[rhs_row], %[rhs_row], %[rhs_st] \n\t"
        "add       %[out_row], %[out_row], %[out_st] \n\t"
        "addi      %[rows],    %[rows],    -1        \n\t"
        "bnez      %[rows],    ROW_LOOP%=            \n\t"
        : [rows] "+&r"(rows), [lhs_row] "+&r"(lhs), [rhs_row] "+&r"(rhs), [out_row] "+&r"(out)
        : [cols] "r"(cols), [lhs_st] "r"(lhs_stride), [rhs_st] "r"(rhs_stride), [out_st] "r"(out_stride), [c] "r"(c)
        : "memory", "cc", "t0", "t3", "t4", "t5", "t6", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "ft8",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

// Zero-spill e16m1 -> e32m2 2D RVV GeGLU (erf): hoists 6 vector constants into
// v20..v30 once per 2D call, issues both FP16 loads at top of loop to hide
// memory latency, uses vfmacc.vf to avoid extra vector copies, and performs
// only one FP16 narrowing at the store.
SPINE_FORCE_INLINE void _spe_binary_f16f16f16_geglu_erf_2d(int64_t      rows,
                                                           int64_t      cols,
                                                           const void * lhs,
                                                           int64_t      lhs_stride,
                                                           const void * rhs,
                                                           int64_t      rhs_stride,
                                                           void *       out,
                                                           int64_t      out_stride) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    const float * const c = kGegluErfConsts;
    __asm__ volatile(
        "vsetvli   t0, zero, e32, m2, ta, ma         \n\t"  // VLMAX for hoisted constants
        "flw       ft0, 12(%[c])                     \n\t"
        "flw       ft1, 16(%[c])                     \n\t"
        "flw       ft2, 20(%[c])                     \n\t"
        "flw       ft3, 24(%[c])                     \n\t"
        "flw       ft4, 28(%[c])                     \n\t"
        "flw       ft5, 108(%[c])                    \n\t"
        "vfmv.v.f  v20, ft0                          \n\t"  // ErfSMALL_P1
        "vfmv.v.f  v22, ft1                          \n\t"  // ErfSMALL_P2
        "vfmv.v.f  v24, ft2                          \n\t"  // ErfSMALL_P3
        "vfmv.v.f  v26, ft3                          \n\t"  // ErfSMALL_P4
        "vfmv.v.f  v28, ft4                          \n\t"  // ErfSMALL_P5_Minus_One
        "vfmv.v.f  v30, ft5                          \n\t"  // 1.0f (= Exp_P5 = Exp_P6 = ErfOne)
        "flw       ft0,  0(%[c])                     \n\t"  // kInvSqrt2
        "flw       ft1,  4(%[c])                     \n\t"  // 0.5
        "flw       ft2,  8(%[c])                     \n\t"  // ErfSMALL_P0
        "flw       ft3,  32(%[c])                    \n\t"  // ErfSplitBoundary
        "flw       ft4,  36(%[c])                    \n\t"  // ErfUpperAbsRange
        "flw       ft5,  40(%[c])                    \n\t"  // ErfBIG_P0
        "flw       ft6,  44(%[c])                    \n\t"  // ErfBIG_P1
        "flw       ft7,  48(%[c])                    \n\t"  // ErfBIG_P2
        "flw       ft8,  52(%[c])                    \n\t"  // ErfBIG_P3
        "flw       ft9,  56(%[c])                    \n\t"  // ErfBIG_P4
        "flw       ft10, 60(%[c])                    \n\t"  // ErfBIG_P5
        "flw       ft11, 64(%[c])                    \n\t"  // ErfBIG_P6_Minus_One
        "flw       fa0,  68(%[c])                    \n\t"  // Exp_LowerRange
        "flw       fa1,  72(%[c])                    \n\t"  // Exp_C
        "flw       fa2,  76(%[c])                    \n\t"  // Exp_Log2Reciprocal
        "flw       fa3,  80(%[c])                    \n\t"  // Exp_log2_hi
        "flw       fa4,  84(%[c])                    \n\t"  // Exp_log2_lo
        "flw       fa5,  88(%[c])                    \n\t"  // Exp_P0
        "flw       fa6,  92(%[c])                    \n\t"  // Exp_P1
        "flw       fa7,  96(%[c])                    \n\t"  // Exp_P2
        "flw       fs0,  100(%[c])                   \n\t"  // Exp_P3
        "flw       fs1,  104(%[c])                   \n\t"  // Exp_P4
        "li        t1,   127                         \n\t"
        "lui       t2,   0x80000                     \n\t"  // sign-bit mask (low 32 bits = 0x80000000)

        "ROW_LOOP%=:                                 \n\t"
        "mv        t3, %[cols]                       \n\t"
        "mv        t4, %[lhs_row]                    \n\t"
        "mv        t5, %[rhs_row]                    \n\t"
        "mv        t6, %[out_row]                    \n\t"

        "COL_LOOP%=:                                 \n\t"
        "vsetvli   t0, t3, e16, m1, ta, ma           \n\t"
        "vle16.v   v0, (t4)                          \n\t"
        "vle16.v   v1, (t5)                          \n\t"
        "vfwcvt.f.f.v v2, v0                         \n\t"  // x (e32m2)
        "vfwcvt.f.f.v v4, v1                         \n\t"  // gate (e32m2)
        "vsetvli   zero, zero, e32, m2, ta, ma       \n\t"

        "vfmul.vf  v6,  v2,  ft0                     \n\t"  // vec_erf = x / sqrt(2)
        "vfmul.vf  v2,  v2,  ft1                     \n\t"  // half_x = 0.5 * x
        "vfabs.v   v10, v6                           \n\t"  // abs_val
        "vand.vx   v6,  v6,  t2                      \n\t"  // sign_mask
        "vfmul.vv  v12, v10, v10                     \n\t"  // sq_val

        "vfmv.v.f  v8,  ft2                          \n\t"  // r_small = S0
        "vfmadd.vv v8,  v12, v20                     \n\t"  // + S1
        "vfmadd.vv v8,  v12, v22                     \n\t"  // + S2
        "vfmadd.vv v8,  v12, v24                     \n\t"  // + S3
        "vfmadd.vv v8,  v12, v26                     \n\t"  // + S4
        "vfmadd.vv v8,  v12, v28                     \n\t"  // + S5_Minus_One
        "vfmadd.vv v8,  v10, v10                     \n\t"  // r_small complete

        "vmfgt.vf  v0,  v10, ft3                     \n\t"  // split_mask
        "vfmin.vf  v10, v10, ft4                     \n\t"  // clamped
        "vfmv.v.f  v12, ft5                          \n\t"  // r_big = B0
        "vfmv.v.f  v14, ft6                          \n\t"  // B1
        "vfmv.v.f  v16, ft7                          \n\t"  // B2
        "vfmadd.vv v12, v10, v14                     \n\t"
        "vfmv.v.f  v14, ft8                          \n\t"  // B3
        "vfmadd.vv v12, v10, v16                     \n\t"
        "vfmv.v.f  v16, ft9                          \n\t"  // B4
        "vfmadd.vv v12, v10, v14                     \n\t"
        "vfmv.v.f  v14, ft10                         \n\t"  // B5
        "vfmadd.vv v12, v10, v16                     \n\t"
        "vfmv.v.f  v16, ft11                         \n\t"  // B6_Minus_One
        "vfmadd.vv v12, v10, v14                     \n\t"
        "vfmadd.vv v12, v10, v16                     \n\t"
        "vfmadd.vv v12, v10, v10                     \n\t"  // r_big complete

        "vfneg.v   v12, v12                          \n\t"  // -r_big
        "vfmax.vf  v12, v12, fa0                     \n\t"  // clamp >= Exp_LowerRange
        "vfmv.v.f  v10, fa1                          \n\t"  // Exp_C
        "vfmacc.vf v10, fa2, v12                     \n\t"  // Exp_C + Log2Recip * r_big
        "vfsub.vf  v10, v10, fa1                     \n\t"  // r
        "vfmacc.vf v12, fa3, v10                     \n\t"  // r_big + log2_hi * r
        "vfmacc.vf v12, fa4, v10                     \n\t"  // fx

        "vfmv.v.f  v14, fa5                          \n\t"  // y = Exp_P0
        "vfmv.v.f  v16, fa6                          \n\t"  // Exp_P1
        "vfcvt.x.f.v v10, v10                        \n\t"  // int(r)
        "vfmadd.vv v14, v12, v16                     \n\t"
        "vfmv.v.f  v16, fa7                          \n\t"  // Exp_P2
        "vadd.vx   v10, v10, t1                      \n\t"  // int(r) + 127
        "vfmadd.vv v14, v12, v16                     \n\t"
        "vfmv.v.f  v16, fs0                          \n\t"  // Exp_P3
        "vsll.vi   v10, v10, 23                      \n\t"  // 2^int(r)
        "vfmadd.vv v14, v12, v16                     \n\t"
        "vfmv.v.f  v16, fs1                          \n\t"  // Exp_P4
        "vfmadd.vv v14, v12, v16                     \n\t"
        "vfmadd.vv v14, v12, v30                     \n\t"  // + Exp_P5 (1.0f)
        "vfmadd.vv v14, v12, v30                     \n\t"  // + Exp_P6 (1.0f)

        "vfmul.vv  v14, v14, v10                     \n\t"  // exp(-r_big)
        "vfsub.vv  v14, v30, v14                     \n\t"  // 1.0 - exp(-r_big)
        "vmerge.vvm v8, v8,  v14, v0                 \n\t"  // select small/big
        "vor.vv    v8,  v8,  v6                      \n\t"  // restore sign
        "vfadd.vv  v8,  v8,  v30                     \n\t"  // 1.0 + erf
        "vfmul.vv  v2,  v2,  v8                      \n\t"  // gelu(x)
        "vfmul.vv  v2,  v2,  v4                      \n\t"  // gelu(x) * gate

        "vsetvli   zero, zero, e16, m1, ta, ma       \n\t"
        "vfncvt.f.f.w v0, v2                         \n\t"
        "vse16.v   v0, (t6)                          \n\t"
        "sh1add    t4,  t0,  t4                      \n\t"
        "sh1add    t5,  t0,  t5                      \n\t"
        "sh1add    t6,  t0,  t6                      \n\t"
        "sub       t3,  t3,  t0                      \n\t"
        "bnez      t3,  COL_LOOP%=                   \n\t"

        "add       %[lhs_row], %[lhs_row], %[lhs_st] \n\t"
        "add       %[rhs_row], %[rhs_row], %[rhs_st] \n\t"
        "add       %[out_row], %[out_row], %[out_st] \n\t"
        "addi      %[rows],    %[rows],    -1        \n\t"
        "bnez      %[rows],    ROW_LOOP%=            \n\t"
        : [rows] "+&r"(rows), [lhs_row] "+&r"(lhs), [rhs_row] "+&r"(rhs), [out_row] "+&r"(out)
        : [cols] "r"(cols), [lhs_st] "r"(lhs_stride), [rhs_st] "r"(rhs_stride), [out_st] "r"(out_stride), [c] "r"(c)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6",
          "ft7", "ft8", "ft9", "ft10", "ft11", "fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7", "fs0", "fs1",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

// Zero-spill e16m1 -> e32m2 2D RVV GeGLU (tanh): hoists all 9 Pade polynomial
// constants into v14..v30 once per 2D call.
SPINE_FORCE_INLINE void _spe_binary_f16f16f16_geglu_tanh_2d(int64_t      rows,
                                                            int64_t      cols,
                                                            const void * lhs,
                                                            int64_t      lhs_stride,
                                                            const void * rhs,
                                                            int64_t      rhs_stride,
                                                            void *       out,
                                                            int64_t      out_stride) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    const float * const c = kGegluTanhConsts;
    __asm__ volatile(
        "vsetvli   t0, zero, e32, m2, ta, ma         \n\t"  // VLMAX for hoisted constants
        "flw       ft0, 24(%[c])                     \n\t"
        "flw       ft1, 28(%[c])                     \n\t"
        "flw       ft2, 32(%[c])                     \n\t"
        "flw       ft3, 36(%[c])                     \n\t"
        "flw       ft4, 40(%[c])                     \n\t"
        "flw       ft5, 44(%[c])                     \n\t"
        "flw       ft6, 52(%[c])                     \n\t"
        "flw       ft7, 56(%[c])                     \n\t"
        "flw       ft8, 60(%[c])                     \n\t"
        "vfmv.v.f  v14, ft0                          \n\t"  // alpha_11
        "vfmv.v.f  v16, ft1                          \n\t"  // alpha_9
        "vfmv.v.f  v18, ft2                          \n\t"  // alpha_7
        "vfmv.v.f  v20, ft3                          \n\t"  // alpha_5
        "vfmv.v.f  v22, ft4                          \n\t"  // alpha_3
        "vfmv.v.f  v24, ft5                          \n\t"  // alpha_1
        "vfmv.v.f  v26, ft6                          \n\t"  // beta_4
        "vfmv.v.f  v28, ft7                          \n\t"  // beta_2
        "vfmv.v.f  v30, ft8                          \n\t"  // beta_0
        "flw       ft0, 0(%[c])                      \n\t"  // GELU_COEF_A
        "flw       ft1, 4(%[c])                      \n\t"  // 1.0f
        "flw       ft2, 8(%[c])                      \n\t"  // SQRT_2_OVER_PI
        "flw       ft3, 12(%[c])                     \n\t"  // -9.0f
        "flw       ft4, 16(%[c])                     \n\t"  // 9.0f
        "flw       ft5, 20(%[c])                     \n\t"  // alpha_13
        "flw       ft6, 48(%[c])                     \n\t"  // beta_6
        "flw       ft7, 64(%[c])                     \n\t"  // 0.5f

        "ROW_LOOP%=:                                 \n\t"
        "mv        t3, %[cols]                       \n\t"
        "mv        t4, %[lhs_row]                    \n\t"
        "mv        t5, %[rhs_row]                    \n\t"
        "mv        t6, %[out_row]                    \n\t"

        "COL_LOOP%=:                                 \n\t"
        "vsetvli   t0, t3, e16, m1, ta, ma           \n\t"
        "vle16.v   v0, (t4)                          \n\t"
        "vle16.v   v1, (t5)                          \n\t"
        "vfwcvt.f.f.v v2, v0                         \n\t"  // x (e32m2)
        "vfwcvt.f.f.v v4, v1                         \n\t"  // gate (e32m2)
        "vsetvli   zero, zero, e32, m2, ta, ma       \n\t"
        "vfmul.vv  v6,  v2,  v2                      \n\t"  // x^2
        "vfmul.vf  v6,  v6,  ft0                     \n\t"  // * 0.044715
        "vfadd.vf  v6,  v6,  ft1                     \n\t"  // + 1.0
        "vfmul.vv  v6,  v6,  v2                      \n\t"  // * x
        "vfmul.vf  v6,  v6,  ft2                     \n\t"  // * sqrt(2/pi)
        "vfmax.vf  v6,  v6,  ft3                     \n\t"  // clamp >= -9.0
        "vfmin.vf  v6,  v6,  ft4                     \n\t"  // clamp <=  9.0
        "vfmul.vv  v8,  v6,  v6                      \n\t"  // sq = t^2
        "vmv.v.v   v10, v8                           \n\t"
        "vfmadd.vf v10, ft5, v14                     \n\t"  // p = alpha_13 * sq + alpha_11
        "vmv.v.v   v12, v8                           \n\t"
        "vfmadd.vf v12, ft6, v26                     \n\t"  // q = beta_6 * sq + beta_4
        "vfmadd.vv v10, v8,  v16                     \n\t"
        "vfmadd.vv v12, v8,  v28                     \n\t"
        "vfmadd.vv v10, v8,  v18                     \n\t"
        "vfmadd.vv v12, v8,  v30                     \n\t"
        "vfmadd.vv v10, v8,  v20                     \n\t"
        "vfmadd.vv v10, v8,  v22                     \n\t"
        "vfmadd.vv v10, v8,  v24                     \n\t"
        "vfmul.vv  v10, v10, v6                      \n\t"  // p * t
        "vfdiv.vv  v10, v10, v12                     \n\t"  // tanh(t) = p / q
        "vfadd.vf  v10, v10, ft1                     \n\t"  // 1 + tanh(t) in [0, 2]
        "vfmul.vf  v10, v10, ft7                     \n\t"  // 0.5 * (1 + tanh(t)) in [0, 1]
        "vfmul.vv  v10, v10, v2                      \n\t"  // x * 0.5 * (1 + tanh(t))
        "vfmul.vv  v10, v10, v4                      \n\t"  // gelu(x) * gate
        "vsetvli   zero, zero, e16, m1, ta, ma       \n\t"
        "vfncvt.f.f.w v0, v10                        \n\t"
        "vse16.v   v0, (t6)                          \n\t"
        "sh1add    t4,  t0,  t4                      \n\t"
        "sh1add    t5,  t0,  t5                      \n\t"
        "sh1add    t6,  t0,  t6                      \n\t"
        "sub       t3,  t3,  t0                      \n\t"
        "bnez      t3,  COL_LOOP%=                   \n\t"

        "add       %[lhs_row], %[lhs_row], %[lhs_st] \n\t"
        "add       %[rhs_row], %[rhs_row], %[rhs_st] \n\t"
        "add       %[out_row], %[out_row], %[out_st] \n\t"
        "addi      %[rows],    %[rows],    -1        \n\t"
        "bnez      %[rows],    ROW_LOOP%=            \n\t"
        : [rows] "+&r"(rows), [lhs_row] "+&r"(lhs), [rhs_row] "+&r"(rhs), [out_row] "+&r"(out)
        : [cols] "r"(cols), [lhs_st] "r"(lhs_stride), [rhs_st] "r"(rhs_stride), [out_st] "r"(out_stride), [c] "r"(c)
        : "memory", "cc", "t0", "t3", "t4", "t5", "t6", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "ft8",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

// Compile-time .rodata constant table for RVV SwiGLU (same polynomial and
// range-reduction constants as SpeSigmoidConstants in spe_kernel_common_inner.h).
alignas(64) inline constexpr float kSwigluConsts[11] = {
    0x1.8000FEp23f,   //  0: vmagic_bias
    -0x1.715476p0f,   //  4: vminus_log2e
    0x1.62E400p-1f,   //  8: vln2_hi
    0x1.7F7D1Cp-20f,  // 12: vln2_lo
    -0x1.0F9F9Cp-7f,  // 16: vc5
    0x1.573A1Ap-5f,   // 20: vc4
    -0x1.555A80p-3f,  // 24: vc3
    0x1.FFFDC6p-2f,   // 28: vc2
    -0x1.FFFFF6p-1f,  // 32: vc1
    1.0f,             // 36: vone
    0x1.5D589Ep+6f,   // 40: vdenorm_cutoff
};

// Zero-spill e32m4 2D RVV SwiGLU: out = (x * sigmoid(x)) * gate.
// Loads all 11 constants into ft0..ft10 once per 2D call and keeps the outer
// row loop inside the asm block.
SPINE_FORCE_INLINE void _spe_binary_f32f32f32_swiglu_2d(int64_t      rows,
                                                        int64_t      cols,
                                                        const void * lhs,
                                                        int64_t      lhs_stride,
                                                        const void * rhs,
                                                        int64_t      rhs_stride,
                                                        void *       out,
                                                        int64_t      out_stride) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    const float * const c = kSwigluConsts;
    __asm__ volatile(
        "flw       ft0,  0(%[c])                     \n\t"  // vmagic_bias
        "flw       ft1,  4(%[c])                     \n\t"  // vminus_log2e
        "flw       ft2,  8(%[c])                     \n\t"  // vln2_hi
        "flw       ft3,  12(%[c])                    \n\t"  // vln2_lo
        "flw       ft4,  16(%[c])                    \n\t"  // vc5
        "flw       ft5,  20(%[c])                    \n\t"  // vc4
        "flw       ft6,  24(%[c])                    \n\t"  // vc3
        "flw       ft7,  28(%[c])                    \n\t"  // vc2
        "flw       ft8,  32(%[c])                    \n\t"  // vc1
        "flw       ft9,  36(%[c])                    \n\t"  // vone
        "flw       ft10, 40(%[c])                    \n\t"  // vdenorm_cutoff

        "ROW_LOOP%=:                                 \n\t"
        "mv        t3, %[cols]                       \n\t"
        "mv        t4, %[lhs_row]                    \n\t"
        "mv        t5, %[rhs_row]                    \n\t"
        "mv        t6, %[out_row]                    \n\t"

        "COL_LOOP%=:                                 \n\t"
        "vsetvli   t0, t3, e32, m4, ta, mu           \n\t"
        "vle32.v   v4,  (t4)                         \n\t"  // x
        "vle32.v   v28, (t5)                         \n\t"  // gate
        "vfabs.v   v8,  v4                           \n\t"  // |x|
        "vfmul.vf  v16, v8,  ft1                     \n\t"  // -|x| * log2(e)
        "vfadd.vf  v16, v16, ft0                     \n\t"  // n + magic_bias
        "vsll.vi   v24, v16, 23                      \n\t"  // s = 2^n
        "vfsub.vf  v16, v16, ft0                     \n\t"  // n
        "vfmacc.vf v8,  ft2, v16                     \n\t"  // |x| + n * ln2_hi
        "vfmacc.vf v8,  ft3, v16                     \n\t"  // t = |x| + n * ln2
        "vfmul.vf  v16, v8,  ft4                     \n\t"  // c5 * t
        "vfadd.vf  v16, v16, ft5                     \n\t"  // + c4
        "vfmul.vv  v16, v8,  v16                     \n\t"
        "vfadd.vf  v16, v16, ft6                     \n\t"  // + c3
        "vfmul.vv  v16, v8,  v16                     \n\t"
        "vfadd.vf  v16, v16, ft7                     \n\t"  // + c2
        "vfmul.vv  v16, v8,  v16                     \n\t"
        "vfadd.vf  v16, v16, ft8                     \n\t"  // + c1
        "vfmul.vv  v8,  v24, v8                      \n\t"  // s * t
        "vfmacc.vv v24, v8,  v16                     \n\t"  // E = exp(-|x|)
        "vfadd.vf  v16, v24, ft9                     \n\t"  // 1 + E
        "vfrec7.v  v16, v16                          \n\t"  // r0 ~= 1 / (1 + E)
        "vfrsub.vf v8,  v16, ft9                     \n\t"
        "vfnmsac.vv v8, v24, v16                     \n\t"
        "vfmacc.vv v16, v8,  v16                     \n\t"  // NR iter 1
        "vfrsub.vf v8,  v16, ft9                     \n\t"
        "vfnmsac.vv v8, v24, v16                     \n\t"
        "vfmacc.vv v16, v8,  v16                     \n\t"  // NR iter 2
        "vfmul.vv  v24, v24, v16                     \n\t"  // sigmoid(-|x|) = E / (1 + E)
        "vfabs.v   v8,  v4                           \n\t"  // |x|
        "vmfeq.vv  v0,  v4,  v8                      \n\t"  // x >= 0 (false for NaN / x < 0)
        "vfsub.vf  v8,  v8,  ft10                    \n\t"  // |x| - denorm_cutoff
        "vsrl.vi   v8,  v8,  31                      \n\t"  // 1 if |x| < cutoff else 0
        "vmul.vv   v24, v24, v8                      \n\t"  // flush underflow/Inf to +0.0f
        "vfrsub.vf v24, v24, ft9, v0.t               \n\t"  // x >= 0 ? 1 - f : f
        "vfmul.vv  v24, v24, v4                      \n\t"  // swish(x) = sigmoid(x) * x
        "vfmul.vv  v24, v24, v28                     \n\t"  // swish(x) * gate
        "vse32.v   v24, (t6)                         \n\t"
        "sh2add    t4,  t0,  t4                      \n\t"
        "sh2add    t5,  t0,  t5                      \n\t"
        "sh2add    t6,  t0,  t6                      \n\t"
        "sub       t3,  t3,  t0                      \n\t"
        "bnez      t3,  COL_LOOP%=                   \n\t"

        "add       %[lhs_row], %[lhs_row], %[lhs_st] \n\t"
        "add       %[rhs_row], %[rhs_row], %[rhs_st] \n\t"
        "add       %[out_row], %[out_row], %[out_st] \n\t"
        "addi      %[rows],    %[rows],    -1        \n\t"
        "bnez      %[rows],    ROW_LOOP%=            \n\t"
        : [rows] "+&r"(rows), [lhs_row] "+&r"(lhs), [rhs_row] "+&r"(rhs), [out_row] "+&r"(out)
        : [cols] "r"(cols), [lhs_st] "r"(lhs_stride), [rhs_st] "r"(rhs_stride), [out_st] "r"(out_stride), [c] "r"(c)
        : "memory", "cc", "t0", "t3", "t4", "t5", "t6", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "ft8",
          "ft9", "ft10", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
          "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29",
          "v30", "v31");
}

// Zero-spill e16m2 -> e32m4 2D RVV SwiGLU: widens x and gate to FP32, computes
// swish(x) * gate, and narrows directly with IEEE-754 vfncvt (preserving NaN/Inf).
SPINE_FORCE_INLINE void _spe_binary_f16f16f16_swiglu_2d(int64_t      rows,
                                                        int64_t      cols,
                                                        const void * lhs,
                                                        int64_t      lhs_stride,
                                                        const void * rhs,
                                                        int64_t      rhs_stride,
                                                        void *       out,
                                                        int64_t      out_stride) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    const float * const c = kSwigluConsts;
    __asm__ volatile(
        "flw       ft0,  0(%[c])                     \n\t"  // vmagic_bias
        "flw       ft1,  4(%[c])                     \n\t"  // vminus_log2e
        "flw       ft2,  8(%[c])                     \n\t"  // vln2_hi
        "flw       ft3,  12(%[c])                    \n\t"  // vln2_lo
        "flw       ft4,  16(%[c])                    \n\t"  // vc5
        "flw       ft5,  20(%[c])                    \n\t"  // vc4
        "flw       ft6,  24(%[c])                    \n\t"  // vc3
        "flw       ft7,  28(%[c])                    \n\t"  // vc2
        "flw       ft8,  32(%[c])                    \n\t"  // vc1
        "flw       ft9,  36(%[c])                    \n\t"  // vone
        "flw       ft10, 40(%[c])                    \n\t"  // vdenorm_cutoff

        "ROW_LOOP%=:                                 \n\t"
        "mv        t3, %[cols]                       \n\t"
        "mv        t4, %[lhs_row]                    \n\t"
        "mv        t5, %[rhs_row]                    \n\t"
        "mv        t6, %[out_row]                    \n\t"

        "COL_LOOP%=:                                 \n\t"
        "vsetvli   t0, t3, e16, m2, ta, mu           \n\t"
        "vle16.v   v0, (t4)                          \n\t"
        "vle16.v   v2, (t5)                          \n\t"
        "vfwcvt.f.f.v v4,  v0                        \n\t"  // x (e32m4)
        "vfwcvt.f.f.v v28, v2                        \n\t"  // gate (e32m4)
        "vsetvli   zero, zero, e32, m4, ta, mu       \n\t"

        "vfabs.v   v8,  v4                           \n\t"  // |x|
        "vfmul.vf  v16, v8,  ft1                     \n\t"  // -|x| * log2(e)
        "vfadd.vf  v16, v16, ft0                     \n\t"  // n + magic_bias
        "vsll.vi   v24, v16, 23                      \n\t"  // s = 2^n
        "vfsub.vf  v16, v16, ft0                     \n\t"  // n
        "vfmacc.vf v8,  ft2, v16                     \n\t"  // |x| + n * ln2_hi
        "vfmacc.vf v8,  ft3, v16                     \n\t"  // t = |x| + n * ln2
        "vfmul.vf  v16, v8,  ft4                     \n\t"  // c5 * t
        "vfadd.vf  v16, v16, ft5                     \n\t"  // + c4
        "vfmul.vv  v16, v8,  v16                     \n\t"
        "vfadd.vf  v16, v16, ft6                     \n\t"  // + c3
        "vfmul.vv  v16, v8,  v16                     \n\t"
        "vfadd.vf  v16, v16, ft7                     \n\t"  // + c2
        "vfmul.vv  v16, v8,  v16                     \n\t"
        "vfadd.vf  v16, v16, ft8                     \n\t"  // + c1
        "vfmul.vv  v8,  v24, v8                      \n\t"  // s * t
        "vfmacc.vv v24, v8,  v16                     \n\t"  // E = exp(-|x|)
        "vfadd.vf  v16, v24, ft9                     \n\t"  // 1 + E
        "vfrec7.v  v16, v16                          \n\t"  // r0 ~= 1 / (1 + E)
        "vfrsub.vf v8,  v16, ft9                     \n\t"
        "vfnmsac.vv v8, v24, v16                     \n\t"
        "vfmacc.vv v16, v8,  v16                     \n\t"  // NR iter 1
        "vfrsub.vf v8,  v16, ft9                     \n\t"
        "vfnmsac.vv v8, v24, v16                     \n\t"
        "vfmacc.vv v16, v8,  v16                     \n\t"  // NR iter 2
        "vfmul.vv  v24, v24, v16                     \n\t"  // sigmoid(-|x|) = E / (1 + E)
        "vfabs.v   v8,  v4                           \n\t"  // |x|
        "vmfeq.vv  v0,  v4,  v8                      \n\t"  // x >= 0 (false for NaN / x < 0)
        "vfsub.vf  v8,  v8,  ft10                    \n\t"  // |x| - denorm_cutoff
        "vsrl.vi   v8,  v8,  31                      \n\t"  // 1 if |x| < cutoff else 0
        "vmul.vv   v24, v24, v8                      \n\t"  // flush underflow/Inf to +0.0f
        "vfrsub.vf v24, v24, ft9, v0.t               \n\t"  // x >= 0 ? 1 - f : f
        "vfmul.vv  v24, v24, v4                      \n\t"  // swish(x) = sigmoid(x) * x
        "vfmul.vv  v24, v24, v28                     \n\t"  // swish(x) * gate

        "vsetvli   zero, zero, e16, m2, ta, mu       \n\t"
        "vfncvt.f.f.w v0, v24                        \n\t"
        "vse16.v   v0, (t6)                          \n\t"
        "sh1add    t4,  t0,  t4                      \n\t"
        "sh1add    t5,  t0,  t5                      \n\t"
        "sh1add    t6,  t0,  t6                      \n\t"
        "sub       t3,  t3,  t0                      \n\t"
        "bnez      t3,  COL_LOOP%=                   \n\t"

        "add       %[lhs_row], %[lhs_row], %[lhs_st] \n\t"
        "add       %[rhs_row], %[rhs_row], %[rhs_st] \n\t"
        "add       %[out_row], %[out_row], %[out_st] \n\t"
        "addi      %[rows],    %[rows],    -1        \n\t"
        "bnez      %[rows],    ROW_LOOP%=            \n\t"
        : [rows] "+&r"(rows), [lhs_row] "+&r"(lhs), [rhs_row] "+&r"(rhs), [out_row] "+&r"(out)
        : [cols] "r"(cols), [lhs_st] "r"(lhs_stride), [rhs_st] "r"(rhs_stride), [out_st] "r"(out_stride), [c] "r"(c)
        : "memory", "cc", "t0", "t3", "t4", "t5", "t6", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "ft8",
          "ft9", "ft10", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
          "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29",
          "v30", "v31");
}

}  // namespace mlir::speir::spekernel_ext::rvv::pointwise_detail
