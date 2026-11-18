// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// Migrated from spine-kernel RVV asm; retain its numerical algorithms.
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

}  // namespace mlir::speir::spekernel_ext::rvv::pointwise_detail
