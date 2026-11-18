// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// Migrated from spine-kernel RVV asm; retain its numerical algorithms.
#include "spe_kernel_common_inner.h"

namespace mlir::speir::spekernel_ext::rvv::pointwise_detail {
using namespace mlir::speir::spekernel;

SPINE_FORCE_INLINE void _spe_cast_f32_f16(int64_t n, const void * in, const void * out) {
    __asm__ volatile(
        "LOOP%=:                                  \t\n"
        "vsetvli        t0, %[n], e32, m4, tu, mu \t\n"
        "slli           t1, t0, 1                 \t\n"
        "slli           t2, t0, 2                 \t\n"
        "vle32.v        v0, (%[IN])               \t\n"
        "add            %[IN], %[IN], t2          \t\n"
        "vsetvli        t0, %[n], e16, m2, tu, mu \t\n"
        "vfncvt.f.f.w   v4, v0                    \t\n"
        "vse16.v        v4, (%[DST])              \t\n"
        "add            %[DST], %[DST], t1        \t\n"
        "sub            %[n],  %[n], t0           \t\n"
        "bnez           %[n], LOOP%=              \t\n"

        : [IN] "+&r"(in), [DST] "+&r"(out), [n] "+&r"(n)
        :
        : "memory", "cc", "t0", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_cast_f16_f32(int64_t n, const void * in, const void * out) {
    __asm__ volatile(
        "LOOP%=:                                  \t\n"
        "vsetvli        t0, %[n], e16, m2, tu, mu \t\n"
        "slli           t1, t0, 2                 \t\n"
        "slli           t2, t0, 1                 \t\n"
        "vle16.v        v0, (%[IN])               \t\n"
        "add            %[IN], %[IN], t2          \t\n"
        "vfwcvt.f.f.v   v4, v0                    \t\n"
        "vsetvli        t0, %[n], e32, m4, tu, mu \t\n"
        "vse32.v        v4, (%[DST])              \t\n"
        "add            %[DST], %[DST], t1        \t\n"
        "sub            %[n],  %[n], t0           \t\n"
        "bnez           %[n], LOOP%=              \t\n"

        : [IN] "+&r"(in), [DST] "+&r"(out), [n] "+&r"(n)
        :
        : "memory", "cc", "t0", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v29", "v30", "v31");
}

}  // namespace mlir::speir::spekernel_ext::rvv::pointwise_detail
