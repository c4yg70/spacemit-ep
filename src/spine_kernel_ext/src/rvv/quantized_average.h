// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <riscv_vector.h>

namespace mlir::speir::spekernel_ext::rvv {
// One i8m1 channel vector widens to i32m4; no per-tap zero-point subtraction.
inline vint32m4_t AddAverageTap(vint32m4_t sum, const int8_t * input, size_t vl) {
    return __riscv_vwadd_wv_i32m4(sum, __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(input, vl), vl), vl);
}

inline vint8m1_t QuantizeAverage(vfloat32m4_t normalized, int32_t zp, size_t vl) {
    const auto nan = __riscv_vmfne_vv_f32m4_b8(normalized, normalized, vl);
    normalized     = __riscv_vfmerge_vfm_f32m4(normalized, 0.0f, nan, vl);
    // Clamp before conversion so infinities saturate without integer overflow.
    normalized     = __riscv_vfmax_vf_f32m4(normalized, -128.0f - zp, vl);
    normalized     = __riscv_vfmin_vf_f32m4(normalized, 127.0f - zp, vl);
    auto rounded   = __riscv_vfcvt_x_f_v_i32m4_rm(normalized, __RISCV_FRM_RNE, vl);
    rounded        = __riscv_vadd_vx_i32m4(rounded, zp, vl);
    return __riscv_vncvt_x_x_w_i8m1(__riscv_vncvt_x_x_w_i16m2(rounded, vl), vl);
}
}  // namespace mlir::speir::spekernel_ext::rvv
