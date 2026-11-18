// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_ext.h"
#include <riscv_vector.h>

namespace mlir::speir::spekernel_ext::rvv {
void spe_conv2d_transpose_finalize_quantize(const int32_t *        acc,
                                            const float *          bias,
                                            const float *          scale,
                                            int8_t *               output,
                                            std::array<int64_t, 2> output_size,
                                            std::array<int64_t, 2> acc_stride,
                                            std::array<int64_t, 2> output_stride,
                                            int64_t                channels,
                                            int8_t                 output_zero_point) {
    const float lower = -128 - static_cast<int32_t>(output_zero_point);
    const float upper = 127 - static_cast<int32_t>(output_zero_point);
    for (int64_t h = 0; h < output_size[0]; ++h) {
        for (int64_t w = 0; w < output_size[1]; ++w) {
            for (int64_t c = 0; c < channels;) {
                const auto vl         = __riscv_vsetvl_e32m2(channels - c);
                auto       normalized = __riscv_vfcvt_f_x_v_f32m2(
                    __riscv_vle32_v_i32m2(acc + h * acc_stride[0] + w * acc_stride[1] + c, vl), vl);
                normalized = __riscv_vfmul_vv_f32m2(normalized, __riscv_vle32_v_f32m2(scale + c, vl), vl);
                if (bias) {
                    normalized = __riscv_vfadd_vv_f32m2(normalized, __riscv_vle32_v_f32m2(bias + c, vl), vl);
                }
                normalized          = __riscv_vfmerge_vfm_f32m2(normalized, 0.0f,
                                                                __riscv_vmfne_vv_f32m2_b16(normalized, normalized, vl), vl);
                normalized          = __riscv_vfmax_vf_f32m2(normalized, lower, vl);
                normalized          = __riscv_vfmin_vf_f32m2(normalized, upper, vl);
                auto rounded        = __riscv_vfcvt_x_f_v_i32m2_rm(normalized, __RISCV_FRM_RNE, vl);
                rounded             = __riscv_vadd_vx_i32m2(rounded, output_zero_point, vl);
                const auto narrowed = __riscv_vncvt_x_x_w_i16m1(rounded, vl);
                __riscv_vse8_v_i8mf2(output + h * output_stride[0] + w * output_stride[1] + c,
                                     __riscv_vncvt_x_x_w_i8mf2(narrowed, vl), vl);
                c += vl;
            }
        }
    }
}
}  // namespace mlir::speir::spekernel_ext::rvv
