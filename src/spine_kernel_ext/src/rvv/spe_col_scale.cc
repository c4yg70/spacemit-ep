// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <riscv_vector.h>

#include <stdexcept>
#include <type_traits>

#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext::rvv {
template <typename in_type, typename out_type>
void spe_col_scale(void *  in_scale,
                   void *  weight_scale,
                   void *  out_scale,
                   void *  col_scale,
                   int64_t channels,
                   int64_t weight_scale_count) {
    static_assert(std::is_same_v<in_type, float> && std::is_same_v<out_type, float>);
    if (channels <= 0 || (weight_scale_count != 1 && weight_scale_count != channels)) {
        throw std::invalid_argument("col_scale requires positive channels and scalar or per-channel weight scales");
    }
    const float  input   = *static_cast<const float *>(in_scale);
    const float  output  = *static_cast<const float *>(out_scale);
    const auto * weights = static_cast<const float *>(weight_scale);
    auto *       scales  = static_cast<float *>(col_scale);
    if (weight_scale_count == 1) {
        const float product = input * weights[0];
        const float scale   = product / output;
        for (int64_t c = 0; c < channels;) {
            const auto vl = __riscv_vsetvl_e32m4(channels - c);
            __riscv_vse32_v_f32m4(scales + c, __riscv_vfmv_v_f_f32m4(scale, vl), vl);
            c += vl;
        }
        return;
    }
    for (int64_t c = 0; c < channels;) {
        const auto vl      = __riscv_vsetvl_e32m4(channels - c);
        const auto product = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(weights + c, vl), input, vl);
        __riscv_vse32_v_f32m4(scales + c, __riscv_vfdiv_vf_f32m4(product, output, vl), vl);
        c += vl;
    }
}

template void spe_col_scale<float, float>(void *, void *, void *, void *, int64_t, int64_t);
}  // namespace mlir::speir::spekernel_ext::rvv
