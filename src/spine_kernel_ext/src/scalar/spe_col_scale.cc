// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <stdexcept>
#include <type_traits>

#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext::scalar {
template <typename in_type, typename out_type>
void spe_col_scale(void *  in_scale,
                   void *  weight_scale,
                   void *  out_scale,
                   void *  col_scale,
                   int64_t channels,
                   int64_t weight_scale_count) {
    static_assert(std::is_same_v<in_type, float> && std::is_same_v<out_type, float>,
                  "col_scale currently supports f32 quantization parameters");
    if (channels <= 0 || (weight_scale_count != 1 && weight_scale_count != channels)) {
        throw std::invalid_argument("col_scale requires positive channels and scalar or per-channel weight scales");
    }
    const in_type input   = *static_cast<const in_type *>(in_scale);
    const in_type output  = *static_cast<const in_type *>(out_scale);
    const auto *  weights = static_cast<const in_type *>(weight_scale);
    auto *        scales  = static_cast<out_type *>(col_scale);
    for (int64_t channel = 0; channel < channels; ++channel) {
        // Preserve the multiply-then-divide f32 evaluation of the preparation DAG.
        // With input == 1, the middle operand can also be signed/zero bias.
        const in_type product = input * weights[weight_scale_count == 1 ? 0 : channel];
        scales[channel]       = static_cast<out_type>(product / output);
    }
}

template void spe_col_scale<float, float>(void *, void *, void *, void *, int64_t, int64_t);
}  // namespace mlir::speir::spekernel_ext::scalar
