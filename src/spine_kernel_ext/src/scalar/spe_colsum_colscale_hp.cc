// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext::scalar {
template <typename T, typename C>
void spe_colsum_colscale_hp(void *                 weight,
                            void *                 bias,
                            void *                 in_scale,
                            void *                 weight_scale,
                            void *                 out_scale,
                            void *                 hp_bias,
                            void *                 hp_scale,
                            std::array<int64_t, 5> shape,
                            int64_t                in_nc_stride,
                            int64_t                groups,
                            int64_t                channels_per_group,
                            int64_t                weight_scale_count,
                            T                      in_zp,
                            T                      out_zp) {
    static_assert(std::is_same_v<T, int8_t> && std::is_same_v<C, _spe_fp16_>);
    if (groups <= 0 || channels_per_group <= 0 || !weight || !in_scale || !weight_scale || !out_scale || !hp_bias ||
        !hp_scale) {
        throw std::invalid_argument("colsum_colscale_hp requires nonempty groups and parameter buffers");
    }
    for (const auto extent : shape) {
        if (extent <= 0) {
            throw std::invalid_argument("colsum_colscale_hp requires positive packed extents");
        }
    }
    const auto product = [](int64_t a, int64_t b) {
        if (a > std::numeric_limits<int64_t>::max() / b) {
            throw std::overflow_error("colsum_colscale_hp geometry exceeds int64");
        }
        return a * b;
    };
    const int64_t channels       = product(groups, channels_per_group);
    const int64_t nc_per_group   = 1 + (channels_per_group - 1) / shape[3];
    const int64_t reduction      = product(product(shape[1], shape[2]), shape[4]);
    const int64_t block_elements = product(reduction, shape[3]);
    if (shape[0] != product(groups, nc_per_group) || in_nc_stride < block_elements ||
        (weight_scale_count != 1 && weight_scale_count != channels)) {
        throw std::invalid_argument("colsum_colscale_hp packed groups, stride or scale count mismatch");
    }
    // Bound both positioned block offsets and the signed i64 reduction.
    (void) product(shape[0], in_nc_stride);
    if (reduction > std::numeric_limits<int64_t>::max() / 128) {
        throw std::overflow_error("colsum_colscale_hp reduction exceeds int64");
    }
    const auto *  weights       = static_cast<const T *>(weight);
    const auto *  biases        = static_cast<const float *>(bias);
    const auto *  weight_scales = static_cast<const float *>(weight_scale);
    const float   input_scale   = *static_cast<const float *>(in_scale);
    const float   output_scale  = *static_cast<const float *>(out_scale);
    auto *        output_bias   = static_cast<C *>(hp_bias);
    auto *        output_scales = static_cast<C *>(hp_scale);
    const int64_t abs_zp        = in_zp < 0 ? -static_cast<int64_t>(in_zp) : static_cast<int64_t>(in_zp);
    for (int64_t c = 0; c < channels; ++c) {
        const int64_t group         = c / channels_per_group;
        const int64_t local_channel = c % channels_per_group;
        const int64_t nc            = group * nc_per_group + local_channel / shape[3];
        const int64_t lane          = local_channel % shape[3];
        int64_t       sum           = 0;
        for (int64_t k0 = 0; k0 < shape[1]; ++k0) {
            for (int64_t k1 = 0; k1 < shape[2]; ++k1) {
                for (int64_t k2 = 0; k2 < shape[4]; ++k2) {
                    const int64_t at = nc * in_nc_stride + ((k0 * shape[2] + k1) * shape[3] + lane) * shape[4] + k2;
                    sum += weights[at];
                }
            }
        }
        // Check before multiplying, including the asymmetric INT32_MIN limit.
        const int64_t abs_sum = sum < 0 ? -sum : sum;
        if (abs_zp && abs_sum > (int64_t{ 1 } + std::numeric_limits<int32_t>::max()) / abs_zp) {
            throw std::overflow_error("quantized weight correction exceeds int32");
        }
        const int64_t correction = -static_cast<int64_t>(in_zp) * sum;
        if (correction < std::numeric_limits<int32_t>::min() || correction > std::numeric_limits<int32_t>::max()) {
            throw std::overflow_error("quantized weight correction exceeds int32");
        }
        const float          scale_product     = input_scale * weight_scales[weight_scale_count == 1 ? 0 : c];
        const float          scale             = scale_product / output_scale;
        // The volatile boundary prevents a multiply/add contraction: the ABI
        // specifies f32 correction*scale, then bias normalization, then out_zp.
        const volatile float scaled_correction = static_cast<float>(correction) * scale;
        const float          normalized_bias   = biases ? biases[c] / output_scale : 0.f;
        const float          corrected_bias    = scaled_correction + normalized_bias;
        output_bias[c]                         = static_cast<C>(corrected_bias + static_cast<float>(out_zp));
        output_scales[c]                       = static_cast<C>(scale);
    }
}

template void spe_colsum_colscale_hp<int8_t, _spe_fp16_>(void *,
                                                         void *,
                                                         void *,
                                                         void *,
                                                         void *,
                                                         void *,
                                                         void *,
                                                         std::array<int64_t, 5>,
                                                         int64_t,
                                                         int64_t,
                                                         int64_t,
                                                         int64_t,
                                                         int8_t,
                                                         int8_t);
}  // namespace mlir::speir::spekernel_ext::scalar
