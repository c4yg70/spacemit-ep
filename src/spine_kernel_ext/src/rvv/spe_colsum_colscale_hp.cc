// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <riscv_vector.h>

#include <type_traits>

#include "spe_colsum_colscale_hp_geometry.h"
#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext::rvv {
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
    const auto geometry =
        detail::ValidateColsumColscaleHp(shape, in_nc_stride, groups, channels_per_group, weight_scale_count,
                                         { weight, in_scale, weight_scale, out_scale, hp_bias, hp_scale });

    // Preserve value-dependent overflow and the original per-channel write
    // order when the geometry alone cannot prove an i32 correction is safe.
    constexpr auto max_weight = -static_cast<int32_t>(std::numeric_limits<int8_t>::min());
    const auto     abs_zp     = in_zp < 0 ? -static_cast<int32_t>(in_zp) : static_cast<int32_t>(in_zp);
    if (abs_zp && geometry.reduction > std::numeric_limits<int32_t>::max() / max_weight / abs_zp) {
        scalar::spe_colsum_colscale_hp<T, C>(weight, bias, in_scale, weight_scale, out_scale, hp_bias, hp_scale, shape,
                                             in_nc_stride, groups, channels_per_group, weight_scale_count, in_zp,
                                             out_zp);
        return;
    }

    auto *       weights       = static_cast<int8_t *>(weight);
    const auto * biases        = static_cast<const float *>(bias);
    const auto * weight_scales = static_cast<const float *>(weight_scale);
    const float  input_scale   = *static_cast<const float *>(in_scale);
    const float  output_scale  = *static_cast<const float *>(out_scale);
    auto *       hp_bias_out   = static_cast<C *>(hp_bias);
    auto *       hp_scale_out  = static_cast<C *>(hp_scale);
    const bool   broadcast     = weight_scale_count == 1;
    const float  scalar_scale  = broadcast ? (input_scale * weight_scales[0]) / output_scale : 0.f;

    auto block_shape = shape;
    block_shape[0]   = 1;
    // Bound the local correction buffer independently of the hardware VLEN.
    std::array<int32_t, 64> correction;
    for (int64_t group = 0; group < groups; ++group) {
        for (int64_t nc = 0; nc < geometry.nc_per_group; ++nc) {
            const auto local_channel = nc * shape[3];
            const auto active        = std::min(shape[3], channels_per_group - local_channel);
            const auto block         = group * geometry.nc_per_group + nc;
            for (int64_t lane = 0; lane < active;) {
                const auto vl             = __riscv_vsetvl_e32m4(std::min<int64_t>(active - lane, correction.size()));
                const auto c              = group * channels_per_group + local_channel + lane;
                auto       correction_vec = __riscv_vmv_v_x_i32m4(0, vl);
                if (in_zp) {
                    auto * src = weights + block * in_nc_stride + lane * shape[4];
                    rvv::spe_colsum<T, int32_t>(src, correction.data(), block_shape, in_nc_stride, vl, vl, in_zp);
                    correction_vec = __riscv_vle32_v_i32m4(correction.data(), vl);
                }
                const auto scale =
                    broadcast ?
                        __riscv_vfmv_v_f_f32m4(scalar_scale, vl) :
                        __riscv_vfdiv_vf_f32m4(
                            __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(weight_scales + c, vl), input_scale, vl),
                            output_scale, vl);
                const auto normalized_bias =
                    biases ? __riscv_vfdiv_vf_f32m4(__riscv_vle32_v_f32m4(biases + c, vl), output_scale, vl) :
                             __riscv_vfmv_v_f_f32m4(0.f, vl);
                const auto scaled_correction =
                    __riscv_vfmul_vv_f32m4(__riscv_vfcvt_f_x_v_f32m4(correction_vec, vl), scale, vl);
                const auto corrected_bias = __riscv_vfadd_vv_f32m4(scaled_correction, normalized_bias, vl);
                const auto adjusted_bias  = __riscv_vfadd_vf_f32m4(corrected_bias, static_cast<float>(out_zp), vl);
                __riscv_vse16_v_f16m2(hp_bias_out + c, __riscv_vfncvt_f_f_w_f16m2(adjusted_bias, vl), vl);
                __riscv_vse16_v_f16m2(hp_scale_out + c, __riscv_vfncvt_f_f_w_f16m2(scale, vl), vl);
                lane += vl;
            }
        }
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
}  // namespace mlir::speir::spekernel_ext::rvv
