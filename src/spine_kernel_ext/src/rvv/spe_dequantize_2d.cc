// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Arithmetic migrated from thirdparty/spine-kernel; see pointwise_2d.md.
#include "asm/spe_dequantize_inner_kernel.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext::rvv {
using namespace mlir::speir::spekernel;
using namespace pointwise_detail;
namespace geometry = mlir::speir::spekernel_ext::pointwise_detail;

template <typename in_type, typename out_type>
void spe_dequantize_2d(void *  in,
                       int64_t in_offset,
                       int64_t in_stride,
                       void *  out,
                       int64_t out_offset,
                       int64_t out_stride,
                       int64_t x0,
                       int64_t x1,
                       float   in_scale,
                       int32_t in_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    int64_t first_row = 0;
    if constexpr (std::is_same_v<in_type, int8_t> && std::is_same_v<out_type, float>) {
        first_row = _spe_dequantize_s8_to_f32_rows(in, in_offset, in_stride, out, out_offset, out_stride, x0, x1,
                                                   in_scale, static_cast<int8_t>(in_zero_point));
    }
    const float zp_f32 = static_cast<float>(in_zero_point) * in_scale;
    for (int64_t row = first_row; row < x0; ++row) {
        auto * input_ptr  = geometry::Row<in_type>(in, in_offset, in_stride, row);
        auto * output_ptr = geometry::Row<out_type>(out, out_offset, out_stride, row);
        auto   remaining  = x1;
        for (int64_t vl; remaining > 0; remaining -= vl, input_ptr += vl, output_ptr += vl) {
            if constexpr (std::is_same_v<in_type, int8_t> && std::is_same_v<out_type, _spe_fp16_>) {
                vl                   = __riscv_vsetvl_e32m4(remaining);
                const auto quantized = __riscv_vle8_v_i8m1(input_ptr, vl);
                auto       centered  = __riscv_vsext_vf4_i32m4(quantized, vl);
                centered             = __riscv_vsub_vx_i32m4(centered, in_zero_point, vl);
                const auto real      = __riscv_vfmul_vf_f32m4(__riscv_vfcvt_f_x_v_f32m4(centered, vl), in_scale, vl);
                __riscv_vse16_v_f16m2(output_ptr, __riscv_vfncvt_f_f_w_f16m2(real, vl), vl);
            } else if constexpr (std::is_same_v<in_type, int8_t>) {
                _spe_dequantize_s8_to_f32(vl, remaining, input_ptr, output_ptr, in_scale, in_zero_point);
            } else if constexpr (std::is_same_v<in_type, uint8_t>) {
                _spe_dequantize_u8_to_f32(vl, remaining, input_ptr, output_ptr, in_scale, in_zero_point);
            } else if constexpr (std::is_same_v<in_type, int16_t>) {
                _spe_dequantize_s16_to_f32(vl, remaining, input_ptr, output_ptr, in_scale, zp_f32);
            } else if constexpr (std::is_same_v<in_type, int32_t>) {
                _spe_dequantize_s32_to_f32(vl, remaining, input_ptr, output_ptr, in_scale, zp_f32);
            }
        }
    }
}

template void
spe_dequantize_2d<int16_t, float>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, float, int32_t);
template void
spe_dequantize_2d<int32_t, float>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, float, int32_t);
template void
spe_dequantize_2d<uint8_t, float>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, float, int32_t);
template void
spe_dequantize_2d<int8_t, float>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, float, int32_t);

template void spe_dequantize_2d<int8_t, _spe_fp16_>(void *,
                                                    int64_t,
                                                    int64_t,
                                                    void *,
                                                    int64_t,
                                                    int64_t,
                                                    int64_t,
                                                    int64_t,
                                                    float,
                                                    int32_t);

}  // namespace mlir::speir::spekernel_ext::rvv
