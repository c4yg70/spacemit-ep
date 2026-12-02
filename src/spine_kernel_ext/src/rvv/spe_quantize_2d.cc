// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Per-tensor ONNX Q: round the normalized value before adding zero point.
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"
#include <limits>
#include <riscv_vector.h>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv {
using namespace mlir::speir::spekernel;
namespace geometry = mlir::speir::spekernel_ext::pointwise_detail;

template <typename in_type, typename out_type, typename division_type>
void spe_quantize_2d(void *  in,
                     int64_t in_offset,
                     int64_t in_stride,
                     void *  out,
                     int64_t out_offset,
                     int64_t out_stride,
                     int64_t x0,
                     int64_t x1,
                     float   out_scale,
                     int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const float scale_scalar = 1.0 / out_scale;
    for (int64_t row = 0; row < x0; ++row) {
        auto * input_ptr  = geometry::Row<in_type>(in, in_offset, in_stride, row);
        auto * output_ptr = geometry::Row<out_type>(out, out_offset, out_stride, row);
        for (int64_t column = 0; column < x1;) {
            const auto   vl = __riscv_vsetvl_e32m4(x1 - column);
            vfloat32m4_t normalized;
            if constexpr (std::is_same_v<in_type, _spe_fp16_>) {
                normalized = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(input_ptr + column, vl), vl);
            } else {
                normalized = __riscv_vle32_v_f32m4(input_ptr + column, vl);
            }
            if constexpr (std::is_same_v<division_type, _spe_fp16_>) {
                const auto half     = __riscv_vfncvt_f_f_w_f16m2(normalized, vl);
                const auto quotient = __riscv_vfdiv_vf_f16m2(half, static_cast<_spe_fp16_>(out_scale), vl);
                normalized          = __riscv_vfwcvt_f_f_v_f32m4(quotient, vl);
            } else if constexpr (std::is_same_v<division_type, float>) {
                normalized = __riscv_vfdiv_vf_f32m4(normalized, out_scale, vl);
            } else {
                normalized = __riscv_vfmul_vf_f32m4(normalized, scale_scalar, vl);
            }
            // Handle NaN before min/max discard it, preserving NaN -> zp in
            // dispatch-composed normalization and activation Q/DQ bridges.
            const auto nan = __riscv_vmfne_vv_f32m4_b8(normalized, normalized, vl);
            normalized     = __riscv_vfmerge_vfm_f32m4(normalized, 0.f, nan, vl);
            if constexpr (std::is_same_v<out_type, int32_t>) {
                // Every unsaturated i32 result, for any legal i32 zero point,
                // has a normalized value within +/- 2^32. Widen before adding
                // zp so values outside i32 can still shift into its range.
                normalized   = __riscv_vfmax_vf_f32m4(normalized, -0x1p32f, vl);
                normalized   = __riscv_vfmin_vf_f32m4(normalized, 0x1p32f, vl);
                auto rounded = __riscv_vfwcvt_x_f_v_i64m8_rm(normalized, __RISCV_FRM_RNE, vl);
                rounded      = __riscv_vadd_vx_i64m8(rounded, out_zero_point, vl);
                __riscv_vse32_v_i32m4(output_ptr + column, __riscv_vnclip_wx_i32m4(rounded, 0, __RISCV_VXRM_RNU, vl),
                                      vl);
            } else {
                const float lower   = float(std::numeric_limits<out_type>::lowest()) - out_zero_point;
                const float upper   = float(std::numeric_limits<out_type>::max()) - out_zero_point;
                normalized          = __riscv_vfmax_vf_f32m4(normalized, lower, vl);
                normalized          = __riscv_vfmin_vf_f32m4(normalized, upper, vl);
                auto rounded        = __riscv_vfcvt_x_f_v_i32m4_rm(normalized, __RISCV_FRM_RNE, vl);
                rounded             = __riscv_vadd_vx_i32m4(rounded, out_zero_point, vl);
                const auto narrowed = __riscv_vncvt_x_x_w_i16m2(rounded, vl);
                if constexpr (std::is_same_v<out_type, int16_t>) {
                    __riscv_vse16_v_i16m2(output_ptr + column, narrowed, vl);
                } else if constexpr (std::is_same_v<out_type, int8_t>) {
                    __riscv_vse8_v_i8m1(output_ptr + column, __riscv_vncvt_x_x_w_i8m1(narrowed, vl), vl);
                } else {
                    const auto bytes = __riscv_vreinterpret_v_i8m1_u8m1(__riscv_vncvt_x_x_w_i8m1(narrowed, vl));
                    __riscv_vse8_v_u8m1(output_ptr + column, bytes, vl);
                }
            }
            column += vl;
        }
    }
}

// Preserve existing generated TileCompiler declarations and two-type symbols.
template <typename in_type, typename out_type>
void spe_quantize_2d(void *  in,
                     int64_t in_offset,
                     int64_t in_stride,
                     void *  out,
                     int64_t out_offset,
                     int64_t out_stride,
                     int64_t x0,
                     int64_t x1,
                     float   out_scale,
                     int32_t out_zero_point) {
    spe_quantize_2d<in_type, out_type, void>(in, in_offset, in_stride, out, out_offset, out_stride, x0, x1, out_scale,
                                             out_zero_point);
}

template void spe_quantize_2d<float, int8_t, float>(void *,
                                                    int64_t,
                                                    int64_t,
                                                    void *,
                                                    int64_t,
                                                    int64_t,
                                                    int64_t,
                                                    int64_t,
                                                    float,
                                                    int32_t);
template void spe_quantize_2d<float, int8_t, _spe_fp16_>(void *,
                                                         int64_t,
                                                         int64_t,
                                                         void *,
                                                         int64_t,
                                                         int64_t,
                                                         int64_t,
                                                         int64_t,
                                                         float,
                                                         int32_t);
template void spe_quantize_2d<float, uint8_t, float>(void *,
                                                     int64_t,
                                                     int64_t,
                                                     void *,
                                                     int64_t,
                                                     int64_t,
                                                     int64_t,
                                                     int64_t,
                                                     float,
                                                     int32_t);
template void spe_quantize_2d<float, uint8_t, _spe_fp16_>(void *,
                                                          int64_t,
                                                          int64_t,
                                                          void *,
                                                          int64_t,
                                                          int64_t,
                                                          int64_t,
                                                          int64_t,
                                                          float,
                                                          int32_t);
template void spe_quantize_2d<_spe_fp16_, int8_t, float>(void *,
                                                         int64_t,
                                                         int64_t,
                                                         void *,
                                                         int64_t,
                                                         int64_t,
                                                         int64_t,
                                                         int64_t,
                                                         float,
                                                         int32_t);
template void spe_quantize_2d<_spe_fp16_, int8_t, _spe_fp16_>(void *,
                                                              int64_t,
                                                              int64_t,
                                                              void *,
                                                              int64_t,
                                                              int64_t,
                                                              int64_t,
                                                              int64_t,
                                                              float,
                                                              int32_t);
template void spe_quantize_2d<_spe_fp16_, uint8_t, float>(void *,
                                                          int64_t,
                                                          int64_t,
                                                          void *,
                                                          int64_t,
                                                          int64_t,
                                                          int64_t,
                                                          int64_t,
                                                          float,
                                                          int32_t);
template void spe_quantize_2d<_spe_fp16_, uint8_t, _spe_fp16_>(void *,
                                                               int64_t,
                                                               int64_t,
                                                               void *,
                                                               int64_t,
                                                               int64_t,
                                                               int64_t,
                                                               int64_t,
                                                               float,
                                                               int32_t);

template void
spe_quantize_2d<float, int16_t>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, float, int32_t);
template void
spe_quantize_2d<float, int32_t>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, float, int32_t);
template void
spe_quantize_2d<float, uint8_t>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, float, int32_t);
template void
spe_quantize_2d<float, int8_t>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, float, int32_t);
template void spe_quantize_2d<_spe_fp16_, uint8_t>(void *,
                                                   int64_t,
                                                   int64_t,
                                                   void *,
                                                   int64_t,
                                                   int64_t,
                                                   int64_t,
                                                   int64_t,
                                                   float,
                                                   int32_t);
template void spe_quantize_2d<_spe_fp16_, int8_t>(void *,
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
