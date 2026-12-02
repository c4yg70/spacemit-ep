// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Arithmetic migrated from thirdparty/spine-kernel; see pointwise_2d.md.

#include "spe_kernel_common_inner.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"
#include <cmath>
#include <type_traits>

namespace mlir::speir::spekernel_ext::scalar {
using namespace mlir::speir::spekernel;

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
    if (pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const float    scale_scalar = 1.0 / out_scale;
    constexpr auto minimum      = numeric_limits_min<out_type>();
    constexpr auto maximum      = numeric_limits_max<out_type>();
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = pointwise_detail::Row<in_type>(in, in_offset, in_stride, row);
        auto * out_ptr = pointwise_detail::Row<out_type>(out, out_offset, out_stride, row);
        for (int64_t i = 0; i < x1; ++i) {
            // ONNX rounds the normalized value before applying the output
            // zero point. Widen the shift/clamp so i32 endpoints stay exact.
            float normalized;
            if constexpr (std::is_void_v<division_type>) {
                normalized = static_cast<float>(in_ptr[i]) * scale_scalar;
            } else {
                // Half operands and quotient have distinct rounding boundaries.
                const division_type value = static_cast<division_type>(in_ptr[i]);
                const division_type scale = static_cast<division_type>(out_scale);
                normalized                = static_cast<float>(
                    static_cast<division_type>(static_cast<float>(value) / static_cast<float>(scale)));
            }
            // Match composed quantized kernels: NaN represents real zero;
            // infinities still saturate at the destination's endpoints.
            normalized   = std::isnan(normalized) ? 0.f : normalized;
            double value = static_cast<double>(std::nearbyintf(normalized)) + out_zero_point;
            value        = std::max(value, static_cast<double>(minimum));
            value        = std::min(value, static_cast<double>(maximum));
            out_ptr[i]   = static_cast<out_type>(value);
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

}  // namespace mlir::speir::spekernel_ext::scalar
