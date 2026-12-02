// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Arithmetic migrated from thirdparty/spine-kernel; see pointwise_2d.md.

#include "spe_kernel_common_inner.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext::scalar {
using namespace mlir::speir::spekernel;

template <typename in_type, typename out_type>
void spe_requantize_2d(void *  in,
                       int64_t in_offset,
                       int64_t in_stride,
                       void *  out,
                       int64_t out_offset,
                       int64_t out_stride,
                       int64_t x0,
                       int64_t x1,
                       float   in_scale,
                       int32_t in_zero_point,
                       float   out_scale,
                       int32_t out_zero_point) {
    if (pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const float    io_scale = in_scale / out_scale;
    const float    io_zp    = out_zero_point - in_zero_point * io_scale;
    constexpr auto minimum  = numeric_limits_min<out_type>();
    constexpr auto maximum  = numeric_limits_max<out_type>();
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = pointwise_detail::Row<in_type>(in, in_offset, in_stride, row);
        auto * out_ptr = pointwise_detail::Row<out_type>(out, out_offset, out_stride, row);
        for (int64_t i = 0; i < x1; ++i) {
            float value = static_cast<float>(in_ptr[i]) * io_scale + io_zp;
            value       = std::max(value, static_cast<float>(minimum));
            value       = std::min(value, static_cast<float>(maximum));
            out_ptr[i]  = static_cast<out_type>(std::nearbyintf(value));
        }
    }
}

template void spe_requantize_2d<int8_t, int8_t>(void *,
                                                int64_t,
                                                int64_t,
                                                void *,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                float,
                                                int32_t,
                                                float,
                                                int32_t);
template void spe_requantize_2d<uint8_t, uint8_t>(void *,
                                                  int64_t,
                                                  int64_t,
                                                  void *,
                                                  int64_t,
                                                  int64_t,
                                                  int64_t,
                                                  int64_t,
                                                  float,
                                                  int32_t,
                                                  float,
                                                  int32_t);

}  // namespace mlir::speir::spekernel_ext::scalar
