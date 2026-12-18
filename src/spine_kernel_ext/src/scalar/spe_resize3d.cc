// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_ext_common_inner.h"
#include <cmath>
#include <type_traits>

namespace mlir::speir::spekernel_ext::scalar {
template <typename T, size_t nb, mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
void spe_resize3d_linear_nc(void *                 in,
                            void *                 out,
                            int64_t                cin,
                            std::array<int64_t, 3> i_full,
                            std::array<int64_t, 3> o_full,
                            std::array<int64_t, 3> i_view,
                            std::array<int64_t, 3> i_origin,
                            std::array<int64_t, 3> o_start,
                            std::array<int64_t, 3> o_size,
                            std::array<int64_t, 3> i_stride,
                            std::array<int64_t, 3> o_stride) {
    const auto * source      = static_cast<const T *>(in);
    auto *       destination = static_cast<T *>(out);
    for (int64_t d = 0; d < o_size[0]; ++d) {
        for (int64_t h = 0; h < o_size[1]; ++h) {
            for (int64_t w = 0; w < o_size[2]; ++w) {
                const std::array<int64_t, 3> at{ o_start[0] + d, o_start[1] + h, o_start[2] + w };
                auto *                       output = destination + d * o_stride[0] + h * o_stride[1] + w * o_stride[2];
                const auto taps = Resize3dLinearTaps<coordinate_mode>(at, i_full, o_full, i_view, i_origin, i_stride);
                for (int64_t c = 0; c < cin; ++c) {
                    float value = 0;
                    for (size_t tap = 0; tap < 8; ++tap) {
                        value = std::fma(taps.weights[tap], float(source[taps.offsets[tap] + c]), value);
                    }
                    if constexpr (std::is_integral_v<T>) {
                        output[c] = T(std::round(value));
                    } else {
                        output[c] = T(value);
                    }
                }
            }
        }
    }
}

template <typename T,
          size_t                                                nb,
          mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode,
          spe_resize2d_nearest_mode                             nearest_mode>
void spe_resize3d_nearest_nc(void *                 in,
                             void *                 out,
                             int64_t                cin,
                             std::array<int64_t, 3> i_full,
                             std::array<int64_t, 3> o_full,
                             std::array<int64_t, 3> i_view,
                             std::array<int64_t, 3> i_origin,
                             std::array<int64_t, 3> o_start,
                             std::array<int64_t, 3> o_size,
                             std::array<int64_t, 3> i_stride,
                             std::array<int64_t, 3> o_stride) {
    const auto * source      = static_cast<const T *>(in);
    auto *       destination = static_cast<T *>(out);
    for (int64_t d = 0; d < o_size[0]; ++d) {
        for (int64_t h = 0; h < o_size[1]; ++h) {
            for (int64_t w = 0; w < o_size[2]; ++w) {
                const std::array<int64_t, 3> at{ o_start[0] + d, o_start[1] + h, o_start[2] + w };
                auto *                       output = destination + d * o_stride[0] + h * o_stride[1] + w * o_stride[2];
                const auto offset = Resize3dNearestOffset<coordinate_mode, nearest_mode>(at, i_full, o_full, i_view,
                                                                                         i_origin, i_stride);
                for (int64_t c = 0; c < cin; ++c) {
                    output[c] = source[offset + c];
                }
            }
        }
    }
}

template void
spe_resize3d_linear_nc<float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC>(
    void *,
    void *,
    int64_t,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>);
template void spe_resize3d_nearest_nc<float,
                                      32,
                                      mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
                                      spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>(void *,
                                                                                     void *,
                                                                                     int64_t,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>);
template void spe_resize3d_nearest_nc<float,
                                      32,
                                      mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
                                      spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>(
    void *,
    void *,
    int64_t,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>);
template void
spe_resize3d_linear_nc<float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL>(
    void *,
    void *,
    int64_t,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>);
template void spe_resize3d_nearest_nc<float,
                                      32,
                                      mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
                                      spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>(void *,
                                                                                     void *,
                                                                                     int64_t,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>);
template void spe_resize3d_nearest_nc<float,
                                      32,
                                      mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
                                      spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>(
    void *,
    void *,
    int64_t,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>);
template void spe_resize3d_linear_nc<_spe_fp16_,
                                     32,
                                     mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC>(
    void *,
    void *,
    int64_t,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>);
template void spe_resize3d_nearest_nc<_spe_fp16_,
                                      32,
                                      mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
                                      spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>(void *,
                                                                                     void *,
                                                                                     int64_t,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>);
template void spe_resize3d_nearest_nc<_spe_fp16_,
                                      32,
                                      mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
                                      spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>(
    void *,
    void *,
    int64_t,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>);
template void spe_resize3d_linear_nc<_spe_fp16_,
                                     32,
                                     mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL>(
    void *,
    void *,
    int64_t,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>);
template void spe_resize3d_nearest_nc<_spe_fp16_,
                                      32,
                                      mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
                                      spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>(void *,
                                                                                     void *,
                                                                                     int64_t,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>);
template void spe_resize3d_nearest_nc<_spe_fp16_,
                                      32,
                                      mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
                                      spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>(
    void *,
    void *,
    int64_t,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>);
template void
spe_resize3d_linear_nc<int8_t, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC>(
    void *,
    void *,
    int64_t,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>);
template void spe_resize3d_nearest_nc<int8_t,
                                      32,
                                      mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
                                      spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>(void *,
                                                                                     void *,
                                                                                     int64_t,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>);
template void spe_resize3d_nearest_nc<int8_t,
                                      32,
                                      mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
                                      spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>(
    void *,
    void *,
    int64_t,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>);
template void
spe_resize3d_linear_nc<int8_t, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL>(
    void *,
    void *,
    int64_t,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>);
template void spe_resize3d_nearest_nc<int8_t,
                                      32,
                                      mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
                                      spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>(void *,
                                                                                     void *,
                                                                                     int64_t,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>,
                                                                                     std::array<int64_t, 3>);
template void spe_resize3d_nearest_nc<int8_t,
                                      32,
                                      mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
                                      spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>(
    void *,
    void *,
    int64_t,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>,
    std::array<int64_t, 3>);
}  // namespace mlir::speir::spekernel_ext::scalar
