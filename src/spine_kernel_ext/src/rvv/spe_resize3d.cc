// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_ext_common_inner.h"
#include <cmath>
#include <riscv_vector.h>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv {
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
                for (int64_t c = 0; c < cin;) {
                    const auto vl  = __riscv_vsetvl_e32m2(cin - c);
                    auto       sum = __riscv_vfmv_v_f_f32m2(0, vl);
                    // Stream each tap; never retain eight wide vector groups.
                    for (size_t tap = 0; tap < 8; ++tap) {
                        vfloat32m2_t value;
                        if constexpr (std::is_same_v<T, float>) {
                            value = __riscv_vle32_v_f32m2(source + taps.offsets[tap] + c, vl);
                        } else {
                            value = __riscv_vfwcvt_f_f_v_f32m2(
                                __riscv_vle16_v_f16m1(source + taps.offsets[tap] + c, vl), vl);
                        }
                        sum = __riscv_vfmacc_vf_f32m2(sum, taps.weights[tap], value, vl);
                    }
                    if constexpr (std::is_same_v<T, float>) {
                        __riscv_vse32_v_f32m2(output + c, sum, vl);
                    } else {
                        __riscv_vse16_v_f16m1(output + c, __riscv_vfncvt_f_f_w_f16m1(sum, vl), vl);
                    }
                    c += vl;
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
                for (int64_t c = 0; c < cin;) {
                    size_t vl;
                    if constexpr (sizeof(T) == 1) {
                        vl = __riscv_vsetvl_e8m1(cin - c);
                        __riscv_vse8_v_i8m1(
                            reinterpret_cast<int8_t *>(output + c),
                            __riscv_vle8_v_i8m1(reinterpret_cast<const int8_t *>(source + offset + c), vl), vl);
                    } else if constexpr (sizeof(T) == 2) {
                        vl = __riscv_vsetvl_e16m1(cin - c);
                        __riscv_vse16_v_u16m1(
                            reinterpret_cast<uint16_t *>(output + c),
                            __riscv_vle16_v_u16m1(reinterpret_cast<const uint16_t *>(source + offset + c), vl), vl);
                    } else {
                        vl = __riscv_vsetvl_e32m1(cin - c);
                        __riscv_vse32_v_u32m1(
                            reinterpret_cast<uint32_t *>(output + c),
                            __riscv_vle32_v_u32m1(reinterpret_cast<const uint32_t *>(source + offset + c), vl), vl);
                    }
                    c += vl;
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
}  // namespace mlir::speir::spekernel_ext::rvv
