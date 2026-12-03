// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Arithmetic migrated from thirdparty/spine-kernel; see pointwise_2d.md.
#include "asm/spe_binary_quantize_inner_kernel.h"
#include "asm/spe_unary_quantize_inner_kernel.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext::rvv {
using namespace mlir::speir::spekernel;
using namespace pointwise_detail;
namespace geometry = mlir::speir::spekernel_ext::pointwise_detail;

template <typename lhs_type, typename rhs_type, typename out_type, spekernel::spe_binary_op op>
void spe_binary_2d_quantize(void *  lhs,
                            int64_t lhs_offset,
                            int64_t lhs_stride,
                            void *  rhs,
                            int64_t rhs_offset,
                            int64_t rhs_stride,
                            void *  out,
                            int64_t out_offset,
                            int64_t out_stride,
                            int64_t x0,
                            int64_t x1,
                            int64_t x2,
                            int64_t x3,
                            float   lhs_scale,
                            int32_t lhs_zero_point,
                            float   rhs_scale,
                            int32_t rhs_zero_point,
                            float   out_scale,
                            int32_t out_zero_point) {
    const int64_t rows = geometry::BroadcastExtent(x0, x2);
    const int64_t cols = geometry::BroadcastExtent(x1, x3);
    if (geometry::Empty(rows, cols)) {
        return;
    }
    auto *        lhs_ptr   = geometry::Row<lhs_type>(lhs, lhs_offset, lhs_stride, 0);
    auto *        rhs_ptr   = geometry::Row<rhs_type>(rhs, rhs_offset, rhs_stride, 0);
    auto *        out_ptr   = geometry::Row<out_type>(out, out_offset, out_stride, 0);
    const int64_t lhs_pitch = x0 == 1 ? 0 : lhs_stride;
    const int64_t rhs_pitch = x2 == 1 ? 0 : rhs_stride;
    if constexpr (op == spe_binary_op::PReLU) {
        if (x1 == x3) {
            const float ratio = lhs_scale / out_scale;
            _spe_binary_quantize_s8s8s8_prelu_vv(cols, lhs_ptr, rhs_ptr, out_ptr, ratio, lhs_zero_point, rhs_scale,
                                                 rhs_zero_point, out_zero_point, rows, lhs_pitch, rhs_pitch,
                                                 out_stride);
        } else if (x3 == 1) {
            const float reciprocal = 1.0f / out_scale;
            for (int64_t row = 0; row < rows; ++row) {
                auto *      src = lhs_ptr + row * lhs_pitch;
                auto *      dst = out_ptr + row * out_stride;
                // rhs_ptr already includes rhs_offset, unlike the legacy wrapper.
                const float alpha =
                    (static_cast<float>(rhs_ptr[row * rhs_pitch]) - static_cast<float>(rhs_zero_point)) * rhs_scale;
                _spe_unary_quantize_s8s8_leakyrelu(src, dst, cols, numeric_limits_min<int8_t>(),
                                                   numeric_limits_max<int8_t>(), lhs_scale, reciprocal, lhs_zero_point,
                                                   out_zero_point, alpha, 1, lhs_stride, out_stride);
            }
        } else {
            // No legacy vector/scalar PReLU implements data-scalar/slope-vector.
            scalar::spe_binary_2d_quantize<lhs_type, rhs_type, out_type, op>(
                lhs, lhs_offset, lhs_stride, rhs, rhs_offset, rhs_stride, out, out_offset, out_stride, x0, x1, x2, x3,
                lhs_scale, lhs_zero_point, rhs_scale, rhs_zero_point, out_scale, out_zero_point);
        }
    } else {
        const bool same_cols = x1 == x3;
        if (!same_cols && x1 == 1) {
            std::swap(lhs_ptr, rhs_ptr);
            std::swap(lhs_scale, rhs_scale);
            std::swap(lhs_zero_point, rhs_zero_point);
        }
        const int64_t vector_pitch = !same_cols && x1 == 1 ? rhs_pitch : lhs_pitch;
        const int64_t scalar_pitch = !same_cols && x1 == 1 ? lhs_pitch : rhs_pitch;
        if constexpr (std::is_same_v<lhs_type, int8_t> && op == spe_binary_op::ADD) {
            if (same_cols) {
                _spe_binary_quantize_s8s8s8_add_vv(cols, lhs_ptr, rhs_ptr, out_ptr, lhs_scale, lhs_zero_point,
                                                   rhs_scale, rhs_zero_point, out_scale, out_zero_point, rows,
                                                   vector_pitch, scalar_pitch, out_stride, x0 == x2);
            } else {
                _spe_binary_quantize_s8s8s8_add_vx(cols, lhs_ptr, rhs_ptr, out_ptr, lhs_scale, lhs_zero_point,
                                                   rhs_scale, rhs_zero_point, out_scale, out_zero_point, rows,
                                                   vector_pitch, scalar_pitch, out_stride);
            }
        } else if constexpr (std::is_same_v<lhs_type, int8_t> && op == spe_binary_op::MUL) {
            if (same_cols) {
                _spe_binary_quantize_s8s8s8_mul_vv(cols, lhs_ptr, rhs_ptr, out_ptr, lhs_scale, lhs_zero_point,
                                                   rhs_scale, rhs_zero_point, out_scale, out_zero_point, rows,
                                                   vector_pitch, scalar_pitch, out_stride);
            } else {
                _spe_binary_quantize_s8s8s8_mul_vx(cols, lhs_ptr, rhs_ptr, out_ptr, lhs_scale, lhs_zero_point,
                                                   rhs_scale, rhs_zero_point, out_scale, out_zero_point, rows,
                                                   vector_pitch, scalar_pitch, out_stride);
            }
        } else if constexpr (std::is_same_v<lhs_type, uint8_t> && op == spe_binary_op::ADD) {
            if (same_cols) {
                _spe_binary_quantize_u8u8u8_add_vv(cols, lhs_ptr, rhs_ptr, out_ptr, lhs_scale, lhs_zero_point,
                                                   rhs_scale, rhs_zero_point, out_scale, out_zero_point, rows,
                                                   vector_pitch, scalar_pitch, out_stride);
            } else {
                _spe_binary_quantize_u8u8u8_add_vx(cols, lhs_ptr, rhs_ptr, out_ptr, lhs_scale, lhs_zero_point,
                                                   rhs_scale, rhs_zero_point, out_scale, out_zero_point, rows,
                                                   vector_pitch, scalar_pitch, out_stride);
            }
        } else if constexpr (std::is_same_v<lhs_type, uint8_t> && op == spe_binary_op::MUL) {
            if (same_cols) {
                _spe_binary_quantize_u8u8u8_mul_vv(cols, lhs_ptr, rhs_ptr, out_ptr, lhs_scale, lhs_zero_point,
                                                   rhs_scale, rhs_zero_point, out_scale, out_zero_point, rows,
                                                   vector_pitch, scalar_pitch, out_stride);
            } else {
                _spe_binary_quantize_u8u8u8_mul_vx(cols, lhs_ptr, rhs_ptr, out_ptr, lhs_scale, lhs_zero_point,
                                                   rhs_scale, rhs_zero_point, out_scale, out_zero_point, rows,
                                                   vector_pitch, scalar_pitch, out_stride);
            }
        }
    }
}

template void spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::PReLU>(void *,
                                                                                   int64_t,
                                                                                   int64_t,
                                                                                   void *,
                                                                                   int64_t,
                                                                                   int64_t,
                                                                                   void *,
                                                                                   int64_t,
                                                                                   int64_t,
                                                                                   int64_t,
                                                                                   int64_t,
                                                                                   int64_t,
                                                                                   int64_t,
                                                                                   float,
                                                                                   int32_t,
                                                                                   float,
                                                                                   int32_t,
                                                                                   float,
                                                                                   int32_t);
template void spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD>(void *,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 void *,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 void *,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 float,
                                                                                 int32_t,
                                                                                 float,
                                                                                 int32_t,
                                                                                 float,
                                                                                 int32_t);
template void spe_binary_2d_quantize<uint8_t, uint8_t, uint8_t, spe_binary_op::ADD>(void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    float,
                                                                                    int32_t,
                                                                                    float,
                                                                                    int32_t,
                                                                                    float,
                                                                                    int32_t);
template void spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::MUL>(void *,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 void *,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 void *,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 float,
                                                                                 int32_t,
                                                                                 float,
                                                                                 int32_t,
                                                                                 float,
                                                                                 int32_t);
template void spe_binary_2d_quantize<uint8_t, uint8_t, uint8_t, spe_binary_op::MUL>(void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    float,
                                                                                    int32_t,
                                                                                    float,
                                                                                    int32_t,
                                                                                    float,
                                                                                    int32_t);
}  // namespace mlir::speir::spekernel_ext::rvv
