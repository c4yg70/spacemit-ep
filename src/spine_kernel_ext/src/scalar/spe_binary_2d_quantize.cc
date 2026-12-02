// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Arithmetic migrated from thirdparty/spine-kernel; see pointwise_2d.md.

#include "spe_kernel_common_inner.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext::scalar {
using namespace mlir::speir::spekernel;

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
    const int64_t rows = pointwise_detail::BroadcastExtent(x0, x2);
    const int64_t cols = pointwise_detail::BroadcastExtent(x1, x3);
    if (pointwise_detail::Empty(rows, cols)) {
        return;
    }
    for (int64_t row = 0; row < rows; ++row) {
        auto * lhs_ptr = pointwise_detail::Row<lhs_type>(lhs, lhs_offset, lhs_stride, x0 == 1 ? 0 : row);
        auto * rhs_ptr = pointwise_detail::Row<rhs_type>(rhs, rhs_offset, rhs_stride, x2 == 1 ? 0 : row);
        auto * out_ptr = pointwise_detail::Row<out_type>(out, out_offset, out_stride, row);
        for (int64_t i = 0; i < cols; i++) {
            double out_val, lhs_val, rhs_val;
            lhs_val = static_cast<double>(lhs_ptr[x1 == 1 ? 0 : i]);
            rhs_val = static_cast<double>(rhs_ptr[x3 == 1 ? 0 : i]);
            lhs_val = (lhs_val - lhs_zero_point) * lhs_scale;
            rhs_val = (rhs_val - rhs_zero_point) * rhs_scale;

            if constexpr (op == spe_binary_op::ADD) {
                out_val = lhs_val + rhs_val;
            } else if constexpr (op == spe_binary_op::SUB) {
                out_val = lhs_val - rhs_val;
            } else if constexpr (op == spe_binary_op::MUL) {
                out_val = lhs_val * rhs_val;
            } else if constexpr (op == spe_binary_op::DIV) {
                out_val = lhs_val / rhs_val;
            } else if constexpr (op == spe_binary_op::PReLU) {
                out_val = lhs_val > 0.0 ? lhs_val : lhs_val * rhs_val;
            }
            out_val    = std::nearbyintf((out_val / out_scale) + out_zero_point);
            out_val    = std::max(out_val, (double) numeric_limits_min<out_type>());
            out_val    = std::min(out_val, (double) numeric_limits_max<out_type>());
            out_ptr[i] = static_cast<out_type>(out_val);
        }
    }
}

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

}  // namespace mlir::speir::spekernel_ext::scalar
