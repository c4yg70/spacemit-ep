// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

#include <cstdint>

namespace mlir::speir::spekernel_ext::scalar {

template <spe_logical_op op>
void spe_logical_unary_2d(void *  in,
                          int64_t in_offset,
                          int64_t in_stride,
                          void *  out,
                          int64_t out_offset,
                          int64_t out_stride,
                          int64_t x0,
                          int64_t x1) {
    static_assert(op == spe_logical_op::Not, "spe_logical_unary_2d supports Not only");
    if (pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        const auto * in_ptr  = pointwise_detail::Row<uint8_t>(in, in_offset, in_stride, row);
        auto *       out_ptr = pointwise_detail::Row<uint8_t>(out, out_offset, out_stride, row);
        for (int64_t col = 0; col < x1; ++col) {
            out_ptr[col] = in_ptr[col] == 0 ? uint8_t{ 1 } : uint8_t{ 0 };
        }
    }
}

template <spe_logical_op op>
void spe_logical_binary_2d(void *  lhs,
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
                           int64_t x3) {
    static_assert(op == spe_logical_op::And || op == spe_logical_op::Or || op == spe_logical_op::Xor,
                  "spe_logical_binary_2d supports And, Or, and Xor only");
    const int64_t rows = pointwise_detail::BroadcastExtent(x0, x2);
    const int64_t cols = pointwise_detail::BroadcastExtent(x1, x3);
    if (pointwise_detail::Empty(rows, cols)) {
        return;
    }
    for (int64_t row = 0; row < rows; ++row) {
        const auto * lhs_ptr = pointwise_detail::Row<uint8_t>(lhs, lhs_offset, lhs_stride, x0 == 1 ? 0 : row);
        const auto * rhs_ptr = pointwise_detail::Row<uint8_t>(rhs, rhs_offset, rhs_stride, x2 == 1 ? 0 : row);
        auto *       out_ptr = pointwise_detail::Row<uint8_t>(out, out_offset, out_stride, row);
        for (int64_t col = 0; col < cols; ++col) {
            const bool a = lhs_ptr[x1 == 1 ? 0 : col] != 0;
            const bool b = rhs_ptr[x3 == 1 ? 0 : col] != 0;
            bool       r = false;
            if constexpr (op == spe_logical_op::And) {
                r = a && b;
            } else if constexpr (op == spe_logical_op::Or) {
                r = a || b;
            } else {
                r = a != b;
            }
            out_ptr[col] = static_cast<uint8_t>(r ? 1 : 0);
        }
    }
}

template void
spe_logical_unary_2d<spe_logical_op::Not>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);

template void spe_logical_binary_2d<spe_logical_op::And>(void *,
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
                                                         int64_t);
template void spe_logical_binary_2d<spe_logical_op::Or>(void *,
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
                                                        int64_t);
template void spe_logical_binary_2d<spe_logical_op::Xor>(void *,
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
                                                         int64_t);

}  // namespace mlir::speir::spekernel_ext::scalar
