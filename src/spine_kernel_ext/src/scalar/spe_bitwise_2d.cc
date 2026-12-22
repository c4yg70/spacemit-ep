// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

#include <cstdint>
#include <type_traits>

namespace mlir::speir::spekernel_ext::scalar {

template <typename T, spe_bitwise_op op>
void spe_bitwise_unary_2d(void *  in,
                          int64_t in_offset,
                          int64_t in_stride,
                          void *  out,
                          int64_t out_offset,
                          int64_t out_stride,
                          int64_t x0,
                          int64_t x1) {
    static_assert(std::is_integral_v<T> && !std::is_same_v<T, bool>,
                  "spe_bitwise_unary_2d supports integer types only");
    static_assert(op == spe_bitwise_op::Not, "spe_bitwise_unary_2d supports Not only");
    if (pointwise_detail::Empty(x0, x1)) {
        return;
    }
    using U = std::make_unsigned_t<T>;
    for (int64_t row = 0; row < x0; ++row) {
        const auto * in_ptr  = pointwise_detail::Row<U>(in, in_offset, in_stride, row);
        auto *       out_ptr = pointwise_detail::Row<U>(out, out_offset, out_stride, row);
        for (int64_t col = 0; col < x1; ++col) {
            out_ptr[col] = static_cast<U>(~in_ptr[col]);
        }
    }
}

template <typename T, spe_bitwise_op op>
void spe_bitwise_binary_2d(void *  lhs,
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
    static_assert(std::is_integral_v<T> && !std::is_same_v<T, bool>,
                  "spe_bitwise_binary_2d supports integer types only");
    static_assert(op == spe_bitwise_op::And || op == spe_bitwise_op::Or || op == spe_bitwise_op::Xor ||
                      op == spe_bitwise_op::ShiftLeft || op == spe_bitwise_op::ShiftRight,
                  "spe_bitwise_binary_2d supports And, Or, Xor, ShiftLeft, and ShiftRight only");
    if constexpr (op == spe_bitwise_op::ShiftLeft || op == spe_bitwise_op::ShiftRight) {
        static_assert(std::is_unsigned_v<T>, "spe_bitwise_binary_2d shift ops support unsigned integer types only");
    }
    const int64_t rows = pointwise_detail::BroadcastExtent(x0, x2);
    const int64_t cols = pointwise_detail::BroadcastExtent(x1, x3);
    if (pointwise_detail::Empty(rows, cols)) {
        return;
    }
    using U               = std::make_unsigned_t<T>;
    constexpr U kBitWidth = static_cast<U>(sizeof(U) * 8);
    for (int64_t row = 0; row < rows; ++row) {
        const auto * lhs_ptr = pointwise_detail::Row<U>(lhs, lhs_offset, lhs_stride, x0 == 1 ? 0 : row);
        const auto * rhs_ptr = pointwise_detail::Row<U>(rhs, rhs_offset, rhs_stride, x2 == 1 ? 0 : row);
        auto *       out_ptr = pointwise_detail::Row<U>(out, out_offset, out_stride, row);
        for (int64_t col = 0; col < cols; ++col) {
            const U a = lhs_ptr[x1 == 1 ? 0 : col];
            const U b = rhs_ptr[x3 == 1 ? 0 : col];
            if constexpr (op == spe_bitwise_op::And) {
                out_ptr[col] = static_cast<U>(a & b);
            } else if constexpr (op == spe_bitwise_op::Or) {
                out_ptr[col] = static_cast<U>(a | b);
            } else if constexpr (op == spe_bitwise_op::Xor) {
                out_ptr[col] = static_cast<U>(a ^ b);
            } else if constexpr (op == spe_bitwise_op::ShiftLeft) {
                out_ptr[col] = b >= kBitWidth ? U{ 0 } : static_cast<U>(a << b);
            } else {
                out_ptr[col] = b >= kBitWidth ? U{ 0 } : static_cast<U>(a >> b);
            }
        }
    }
}

#define INSTANTIATE_BITWISE(T)                                                                                       \
    template void spe_bitwise_unary_2d<T, spe_bitwise_op::Not>(void *, int64_t, int64_t, void *, int64_t, int64_t,   \
                                                               int64_t, int64_t);                                    \
    template void spe_bitwise_binary_2d<T, spe_bitwise_op::And>(void *, int64_t, int64_t, void *, int64_t, int64_t,  \
                                                                void *, int64_t, int64_t, int64_t, int64_t, int64_t, \
                                                                int64_t);                                            \
    template void spe_bitwise_binary_2d<T, spe_bitwise_op::Or>(void *, int64_t, int64_t, void *, int64_t, int64_t,   \
                                                               void *, int64_t, int64_t, int64_t, int64_t, int64_t,  \
                                                               int64_t);                                             \
    template void spe_bitwise_binary_2d<T, spe_bitwise_op::Xor>(void *, int64_t, int64_t, void *, int64_t, int64_t,  \
                                                                void *, int64_t, int64_t, int64_t, int64_t, int64_t, \
                                                                int64_t);

INSTANTIATE_BITWISE(int8_t)
INSTANTIATE_BITWISE(uint8_t)
INSTANTIATE_BITWISE(int16_t)
INSTANTIATE_BITWISE(uint16_t)
INSTANTIATE_BITWISE(int32_t)
INSTANTIATE_BITWISE(uint32_t)
INSTANTIATE_BITWISE(int64_t)
INSTANTIATE_BITWISE(uint64_t)

#define INSTANTIATE_BITSHIFT(T)                                                                                    \
    template void spe_bitwise_binary_2d<T, spe_bitwise_op::ShiftLeft>(void *, int64_t, int64_t, void *, int64_t,   \
                                                                      int64_t, void *, int64_t, int64_t, int64_t,  \
                                                                      int64_t, int64_t, int64_t);                  \
    template void spe_bitwise_binary_2d<T, spe_bitwise_op::ShiftRight>(void *, int64_t, int64_t, void *, int64_t,  \
                                                                       int64_t, void *, int64_t, int64_t, int64_t, \
                                                                       int64_t, int64_t, int64_t);

INSTANTIATE_BITSHIFT(uint8_t)
INSTANTIATE_BITSHIFT(uint16_t)
INSTANTIATE_BITSHIFT(uint32_t)
INSTANTIATE_BITSHIFT(uint64_t)

#undef INSTANTIATE_BITSHIFT
#undef INSTANTIATE_BITWISE

}  // namespace mlir::speir::spekernel_ext::scalar
