// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

#include <riscv_vector.h>

#include <cstdint>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv {
namespace {

template <typename U> void BitwiseNotRow(const U * in, U * out, int64_t cols) {
    if constexpr (sizeof(U) == 1) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e8m8(cols - col);
            __riscv_vse8_v_u8m8(out + col, __riscv_vnot_v_u8m8(__riscv_vle8_v_u8m8(in + col, vl), vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (sizeof(U) == 2) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e16m8(cols - col);
            __riscv_vse16_v_u16m8(out + col, __riscv_vnot_v_u16m8(__riscv_vle16_v_u16m8(in + col, vl), vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (sizeof(U) == 4) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e32m8(cols - col);
            __riscv_vse32_v_u32m8(out + col, __riscv_vnot_v_u32m8(__riscv_vle32_v_u32m8(in + col, vl), vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else {
        static_assert(sizeof(U) == 8);
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e64m8(cols - col);
            __riscv_vse64_v_u64m8(out + col, __riscv_vnot_v_u64m8(__riscv_vle64_v_u64m8(in + col, vl), vl), vl);
            col += static_cast<int64_t>(vl);
        }
    }
}

template <typename U, spe_bitwise_op op> void BitwiseBinaryVvRow(const U * lhs, const U * rhs, U * out, int64_t cols) {
    if constexpr (sizeof(U) == 1) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e8m8(cols - col);
            const auto   va = __riscv_vle8_v_u8m8(lhs + col, vl);
            const auto   vb = __riscv_vle8_v_u8m8(rhs + col, vl);
            vuint8m8_t   vr;
            if constexpr (op == spe_bitwise_op::And) {
                vr = __riscv_vand_vv_u8m8(va, vb, vl);
            } else if constexpr (op == spe_bitwise_op::Or) {
                vr = __riscv_vor_vv_u8m8(va, vb, vl);
            } else {
                vr = __riscv_vxor_vv_u8m8(va, vb, vl);
            }
            __riscv_vse8_v_u8m8(out + col, vr, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (sizeof(U) == 2) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e16m8(cols - col);
            const auto   va = __riscv_vle16_v_u16m8(lhs + col, vl);
            const auto   vb = __riscv_vle16_v_u16m8(rhs + col, vl);
            vuint16m8_t  vr;
            if constexpr (op == spe_bitwise_op::And) {
                vr = __riscv_vand_vv_u16m8(va, vb, vl);
            } else if constexpr (op == spe_bitwise_op::Or) {
                vr = __riscv_vor_vv_u16m8(va, vb, vl);
            } else {
                vr = __riscv_vxor_vv_u16m8(va, vb, vl);
            }
            __riscv_vse16_v_u16m8(out + col, vr, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (sizeof(U) == 4) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e32m8(cols - col);
            const auto   va = __riscv_vle32_v_u32m8(lhs + col, vl);
            const auto   vb = __riscv_vle32_v_u32m8(rhs + col, vl);
            vuint32m8_t  vr;
            if constexpr (op == spe_bitwise_op::And) {
                vr = __riscv_vand_vv_u32m8(va, vb, vl);
            } else if constexpr (op == spe_bitwise_op::Or) {
                vr = __riscv_vor_vv_u32m8(va, vb, vl);
            } else {
                vr = __riscv_vxor_vv_u32m8(va, vb, vl);
            }
            __riscv_vse32_v_u32m8(out + col, vr, vl);
            col += static_cast<int64_t>(vl);
        }
    } else {
        static_assert(sizeof(U) == 8);
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e64m8(cols - col);
            const auto   va = __riscv_vle64_v_u64m8(lhs + col, vl);
            const auto   vb = __riscv_vle64_v_u64m8(rhs + col, vl);
            vuint64m8_t  vr;
            if constexpr (op == spe_bitwise_op::And) {
                vr = __riscv_vand_vv_u64m8(va, vb, vl);
            } else if constexpr (op == spe_bitwise_op::Or) {
                vr = __riscv_vor_vv_u64m8(va, vb, vl);
            } else {
                vr = __riscv_vxor_vv_u64m8(va, vb, vl);
            }
            __riscv_vse64_v_u64m8(out + col, vr, vl);
            col += static_cast<int64_t>(vl);
        }
    }
}

template <typename U, spe_bitwise_op op> void BitwiseBinaryVxRow(const U * vec, U scalar, U * out, int64_t cols) {
    if constexpr (sizeof(U) == 1) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e8m8(cols - col);
            const auto   va = __riscv_vle8_v_u8m8(vec + col, vl);
            vuint8m8_t   vr;
            if constexpr (op == spe_bitwise_op::And) {
                vr = __riscv_vand_vx_u8m8(va, scalar, vl);
            } else if constexpr (op == spe_bitwise_op::Or) {
                vr = __riscv_vor_vx_u8m8(va, scalar, vl);
            } else {
                vr = __riscv_vxor_vx_u8m8(va, scalar, vl);
            }
            __riscv_vse8_v_u8m8(out + col, vr, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (sizeof(U) == 2) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e16m8(cols - col);
            const auto   va = __riscv_vle16_v_u16m8(vec + col, vl);
            vuint16m8_t  vr;
            if constexpr (op == spe_bitwise_op::And) {
                vr = __riscv_vand_vx_u16m8(va, scalar, vl);
            } else if constexpr (op == spe_bitwise_op::Or) {
                vr = __riscv_vor_vx_u16m8(va, scalar, vl);
            } else {
                vr = __riscv_vxor_vx_u16m8(va, scalar, vl);
            }
            __riscv_vse16_v_u16m8(out + col, vr, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (sizeof(U) == 4) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e32m8(cols - col);
            const auto   va = __riscv_vle32_v_u32m8(vec + col, vl);
            vuint32m8_t  vr;
            if constexpr (op == spe_bitwise_op::And) {
                vr = __riscv_vand_vx_u32m8(va, scalar, vl);
            } else if constexpr (op == spe_bitwise_op::Or) {
                vr = __riscv_vor_vx_u32m8(va, scalar, vl);
            } else {
                vr = __riscv_vxor_vx_u32m8(va, scalar, vl);
            }
            __riscv_vse32_v_u32m8(out + col, vr, vl);
            col += static_cast<int64_t>(vl);
        }
    } else {
        static_assert(sizeof(U) == 8);
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e64m8(cols - col);
            const auto   va = __riscv_vle64_v_u64m8(vec + col, vl);
            vuint64m8_t  vr;
            if constexpr (op == spe_bitwise_op::And) {
                vr = __riscv_vand_vx_u64m8(va, scalar, vl);
            } else if constexpr (op == spe_bitwise_op::Or) {
                vr = __riscv_vor_vx_u64m8(va, scalar, vl);
            } else {
                vr = __riscv_vxor_vx_u64m8(va, scalar, vl);
            }
            __riscv_vse64_v_u64m8(out + col, vr, vl);
            col += static_cast<int64_t>(vl);
        }
    }
}

}  // namespace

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
        BitwiseNotRow(in_ptr, out_ptr, x1);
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
    static_assert(op == spe_bitwise_op::And || op == spe_bitwise_op::Or || op == spe_bitwise_op::Xor,
                  "spe_bitwise_binary_2d supports And, Or, and Xor only");
    const int64_t rows = pointwise_detail::BroadcastExtent(x0, x2);
    const int64_t cols = pointwise_detail::BroadcastExtent(x1, x3);
    if (pointwise_detail::Empty(rows, cols)) {
        return;
    }
    using U = std::make_unsigned_t<T>;
    for (int64_t row = 0; row < rows; ++row) {
        const auto * lhs_ptr = pointwise_detail::Row<U>(lhs, lhs_offset, lhs_stride, x0 == 1 ? 0 : row);
        const auto * rhs_ptr = pointwise_detail::Row<U>(rhs, rhs_offset, rhs_stride, x2 == 1 ? 0 : row);
        auto *       out_ptr = pointwise_detail::Row<U>(out, out_offset, out_stride, row);
        if (x1 == x3) {
            BitwiseBinaryVvRow<U, op>(lhs_ptr, rhs_ptr, out_ptr, cols);
        } else if (x3 == 1) {
            BitwiseBinaryVxRow<U, op>(lhs_ptr, rhs_ptr[0], out_ptr, cols);
        } else {
            BitwiseBinaryVxRow<U, op>(rhs_ptr, lhs_ptr[0], out_ptr, cols);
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

#undef INSTANTIATE_BITWISE

}  // namespace mlir::speir::spekernel_ext::rvv
