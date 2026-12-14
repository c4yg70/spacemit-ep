// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

#include <riscv_vector.h>

#include <cstdint>

namespace mlir::speir::spekernel_ext::rvv {
namespace {

void FillByteRow(uint8_t * out, int64_t cols, uint8_t value) {
    for (int64_t col = 0; col < cols;) {
        const size_t vl = __riscv_vsetvl_e8m8(cols - col);
        __riscv_vse8_v_u8m8(out + col, __riscv_vmv_v_x_u8m8(value, vl), vl);
        col += static_cast<int64_t>(vl);
    }
}

void NormalizeRow(const uint8_t * in, uint8_t * out, int64_t cols) {
    for (int64_t col = 0; col < cols;) {
        const size_t vl      = __riscv_vsetvl_e8m8(cols - col);
        const auto   nonzero = __riscv_vmsne_vx_u8m8_b1(__riscv_vle8_v_u8m8(in + col, vl), 0, vl);
        const auto   zero    = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8(out + col, __riscv_vmerge_vxm_u8m8(zero, 1, nonzero, vl), vl);
        col += static_cast<int64_t>(vl);
    }
}

void InvertRow(const uint8_t * in, uint8_t * out, int64_t cols) {
    for (int64_t col = 0; col < cols;) {
        const size_t vl     = __riscv_vsetvl_e8m8(cols - col);
        const auto   is_off = __riscv_vmseq_vx_u8m8_b1(__riscv_vle8_v_u8m8(in + col, vl), 0, vl);
        const auto   zero   = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8(out + col, __riscv_vmerge_vxm_u8m8(zero, 1, is_off, vl), vl);
        col += static_cast<int64_t>(vl);
    }
}

template <spe_logical_op op> void LogicalScalarRow(const uint8_t * vec, uint8_t scalar, uint8_t * out, int64_t cols) {
    const bool s = scalar != 0;
    if constexpr (op == spe_logical_op::And) {
        if (!s) {
            FillByteRow(out, cols, 0);
        } else {
            NormalizeRow(vec, out, cols);
        }
    } else if constexpr (op == spe_logical_op::Or) {
        if (s) {
            FillByteRow(out, cols, 1);
        } else {
            NormalizeRow(vec, out, cols);
        }
    } else {
        static_assert(op == spe_logical_op::Xor);
        if (s) {
            InvertRow(vec, out, cols);
        } else {
            NormalizeRow(vec, out, cols);
        }
    }
}

}  // namespace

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
        InvertRow(in_ptr, out_ptr, x1);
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
        if (x1 == x3) {
            for (int64_t col = 0; col < cols;) {
                const size_t vl   = __riscv_vsetvl_e8m8(cols - col);
                const auto   ma   = __riscv_vmsne_vx_u8m8_b1(__riscv_vle8_v_u8m8(lhs_ptr + col, vl), 0, vl);
                const auto   mb   = __riscv_vmsne_vx_u8m8_b1(__riscv_vle8_v_u8m8(rhs_ptr + col, vl), 0, vl);
                vbool1_t     mask = ma;
                if constexpr (op == spe_logical_op::And) {
                    mask = __riscv_vmand_mm_b1(ma, mb, vl);
                } else if constexpr (op == spe_logical_op::Or) {
                    mask = __riscv_vmor_mm_b1(ma, mb, vl);
                } else {
                    mask = __riscv_vmxor_mm_b1(ma, mb, vl);
                }
                const auto zero = __riscv_vmv_v_x_u8m8(0, vl);
                __riscv_vse8_v_u8m8(out_ptr + col, __riscv_vmerge_vxm_u8m8(zero, 1, mask, vl), vl);
                col += static_cast<int64_t>(vl);
            }
        } else if (x3 == 1) {
            LogicalScalarRow<op>(lhs_ptr, rhs_ptr[0], out_ptr, cols);
        } else {
            LogicalScalarRow<op>(rhs_ptr, lhs_ptr[0], out_ptr, cols);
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

}  // namespace mlir::speir::spekernel_ext::rvv
