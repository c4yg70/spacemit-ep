// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Migrated from spine-kernel spe_binary.cc. The public vector/scalar template
// dimension becomes row-local broadcast geometry; row math stays architecture specific.

#include "asm/spe_binary_inner_kernel.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext::rvv {
using namespace mlir::speir::spekernel;
using namespace pointwise_detail;

namespace {

// Commutative operations can share the vector/scalar path. SUB, DIV, POW and
// PReLU select a distinct scalar/vector body, never exchanging operand roles.
#define COMMUTATIVE_ROW(PREFIX, NAME)                 \
    if (lhs_cols == rhs_cols) {                       \
        PREFIX##_##NAME##_vv(cols, lhs, rhs, out);    \
    } else if (rhs_cols == 1) {                       \
        PREFIX##_##NAME##_vf(cols, lhs, rhs[0], out); \
    } else {                                          \
        PREFIX##_##NAME##_vf(cols, rhs, lhs[0], out); \
    }
#define ORDERED_ROW(PREFIX, NAME)                     \
    if (lhs_cols == rhs_cols) {                       \
        PREFIX##_##NAME##_vv(cols, lhs, rhs, out);    \
    } else if (rhs_cols == 1) {                       \
        PREFIX##_##NAME##_vf(cols, lhs, rhs[0], out); \
    } else {                                          \
        PREFIX##_##NAME##_fv(cols, lhs[0], rhs, out); \
    }

template <typename T, spe_binary_op op>
void BinaryRow(const T * lhs, const T * rhs, T * out, int64_t lhs_cols, int64_t rhs_cols, int64_t cols) {
    if constexpr (std::is_same_v<T, float>) {
        if constexpr (op == spe_binary_op::ADD) {
            COMMUTATIVE_ROW(_spe_binary_f32f32f32, add)
        } else if constexpr (op == spe_binary_op::SUB) {
            ORDERED_ROW(_spe_binary_f32f32f32, sub)
        } else if constexpr (op == spe_binary_op::MUL) {
            COMMUTATIVE_ROW(_spe_binary_f32f32f32, mul)
        } else if constexpr (op == spe_binary_op::DIV) {
            if (lhs_cols == rhs_cols) {
                _spe_binary_f32f32f32_div_vv(cols, lhs, rhs, out);
            } else if (rhs_cols == 1) {
                const float reciprocal = 1.0 / rhs[0];
                _spe_binary_f32f32f32_div_vf(cols, lhs, reciprocal, out);
            } else {
                _spe_binary_f32f32f32_div_fv(cols, lhs[0], rhs, out);
            }
        } else if constexpr (op == spe_binary_op::MUL_ADD) {
            COMMUTATIVE_ROW(_spe_binary_f32f32f32, muladd)
        } else if constexpr (op == spe_binary_op::POW) {
            ORDERED_ROW(_spe_binary_f32f32f32, pow)
        } else if constexpr (op == spe_binary_op::PReLU) {
            ORDERED_ROW(_spe_binary_f32f32f32, prelu)
        }
    } else if constexpr (std::is_same_v<T, _spe_fp16_>) {
        if constexpr (op == spe_binary_op::ADD) {
            COMMUTATIVE_ROW(_spe_binary_f16f16f16, add)
        } else if constexpr (op == spe_binary_op::SUB) {
            ORDERED_ROW(_spe_binary_f16f16f16, sub)
        } else if constexpr (op == spe_binary_op::MUL) {
            COMMUTATIVE_ROW(_spe_binary_f16f16f16, mul)
        } else if constexpr (op == spe_binary_op::DIV) {
            if (lhs_cols == rhs_cols) {
                _spe_binary_f16f16f16_div_vv(cols, lhs, rhs, out);
            } else if (rhs_cols == 1) {
                const _spe_fp16_ reciprocal = static_cast<_spe_fp16_>(1.0) / rhs[0];
                _spe_binary_f16f16f16_div_vf(cols, lhs, reciprocal, out);
            } else {
                _spe_binary_f16f16f16_div_fv(cols, lhs[0], rhs, out);
            }
        } else if constexpr (op == spe_binary_op::MUL_ADD) {
            COMMUTATIVE_ROW(_spe_binary_f16f16f16, muladd)
        } else if constexpr (op == spe_binary_op::POW) {
            // The legacy f16 RVV entry itself uses float std::pow.
            for (int64_t col = 0; col < cols; ++col) {
                out[col] = static_cast<T>(std::pow(static_cast<float>(lhs[lhs_cols == 1 ? 0 : col]),
                                                   static_cast<float>(rhs[rhs_cols == 1 ? 0 : col])));
            }
        } else if constexpr (op == spe_binary_op::PReLU) {
            ORDERED_ROW(_spe_binary_f16f16f16, prelu)
        }
    }
}

#undef COMMUTATIVE_ROW
#undef ORDERED_ROW
}  // namespace

template <typename L, typename R, typename O, spe_binary_op op>
void spe_binary_2d(void *  lhs,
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
    if constexpr (op == spe_binary_op::GegluErf || op == spe_binary_op::GegluTanh || op == spe_binary_op::Swiglu) {
        if (x0 < 0 || x1 < 0 || x2 < 0 || x3 < 0) {
            throw std::invalid_argument("negative pointwise extent");
        }
        if (x0 != x2 || x1 != x3) {
            if constexpr (op == spe_binary_op::Swiglu) {
                throw std::invalid_argument("SwiGLU requires identical input shapes without broadcasting");
            } else {
                throw std::invalid_argument("GeGLU requires identical input shapes without broadcasting");
            }
        }
        if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
            return;
        }
        const auto * lhs_ptr = spekernel_ext::pointwise_detail::Row<L>(lhs, lhs_offset, lhs_stride, 0);
        const auto * rhs_ptr = spekernel_ext::pointwise_detail::Row<R>(rhs, rhs_offset, rhs_stride, 0);
        auto *       out_ptr = spekernel_ext::pointwise_detail::Row<O>(out, out_offset, out_stride, 0);
        if constexpr (std::is_same_v<L, float>) {
            if constexpr (op == spe_binary_op::GegluErf) {
                _spe_binary_f32f32f32_geglu_erf_2d(x0, x1, lhs_ptr, lhs_stride, rhs_ptr, rhs_stride, out_ptr,
                                                   out_stride);
            } else if constexpr (op == spe_binary_op::GegluTanh) {
                _spe_binary_f32f32f32_geglu_tanh_2d(x0, x1, lhs_ptr, lhs_stride, rhs_ptr, rhs_stride, out_ptr,
                                                    out_stride);
            } else {
                _spe_binary_f32f32f32_swiglu_2d(x0, x1, lhs_ptr, lhs_stride, rhs_ptr, rhs_stride, out_ptr, out_stride);
            }
        } else {
            static_assert(std::is_same_v<L, _spe_fp16_>);
            if constexpr (op == spe_binary_op::GegluErf) {
                _spe_binary_f16f16f16_geglu_erf_2d(x0, x1, lhs_ptr, lhs_stride, rhs_ptr, rhs_stride, out_ptr,
                                                   out_stride);
            } else if constexpr (op == spe_binary_op::GegluTanh) {
                _spe_binary_f16f16f16_geglu_tanh_2d(x0, x1, lhs_ptr, lhs_stride, rhs_ptr, rhs_stride, out_ptr,
                                                    out_stride);
            } else {
                _spe_binary_f16f16f16_swiglu_2d(x0, x1, lhs_ptr, lhs_stride, rhs_ptr, rhs_stride, out_ptr, out_stride);
            }
        }
        return;
    }
    const int64_t rows = spekernel_ext::pointwise_detail::BroadcastExtent(x0, x2);
    const int64_t cols = spekernel_ext::pointwise_detail::BroadcastExtent(x1, x3);
    if (spekernel_ext::pointwise_detail::Empty(rows, cols)) {
        return;
    }
    for (int64_t row = 0; row < rows; ++row) {
        const auto * lhs_ptr = spekernel_ext::pointwise_detail::Row<L>(lhs, lhs_offset, lhs_stride, x0 == 1 ? 0 : row);
        const auto * rhs_ptr = spekernel_ext::pointwise_detail::Row<R>(rhs, rhs_offset, rhs_stride, x2 == 1 ? 0 : row);
        auto *       out_ptr = spekernel_ext::pointwise_detail::Row<O>(out, out_offset, out_stride, row);
        if constexpr (std::is_same_v<L, R> && std::is_same_v<L, O>) {
            BinaryRow<L, op>(lhs_ptr, rhs_ptr, out_ptr, x1, x3, cols);
        } else {
            static_assert(std::is_same_v<L, float> && std::is_same_v<R, float> && std::is_same_v<O, _spe_fp16_> &&
                          op == spe_binary_op::MUL);
            if (x3 == 1) {
                _spe_binary_f32f32f16_mul_vf(cols, lhs_ptr, rhs_ptr[0], out_ptr);
            } else if (x1 == 1) {
                _spe_binary_f32f32f16_mul_vf(cols, rhs_ptr, lhs_ptr[0], out_ptr);
            } else {
                // Legacy has no mixed-type vv kernel. Use the ext scalar
                // semantics (double intermediate) for this missing direction.
                for (int64_t col = 0; col < cols; ++col) {
                    out_ptr[col] =
                        static_cast<O>(static_cast<double>(lhs_ptr[col]) * static_cast<double>(rhs_ptr[col]));
                }
            }
        }
    }
}

#define INSTANTIATE_BINARY(L, R, O, OP)                                                                          \
    template void spe_binary_2d<L, R, O, spe_binary_op::OP>(void *, int64_t, int64_t, void *, int64_t, int64_t,  \
                                                            void *, int64_t, int64_t, int64_t, int64_t, int64_t, \
                                                            int64_t);
#define INSTANTIATE_SAME(T)                \
    INSTANTIATE_BINARY(T, T, T, ADD)       \
    INSTANTIATE_BINARY(T, T, T, SUB)       \
    INSTANTIATE_BINARY(T, T, T, MUL)       \
    INSTANTIATE_BINARY(T, T, T, DIV)       \
    INSTANTIATE_BINARY(T, T, T, MUL_ADD)   \
    INSTANTIATE_BINARY(T, T, T, POW)       \
    INSTANTIATE_BINARY(T, T, T, PReLU)     \
    INSTANTIATE_BINARY(T, T, T, GegluErf)  \
    INSTANTIATE_BINARY(T, T, T, GegluTanh) \
    INSTANTIATE_BINARY(T, T, T, Swiglu)

INSTANTIATE_SAME(float)
INSTANTIATE_SAME(_spe_fp16_)
INSTANTIATE_BINARY(float, float, _spe_fp16_, MUL)
#undef INSTANTIATE_SAME
#undef INSTANTIATE_BINARY

}  // namespace mlir::speir::spekernel_ext::rvv
