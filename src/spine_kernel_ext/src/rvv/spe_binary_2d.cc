// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Migrated from spine-kernel spe_binary.cc. The public vector/scalar template
// dimension becomes row-local broadcast geometry; row math stays architecture specific.

#include "asm/spe_binary_inner_kernel.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

#include <cstdint>
#include <riscv_vector.h>
#include <stdexcept>
#include <type_traits>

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

template <typename T> void CheckNonZeroDivisorRowRvv(const T * rhs, int64_t count) {
#define CHECK_ZERO_ROW(TYPE, BITS, SUFFIX, MASK)                                 \
    if constexpr (std::is_same_v<T, TYPE>) {                                     \
        for (int64_t col = 0; col < count;) {                                    \
            const size_t vl = __riscv_vsetvl_e##BITS##m4(count - col);           \
            const auto   vb = __riscv_vle##BITS##_v_##SUFFIX##m4(rhs + col, vl); \
            const auto   zr = __riscv_vmseq_vx_##SUFFIX##m4_##MASK(vb, 0, vl);   \
            if (__riscv_vfirst_m_##MASK(zr, vl) >= 0) {                          \
                throw std::invalid_argument("Integer modulo by zero");           \
            }                                                                    \
            col += static_cast<int64_t>(vl);                                     \
        }                                                                        \
    }
    CHECK_ZERO_ROW(int8_t, 8, i8, b2)
    else CHECK_ZERO_ROW(uint8_t, 8, u8, b2) else CHECK_ZERO_ROW(int16_t, 16, i16, b4) else CHECK_ZERO_ROW(
        uint16_t, 16, u16, b4) else CHECK_ZERO_ROW(int32_t, 32, i32,
                                                   b8) else CHECK_ZERO_ROW(uint32_t, 32, u32,
                                                                           b8) else CHECK_ZERO_ROW(int64_t, 64, i64,
                                                                                                   b16) else {
        static_assert(std::is_same_v<T, uint64_t>);
        for (int64_t col = 0; col < count;) {
            const size_t vl = __riscv_vsetvl_e64m4(count - col);
            const auto   vb = __riscv_vle64_v_u64m4(rhs + col, vl);
            const auto   zr = __riscv_vmseq_vx_u64m4_b16(vb, 0, vl);
            if (__riscv_vfirst_m_b16(zr, vl) >= 0) {
                throw std::invalid_argument("Integer modulo by zero");
            }
            col += static_cast<int64_t>(vl);
        }
    }
#undef CHECK_ZERO_ROW
}

template <typename T, spe_binary_op op>
void ModIntRowRvv(const T * lhs, const T * rhs, T * out, int64_t lhs_cols, int64_t rhs_cols, int64_t cols) {
#define MOD_SIGNED_ROW(TYPE, BITS, SUFFIX, MASK)                                                                 \
    if constexpr (std::is_same_v<T, TYPE>) {                                                                     \
        for (int64_t col = 0; col < cols;) {                                                                     \
            const size_t     vl = __riscv_vsetvl_e##BITS##m4(cols - col);                                        \
            const auto       va = lhs_cols == 1 ? __riscv_vmv_v_x_##SUFFIX##m4(lhs[0], vl) :                     \
                                                  __riscv_vle##BITS##_v_##SUFFIX##m4(lhs + col, vl);             \
            vint##BITS##m4_t vr;                                                                                 \
            if (rhs_cols == 1) {                                                                                 \
                const TYPE b = rhs[0];                                                                           \
                vr           = __riscv_vrem_vx_##SUFFIX##m4(va, b, vl);                                          \
                if constexpr (op == spe_binary_op::ModFloor) {                                                   \
                    const auto nz = __riscv_vmsne_vx_##SUFFIX##m4_##MASK(vr, 0, vl);                             \
                    const auto diff_sg =                                                                         \
                        __riscv_vmslt_vx_##SUFFIX##m4_##MASK(__riscv_vxor_vx_##SUFFIX##m4(vr, b, vl), 0, vl);    \
                    const auto fix = __riscv_vmand_mm_##MASK(nz, diff_sg, vl);                                   \
                    vr = __riscv_vmerge_vvm_##SUFFIX##m4(vr, __riscv_vadd_vx_##SUFFIX##m4(vr, b, vl), fix, vl);  \
                }                                                                                                \
            } else {                                                                                             \
                const auto vb = __riscv_vle##BITS##_v_##SUFFIX##m4(rhs + col, vl);                               \
                vr            = __riscv_vrem_vv_##SUFFIX##m4(va, vb, vl);                                        \
                if constexpr (op == spe_binary_op::ModFloor) {                                                   \
                    const auto nz = __riscv_vmsne_vx_##SUFFIX##m4_##MASK(vr, 0, vl);                             \
                    const auto diff_sg =                                                                         \
                        __riscv_vmslt_vx_##SUFFIX##m4_##MASK(__riscv_vxor_vv_##SUFFIX##m4(vr, vb, vl), 0, vl);   \
                    const auto fix = __riscv_vmand_mm_##MASK(nz, diff_sg, vl);                                   \
                    vr = __riscv_vmerge_vvm_##SUFFIX##m4(vr, __riscv_vadd_vv_##SUFFIX##m4(vr, vb, vl), fix, vl); \
                }                                                                                                \
            }                                                                                                    \
            __riscv_vse##BITS##_v_##SUFFIX##m4(out + col, vr, vl);                                               \
            col += static_cast<int64_t>(vl);                                                                     \
        }                                                                                                        \
    }
#define MOD_UNSIGNED_ROW(TYPE, BITS, SUFFIX)                                                          \
    if constexpr (std::is_same_v<T, TYPE>) {                                                          \
        for (int64_t col = 0; col < cols;) {                                                          \
            const size_t      vl = __riscv_vsetvl_e##BITS##m4(cols - col);                            \
            const auto        va = lhs_cols == 1 ? __riscv_vmv_v_x_##SUFFIX##m4(lhs[0], vl) :         \
                                                   __riscv_vle##BITS##_v_##SUFFIX##m4(lhs + col, vl); \
            vuint##BITS##m4_t vr;                                                                     \
            if (rhs_cols == 1) {                                                                      \
                vr = __riscv_vremu_vx_##SUFFIX##m4(va, rhs[0], vl);                                   \
            } else {                                                                                  \
                const auto vb = __riscv_vle##BITS##_v_##SUFFIX##m4(rhs + col, vl);                    \
                vr            = __riscv_vremu_vv_##SUFFIX##m4(va, vb, vl);                            \
            }                                                                                         \
            __riscv_vse##BITS##_v_##SUFFIX##m4(out + col, vr, vl);                                    \
            col += static_cast<int64_t>(vl);                                                          \
        }                                                                                             \
    }

    MOD_SIGNED_ROW(int8_t, 8, i8, b2)
    else MOD_UNSIGNED_ROW(uint8_t, 8, u8) else MOD_SIGNED_ROW(int16_t, 16, i16, b4) else MOD_UNSIGNED_ROW(
        uint16_t, 16,
        u16) else MOD_SIGNED_ROW(int32_t, 32, i32,
                                 b8) else MOD_UNSIGNED_ROW(uint32_t, 32,
                                                           u32) else MOD_SIGNED_ROW(int64_t, 64, i64,
                                                                                    b16) else MOD_UNSIGNED_ROW(uint64_t,
                                                                                                               64, u64)

#undef MOD_UNSIGNED_ROW
#undef MOD_SIGNED_ROW
}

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
    if constexpr ((op == spe_binary_op::ModFloor || op == spe_binary_op::ModTrunc) && std::is_same_v<L, R> &&
                  std::is_same_v<L, O> && std::is_integral_v<L>) {
        const int64_t rhs_rows = (x2 == 1) ? 1 : rows;
        for (int64_t r = 0; r < rhs_rows; ++r) {
            const auto * rhs_ptr = spekernel_ext::pointwise_detail::Row<R>(rhs, rhs_offset, rhs_stride, r);
            CheckNonZeroDivisorRowRvv(rhs_ptr, x3);
        }
        for (int64_t row = 0; row < rows; ++row) {
            const auto * lhs_ptr =
                spekernel_ext::pointwise_detail::Row<L>(lhs, lhs_offset, lhs_stride, x0 == 1 ? 0 : row);
            const auto * rhs_ptr =
                spekernel_ext::pointwise_detail::Row<R>(rhs, rhs_offset, rhs_stride, x2 == 1 ? 0 : row);
            auto * out_ptr = spekernel_ext::pointwise_detail::Row<O>(out, out_offset, out_stride, row);
            ModIntRowRvv<L, op>(lhs_ptr, rhs_ptr, out_ptr, x1, x3, cols);
        }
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

#define INSTANTIATE_MOD_INT(T)            \
    INSTANTIATE_BINARY(T, T, T, ModFloor) \
    INSTANTIATE_BINARY(T, T, T, ModTrunc)

INSTANTIATE_MOD_INT(int8_t)
INSTANTIATE_MOD_INT(uint8_t)
INSTANTIATE_MOD_INT(int16_t)
INSTANTIATE_MOD_INT(uint16_t)
INSTANTIATE_MOD_INT(int32_t)
INSTANTIATE_MOD_INT(uint32_t)
INSTANTIATE_MOD_INT(int64_t)
INSTANTIATE_MOD_INT(uint64_t)

#undef INSTANTIATE_MOD_INT
#undef INSTANTIATE_SAME
#undef INSTANTIATE_BINARY

}  // namespace mlir::speir::spekernel_ext::rvv
