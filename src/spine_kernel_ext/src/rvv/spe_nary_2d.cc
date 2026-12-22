// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

#include <cmath>
#include <cstdint>
#include <riscv_vector.h>
#include <type_traits>
#include <vector>

namespace mlir::speir::spekernel_ext::rvv {
using mlir::speir::spekernel::spe_nary_op;

namespace {

template <typename T, spe_nary_op op>
void SumOrMeanRowRvv(const T * const * row_ptrs,
                     const int64_t *   in_cols,
                     int64_t           num_inputs,
                     T *               out_ptr,
                     int64_t           out_cols) {
    const float divisor = static_cast<float>(num_inputs);
    for (int64_t col = 0; col < out_cols;) {
        const size_t vl = __riscv_vsetvl_e32m4(out_cols - col);
        vfloat32m4_t acc;
        if (in_cols[0] == 1) {
            acc = __riscv_vfmv_v_f_f32m4(static_cast<float>(row_ptrs[0][0]), vl);
        } else if constexpr (std::is_same_v<T, float>) {
            acc = __riscv_vle32_v_f32m4(row_ptrs[0] + col, vl);
        } else {
            acc = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(row_ptrs[0] + col, vl), vl);
        }
        for (int64_t k = 1; k < num_inputs; ++k) {
            if (in_cols[k] == 1) {
                acc = __riscv_vfadd_vf_f32m4(acc, static_cast<float>(row_ptrs[k][0]), vl);
            } else if constexpr (std::is_same_v<T, float>) {
                acc = __riscv_vfadd_vv_f32m4(acc, __riscv_vle32_v_f32m4(row_ptrs[k] + col, vl), vl);
            } else {
                const auto val = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(row_ptrs[k] + col, vl), vl);
                acc            = __riscv_vfadd_vv_f32m4(acc, val, vl);
            }
        }
        if constexpr (op == spe_nary_op::Mean) {
            acc = __riscv_vfdiv_vf_f32m4(acc, divisor, vl);
        }
        if constexpr (std::is_same_v<T, float>) {
            __riscv_vse32_v_f32m4(out_ptr + col, acc, vl);
        } else {
            __riscv_vse16_v_f16m2(out_ptr + col, __riscv_vfncvt_f_f_w_f16m2(acc, vl), vl);
        }
        col += static_cast<int64_t>(vl);
    }
}

template <typename T, spe_nary_op op>
void FloatExtremumRowRvv(const T * const * row_ptrs,
                         const int64_t *   in_cols,
                         int64_t           num_inputs,
                         T *               out_ptr,
                         int64_t           out_cols) {
    if constexpr (std::is_same_v<T, float>) {
        for (int64_t col = 0; col < out_cols;) {
            const size_t vl  = __riscv_vsetvl_e32m4(out_cols - col);
            auto         acc = in_cols[0] == 1 ? __riscv_vfmv_v_f_f32m4(row_ptrs[0][0], vl) :
                                                 __riscv_vle32_v_f32m4(row_ptrs[0] + col, vl);
            for (int64_t k = 1; k < num_inputs; ++k) {
                const auto acc_nan = __riscv_vmfne_vv_f32m4_b8(acc, acc, vl);
                if (in_cols[k] == 1) {
                    const float s = row_ptrs[k][0];
                    if (std::isnan(s)) {
                        acc = __riscv_vmerge_vvm_f32m4(__riscv_vfmv_v_f_f32m4(s, vl), acc, acc_nan, vl);
                    } else {
                        const auto res = op == spe_nary_op::Max ? __riscv_vfmax_vf_f32m4(acc, s, vl) :
                                                                  __riscv_vfmin_vf_f32m4(acc, s, vl);
                        acc            = __riscv_vmerge_vvm_f32m4(res, acc, acc_nan, vl);
                    }
                } else {
                    const auto val     = __riscv_vle32_v_f32m4(row_ptrs[k] + col, vl);
                    const auto val_nan = __riscv_vmfne_vv_f32m4_b8(val, val, vl);
                    auto       res     = op == spe_nary_op::Max ? __riscv_vfmax_vv_f32m4(acc, val, vl) :
                                                                  __riscv_vfmin_vv_f32m4(acc, val, vl);
                    res                = __riscv_vmerge_vvm_f32m4(res, val, val_nan, vl);
                    acc                = __riscv_vmerge_vvm_f32m4(res, acc, acc_nan, vl);
                }
            }
            __riscv_vse32_v_f32m4(out_ptr + col, acc, vl);
            col += static_cast<int64_t>(vl);
        }
    } else {
        static_assert(std::is_same_v<T, _spe_fp16_>);
        for (int64_t col = 0; col < out_cols;) {
            const size_t vl  = __riscv_vsetvl_e16m4(out_cols - col);
            auto         acc = in_cols[0] == 1 ? __riscv_vfmv_v_f_f16m4(row_ptrs[0][0], vl) :
                                                 __riscv_vle16_v_f16m4(row_ptrs[0] + col, vl);
            for (int64_t k = 1; k < num_inputs; ++k) {
                const auto acc_nan = __riscv_vmfne_vv_f16m4_b4(acc, acc, vl);
                if (in_cols[k] == 1) {
                    const _spe_fp16_ s = row_ptrs[k][0];
                    if (std::isnan(static_cast<float>(s))) {
                        acc = __riscv_vmerge_vvm_f16m4(__riscv_vfmv_v_f_f16m4(s, vl), acc, acc_nan, vl);
                    } else {
                        const auto res = op == spe_nary_op::Max ? __riscv_vfmax_vf_f16m4(acc, s, vl) :
                                                                  __riscv_vfmin_vf_f16m4(acc, s, vl);
                        acc            = __riscv_vmerge_vvm_f16m4(res, acc, acc_nan, vl);
                    }
                } else {
                    const auto val     = __riscv_vle16_v_f16m4(row_ptrs[k] + col, vl);
                    const auto val_nan = __riscv_vmfne_vv_f16m4_b4(val, val, vl);
                    auto       res     = op == spe_nary_op::Max ? __riscv_vfmax_vv_f16m4(acc, val, vl) :
                                                                  __riscv_vfmin_vv_f16m4(acc, val, vl);
                    res                = __riscv_vmerge_vvm_f16m4(res, val, val_nan, vl);
                    acc                = __riscv_vmerge_vvm_f16m4(res, acc, acc_nan, vl);
                }
            }
            __riscv_vse16_v_f16m4(out_ptr + col, acc, vl);
            col += static_cast<int64_t>(vl);
        }
    }
}

template <typename T, spe_nary_op op>
void IntExtremumRowRvv(const T * const * row_ptrs,
                       const int64_t *   in_cols,
                       int64_t           num_inputs,
                       T *               out_ptr,
                       int64_t           out_cols) {
#define INT_EXTREMUM_ROW(TYPE, BITS, SUFFIX, MAX_FN, MIN_FN)                                                     \
    if constexpr (std::is_same_v<T, TYPE>) {                                                                     \
        for (int64_t col = 0; col < out_cols;) {                                                                 \
            const size_t vl  = __riscv_vsetvl_e##BITS##m8(out_cols - col);                                       \
            auto         acc = in_cols[0] == 1 ? __riscv_vmv_v_x_##SUFFIX##m8(row_ptrs[0][0], vl) :              \
                                                 __riscv_vle##BITS##_v_##SUFFIX##m8(row_ptrs[0] + col, vl);      \
            for (int64_t k = 1; k < num_inputs; ++k) {                                                           \
                if (in_cols[k] == 1) {                                                                           \
                    const TYPE s = row_ptrs[k][0];                                                               \
                    acc          = op == spe_nary_op::Max ? __riscv_##MAX_FN##_vx_##SUFFIX##m8(acc, s, vl) :     \
                                                            __riscv_##MIN_FN##_vx_##SUFFIX##m8(acc, s, vl);      \
                } else {                                                                                         \
                    const auto val = __riscv_vle##BITS##_v_##SUFFIX##m8(row_ptrs[k] + col, vl);                  \
                    acc            = op == spe_nary_op::Max ? __riscv_##MAX_FN##_vv_##SUFFIX##m8(acc, val, vl) : \
                                                              __riscv_##MIN_FN##_vv_##SUFFIX##m8(acc, val, vl);  \
                }                                                                                                \
            }                                                                                                    \
            __riscv_vse##BITS##_v_##SUFFIX##m8(out_ptr + col, acc, vl);                                          \
            col += static_cast<int64_t>(vl);                                                                     \
        }                                                                                                        \
    }

    INT_EXTREMUM_ROW(int8_t, 8, i8, vmax, vmin)
    else INT_EXTREMUM_ROW(uint8_t, 8, u8, vmaxu, vminu) else INT_EXTREMUM_ROW(int16_t, 16, i16, vmax, vmin) else INT_EXTREMUM_ROW(
        uint16_t, 16, u16, vmaxu,
        vminu) else INT_EXTREMUM_ROW(int32_t, 32, i32, vmax,
                                     vmin) else INT_EXTREMUM_ROW(uint32_t, 32, u32, vmaxu,
                                                                 vminu) else INT_EXTREMUM_ROW(int64_t, 64, i64, vmax,
                                                                                              vmin) else INT_EXTREMUM_ROW(uint64_t,
                                                                                                                          64,
                                                                                                                          u64,
                                                                                                                          vmaxu,
                                                                                                                          vminu)

#undef INT_EXTREMUM_ROW
}

}  // namespace

template <typename T, spe_nary_op op>
void spe_nary_2d(const void * const * inputs,
                 const int64_t *      in_offsets,
                 const int64_t *      in_strides,
                 const int64_t *      in_rows,
                 const int64_t *      in_cols,
                 int64_t              num_inputs,
                 void *               out,
                 int64_t              out_offset,
                 int64_t              out_stride,
                 int64_t              out_rows,
                 int64_t              out_cols) {
    static_assert(op == spe_nary_op::Sum || op == spe_nary_op::Mean || op == spe_nary_op::Max || op == spe_nary_op::Min,
                  "spe_nary_2d supports Sum, Mean, Max, and Min only");
    if constexpr (op == spe_nary_op::Sum || op == spe_nary_op::Mean) {
        static_assert(std::is_same_v<T, float> || std::is_same_v<T, _spe_fp16_>,
                      "spe_nary_2d Sum/Mean support float and _spe_fp16_ only");
    }
    if (!pointwise_detail::ValidateNaryGeometry(inputs, in_offsets, in_strides, in_rows, in_cols, num_inputs, out,
                                                out_rows, out_cols)) {
        return;
    }

    constexpr int64_t      kInlineInputs = 16;
    const T *              stack_rows[kInlineInputs];
    std::vector<const T *> heap_rows;
    const T **             row_ptrs = stack_rows;
    if (num_inputs > kInlineInputs) {
        heap_rows.resize(static_cast<size_t>(num_inputs));
        row_ptrs = heap_rows.data();
    }

    for (int64_t row = 0; row < out_rows; ++row) {
        for (int64_t k = 0; k < num_inputs; ++k) {
            row_ptrs[k] =
                pointwise_detail::ConstRow<T>(inputs[k], in_offsets[k], in_strides[k], in_rows[k] == 1 ? 0 : row);
        }
        auto * out_ptr = pointwise_detail::Row<T>(out, out_offset, out_stride, row);
        if constexpr (op == spe_nary_op::Sum || op == spe_nary_op::Mean) {
            SumOrMeanRowRvv<T, op>(row_ptrs, in_cols, num_inputs, out_ptr, out_cols);
        } else if constexpr (std::is_integral_v<T>) {
            IntExtremumRowRvv<T, op>(row_ptrs, in_cols, num_inputs, out_ptr, out_cols);
        } else {
            FloatExtremumRowRvv<T, op>(row_ptrs, in_cols, num_inputs, out_ptr, out_cols);
        }
    }
}

#define INSTANTIATE_NARY(T, OP)                                                                                        \
    template void spe_nary_2d<T, spe_nary_op::OP>(const void * const *, const int64_t *, const int64_t *,              \
                                                  const int64_t *, const int64_t *, int64_t, void *, int64_t, int64_t, \
                                                  int64_t, int64_t);

INSTANTIATE_NARY(float, Sum)
INSTANTIATE_NARY(_spe_fp16_, Sum)
INSTANTIATE_NARY(float, Mean)
INSTANTIATE_NARY(_spe_fp16_, Mean)

#define INSTANTIATE_NARY_EXTREMA(T) \
    INSTANTIATE_NARY(T, Max)        \
    INSTANTIATE_NARY(T, Min)

INSTANTIATE_NARY_EXTREMA(float)
INSTANTIATE_NARY_EXTREMA(_spe_fp16_)
INSTANTIATE_NARY_EXTREMA(int8_t)
INSTANTIATE_NARY_EXTREMA(uint8_t)
INSTANTIATE_NARY_EXTREMA(int16_t)
INSTANTIATE_NARY_EXTREMA(uint16_t)
INSTANTIATE_NARY_EXTREMA(int32_t)
INSTANTIATE_NARY_EXTREMA(uint32_t)
INSTANTIATE_NARY_EXTREMA(int64_t)
INSTANTIATE_NARY_EXTREMA(uint64_t)

#undef INSTANTIATE_NARY_EXTREMA
#undef INSTANTIATE_NARY

}  // namespace mlir::speir::spekernel_ext::rvv
