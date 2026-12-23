// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace mlir::speir::spekernel_ext::scalar {
using mlir::speir::spekernel::spe_nary_op;

namespace {

template <typename T, spe_nary_op op> inline T CombineExtremum(T a, T b) {
    if constexpr (std::is_integral_v<T>) {
        if constexpr (op == spe_nary_op::Max) {
            return a > b ? a : b;
        } else {
            return a < b ? a : b;
        }
    } else {
        const float fa = static_cast<float>(a);
        const float fb = static_cast<float>(b);
        if (std::isnan(fa)) {
            return a;
        }
        if (std::isnan(fb)) {
            return b;
        }
        if (fa == fb) {
            if constexpr (op == spe_nary_op::Max) {
                return std::signbit(fa) ? b : a;
            } else {
                return std::signbit(fa) ? a : b;
            }
        }
        if constexpr (op == spe_nary_op::Max) {
            return fa > fb ? a : b;
        } else {
            return fa < fb ? a : b;
        }
    }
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

    const float divisor = static_cast<float>(num_inputs);
    for (int64_t row = 0; row < out_rows; ++row) {
        for (int64_t k = 0; k < num_inputs; ++k) {
            row_ptrs[k] =
                pointwise_detail::ConstRow<T>(inputs[k], in_offsets[k], in_strides[k], in_rows[k] == 1 ? 0 : row);
        }
        auto * out_ptr = pointwise_detail::Row<T>(out, out_offset, out_stride, row);
        if constexpr (op == spe_nary_op::Sum || op == spe_nary_op::Mean) {
            for (int64_t col = 0; col < out_cols; ++col) {
                float acc = static_cast<float>(row_ptrs[0][in_cols[0] == 1 ? 0 : col]);
                for (int64_t k = 1; k < num_inputs; ++k) {
                    acc += static_cast<float>(row_ptrs[k][in_cols[k] == 1 ? 0 : col]);
                }
                if constexpr (op == spe_nary_op::Mean) {
                    acc /= divisor;
                }
                out_ptr[col] = static_cast<T>(acc);
            }
        } else {
            for (int64_t col = 0; col < out_cols; ++col) {
                T acc = row_ptrs[0][in_cols[0] == 1 ? 0 : col];
                for (int64_t k = 1; k < num_inputs; ++k) {
                    acc = CombineExtremum<T, op>(acc, row_ptrs[k][in_cols[k] == 1 ? 0 : col]);
                }
                out_ptr[col] = acc;
            }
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

}  // namespace mlir::speir::spekernel_ext::scalar
