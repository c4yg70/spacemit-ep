// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "asm/spe_softmax_columns_inner_kernel.h"
#include "asm/spe_softmax_rows_inner_kernel.h"
#include "spe_kernel_ext.h"

#include <cassert>
#include <cstdint>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv {
namespace {

template <typename T, bool nc>
void RunSoftmax(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),
                MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2),
                int64_t c,
                int64_t n,
                void *  workspace) {
    if (c <= 0 || n <= 0) {
        return;
    }
    assert(input_stride[1] == sizeof(T) && output_stride[1] == sizeof(T));
    const auto * source      = static_cast<const uint8_t *>(input) + input_offset;
    auto *       destination = static_cast<uint8_t *>(output) + output_offset;
    if (workspace == nullptr || reinterpret_cast<uintptr_t>(source) % alignof(T) != 0 ||
        reinterpret_cast<uintptr_t>(destination) % alignof(T) != 0 || input_stride[0] % alignof(T) != 0 ||
        output_stride[0] % alignof(T) != 0) {
        auto fallback = nc ? scalar::spe_softmax_nc<T> : scalar::spe_softmax_cn<T>;
        fallback(input, input_offset, input_stride, output, output_offset, output_stride, c, n, workspace);
        return;
    }
    auto * scratch = static_cast<float *>(workspace);
    if constexpr (nc) {
        // NC reserves the first c floats. A contiguous [n,1] tile reuses
        // the remaining n floats as one CN row, never the FP16 row batch.
        scratch += c;
        if (c != 1 || input_stride[0] != sizeof(T) || output_stride[0] != sizeof(T)) {
            if constexpr (std::is_same_v<T, float>) {
                return softmax_detail::_spe_softmax_columns_f32(source, input_stride[0], destination, output_stride[0],
                                                                c, n, scratch);
            } else {
                return softmax_detail::_spe_softmax_columns_f16(source, input_stride[0], destination, output_stride[0],
                                                                c, n, scratch);
            }
        }
    }
    if constexpr (std::is_same_v<T, float>) {
        softmax_detail::_spe_softmax_rows_f32(source, input_stride[0], destination, output_stride[0], c, n, scratch);
    } else {
        // Eight NaN-boxed FP16 row maxima follow the N FP32 weights.
        auto * row_max = scratch + n;
        while (c >= kSoftmaxCnRowBatch) {
            softmax_detail::_spe_softmax_rows_f16_reduce_max_8rows_m1(source, input_stride[0], n, row_max);
            for (int64_t row = 0; row < kSoftmaxCnRowBatch; ++row) {
                softmax_detail::_spe_softmax_rows_f16_with_max(
                    source + row * input_stride[0], destination + row * output_stride[0], n, scratch, row_max[row]);
            }
            c -= kSoftmaxCnRowBatch;
            if (c == 0) {
                return;
            }
            source += kSoftmaxCnRowBatch * input_stride[0];
            destination += kSoftmaxCnRowBatch * output_stride[0];
        }
        softmax_detail::_spe_softmax_rows_f16(source, input_stride[0], destination, output_stride[0], c, n, scratch);
    }
}

}  // namespace

template <typename T>
void spe_softmax_nc(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),
                    MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2),
                    int64_t c,
                    int64_t n,
                    void *  workspace) {
    RunSoftmax<T, true>(input, input_offset, input_stride, output, output_offset, output_stride, c, n, workspace);
}

template <typename T>
void spe_softmax_cn(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),
                    MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2),
                    int64_t c,
                    int64_t n,
                    void *  workspace) {
    RunSoftmax<T, false>(input, input_offset, input_stride, output, output_offset, output_stride, c, n, workspace);
}

#define INSTANTIATE_SOFTMAX(T)                                                                                       \
    template void spe_softmax_nc<T>(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2), MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2), \
                                    int64_t, int64_t, void *);                                                       \
    template void spe_softmax_cn<T>(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2), MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2), \
                                    int64_t, int64_t, void *);

INSTANTIATE_SOFTMAX(float)
INSTANTIATE_SOFTMAX(_spe_fp16_)
#undef INSTANTIATE_SOFTMAX

}  // namespace mlir::speir::spekernel_ext::rvv
