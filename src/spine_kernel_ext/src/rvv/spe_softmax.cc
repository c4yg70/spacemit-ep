// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "asm/spe_softmax_cn_inner_kernel.h"
#include "asm/spe_softmax_nc_inner_kernel.h"
#include "spe_kernel_ext.h"

#include <cstdint>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv {
namespace {

template <typename T, bool nc>
void RunSoftmax(void *  input,
                int64_t input_offset,
                int64_t input_stride,
                void *  output,
                int64_t output_offset,
                int64_t output_stride,
                int64_t n,
                int64_t c,
                void *  workspace) {
    if (n <= 0 || c <= 0) {
        return;
    }
    const auto * source      = static_cast<const uint8_t *>(input) + input_offset;
    auto *       destination = static_cast<uint8_t *>(output) + output_offset;
    if (workspace == nullptr || reinterpret_cast<uintptr_t>(source) % alignof(T) != 0 ||
        reinterpret_cast<uintptr_t>(destination) % alignof(T) != 0 || input_stride % alignof(T) != 0 ||
        output_stride % alignof(T) != 0) {
        auto fallback = nc ? scalar::spe_softmax_nc<T> : scalar::spe_softmax_cn<T>;
        fallback(input, input_offset, input_stride, output, output_offset, output_stride, n, c, workspace);
        return;
    }
    auto * scratch = static_cast<float *>(workspace);
    if constexpr (!nc) {
        // The first n floats are reserved by the common workspace ABI.
        auto * weights = scratch + n;
        if constexpr (std::is_same_v<T, float>) {
            softmax_detail::_spe_softmax_cn_f32(source, input_stride, destination, output_stride, n, c, weights);
        } else {
            softmax_detail::_spe_softmax_cn_f16(source, input_stride, destination, output_stride, n, c, weights);
        }
    } else if constexpr (std::is_same_v<T, float>) {
        softmax_detail::_spe_softmax_nc_f32(source, input_stride, destination, output_stride, n, c, scratch);
    } else {
        // Eight NaN-boxed FP16 row maxima follow the C FP32 weights.
        auto * row_max = scratch + c;
        while (n >= kSoftmaxNcRowBatch) {
            softmax_detail::_spe_softmax_nc_f16_reduce_max_8rows_m1(source, input_stride, c, row_max);
            for (int64_t row = 0; row < kSoftmaxNcRowBatch; ++row) {
                softmax_detail::_spe_softmax_nc_f16_with_max(
                    source + row * input_stride, destination + row * output_stride, c, scratch, row_max[row]);
            }
            n -= kSoftmaxNcRowBatch;
            if (n == 0) {
                return;
            }
            source += kSoftmaxNcRowBatch * input_stride;
            destination += kSoftmaxNcRowBatch * output_stride;
        }
        softmax_detail::_spe_softmax_nc_f16(source, input_stride, destination, output_stride, n, c, scratch);
    }
}

}  // namespace

template <typename T>
void spe_softmax_nc(void *  input,
                    int64_t input_offset,
                    int64_t input_stride,
                    void *  output,
                    int64_t output_offset,
                    int64_t output_stride,
                    int64_t n,
                    int64_t c,
                    void *  workspace) {
    RunSoftmax<T, true>(input, input_offset, input_stride, output, output_offset, output_stride, n, c, workspace);
}

template <typename T>
void spe_softmax_cn(void *  input,
                    int64_t input_offset,
                    int64_t input_stride,
                    void *  output,
                    int64_t output_offset,
                    int64_t output_stride,
                    int64_t n,
                    int64_t c,
                    void *  workspace) {
    RunSoftmax<T, false>(input, input_offset, input_stride, output, output_offset, output_stride, n, c, workspace);
}

#define INSTANTIATE_SOFTMAX(T)                                                                                     \
    template void spe_softmax_nc<T>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, void *); \
    template void spe_softmax_cn<T>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, void *);

INSTANTIATE_SOFTMAX(float)
INSTANTIATE_SOFTMAX(_spe_fp16_)
#undef INSTANTIATE_SOFTMAX

}  // namespace mlir::speir::spekernel_ext::rvv
