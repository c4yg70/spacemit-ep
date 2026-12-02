// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"
#include "spe_kernel_ext_utils.h"
#include <algorithm>
#include <cassert>
#include <limits>
#include <type_traits>

namespace mlir::speir::spekernel_ext::scalar {
template <typename T>
void spe_poolnd_max_nc(const T * const * input_taps, T * output, int64_t valid_taps, int64_t channels) {
    for (int64_t c = 0; c < channels; ++c) {
        if constexpr (std::is_same_v<T, int8_t>) {
            int8_t maximum = INT8_MIN;
            for (int64_t tap = 0; tap < valid_taps; ++tap) {
                maximum = std::max(maximum, input_taps[tap][c]);
            }
            output[c] = maximum;
        } else {
            float maximum = -std::numeric_limits<float>::infinity();
            for (int64_t tap = 0; tap < valid_taps; ++tap) {
                maximum = std::fmax(maximum, float(input_taps[tap][c]));
            }
            output[c] = T(maximum);
        }
    }
}

template <typename T>
void spe_poolnd_avg_nc(const T * const * input_taps,
                       T *               output,
                       int64_t           valid_taps,
                       int64_t           channels,
                       int64_t           divisor) {
    for (int64_t c = 0; c < channels; ++c) {
        float sum = 0;
        for (int64_t tap = 0; tap < valid_taps; ++tap) {
            sum += float(input_taps[tap][c]);
        }
        output[c] = T(divisor ? sum / float(divisor) : 0);
    }
}

template <typename T>
void spe_poolnd_avg_quantize_nc(const T * const * input_taps,
                                T *               output,
                                int64_t           valid_taps,
                                int64_t           channels,
                                int64_t           divisor,
                                float             input_scale,
                                int32_t           input_zero_point,
                                float             output_scale,
                                int32_t           output_zero_point) {
    static_assert(std::is_same_v<T, int8_t>);
    assert(valid_taps >= 0 && valid_taps <= std::numeric_limits<int64_t>::max() / 255);
    const auto params = PrepareQuantizedAverage(valid_taps, divisor, input_scale, input_zero_point, output_scale);
    for (int64_t c = 0; c < channels; ++c) {
        int64_t sum = -params.colsum;
        for (int64_t tap = 0; tap < valid_taps; ++tap) {
            sum += input_taps[tap][c];
        }
        output[c] = QuantizePoolNdInt8(divisor ? float(sum) * params.scale : 0, output_zero_point);
    }
}

#define MAX(T) template void spe_poolnd_max_nc<T>(const T * const *, T *, int64_t, int64_t)
#define AVG(T) template void spe_poolnd_avg_nc<T>(const T * const *, T *, int64_t, int64_t, int64_t)
MAX(float);
MAX(_spe_fp16_);
MAX(int8_t);
AVG(float);
AVG(_spe_fp16_);
template void spe_poolnd_avg_quantize_nc<int8_t>(const int8_t * const *,
                                                 int8_t *,
                                                 int64_t,
                                                 int64_t,
                                                 int64_t,
                                                 float,
                                                 int32_t,
                                                 float,
                                                 int32_t);
#undef AVG
#undef MAX
}  // namespace mlir::speir::spekernel_ext::scalar
