// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_cxx.h"
#include "spe_kernel_ext.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace mlir::speir::spekernel_ext::scalar {
namespace {

template <typename T> double Read(const char * address) {
    T value;
    spekernel::scalar::spe_memcpy(&value, address, sizeof(T));
    return static_cast<double>(value);
}

// Each distribution is read completely before its output is written. Keeping
// the logarithm in the widened domain avoids materializing an FP16 probability
// that can underflow to zero even when its log is finite and representable.
template <typename T, bool channel_last, bool logarithmic>
void Softmax(void *  input,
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
    const auto *  source                     = static_cast<const char *>(input) + input_offset;
    auto *        destination                = static_cast<char *>(output) + output_offset;
    const int64_t input_distribution_stride  = channel_last ? input_stride : static_cast<int64_t>(sizeof(T));
    const int64_t output_distribution_stride = channel_last ? output_stride : static_cast<int64_t>(sizeof(T));
    const int64_t input_reduction_stride     = channel_last ? static_cast<int64_t>(sizeof(T)) : input_stride;
    const int64_t output_reduction_stride    = channel_last ? static_cast<int64_t>(sizeof(T)) : output_stride;
    auto *        scratch                    = static_cast<float *>(workspace);
    for (int64_t distribution = 0; distribution < n; ++distribution) {
        const auto * in      = source + distribution * input_distribution_stride;
        auto *       out     = destination + distribution * output_distribution_stride;
        double       maximum = -std::numeric_limits<double>::infinity();
        for (int64_t reduction = 0; reduction < c; ++reduction) {
            maximum = std::max(maximum, Read<T>(in + reduction * input_reduction_stride));
        }
        // Retain centered logits for LogSoftmax and shifted exponentials for
        // Softmax. CN keeps [C,N] scratch order; NC reuses one row.
        float *       staged         = nullptr;
        const int64_t scratch_stride = channel_last ? 1 : n;
        if (scratch != nullptr) {
            staged = channel_last ? scratch : scratch + n + distribution;
        }
        double sum = 0;
        for (int64_t reduction = 0; reduction < c; ++reduction) {
            const double shifted = Read<T>(in + reduction * input_reduction_stride) - maximum;
            const double weight  = std::exp(shifted);
            if (staged != nullptr) {
                staged[reduction * scratch_stride] = static_cast<float>(logarithmic ? shifted : weight);
            }
            sum += weight;
        }
        const double normalizer = logarithmic ? std::log(sum) : 1.0 / sum;
        for (int64_t reduction = 0; reduction < c; ++reduction) {
            double component;
            if (staged != nullptr) {
                component = staged[reduction * scratch_stride];
            } else {
                const double shifted = Read<T>(in + reduction * input_reduction_stride) - maximum;
                component            = logarithmic ? shifted : std::exp(shifted);
            }
            const T value = static_cast<T>(logarithmic ? component - normalizer : component * normalizer);
            spekernel::scalar::spe_memcpy(out + reduction * output_reduction_stride, &value, sizeof(T));
        }
    }
}
}  // namespace

template <typename T>
void spe_log_softmax_nc(void *  input,
                        int64_t input_offset,
                        int64_t input_stride,
                        void *  output,
                        int64_t output_offset,
                        int64_t output_stride,
                        int64_t n,
                        int64_t c,
                        void *  workspace) {
    Softmax<T, true, true>(input, input_offset, input_stride, output, output_offset, output_stride, n, c, workspace);
}

template <typename T>
void spe_log_softmax_cn(void *  input,
                        int64_t input_offset,
                        int64_t input_stride,
                        void *  output,
                        int64_t output_offset,
                        int64_t output_stride,
                        int64_t n,
                        int64_t c,
                        void *  workspace) {
    Softmax<T, false, true>(input, input_offset, input_stride, output, output_offset, output_stride, n, c, workspace);
}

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
    Softmax<T, true, false>(input, input_offset, input_stride, output, output_offset, output_stride, n, c, workspace);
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
    Softmax<T, false, false>(input, input_offset, input_stride, output, output_offset, output_stride, n, c, workspace);
}

#define INSTANTIATE_SOFTMAX(T)                                                                                         \
    template void spe_log_softmax_nc<T>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, void *); \
    template void spe_log_softmax_cn<T>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, void *); \
    template void spe_softmax_nc<T>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, void *);     \
    template void spe_softmax_cn<T>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, void *);
INSTANTIATE_SOFTMAX(float)
INSTANTIATE_SOFTMAX(_spe_fp16_)
#undef INSTANTIATE_SOFTMAX

}  // namespace mlir::speir::spekernel_ext::scalar
