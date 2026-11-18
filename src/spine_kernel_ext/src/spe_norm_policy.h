// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>
#include <cstdint>

namespace mlir::speir::spekernel_ext::norm_detail {

enum class NormKind { kLayer, kRms, kSimplified, kSkipSimplified, kInstance, kGroup };

struct NormView {
    void *  data;
    int64_t offset;
    int64_t row_stride;
    int64_t channel_stride;

    int8_t * Row(int64_t row) const { return static_cast<int8_t *>(data) + offset + row * row_stride; }
};

struct NormArgs {
    NormView     input;
    NormView     output;
    const void * gamma;
    int64_t      n;
    int64_t      c;
    float        epsilon;
    const void * beta     = nullptr;
    const void * skip     = nullptr;
    const void * pre_bias = nullptr;
    void *       residual = nullptr;
    float *      mean     = nullptr;
    float *      inverse  = nullptr;
};

struct NormStatistics {
    float mean;
    // Reciprocal standard deviation, except GroupNorm which uses division.
    float normalizer;
};

template <typename T> inline float RoundInput(float value) {
    // Function tensor boundaries must survive contraction and excess precision.
    volatile float stored = float(T(value));
    return stored;
}

template <NormKind kind, typename T, bool input_precision = false> struct NormPolicy;

template <typename T> struct NormPolicy<NormKind::kRms, T> {
    static constexpr bool need_mean         = false;
    static constexpr bool one_pass_moments  = false;
    static constexpr bool fused_squares     = false;
    static constexpr bool centered_variance = false;
    static constexpr bool round_squares     = false;
    static constexpr bool center_value      = false;
    static constexpr bool round_centered    = false;
    static constexpr bool divide            = false;
    static constexpr bool round_normalized  = true;
    static constexpr bool round_affine      = false;
    static constexpr bool skip_input        = false;

    static float Mean(float, int64_t) { return 0.f; }

    static NormStatistics Statistics(float mean, float square, int64_t c, float epsilon) {
        return { mean, 1.f / std::sqrt(square / float(c) + epsilon) };
    }
};

template <typename T> struct NormPolicy<NormKind::kSimplified, T> : NormPolicy<NormKind::kRms, T> {
    static constexpr bool round_normalized = false;
};

template <typename T> struct NormPolicy<NormKind::kSkipSimplified, T> : NormPolicy<NormKind::kSimplified, T> {
    static constexpr bool skip_input = true;
};

template <typename T> struct NormPolicy<NormKind::kInstance, T> : NormPolicy<NormKind::kSimplified, T> {
    static constexpr bool need_mean         = true;
    static constexpr bool centered_variance = true;
    static constexpr bool center_value      = true;

    static float Mean(float sum, int64_t c) { return sum / float(c); }
};

template <typename T> struct NormPolicy<NormKind::kLayer, T> : NormPolicy<NormKind::kInstance, T> {
    static constexpr bool one_pass_moments  = true;
    static constexpr bool fused_squares     = true;
    static constexpr bool centered_variance = false;

    static float Mean(float sum, int64_t c) { return sum * (1.f / float(c)); }

    static NormStatistics Statistics(float mean, float square, int64_t c, float epsilon) {
        const float square_mean = square * (1.f / float(c));
        if (c == 1) {
            // Retain upstream's scalar FP32 subtraction, including epsilon=0.
            volatile float mean_square = mean * mean;
            const float    variance    = square_mean - mean_square;
            return { mean, 1.f / std::sqrt(variance + epsilon) };
        }
        return { mean, float(1.0 / std::sqrt(double(square_mean) - double(mean) * mean + epsilon)) };
    }
};

template <typename T, bool input_precision>
struct NormPolicy<NormKind::kGroup, T, input_precision> : NormPolicy<NormKind::kInstance, T> {
    static constexpr bool one_pass_moments  = true;
    static constexpr bool centered_variance = false;
    static constexpr bool round_squares     = input_precision;
    static constexpr bool round_centered    = input_precision;
    static constexpr bool divide            = true;
    static constexpr bool round_normalized  = true;
    static constexpr bool round_affine      = true;

    static float Mean(float sum, int64_t c) {
        const float mean = sum / float(c);
        if constexpr (input_precision) {
            return RoundInput<T>(mean);
        }
        return mean;
    }

    static NormStatistics Statistics(float mean, float square, int64_t c, float epsilon) {
        float variance = square / float(c);
        if constexpr (input_precision) {
            variance = RoundInput<T>(variance);
        }
        variance -= input_precision ? RoundInput<T>(mean * mean) : mean * mean;
        if constexpr (input_precision) {
            variance = RoundInput<T>(variance);
        }
        float stabilized = variance + (input_precision ? RoundInput<T>(epsilon) : epsilon);
        if constexpr (input_precision) {
            stabilized = RoundInput<T>(stabilized);
        }
        float deviation = std::sqrt(stabilized);
        if constexpr (input_precision) {
            deviation = RoundInput<T>(deviation);
        }
        return { mean, deviation };
    }
};

// Address traversal is independent of the exact tensor narrowing sequence.
template <NormKind kind, typename InT, bool input_precision = false>
inline float NormalizeValue(float value, const NormStatistics & statistics, float gamma, float beta, bool has_beta) {
    using Policy = NormPolicy<kind, InT, input_precision>;
    if constexpr (Policy::center_value) {
        value -= statistics.mean;
    }
    if constexpr (Policy::round_centered) {
        value = RoundInput<InT>(value);
    }
    if constexpr (Policy::divide) {
        value /= statistics.normalizer;
    } else {
        value *= statistics.normalizer;
    }
    if constexpr (Policy::round_normalized) {
        if constexpr (kind == NormKind::kGroup) {
            value = RoundInput<InT>(value);
        } else {
            value = float(InT(value));
        }
    }
    value *= gamma;
    if constexpr (Policy::round_affine) {
        value = RoundInput<InT>(value);
    }
    if (has_beta) {
        value += beta;
    }
    return value;
}

}  // namespace mlir::speir::spekernel_ext::norm_detail
