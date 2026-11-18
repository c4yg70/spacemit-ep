// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string_view>
#include "paddle/common/enforce.h"

namespace common::pointwise_quantization {
struct ClipBounds {
    float minimum{ -std::numeric_limits<float>::infinity() };
    float maximum{ std::numeric_limits<float>::infinity() };
};

inline bool NormalizeClipBounds(ClipBounds * bounds) {
    if (std::isnan(bounds->minimum) || std::isnan(bounds->maximum)) return false;
    // ONNX min > max denotes the constant maximum, not an empty interval.
    bounds->minimum = std::min(bounds->minimum, bounds->maximum);
    return true;
}

inline double RoundClipToEven(float value) {
    const double lower = std::floor(static_cast<double>(value));
    const double fraction = static_cast<double>(value) - lower;
    return lower + (fraction > .5 || (fraction == .5 && std::fmod(lower, 2.0) != 0.0) ? 1.0 : 0.0);
}

// Compile-time real bound -> output code, independent of the compiler host's
// rounding mode. Both F32 arithmetic and the final integer rounding use RNE.
inline float QuantizeClipBound(float bound, float scale, int zero) {
    const int saved_rounding = std::fegetround();
    PADDLE_ENFORCE_EQ(saved_rounding >= 0 &&
                         (saved_rounding == FE_TONEAREST || std::fesetround(FE_TONEAREST) == 0),
                     true, ::common::errors::InvalidArgument(
                         "Clip bound encoding requires nearest-even floating-point rounding"));
    // Volatile loads after setting the mode keep division/multiplication
    // dependent on that point; a volatile final store alone would still allow
    // the reciprocal to be computed under the caller's rounding mode.
    const volatile float runtime_scale = scale;
    const volatile float runtime_bound = bound;
    const volatile float reciprocal = 1.0f / runtime_scale;
    const volatile float normalized = runtime_bound * reciprocal;
    const float limited = std::clamp(static_cast<float>(normalized), float(-128 - zero), float(127 - zero));
    const float result = static_cast<float>(RoundClipToEven(limited) + zero);
    PADDLE_ENFORCE_EQ(saved_rounding == FE_TONEAREST || std::fesetround(saved_rounding) == 0,
                     true, ::common::errors::InvalidArgument(
                         "Clip bound encoding could not restore floating-point rounding"));
    return result;
}

inline bool NativeClipEncodingSupported(float input, int input_zero, float output, int output_zero, ClipBounds bounds) {
    if (!NormalizeClipBounds(&bounds) || !std::isfinite(input) || input <= 0 || !std::isfinite(output) || output <= 0 ||
        input_zero < -128 || input_zero > 127 || output_zero < -128 || output_zero > 127) return false;
    const float reciprocal = 1.0f / output;
    if (!std::isfinite(reciprocal)) return false;
    // Clip may force a value outside the reachable DQ range. Prove the actual
    // clipped endpoints safe for RVV's f32 -> i32, then integer zero addition.
    for (int code : { -128, 127 }) {
        const float decoded = static_cast<float>(code - input_zero) * input;
        if (!std::isfinite(decoded)) return false;
        const float normalized = std::clamp(decoded, bounds.minimum, bounds.maximum) * reciprocal;
        if (!std::isfinite(normalized)) return false;
        const double rounded = RoundClipToEven(normalized);
        for (double converted : { rounded, rounded + output_zero }) {
            if (converted < std::numeric_limits<int32_t>::min() || converted > std::numeric_limits<int32_t>::max())
                return false;
        }
    }
    return true;
}

// Semantic/consumer support is independent of a native quantized instance.
inline bool DefaultUnaryKind(std::string_view kind) {
    return kind == "pd_op.relu" || kind == "pd_op.leaky_relu" || kind == "pd_op.hard_sigmoid" ||
           kind == "pd_op.hard_swish" || kind == "pd_op.sigmoid" || kind == "pd_op.swish" || kind == "pd_op.gelu" ||
           kind == "pd_op.elu" || kind == "pd_op.celu" || kind == "pd_op.selu" || kind == "pd_op.clip" ||
           kind == "pd_op.sqrt" || kind == "pd_op.rsqrt" || kind == "pd_op.abs" || kind == "pd_op.neg" ||
           kind == "pd_op.log" || kind == "pd_op.erf" || kind == "pd_op.reciprocal" || kind == "pd_op.softplus" ||
           kind == "pd_op.softsign" || kind == "pd_op.sin" || kind == "pd_op.cos" || kind == "pd_op.tan" ||
           kind == "pd_op.sinh" || kind == "pd_op.cosh" || kind == "pd_op.tanh" || kind == "pd_op.floor" ||
           kind == "pd_op.ceil";
}

inline bool DefaultBinaryKind(std::string_view kind) {
    return kind == "pd_op.add" || kind == "pd_op.subtract" || kind == "pd_op.multiply" || kind == "pd_op.divide" ||
           kind == "pd_op.pow" || kind == "pd_op.prelu";
}

inline bool TileCompilerUnaryKind(std::string_view kind) {
    return kind == "pd_op.clip" || kind == "pd_op.swish" || kind == "pd_op.hard_swish" || kind == "pd_op.gelu";
}

inline bool TileCompilerBinaryKind(std::string_view kind) {
    return kind == "pd_op.add" || kind == "pd_op.multiply";
}

inline bool ValidScale(float scale) {
    return std::isfinite(scale) && scale > 0;
}

inline bool ValidEncoding(float lhs, float rhs, float output, int output_zero, bool binary) {
    return ValidScale(lhs) && (!binary || ValidScale(rhs)) && ValidScale(output) &&
           std::isfinite(1.f / output) && output_zero >= -128 && output_zero <= 127;
}

inline bool NativeUnaryKind(std::string_view kind) {
    return kind == "pd_op.relu" || kind == "pd_op.leaky_relu" || kind == "pd_op.tanh" || kind == "pd_op.sigmoid" ||
           kind == "pd_op.clip" || kind == "pd_op.hard_sigmoid" || kind == "pd_op.swish" || kind == "pd_op.hard_swish" ||
           kind == "pd_op.elu" || kind == "pd_op.gelu" || kind == "pd_op.abs" || kind == "pd_op.erf";
}

inline bool NativeUnaryEncodingSupported(std::string_view kind, float input, float output, int output_zero) {
    if (!NativeUnaryKind(kind) || output_zero < -128 || output_zero > 127 || !std::isfinite(input) || input <= 0 ||
        !std::isfinite(output) || output <= 0 || !std::isfinite(1.f / output) || !std::isfinite(input * 255.f)) {
        return false;
    }
    const float ratio = input / output;
    return std::isfinite(ratio) && ratio > 0 &&
           ratio < static_cast<float>(std::numeric_limits<int32_t>::max() / (2 * 255));
}

// Add/Mul retain the legacy SPE quantized-binary rounding contract, including
// asymmetric output zero points. Unary/PRelu also accept every signed I8 zero point.
// Bounds protect RVV fixed-point multiplier construction and signed shifts.
inline bool NativeEncodingSupported(std::string_view kind, float lhs, float rhs, float output, int output_zero) {
    if (output_zero < -128 || output_zero > 127 || !std::isfinite(lhs) || lhs <= 0 || !std::isfinite(output) || output <= 0 ||
        !std::isfinite(1.0f / output) || !std::isfinite(lhs * 255.0f)) {
        return false;
    }
    const float a = lhs / output;
    if (!std::isfinite(a) || a <= 0) {
        return false;
    }
    if (NativeUnaryKind(kind)) {
        // RVV converts to i32 before saturation. The largest centered i8 is
        // 255; reserve a factor of two for intermediate float rounding.
        return NativeUnaryEncodingSupported(kind, lhs, output, output_zero);
    }
    if (!std::isfinite(rhs) || rhs <= 0 || !std::isfinite(rhs * 255.0f)) {
        return false;
    }
    if (kind == "pd_op.prelu") {
        const float bound = a * std::max(1.f, rhs * 255.f);
        return std::isfinite(bound) && bound < static_cast<float>(std::numeric_limits<int32_t>::max() / (2 * 255));
    }
    if (kind == "pd_op.add") {
        // RVV uses shift=21-floor(log2(max(input/output))) and two signed
        // i32 multipliers. Keep shift in [0,31]: exponent in [-10,21].
        const float b       = rhs / output;
        const float greater = std::max(a, b);
        return std::isfinite(b) && b > 0 && greater >= std::ldexp(1.0f, -10) && greater < std::ldexp(1.0f, 22);
    }
    if (kind == "pd_op.multiply") {
        // RVV uses shift=14-floor(log2(lhs*rhs/output)) then signed 1<<shift.
        // Keep shift in [0,30]: exponent in [-16,14]. Each centered i8
        // product is bounded by 255*255 before requantization.
        const float ratio = lhs * rhs / output;
        return std::isfinite(lhs * rhs * (255.0f * 255.0f)) && std::isfinite(ratio) && ratio >= std::ldexp(1.0f, -16) &&
               ratio < std::ldexp(1.0f, 15);
    }
    return false;
}
}  // namespace common::pointwise_quantization
