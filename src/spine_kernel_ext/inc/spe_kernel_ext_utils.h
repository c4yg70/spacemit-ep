// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "spe_kernel_data_types.h"
#include "spe_kernel_op_types.h"

namespace mlir::speir::spekernel_ext {

enum class EpilogueKind { kNone, kRelu, kClamp };

// Row-table average has no runtime bounds. Its historical MINMAXCLIP tag
// only encodes ReLU. A bounded Clip must remain a separate operation.
constexpr std::optional<size_t> AveragePoolEpilogue(EpilogueKind kind) {
    switch (kind) {
        case EpilogueKind::kNone:
            return EPILOGUE_TYPE_NONE;
        case EpilogueKind::kRelu:
            return EPILOGUE_TYPE_MINMAXCLIP;
        case EpilogueKind::kClamp:
            return std::nullopt;
    }
    return std::nullopt;
}

constexpr bool SupportsAveragePoolEpilogue(size_t epilogue) {
    return epilogue == AveragePoolEpilogue(EpilogueKind::kNone).value() ||
           epilogue == AveragePoolEpilogue(EpilogueKind::kRelu).value();
}

template <size_t epilogue> constexpr bool AveragePoolRelu() {
    static_assert(SupportsAveragePoolEpilogue(epilogue));
    return epilogue == AveragePoolEpilogue(EpilogueKind::kRelu).value();
}

// Both DW variants carry optional bias and explicit bounds in the parameter
// block. Only the integer variant also performs final requantization.
constexpr size_t DepthwiseEpilogue(bool requant) {
    return requant ? EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT : EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
}

struct QuantizedAverageParams {
    float   scale;
    int64_t colsum;
};

// valid_count excludes padding; divisor may include it. Keep multiplication
// separate from zero-point addition so ties round before the output offset.
inline QuantizedAverageParams PrepareQuantizedAverage(int64_t valid_count,
                                                      int64_t divisor,
                                                      float   in_scale,
                                                      int32_t in_zp,
                                                      float   out_scale = 1.0f) {
    return { divisor ? (in_scale / static_cast<float>(divisor)) / out_scale : 0.0f,
             valid_count * static_cast<int64_t>(in_zp) };
}

// Saturate before the integer conversion, including infinite arithmetic
// results. NaN has no real-domain ordering and maps to the encoded zero.
inline int8_t QuantizeInt8(float normalized, int32_t zero_point, int32_t minimum = -128, int32_t maximum = 127) {
    const float rounded = std::isnan(normalized) ? 0.0f : std::nearbyintf(normalized);
    const float shifted = rounded + static_cast<float>(zero_point);
    const float lower   = static_cast<float>(std::clamp(minimum, -128, 127));
    const float upper   = static_cast<float>(std::clamp(maximum, -128, 127));
    return static_cast<int8_t>(std::min(std::max(shifted, lower), upper));
}

// The epilogue pointers already address this call's channel block. Dense
// callers use byte block strides to select that block; DW/MV index its lanes.
inline int8_t RequantizeAccumulator(int64_t                                                      accumulator,
                                    int64_t                                                      channel,
                                    const mlir::speir::spekernel::spe_epilogue_params_t<float> & epilogue,
                                    const float * bias_override = nullptr) {
    const auto &  p          = epilogue.parameters;
    const int64_t correction = p.MMT4D.cols_sum ? p.MMT4D.cols_sum[channel] : 0;
    const float * bias       = bias_override ? bias_override : p.AddBias.bias;
    const float   normalized = static_cast<float>(accumulator + correction) * p.ReQuantAndDeQuant.scale[channel] +
                             (bias ? bias[channel] : 0.0f);
    return QuantizeInt8(normalized, p.ReQuantAndDeQuant.zero_point, p.MinMaxClip.min_value, p.MinMaxClip.max_value);
}

// Private modes shared by RVV kernels and the DefaultImpl staging adapter.
inline constexpr int64_t kUnaryQuantizeArithmetic  = 0;
inline constexpr int64_t kUnaryQuantizeAutoLookup  = 1;
inline constexpr int64_t kUnaryQuantizeForceLookup = 2;

inline bool UnaryQuantizeUsesLookup(spekernel::spe_unary_op op,
                                    int64_t                 precision_mode,
                                    int64_t                 rows,
                                    int64_t                 columns,
                                    int64_t                 vector_bytes) {
    if (vector_bytes != 128) {
        return false;
    }
    if (precision_mode == kUnaryQuantizeForceLookup) {
        return true;
    }
    if (precision_mode != kUnaryQuantizeAutoLookup) {
        return false;
    }
    if (columns >= 512) {
        return true;
    }
    // Swish amortizes a single table over the whole rectangle. Ordinary
    // Swish processes one e8,m1 vector of elements per arithmetic iteration.
    constexpr int64_t min_vector_work = 8;
    const int64_t     vectors_per_row = 1 + (columns - 1) / vector_bytes;
    return op == spekernel::spe_unary_op::Swish && rows >= 1 + (min_vector_work - 1) / vectors_per_row;
}

}  // namespace mlir::speir::spekernel_ext
