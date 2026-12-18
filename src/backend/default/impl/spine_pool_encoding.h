// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/operator_item.h"
#include <cmath>

namespace spacemit::operator_impl::detail {
struct PoolEncoding {
    float   input_scale{ 1 }, output_scale{ 1 };
    int32_t input_zero{}, output_zero{};
};

// Global pools place the two scale/zero pairs directly after X. Local pools
// keep a reserved operand between X and the same four immutable scalars.
inline PoolEncoding ReadPoolEncoding(const OperatorItem &                 item,
                                     const std::vector<SpineTensorInfo> & inputs,
                                     size_t                               first,
                                     bool                                 average) {
    if (inputs.size() != first + 4) {
        SPINE_THROW_INVALID_ARGUMENT("quantized pooling requires four encoding scalars");
    }
    for (size_t i = first; i < inputs.size(); ++i) {
        if (!item.HasInput(i) || !item.IsConstantInput(i) || !item.GetInput(i).data || Product(inputs[i].shape) != 1 ||
            inputs[i].dtype != ((i - first) % 2 ? core::dtype::kInt8 : core::dtype::kFloat32)) {
            SPINE_THROW_INVALID_ARGUMENT("pooling requires immutable per-tensor F32/I8 encodings");
        }
    }
    PoolEncoding encoding;
    encoding.input_scale  = *static_cast<const float *>(item.GetInput(first).data);
    encoding.input_zero   = *static_cast<const int8_t *>(item.GetInput(first + 1).data);
    encoding.output_scale = *static_cast<const float *>(item.GetInput(first + 2).data);
    encoding.output_zero  = *static_cast<const int8_t *>(item.GetInput(first + 3).data);
    if (!std::isfinite(encoding.input_scale) || encoding.input_scale <= 0 || !std::isfinite(encoding.output_scale) ||
        encoding.output_scale <= 0 ||
        (!average && (encoding.input_scale != encoding.output_scale || encoding.input_zero != encoding.output_zero))) {
        SPINE_THROW_INVALID_ARGUMENT("invalid pooling quantization encoding");
    }
    return encoding;
}
}  // namespace spacemit::operator_impl::detail
