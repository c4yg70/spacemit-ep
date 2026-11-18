// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "paddle/common/ddim.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/operation.h"

namespace paddle::dialect {

// Self-attention schema shared by inference and static whole-operator admission.
// Rank three is exclusively B,S,H*D: it must never be guessed as H,S,D.
inline std::vector<int64_t> ValidateAttentionQkv(const std::vector<::pir::Type> & inputs,
                                              const ::pir::AttributeMap & attrs, bool require_static = true) {
    const auto require = [](bool ok, const char * why) {
        if (!ok) throw std::invalid_argument(std::string("pd_op.attention: ") + why);
    };
    require(inputs.size() == 3, "requires Q, K and V");
    for (const auto & item : attrs) {
        require(item.first == "q_num_heads" || item.first == "kv_num_heads" || item.first == "q_scale" || item.first == "k_scale" ||
                    item.first == "v_scale" || item.first == "qk_scale" ||
                    item.first == "source_name" || item.first == "source_domain" || item.first == "source_opset" ||
                    item.first == "sym_shape_str" || item.first.rfind("spine.", 0) == 0,
                "unsupported attribute; legacy Attention must be normalized before import");
    }
    auto heads_it = attrs.find("q_num_heads");
    require(heads_it != attrs.end(), "q_num_heads is required");
    auto heads = heads_it->second.dyn_cast<::pir::Int64Attribute>();
    require(heads && heads.data() > 0, "q_num_heads must be positive int64");
    const auto kv_it = attrs.find("kv_num_heads");
    if (kv_it != attrs.end()) {
        const auto kv_heads = kv_it->second.dyn_cast<::pir::Int64Attribute>();
        require(kv_heads && kv_heads.data() > 0, "kv_num_heads must be positive int64");
        require(kv_heads.data() == heads.data(), "unequal Q/KV head counts are unsupported");
    }
    for (const char * name : { "q_scale", "k_scale", "v_scale", "qk_scale" }) {
        const auto it = attrs.find(name);
        if (it == attrs.end()) continue;  // Every omitted scale defaults to one.
        const auto scale = it->second.dyn_cast<::pir::FloatAttribute>();
        require(scale && std::isfinite(scale.data()), "scales must be finite float32");
    }
    std::vector<std::vector<int64_t>> shapes;
    std::vector<int64_t> shape;
    ::pir::Type dtype;
    for (auto input : inputs) {
        auto tensor = input.dyn_cast<::pir::DenseTensorType>();
        require(static_cast<bool>(tensor), "inputs must be tensors");
        require(tensor.dtype().isa<::pir::Float16Type>() || tensor.dtype().isa<::pir::Float32Type>(),
                "only float16 and float32 are supported");
        const auto dims = ::common::vectorize(tensor.dims());
        require(dims.size() == 3 || dims.size() == 4, "rank must be three or four");
        int64_t count = 1;
        for (auto d : dims) {
            if (!require_static && d < 0) continue;
            require(d > 0 && count <= std::numeric_limits<int64_t>::max() / d, "invalid static dimensions");
            count *= d;
        }
        require(count <= std::numeric_limits<int64_t>::max() / 4, "tensor byte size overflows");
        if (!dtype) { dtype = tensor.dtype(); shape = dims; }
        require(dtype == tensor.dtype() && shape.size() == dims.size(), "Q/K/V ranks and dtypes must agree");
        for (size_t axis = 0; axis < shape.size() - (shapes.size() < 2 ? 0 : 1); ++axis) {
            require(shape[axis] < 0 || dims[axis] < 0 || shape[axis] == dims[axis],
                    "Q/K shapes and Q/K/V batch, heads and sequence must agree");
            if (shape[axis] < 0 && dims[axis] >= 0) shape[axis] = dims[axis];
        }
        shapes.push_back(dims);
    }
    require(shape.size() == 3 ? (shape[2] < 0 || shape[2] % heads.data() == 0) &&
                               (shapes[2][2] < 0 || shapes[2][2] % heads.data() == 0) :
                               (shape[1] < 0 || shape[1] == heads.data()),
            "head count does not match the tensor layout");
    auto result = shapes[2];
    for (size_t axis = 0; axis + 1 < result.size(); ++axis)
        if (result[axis] < 0 && shape[axis] >= 0) result[axis] = shape[axis];
    if (result.size() == 4) result[1] = heads.data();
    return result;
}
// An additive tensor may broadcast into scores but may not expand their shape.
inline void ValidateAttentionMask(::pir::Type input, ::pir::Type dtype,
                                  const std::vector<int64_t> & scores, bool require_static = true) {
    const auto require = [](bool ok, const char * why) {
        if (!ok) throw std::invalid_argument(std::string("attention mask: ") + why);
    };
    const auto tensor = input.dyn_cast<::pir::DenseTensorType>();
    require(tensor && tensor.dtype() == dtype, "requires the Q/K/V floating dtype");
    const auto dims = ::common::vectorize(tensor.dims());
    require(dims.size() <= scores.size(), "rank exceeds the score rank");
    int64_t count = 1;
    for (size_t i = 0; i < dims.size(); ++i) {
        const auto d = dims[i];
        if (!require_static && d < 0) continue;
        require(d > 0 && count <= std::numeric_limits<int64_t>::max() / d, "invalid static dimensions");
        count *= d;
        require(d == 1 || scores[scores.size() - dims.size() + i] < 0 || d == scores[scores.size() - dims.size() + i], "cannot broadcast to scores");
    }
    require(count <= std::numeric_limits<int64_t>::max() / 4, "tensor byte size overflows");
}

inline std::vector<int64_t> ValidateAttentionInputs(const std::vector<::pir::Type> & inputs,
                                                    const ::pir::AttributeMap & attrs, bool require_static = true) {
    const auto result = ValidateAttentionQkv({inputs[0], inputs[1], inputs[2]}, attrs, require_static);
    if (inputs.size() > 3) {
        if (result.size() != 4) throw std::invalid_argument("masked attention requires rank-four Q/K/V");
        const auto dtype = inputs[0].cast<::pir::DenseTensorType>().dtype();
        const std::vector<int64_t> scores{result[0], result[1], result[2], result[2]};
        for (size_t i = 3; i < inputs.size(); ++i) ValidateAttentionMask(inputs[i], dtype, scores, require_static);
    }
    return result;
}

// Omission is exactly three operands; explicit null optional slots are invalid.
inline std::vector<int64_t> ValidateAttention(const std::vector<::pir::Type> & inputs,
                                              const ::pir::AttributeMap & attrs, bool require_static = true) {
    if (inputs.size() != 3 && inputs.size() != 4)
        throw std::invalid_argument("pd_op.attention: requires Q/K/V and an optional attention_mask");
    return ValidateAttentionInputs(inputs, attrs, require_static);
}

// The two additions round independently: attention_mask first, shift_mask second.
inline std::vector<int64_t> ValidateSwinAttention(const std::vector<::pir::Type> & inputs,
                                                  const ::pir::AttributeMap & attrs, bool require_static = true) {
    if (inputs.size() != 5)
        throw std::invalid_argument("pd_op.swin_attention: requires Q/K/V, attention_mask and shift_mask");
    return ValidateAttentionInputs(inputs, attrs, require_static);
}
}  // namespace paddle::dialect
