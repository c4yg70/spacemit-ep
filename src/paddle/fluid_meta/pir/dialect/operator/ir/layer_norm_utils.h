// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "paddle/common/ddim.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/operation.h"

namespace paddle::dialect {

inline int64_t LayerNormAxis(int64_t rank, int64_t axis) {
    if (rank < 1 || axis < -rank || axis >= rank)
        throw std::invalid_argument("pd_op.layer_norm: axis is outside the ranked input");
    return axis < 0 ? axis + rank : axis;
}

inline int64_t LayerNormAxis(const ::pir::AttributeMap & attrs, int64_t rank) {
    const auto found = attrs.find("axis");
    if (found == attrs.end()) return LayerNormAxis(rank, -1);
    if (const auto value = found->second.dyn_cast<::pir::Int64Attribute>()) return LayerNormAxis(rank, value.data());
    if (const auto value = found->second.dyn_cast<::pir::Int32Attribute>()) return LayerNormAxis(rank, value.data());
    throw std::invalid_argument("pd_op.layer_norm: axis must be an integer");
}

inline int64_t LayerNormSuffixElements(const std::vector<int64_t> & shape, int64_t axis) {
    axis = LayerNormAxis(shape.size(), axis);
    int64_t count = 1;
    for (size_t i = axis; i < shape.size(); ++i) {
        if (shape[i] <= 0 || count > std::numeric_limits<int64_t>::max() / shape[i])
            throw std::invalid_argument("pd_op.layer_norm: suffix must be positive and not overflow");
        count *= shape[i];
    }
    return count;
}

// Affine describes the complete logical suffix, with optional singleton prefix
// dimensions. A flattened vector is not a substitute for the logical shape.
inline bool LayerNormAffineMatches(const std::vector<int64_t> & shape, int64_t axis,
                                   const std::vector<int64_t> & affine, bool require_static = true) {
    axis = LayerNormAxis(shape.size(), axis);
    if (affine.size() < shape.size() - axis || affine.size() > shape.size()) return false;
    const auto offset = shape.size() - affine.size();
    for (size_t i = 0; i < affine.size(); ++i) {
        const int64_t expected = i + offset < static_cast<size_t>(axis) ? 1 : shape[i + offset];
        if (affine[i] == 0 || expected == 0) return false;
        if (!require_static && (affine[i] < 0 || expected < 0)) continue;
        if (affine[i] <= 0 || affine[i] != expected) return false;
    }
    return true;
}

// NC has one channel step. Logical suffix axes can collapse only if their
// physical strides follow that same step; singleton pitches do not move bytes.
inline std::optional<int64_t> LayerNormSuffixStep(const std::vector<int64_t> & shape,
                                                const std::vector<int64_t> & strides, int64_t axis) {
    if (shape.empty() || shape.size() != strides.size()) return std::nullopt;
    if (axis < -static_cast<int64_t>(shape.size()) || axis >= static_cast<int64_t>(shape.size())) return std::nullopt;
    if (axis < 0) axis += shape.size();
    int64_t count = 1, step = 0;
    for (size_t i = shape.size(); i-- > static_cast<size_t>(axis);) {
        if (shape[i] <= 0 || count > std::numeric_limits<int64_t>::max() / shape[i]) return std::nullopt;
        if (shape[i] > 1) {
            if (!step) step = strides[i];
            if (step <= 0 || count > std::numeric_limits<int64_t>::max() / step || strides[i] != count * step)
                return std::nullopt;
        }
        count *= shape[i];
    }
    return step ? step : 1;
}

inline float LayerNormEpsilon(const ::pir::AttributeMap & attrs) {
    const auto found = attrs.find("epsilon");
    double epsilon = 1e-5;
    if (found != attrs.end()) {
        if (const auto value = found->second.dyn_cast<::pir::FloatAttribute>()) epsilon = value.data();
        else if (const auto value = found->second.dyn_cast<::pir::DoubleAttribute>()) epsilon = value.data();
        else throw std::invalid_argument("pd_op.layer_norm: epsilon must be floating point");
    }
    if (!std::isfinite(epsilon) || epsilon < 0 || epsilon > std::numeric_limits<float>::max())
        throw std::invalid_argument("pd_op.layer_norm: epsilon must be finite and nonnegative");
    return static_cast<float>(epsilon);
}

inline std::vector<int64_t> ValidateLayerNorm(const std::vector<::pir::Type> & inputs,
                                            const ::pir::AttributeMap & attrs, bool require_static = false) {
    const auto require = [](bool ok, const char * why) {
        if (!ok) throw std::invalid_argument(std::string("pd_op.layer_norm: ") + why);
    };
    require(inputs.size() >= 3 && inputs.size() <= 7, "requires X, gamma and optional beta/encoding slots");
    const auto x = inputs[0].dyn_cast<::pir::DenseTensorType>();
    require(static_cast<bool>(x), "X must be a tensor");
    const auto shape = ::common::vectorize(x.dims());
    const auto axis = LayerNormAxis(attrs, shape.size());
    (void) LayerNormEpsilon(attrs);
    const auto found = attrs.find("precision");
    const auto precision = found == attrs.end() ? ::pir::StrAttribute{} : found->second.dyn_cast<::pir::StrAttribute>();
    const bool quantized = precision && precision.AsString() == "int8";
    require(found == attrs.end() || (precision && (quantized || precision.AsString() == "float")), "invalid precision");
    require(quantized ? x.dtype().isa<::pir::Int8Type>() :
                       (x.dtype().isa<::pir::Float16Type>() || x.dtype().isa<::pir::Float32Type>()), "invalid data dtype");
    for (auto extent : shape) require(extent > 0 || (!require_static && extent < 0), "invalid dimension");
    if (require_static) (void) LayerNormSuffixElements(shape, axis);
    for (size_t slot = 1; slot < 3; ++slot) {
        if (slot == 2 && !inputs[slot]) continue;
        const auto affine = inputs[slot].dyn_cast<::pir::DenseTensorType>();
        require(affine && (quantized ? affine.dtype().isa<::pir::Float32Type>() : affine.dtype() == x.dtype()),
                "invalid affine dtype");
        require(LayerNormAffineMatches(shape, axis, ::common::vectorize(affine.dims()), require_static),
                "affine must cover the complete logical suffix");
    }
    if (quantized) require(inputs.size() == 7, "encoded form requires seven operands");
    for (size_t slot = 3; slot < inputs.size(); ++slot) {
        if (!quantized) { require(!inputs[slot], "floating form cannot consume encodings"); continue; }
        const auto encoding = inputs[slot].dyn_cast<::pir::DenseTensorType>();
        require(encoding && (slot % 2 ? encoding.dtype().isa<::pir::Float32Type>() : encoding.dtype().isa<::pir::Int8Type>()),
                "invalid encoding dtype");
        for (auto extent : ::common::vectorize(encoding.dims())) require(extent == 1, "encodings must be per-tensor");
    }
    return shape;
}

}  // namespace paddle::dialect
