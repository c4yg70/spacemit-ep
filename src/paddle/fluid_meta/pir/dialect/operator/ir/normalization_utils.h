// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "paddle/common/ddim.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include <cmath>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace paddle::dialect {
inline bool IsExtendedNormalization(std::string_view name) {
    return name == "pd_op.rms_norm" || name == "pd_op.simplified_layer_norm" ||
           name == "pd_op.skip_simplified_layer_norm" || name == "pd_op.instance_norm" || name == "pd_op.group_norm";
}

inline int64_t NormalizationInteger(const ::pir::AttributeMap & attrs, const char * name, int64_t fallback) {
    auto it = attrs.find(name);
    if (it == attrs.end()) {
        return fallback;
    }
    if (auto v = it->second.dyn_cast<::pir::Int64Attribute>()) {
        return v.data();
    }
    if (auto v = it->second.dyn_cast<::pir::Int32Attribute>()) {
        return v.data();
    }
    throw std::invalid_argument(std::string("Normalization integer attribute: ") + name);
}

inline bool NormalizationBroadcast(const std::vector<int64_t> & input, const std::vector<int64_t> & parameter) {
    if (parameter.size() > input.size()) {
        return false;
    }
    for (size_t i = 0; i < parameter.size(); ++i) {
        auto p = parameter[i], x = input[input.size() - parameter.size() + i];
        if (p >= 0 && x >= 0 && p != 1 && p != x) {
            return false;
        }
    }
    return true;
}

inline std::vector<::pir::Type> InferExtendedNormalization(std::string_view                 name,
                                                           const std::vector<::pir::Type> & inputs,
                                                           const ::pir::AttributeMap &      attrs) {
    const auto require = [](bool ok, const char * why) {
        if (!ok) {
            throw std::invalid_argument(why);
        }
    };
    const bool   skip    = name == "pd_op.skip_simplified_layer_norm";
    const bool   spatial = name == "pd_op.instance_norm" || name == "pd_op.group_norm";
    const size_t base    = skip ? 4 : spatial ? 3 : 2;
    require(inputs.size() == base + (skip ? 6 : 4), "Normalization operand count mismatch");
    require(bool(inputs[0]) && bool(inputs[skip ? 2 : 1]), "Normalization needs input and scale");
    const auto x     = inputs[0].dyn_cast<::pir::DenseTensorType>();
    const auto scale = inputs[skip ? 2 : 1].dyn_cast<::pir::DenseTensorType>();
    require(bool(x) && bool(scale), "Normalization requires ranked tensors");
    const auto    dims = ::common::vectorize<int64_t>(x.dims());
    const int64_t rank = dims.size();
    require(rank > 0, "Normalization requires positive rank");
    const auto floating = [](::pir::Type t) {
        return t.isa<::pir::Float16Type>() || t.isa<::pir::Float32Type>();
    };
    const bool quantized = x.dtype().isa<::pir::Int8Type>();
    require(quantized || floating(x.dtype()), "Normalization supports F32/F16 or encoded I8");
    require(floating(scale.dtype()), "Normalization affine must be floating point");
    require(NormalizationInteger(attrs, "stash_type", 1) == 1, "Normalization supports FP32 stash_type=1");
    if (auto it = attrs.find("epsilon"); it != attrs.end()) {
        auto f = it->second.dyn_cast<::pir::FloatAttribute>();
        auto d = it->second.dyn_cast<::pir::DoubleAttribute>();
        require(bool(f) || bool(d), "Normalization epsilon must be floating point");
        const double e = f ? f.data() : d.data();
        require(std::isfinite(e) && e >= 0, "Normalization epsilon must be finite and nonnegative");
    }
    int64_t axis = NormalizationInteger(attrs, "axis", -1);
    require(axis >= -rank && axis < rank, "Normalization axis out of range");
    if (axis < 0) {
        axis += rank;
    }
    auto stats = dims;
    for (int64_t i = axis; i < rank; ++i) {
        require(dims[i] != 0, "Normalization region must be nonempty");
        stats[i] = 1;
    }
    if (spatial) {
        require(rank >= 3 && bool(inputs[2]), "Spatial normalization needs rank>=3 and bias");
        auto channel = NormalizationInteger(attrs, "channel_axis", rank - 1);
        if (channel < 0) {
            channel += rank;
        }
        require(channel == 1 || channel == rank - 1, "Spatial normalization channel axis must be first or last");
        int64_t groups = name == "pd_op.instance_norm" ? dims[channel] : NormalizationInteger(attrs, "groups", -1);
        require(groups != 0 && (groups > 0 || (name == "pd_op.instance_norm" && groups == -1)),
                "Normalization groups must be positive");
        require(dims[channel] < 0 || groups < 0 || dims[channel] % groups == 0,
                "Normalization channels must divide into groups");
        const int64_t affine = NormalizationInteger(attrs, "group_affine", 0) ? groups : dims[channel];
        for (size_t i : { size_t(1), size_t(2) }) {
            auto t = inputs[i].dyn_cast<::pir::DenseTensorType>();
            require(bool(t) && t.dtype() == scale.dtype() && t.dims().size() == 1 &&
                        (affine < 0 || t.dims()[0] < 0 || t.dims()[0] == affine),
                    "Spatial normalization affine shape/dtype mismatch");
        }
        require(quantized || x.dtype() == scale.dtype(), "Spatial normalization dtype mismatch");
    } else {
        require(NormalizationBroadcast(dims, ::common::vectorize<int64_t>(scale.dims())),
                "Normalization scale cannot broadcast into input");
        if (skip) {
            require(rank == 2 || rank == 3, "SkipSimplifiedLayerNorm requires rank2 or rank3");
            require(bool(inputs[1]), "SkipSimplifiedLayerNorm requires skip");
            auto s = inputs[1].dyn_cast<::pir::DenseTensorType>();
            require(bool(s) && s.dtype() == x.dtype() &&
                        NormalizationBroadcast(dims, ::common::vectorize<int64_t>(s.dims())),
                    "Skip shape/dtype mismatch");
            require(scale.dims().size() == 1 && (dims.back() < 0 || scale.dims()[0] == dims.back()),
                    "Skip scale must cover hidden dimension");
            if (inputs[3]) {
                auto b = inputs[3].dyn_cast<::pir::DenseTensorType>();
                require(bool(b) && b.dtype() == scale.dtype() && b.dims() == scale.dims(),
                        "Skip bias must match scale");
            }
            require(quantized || x.dtype() == scale.dtype(), "Skip normalization dtype mismatch");
        }
    }
    if (quantized) {
        for (size_t i = base; i < inputs.size(); ++i) {
            auto t = inputs[i].dyn_cast<::pir::DenseTensorType>();
            require(bool(t) && (t.dims().size() == 0 || (t.dims().size() == 1 && t.dims()[0] == 1)) &&
                        ((i - base) % 2 ? t.dtype().isa<::pir::Int8Type>() : t.dtype().isa<::pir::Float32Type>()),
                    "Normalization QDQ needs scalar F32 scale and I8 zero point");
        }
    }
    auto * ctx = ::pir::IrContext::Instance();
    std::vector<::pir::Type> result{ ::pir::DenseTensorType::get(ctx, quantized ? x.dtype() : scale.dtype(),
                                                                 x.dims()) };
    if (!skip && name != "pd_op.simplified_layer_norm") {
        return result;
    }
    const int64_t mask = NormalizationInteger(attrs, "output_mask", 1);
    require(mask > 0 && (mask & 1), "Normalization needs primary output");
    const int64_t allowed = skip ? 15 : 3;
    require((mask & ~allowed) == 0 && (!quantized || mask == 1), "Normalization auxiliary output contract mismatch");
    for (int64_t i = 1; (mask >> i) != 0; ++i) {
        result.push_back(::pir::DenseTensorType::get(ctx, i == 3 ? x.dtype() : ::pir::Float32Type::get(ctx),
                                                     ::common::make_ddim(i == 3 ? dims : stats)));
    }
    return result;
}
}  // namespace paddle::dialect
