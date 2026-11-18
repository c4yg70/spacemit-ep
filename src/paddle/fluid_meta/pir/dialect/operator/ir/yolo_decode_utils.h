// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "paddle/common/ddim.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"

namespace paddle::dialect {

// The raw's axis order, as the operator declares it: NCW is channel major and
// NWC is position major. Throws for any other value, so a reader that asks this
// question cannot disagree with the validator about what it means.
inline bool YoloDecodePositionMajor(const ::pir::AttributeMap & attrs) {
    auto it = attrs.find("data_format");
    if (it == attrs.end()) {
        return false;
    }
    auto value = it->second.dyn_cast<::pir::StrAttribute>();
    if (!value) {
        throw std::invalid_argument("pd_op.yolo_decode: data_format must be a string");
    }
    if (value.AsString() == "NCW") {
        return false;
    }
    if (value.AsString() == "NWC") {
        return true;
    }
    throw std::invalid_argument("pd_op.yolo_decode: data_format must be NCW or NWC");
}

// Inference accepts unresolved extents; whole-operator admission keeps the
// default static storage requirement. Attribute and known-dimension checks agree.
inline std::vector<int64_t> ValidateYoloDecode(const std::vector<::pir::Type> & inputs,
                                               const ::pir::AttributeMap & attrs, bool require_static = true) {
    const auto require = [](bool condition, const char * message) {
        if (!condition) throw std::invalid_argument(std::string("pd_op.yolo_decode: ") + message);
    };
    require(inputs.size() == 6, "requires six inputs; legacy five-input schema is unsupported");
    require(!attrs.count("num_class") && !attrs.count("reg_max"), "legacy attributes are unsupported");
    const auto integer = [&](const char * name, int64_t fallback) {
        auto it = attrs.find(name);
        if (it == attrs.end()) return fallback;
        auto value = it->second.dyn_cast<::pir::Int64Attribute>();
        require(static_cast<bool>(value), "integer attributes must be int64");
        return value.data();
    };
    const int64_t c = integer("classnum", 0), g = integer("gridnum", 4);
    require(c > 0, "classnum is required and must be positive");
    require(g > 0 && g % 2 == 0, "gridnum must be a positive even number");
    require(c <= std::numeric_limits<int64_t>::max() - g, "output channels overflow");
    // data_format describes the RAW input's axis order: NCW is
    // [N, G*X+C, F] (channel major), NWC is [N, F, G*X+C] (position major).
    // out_format describes the OUTPUT's axis order and is pinned to NCW: the
    // decoder's result is [N, G+C, F] whatever the raw layout is, because the
    // model's own output tensor is the NCW one. A rewrite that moves the raw to
    // NWC must therefore state out_format explicitly rather than let it follow
    // data_format.
    const auto format = [&](const char * name, const char * fallback) {
        auto it = attrs.find(name);
        if (it == attrs.end()) return std::string(fallback);
        auto value = it->second.dyn_cast<::pir::StrAttribute>();
        require(static_cast<bool>(value), "format attributes must be strings");
        return value.AsString();
    };
    const bool position_major = YoloDecodePositionMajor(attrs);
    const std::string out_format = format("out_format", "NCW");
    require(out_format == "NCW", "only out_format NCW is supported");
    std::vector<std::vector<int64_t>> dims;
    ::pir::Type dtype;
    for (auto input : inputs) {
        auto tensor = input.dyn_cast<::pir::DenseTensorType>();
        require(static_cast<bool>(tensor), "every input must be a tensor");
        require(tensor.dtype().isa<::pir::Float16Type>() || tensor.dtype().isa<::pir::Float32Type>(),
                "only f16 and f32 are supported");
        if (!dtype) dtype = tensor.dtype();
        require(dtype == tensor.dtype(), "input dtypes must agree");
        dims.push_back(::common::vectorize(tensor.dims()));
        for (auto d : dims.back()) require((!require_static && d < 0) || d > 0, "requires positive static dimensions");
    }
    const auto equal = [](int64_t a, int64_t b) { return a < 0 || b < 0 || a == b; };
    const auto & raw = dims[0];
    const auto & weight = dims[1];
    require(raw.size() == 3, "raw must have rank three");
    require(weight.size() == 4 && equal(weight[0], 1) && equal(weight[2], 1) && equal(weight[3], 1),
            "projection must be [1, X, 1, 1]");
    require(weight[1] <= (std::numeric_limits<int64_t>::max() - c) / g, "input channels overflow");
    const int64_t channels = raw[position_major ? 2 : 1];
    const int64_t features = raw[position_major ? 1 : 2];
    require(weight[1] < 0 || equal(channels, g * weight[1] + c), "raw channels must equal gridnum * X + classnum");
    require(channels < 0 || (channels > c && (channels - c) % g == 0), "raw channels must encode a positive projection width");
    int64_t known_batch = raw[0], known_features = features;
    const auto constrain = [&](int64_t value, int64_t & dimension) {
        if (value < 0 || value == 1) return;
        require(dimension < 0 || dimension == value, "broadcast tensors have inconsistent known dimensions");
        if (dimension < 0) dimension = value;
    };
    // The offsets, the scale and the output all index the position axis the same
    // way the raw does, so F is the one extent every tensor agrees on.
    for (size_t i : {size_t{2}, size_t{3}}) {
        const auto & offset = dims[i];
        require(offset.size() == 3 && (offset[0] == 1 || equal(offset[0], raw[0])) && equal(offset[1], g / 2) &&
                    (offset[2] == 1 || equal(offset[2], features)), "offset must be [1 or N, G/2, 1 or F]");
        constrain(offset[0], known_batch);
        constrain(offset[2], known_features);
    }
    require(dims[4].size() == 1 && equal(dims[4][0], 1), "divisor must be [1]");
    require(dims[5].size() == 2 && equal(dims[5][0], 1) && (dims[5][1] == 1 || equal(dims[5][1], features)),
            "scale must be [1, 1 or F]");
    constrain(dims[5][1], known_features);
    return {known_batch, g + c, known_features};
}

}  // namespace paddle::dialect
