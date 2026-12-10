// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

#include "paddle/common/ddim.h"
#include "paddle/common/yolo_decode_geometry.h"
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
    std::array<std::vector<int64_t>, 6> dims;
    ::pir::Type dtype;
    for (size_t i = 0; i < inputs.size(); ++i) {
        auto tensor = inputs[i].dyn_cast<::pir::DenseTensorType>();
        require(static_cast<bool>(tensor), "every input must be a tensor");
        require(tensor.dtype().isa<::pir::Float16Type>() || tensor.dtype().isa<::pir::Float32Type>(),
                "only f16 and f32 are supported");
        if (!dtype) dtype = tensor.dtype();
        require(dtype == tensor.dtype(), "input dtypes must agree");
        dims[i] = ::common::vectorize(tensor.dims());
    }
    return ::common::YoloDecodeOutputShape(dims, c, g, position_major, require_static);
}

}  // namespace paddle::dialect
