// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <stdexcept>
#include <string>

#include "paddle/common/ddim.h"
#include "paddle/common/grid_sample_geometry.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/operation.h"

namespace paddle::dialect {

inline std::vector<int64_t> ValidateGridSample(const std::vector<::pir::Type> & inputs,
                                               const ::pir::AttributeMap & attrs, bool require_static = true) {
    if (inputs.size() != 2 || !inputs[0] || !inputs[1]) throw std::invalid_argument("pd_op.grid_sample requires X and grid");
    for (const auto & [key, value] : attrs) {
        if (key != "mode" && key != "padding_mode" && key != "align_corners" && key != "data_format" &&
            key != "source_name" && key != "source_domain" && key != "source_opset" &&
            key != "sym_shape_str" && key.rfind("spine.", 0) != 0) {
            throw std::invalid_argument("pd_op.grid_sample: unsupported attribute " + key);
        }
    }
    const auto string_attr = [&](const char * key, const char * fallback) -> std::string {
        const auto it = attrs.find(key);
        if (it == attrs.end()) return fallback;
        const auto value = it->second.dyn_cast<::pir::StrAttribute>();
        if (!value) throw std::invalid_argument(std::string("pd_op.grid_sample expects a string for ") + key);
        return value.AsString();
    };
    const auto mode = string_attr("mode", "bilinear");
    const auto format = string_attr("data_format", "NCHW");
    if ((mode != "nearest" && mode != "bilinear") || string_attr("padding_mode", "zeros") != "zeros" ||
        (format != "NCHW" && format != "NHWC")) {
        throw std::invalid_argument("pd_op.grid_sample requires nearest/bilinear, zero padding and NCHW/NHWC");
    }
    const auto align = attrs.find("align_corners");
    if (align != attrs.end() && !align->second.isa<::pir::BoolAttribute>())
        throw std::invalid_argument("pd_op.grid_sample expects boolean align_corners");

    const auto x = inputs[0].dyn_cast<::pir::DenseTensorType>();
    const auto grid = inputs[1].dyn_cast<::pir::DenseTensorType>();
    if (!x || !grid) throw std::invalid_argument("pd_op.grid_sample requires two tensors");
    const auto element_bytes = [](::pir::Type dtype) {
        return dtype.isa<::pir::Float16Type>() ? 2 : dtype.isa<::pir::Float32Type>() ? 4 : 0;
    };
    auto shape = ::common::ResolveGridSampleShape(::common::vectorize(x.dims()), ::common::vectorize(grid.dims()),
                                                  format == "NHWC", element_bytes(x.dtype()), element_bytes(grid.dtype()),
                                                  require_static);
    if (shape.empty()) {
        throw std::invalid_argument("pd_op.grid_sample requires 4D FP16/FP32 tensors and an [N,OH,OW,2] grid matching X");
    }
    return shape;
}

}  // namespace paddle::dialect
