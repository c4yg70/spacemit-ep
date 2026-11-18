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
#include "paddle/pir/include/core/operation.h"

namespace paddle::dialect {

// The position-free ONNX schema; whole-operator admission and both inference
// paths share it so unsupported geometry cannot enter executable IR.
inline std::vector<int64_t> ValidateRotaryEmbedding(const std::vector<::pir::Type> & inputs,
                                                    const ::pir::AttributeMap & attrs, bool require_static = true) {
    const auto require = [](bool ok, const char * why) {
        if (!ok) throw std::invalid_argument(std::string("pd_op.rotary_embedding: ") + why);
    };
    require(inputs.size() == 3, "requires X, cosine and sine; position_ids is unsupported");
    for (const auto & item : attrs) {
        require(item.first == "num_heads" || item.first == "interleaved" || item.first == "rotary_embedding_dim" ||
                    item.first == "source_name" || item.first == "source_domain" || item.first == "source_opset" ||
                    item.first == "sym_shape_str" || item.first.rfind("spine.", 0) == 0,
                "unsupported attribute");
    }
    const auto integer = [&](const char * key) {
        const auto found = attrs.find(key);
        if (found == attrs.end()) return int64_t(0);
        const auto attr = found->second.dyn_cast<::pir::Int64Attribute>();
        require(bool(attr), "attributes must be int64");
        return attr.data();
    };
    const auto heads = integer("num_heads"), rotary = integer("rotary_embedding_dim"),
               interleaved = integer("interleaved");
    require(heads >= 0 && rotary >= 0 && (interleaved == 0 || interleaved == 1), "invalid attribute value");
    std::vector<std::vector<int64_t>> shapes;
    ::pir::Type dtype;
    for (auto input : inputs) {
        const auto tensor = input.dyn_cast<::pir::DenseTensorType>();
        require(bool(tensor), "inputs must be tensors");
        require(tensor.dtype().isa<::pir::Float16Type>() || tensor.dtype().isa<::pir::Float32Type>(),
                "only float16 and float32 are supported");
        if (!dtype) dtype = tensor.dtype();
        require(tensor.dtype() == dtype, "dtypes must match");
        shapes.push_back(::common::vectorize(tensor.dims()));
        int64_t count = 4;
        for (auto dim : shapes.back()) {
            if (!require_static && dim < 0) continue;
            require(dim > 0 && dim <= std::numeric_limits<int64_t>::max() / count, "invalid static dimensions");
            count *= dim;
        }
    }
    const auto & x = shapes[0];
    require(x.size() == 3 || x.size() == 4, "X must be rank three or four");
    require(x.size() == 3 ? (heads > 0 && (x[2] < 0 || x[2] % heads == 0)) : (heads == 0 || x[1] < 0 || heads == x[1]),
            "head count disagrees with layout");
    const int64_t dimension = x.size() == 3 ? (x[2] < 0 ? -1 : x[2] / heads) : x[3];
    const int64_t rotated = rotary == 0 ? dimension : rotary;
    require((!require_static && rotated < 0) || (rotated > 0 && (dimension < 0 || rotated <= dimension) && rotated % 2 == 0),
            "invalid rotary dimension");
    std::vector<int64_t> cache{ x[0], x[x.size() == 3 ? 1 : 2], rotated < 0 ? -1 : rotated / 2 };
    for (size_t i = 1; i <= 2; ++i) {
        require(shapes[i].size() == cache.size(), "cache must be B,S,rotary_dimension/2");
        for (size_t axis = 0; axis < cache.size(); ++axis) {
            require(cache[axis] < 0 || shapes[i][axis] < 0 || shapes[i][axis] == cache[axis],
                    "cache must be B,S,rotary_dimension/2");
            if (cache[axis] < 0 && shapes[i][axis] >= 0) cache[axis] = shapes[i][axis];
        }
    }
    return x;
}
}  // namespace paddle::dialect
