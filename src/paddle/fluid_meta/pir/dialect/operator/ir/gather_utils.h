// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/common/ddim.h"
#include "paddle/pir/include/core/operation_utils.h"

namespace paddle::dialect {

// ONNX scalars can have unit backing storage. A real [1] index vector must
// retain its axis; never infer scalar semantics from element count alone.
inline bool GatherIndexIsScalar(const ::pir::AttributeMap & attrs, const std::vector<int64_t> & storage) {
    const auto it = attrs.find("index_is_scalar");
    if (it == attrs.end()) return false;
    const auto marker = it->second.dyn_cast<::pir::BoolAttribute>();
    if (!marker) throw std::invalid_argument("Gather index_is_scalar must be a Boolean attribute");
    if (marker.data() && !storage.empty() && storage != std::vector<int64_t>{1}) {
        throw std::invalid_argument("Gather scalar index requires rank-zero or [1] backing storage");
    }
    return marker.data();
}

inline int64_t GatherAxis(const ::pir::AttributeMap & attrs, int64_t rank) {
    int64_t axis = 0;
    if (const auto it = attrs.find("axis"); it != attrs.end()) {
        if (const auto value = it->second.dyn_cast<::pir::Int64Attribute>()) axis = value.data();
        else if (const auto value = it->second.dyn_cast<::pir::Int32Attribute>()) axis = value.data();
        else throw std::invalid_argument("Gather axis must be a static integer attribute");
    }
    if (rank <= 0 || axis < -rank || axis >= rank) throw std::invalid_argument("Gather axis is out of range");
    return axis < 0 ? axis + rank : axis;
}

// Backend callers must not assume a hand-built PIR result passed ONNX import.
// In particular, the byte-copy kernel cannot write into a narrower result type.
inline void ValidateGatherOperation(const ::pir::Operation & op, bool require_static = true) {
    if (op.num_operands() != 2 || op.num_results() != 1 || !op.operand_source(0) || !op.operand_source(1))
        throw std::invalid_argument("Gather requires two tensor operands and one result");
    const auto data = op.operand_source(0).type().dyn_cast<::pir::DenseTensorType>();
    const auto index = op.operand_source(1).type().dyn_cast<::pir::DenseTensorType>();
    const auto result = op.result(0).type().dyn_cast<::pir::DenseTensorType>();
    if (!data || !index || !result || result.dtype() != data.dtype() || result.data_layout() != data.data_layout() ||
        (!index.dtype().isa<::pir::Int32Type>() && !index.dtype().isa<::pir::Int64Type>()))
        throw std::invalid_argument("Gather data/result dtype or layout and index type violate its schema");
    const auto dtype = data.dtype();
    const int64_t bytes =
        (dtype.isa<::pir::Float16Type>() || dtype.isa<::pir::Int16Type>() || dtype.isa<::pir::UInt16Type>()) ? 2 :
        (dtype.isa<::pir::Float32Type>() || dtype.isa<::pir::Int32Type>() || dtype.isa<::pir::UInt32Type>()) ? 4 :
        (dtype.isa<::pir::Float64Type>() || dtype.isa<::pir::Int64Type>() || dtype.isa<::pir::UInt64Type>()) ? 8 :
        (dtype.isa<::pir::Int8Type>() || dtype.isa<::pir::UInt8Type>() || dtype.isa<::pir::BoolType>()) ? 1 : 0;
    if (!bytes) throw std::invalid_argument("Gather data dtype is unsupported");
    const auto checked = [require_static](const std::vector<int64_t> & shape, int64_t width) {
        for (auto dim : shape) {
            if (!require_static && dim < 0) continue;
            if (!require_static && dim == 0) continue;
            if (dim <= 0 || width > std::numeric_limits<int64_t>::max() / dim)
                throw std::invalid_argument("Gather requires positive static non-overflowing storage");
            width *= dim;
        }
    };
    auto expected = ::common::vectorize<int64_t>(data.dims());
    auto index_shape = ::common::vectorize<int64_t>(index.dims());
    const auto output_shape = ::common::vectorize<int64_t>(result.dims());
    checked(expected, bytes);
    checked(index_shape, index.dtype().isa<::pir::Int64Type>() ? 8 : 4);
    checked(output_shape, bytes);
    const auto axis = GatherAxis(op.attributes(), expected.size());
    if (GatherIndexIsScalar(op.attributes(), index_shape)) index_shape.clear();
    expected.erase(expected.begin() + axis);
    expected.insert(expected.begin() + axis, index_shape.begin(), index_shape.end());
    if ((require_static && output_shape.empty()) || output_shape.size() != expected.size())
        throw std::invalid_argument("Gather result must match prefix + logical indices + suffix");
    for (size_t i = 0; i < expected.size(); ++i)
        if (output_shape[i] >= 0 && expected[i] >= 0 && output_shape[i] != expected[i])
            throw std::invalid_argument("Gather result has inconsistent known dimensions");
}

inline void ValidateGatherElementsOperation(const ::pir::Operation & op, bool require_static = true) {
    if (op.num_operands() != 2 || op.num_results() != 1 || !op.operand_source(0) || !op.operand_source(1))
        throw std::invalid_argument("GatherElements requires two tensor operands and one result");
    const auto data   = op.operand_source(0).type().dyn_cast<::pir::DenseTensorType>();
    const auto index  = op.operand_source(1).type().dyn_cast<::pir::DenseTensorType>();
    const auto result = op.result(0).type().dyn_cast<::pir::DenseTensorType>();
    if (!data || !index || !result || result.dtype() != data.dtype() || result.data_layout() != data.data_layout() ||
        (!index.dtype().isa<::pir::Int32Type>() && !index.dtype().isa<::pir::Int64Type>()))
        throw std::invalid_argument("GatherElements data/result dtype or layout and index type violate its schema");
    const auto dtype = data.dtype();
    const int64_t bytes =
        (dtype.isa<::pir::Float16Type>() || dtype.isa<::pir::Int16Type>() || dtype.isa<::pir::UInt16Type>()) ? 2 :
        (dtype.isa<::pir::Float32Type>() || dtype.isa<::pir::Int32Type>() || dtype.isa<::pir::UInt32Type>()) ? 4 :
        (dtype.isa<::pir::Float64Type>() || dtype.isa<::pir::Int64Type>() || dtype.isa<::pir::UInt64Type>()) ? 8 :
        (dtype.isa<::pir::Int8Type>() || dtype.isa<::pir::UInt8Type>() || dtype.isa<::pir::BoolType>()) ? 1 : 0;
    if (!bytes) throw std::invalid_argument("GatherElements data dtype is unsupported");
    const auto checked = [require_static](const std::vector<int64_t> & shape, int64_t width) {
        for (auto dim : shape) {
            if (!require_static && dim < 0) continue;
            if (!require_static && dim == 0) continue;
            if (dim <= 0 || width > std::numeric_limits<int64_t>::max() / dim)
                throw std::invalid_argument("GatherElements requires positive static non-overflowing storage");
            width *= dim;
        }
    };
    const auto data_shape   = ::common::vectorize<int64_t>(data.dims());
    const auto index_shape  = ::common::vectorize<int64_t>(index.dims());
    const auto output_shape = ::common::vectorize<int64_t>(result.dims());
    if (data_shape.empty() || index_shape.size() != data_shape.size() || output_shape.size() != index_shape.size())
        throw std::invalid_argument("GatherElements requires matching rank >= 1 for data, indices, and output");
    checked(data_shape, bytes);
    checked(index_shape, index.dtype().isa<::pir::Int64Type>() ? 8 : 4);
    checked(output_shape, bytes);
    const auto axis = GatherAxis(op.attributes(), static_cast<int64_t>(data_shape.size()));
    bool       empty_index = false;
    for (auto dim : index_shape) {
        if (dim == 0) empty_index = true;
    }
    for (size_t i = 0; i < index_shape.size(); ++i) {
        if (output_shape[i] >= 0 && index_shape[i] >= 0 && output_shape[i] != index_shape[i])
            throw std::invalid_argument("GatherElements result shape must match indices shape");
        if (!empty_index && static_cast<int64_t>(i) != axis && data_shape[i] >= 0 && index_shape[i] >= 0 &&
            index_shape[i] > data_shape[i])
            throw std::invalid_argument("GatherElements non-axis index extent exceeds data extent");
    }
}

}  // namespace paddle::dialect
