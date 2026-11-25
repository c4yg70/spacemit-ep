// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cstring>
#include <limits>

#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"

namespace pir::static_tensor {
using Dims = std::vector<int64_t>;

inline bool Product(const Dims & dims, int64_t * count) {
    *count = 1;
    for (auto d : dims) {
        if (d <= 0 || *count > std::numeric_limits<int64_t>::max() / d) return false;
        *count *= d;
    }
    return true;
}

inline bool Exported(Value v, const std::vector<Value> * outputs) {
    return outputs && std::find(outputs->begin(), outputs->end(), v) != outputs->end();
}

inline bool Private(Value v, const std::vector<Value> * outputs) {
    return v.HasOneUse() && !Exported(v, outputs);
}

inline bool Integers(Value value, const QuantizationContext * constants, Dims * result) {
    if (!value) return false;
    if (auto values = ::paddle::dialect::ReadAssignValueIntegers(value)) {
        *result = std::move(*values);
        return true;
    }
    const auto dtype = ValueDtype(value);
    const auto dims = ValueDims(value);
    if (dims.size() != 1 || dims[0] <= 0 || (!dtype.isa<Int64Type>() && !dtype.isa<Int32Type>())) return false;
    if (!constants || !constants->IsInitializer(value)) return false;
    const auto * bytes = constants->Find(value);
    const size_t width = dtype.isa<Int64Type>() ? 8 : 4;
    if (!bytes || static_cast<uint64_t>(dims[0]) > std::numeric_limits<size_t>::max()/width ||
        bytes->size() != static_cast<size_t>(dims[0])*width) return false;
    result->resize(dims[0]);
    for (size_t i = 0; i < result->size(); ++i) {
        if (width == 8) std::memcpy(&(*result)[i], bytes->data()+i*width, width);
        else { int32_t v; std::memcpy(&v, bytes->data()+i*width, width); (*result)[i] = v; }
    }
    return true;
}

// A static result type alone is not evidence that a runtime shape is constant.
inline bool Reshape(Operation * op, const QuantizationContext * constants) {
    if (!IsNamed(op, "pd_op.reshape") || op->num_results() != 1 || op->num_operands() < 1) return false;
    const auto input = ValueDims(op->operand_source(0)), output = ValueDims(op->result(0));
    if (ValueDtype(op->operand_source(0)) != ValueDtype(op->result(0))) return false;
    const auto shape_attr = op->attribute("shape");
    auto target = ReadIntegerArrayAttr(shape_attr);
    if (shape_attr && !target) return false;
    if (op->num_operands() > 1 && op->operand_source(1)) {
        Dims values;
        if (!Integers(op->operand_source(1), constants, &values) ||
            (target && *target != values)) return false;
        target = std::move(values);
    }
    if (!target || target->size() != output.size()) return false;
    const auto allowzero_attr = op->attribute("allowzero");
    const auto allowzero = allowzero_attr ? ReadIntegerAttr(allowzero_attr) : std::optional<int64_t>{0};
    if (allowzero != 0 && allowzero != 1) return false;
    int64_t count, out_count, specified = 1;
    if (!Product(input, &count) || !Product(output, &out_count) || count != out_count) return false;
    int inferred = -1;
    for (size_t i = 0; i < target->size(); ++i) {
        auto & d = (*target)[i];
        if (d == 0 && *allowzero == 0) { if (i >= input.size()) return false; d = input[i]; }
        if (d == -1) { if (inferred >= 0) return false; inferred = static_cast<int>(i); }
        else { if (d <= 0 || specified > std::numeric_limits<int64_t>::max()/d) return false; specified *= d; }
    }
    if (inferred >= 0) { if (count % specified) return false; (*target)[inferred] = count/specified; }
    else if (count != specified) return false;
    return *target == output;
}

inline bool Permutation(Operation * op, Dims * perm) {
    if (!IsNamed(op, "pd_op.transpose") || op->num_operands() != 1 || op->num_results() != 1) return false;
    const auto input = ValueDims(op->operand_source(0)), output = ValueDims(op->result(0));
    int64_t count;
    if (!Product(input, &count) || ValueDtype(op->operand_source(0)) != ValueDtype(op->result(0))) return false;
    auto permutation = ReadIntegerArrayAttr(op->attribute("perm"));
    if (!permutation) return false;
    *perm = std::move(*permutation);
    if (perm->size() != input.size() || output.size() != input.size()) return false;
    std::vector<bool> seen(input.size());
    for (size_t i = 0; i < perm->size(); ++i) {
        const auto axis = (*perm)[i];
        if (axis < 0 || axis >= static_cast<int64_t>(input.size()) || seen[axis] || output[i] != input[axis]) return false;
        seen[axis] = true;
    }
    return true;
}

// Split sections must be proven from their actual specification, not just
// inferred result element counts. expected_axis is normalized and explicit.
inline bool Sections(Operation * split, int64_t expected_axis,
                     const QuantizationContext * constants, Dims * sections) {
    if (!IsNamed(split, "pd_op.split") || split->num_operands() < 1 || split->num_results() < 2) return false;
    const auto input = split->operand_source(0);
    const auto shape = ValueDims(input);
    int64_t count;
    if (shape.size() < 2 || expected_axis < 0 || expected_axis >= static_cast<int64_t>(shape.size()) ||
        !Product(shape, &count)) return false;
    const auto axis_attr = split->attribute("axis");
    const auto axis = axis_attr ? ReadIntegerAttr(axis_attr) : std::optional<int64_t>{0};
    if (axis != expected_axis && axis != expected_axis-static_cast<int64_t>(shape.size())) return false;
    const auto split_attr = split->attribute("split");
    if (split_attr) {
        auto values = ReadIntegerArrayAttr(split_attr);
        if (!values) return false;
        *sections = std::move(*values);
    } else {
        sections->clear();
    }
    if (split->num_operands() > 1 && split->operand_source(1)) {
        Dims operand_sections;
        if (!Integers(split->operand_source(1), constants, &operand_sections) ||
            (split_attr && *sections != operand_sections)) return false;
        *sections = std::move(operand_sections);
    }
    if (sections->empty()) {
        // Without explicit sizes the supported ONNX contract is equal split.
        if (shape[expected_axis] % split->num_results()) return false;
        sections->assign(split->num_results(), shape[expected_axis]/split->num_results());
    }
    if (sections->size() != split->num_results()) return false;
    int64_t offset = 0;
    for (uint32_t i = 0; i < split->num_results(); ++i) {
        auto expected = shape;
        expected[expected_axis] = (*sections)[i];
        if ((*sections)[i] <= 0 || (*sections)[i] > shape[expected_axis]-offset ||
            ValueDims(split->result(i)) != expected || ValueDtype(split->result(i)) != ValueDtype(input)) return false;
        offset += (*sections)[i];
    }
    return offset == shape[expected_axis];
}

inline bool ColumnSections(Operation * split, const QuantizationContext * constants, Dims * sections) {
    if (!split || split->num_operands() < 1 || !split->operand_source(0)) return false;
    return Sections(split, static_cast<int64_t>(ValueDims(split->operand_source(0)).size())-1, constants, sections);
}

inline bool SingletonBatches(const Dims & dims) {
    return dims.size() >= 2 && std::all_of(dims.begin(), dims.end()-2, [](int64_t d) { return d == 1; });
}
}  // namespace pir::static_tensor
