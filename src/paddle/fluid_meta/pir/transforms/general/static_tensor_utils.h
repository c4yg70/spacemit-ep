// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <limits>

#include "paddle/common/shape_expression.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/phi_meta/infermeta/infermeta.h"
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

inline bool Integers(Value value, const TensorDataContext * constants, Dims * result) {
    if (!value) return false;
    const auto type = AsTensorType(value);
    constexpr auto limit = ::common::shape_expr::kMaxElements;
    if (!type || type.dims().size() != 1 || type.dims()[0] < 0 || type.dims()[0] > static_cast<int64_t>(limit))
        return false;
    if (auto values = ::paddle::dialect::ReadAssignValueIntegers(value)) {
        *result = std::move(*values);
        return true;
    }
    return constants && constants->IsInitializer(value) && constants->ReadInt64(value, result, limit);
}

// A static result type alone is not evidence that a runtime shape is constant.
inline bool Reshape(Operation * op, const TensorDataContext * constants) {
    if (!IsNamed(op, "pd_op.reshape") || op->num_results() != 1 || op->num_operands() < 1) return false;
    const auto src_type = AsTensorType(op->operand_source(0)), dst_type = AsTensorType(op->result(0));
    if (!src_type || !dst_type || src_type.dims().size() < 0 || dst_type.dims().size() < 0) return false;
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
    const auto attr = op->attribute("allowzero");
    const auto allowzero = !attr ? std::optional<int64_t>{0} :
        attr.isa<BoolAttribute>() ? std::optional<int64_t>{attr.dyn_cast<BoolAttribute>().data()} : ReadIntegerAttr(attr);
    if (allowzero != 0 && allowzero != 1) return false;
    // These rewrites need positive geometry. A valid zero-sized view still
    // belongs to ordinary inference and is not proof for a view merge.
    int64_t count;
    if (!Product(input, &count) || !Product(output, &count)) return false;
    phi::MetaTensor source, inferred;
    source.set_dims(AsTensorType(op->operand_source(0)).dims());
    try {
        phi::ReshapeInferMeta(source, *target, &inferred, *allowzero != 0);
    } catch (const std::invalid_argument &) {
        return false;
    } catch (const std::overflow_error &) {
        return false;
    }
    return inferred.dims() == AsTensorType(op->result(0)).dims();
}

inline bool Permutation(Operation * op, Dims * perm) {
    if (!IsNamed(op, "pd_op.transpose") || op->num_operands() != 1 || op->num_results() != 1) return false;
    const auto src_type = AsTensorType(op->operand_source(0)), dst_type = AsTensorType(op->result(0));
    if (!src_type || !dst_type || src_type.dims().size() < 0 || dst_type.dims().size() < 0) return false;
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
                     const TensorDataContext * constants, Dims * sections) {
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
    if (sections->empty() && (split_attr || (split->num_operands() > 1 && split->operand_source(1)))) return false;
    phi::MetaTensor source;
    source.set_dims(AsTensorType(input).dims());
    std::vector<phi::TensorMeta> inferred(split->num_results());
    try {
        phi::SplitInferMeta(source, *sections, expected_axis, &inferred, split->HasAttribute("num_outputs"));
    } catch (const std::invalid_argument &) {
        return false;
    }
    sections->clear();
    for (uint32_t i = 0; i < split->num_results(); ++i) {
        const auto type = AsTensorType(split->result(i));
        if (!type || type.dims() != inferred[i].dims || type.dtype() != ValueDtype(input) ||
            type.dims()[expected_axis] <= 0) return false;
        sections->push_back(type.dims()[expected_axis]);
    }
    return true;
}

inline bool ColumnSections(Operation * split, const TensorDataContext * constants, Dims * sections) {
    if (!split || split->num_operands() < 1 || !split->operand_source(0)) return false;
    return Sections(split, static_cast<int64_t>(ValueDims(split->operand_source(0)).size())-1, constants, sections);
}

inline bool SingletonBatches(const Dims & dims) {
    return dims.size() >= 2 && std::all_of(dims.begin(), dims.end()-2, [](int64_t d) { return d == 1; });
}
}  // namespace pir::static_tensor
