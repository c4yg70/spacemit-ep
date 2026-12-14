// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/concat_slice_elimination_pass.h"

#include <limits>

#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace pir {
namespace {
using Dims = std::vector<int64_t>;

bool Tensor(Value value, Dims * shape) {
    if (!value || !value.type().isa<DenseTensorType>()) return false;
    *shape = ValueDims(value);
    int64_t count;
    return !shape->empty() && static_tensor::Product(*shape,&count);
}

bool SameMetadata(Value a, Value b) {
    const auto x = a.type().cast<DenseTensorType>(), y = b.type().cast<DenseTensorType>();
    return x.dtype() == y.dtype() && x.data_layout() == y.data_layout() &&
           x.lod() == y.lod() && x.offset() == y.offset();
}

enum class ViewKind { kConcat, kSlice, kSplit };

bool PlainAttributes(Operation * op, ViewKind kind) {
    for (const auto & item : op->attributes()) {
        const auto & name = item.first;
        if (name == "sym_shape_str" || name.rfind("spine.", 0) == 0) continue;
        switch (kind) {
            case ViewKind::kSlice:
                if (name != "starts" && name != "ends" && name != "axes" && name != "strides") return false;
                break;
            case ViewKind::kConcat:
                if (name != "axis") return false;
                break;
            case ViewKind::kSplit:
                if (name != "axis" && name != "split" && name != "sections" && name != "num" &&
                    name != "num_outputs") {
                    return false;
                }
                break;
        }
    }
    return true;
}

bool IntegerArray(Operation * op, const char * name, Dims * values) {
    const auto attr = op->attribute(name).dyn_cast<ArrayAttribute>();
    if (!attr) return false;
    for (size_t i = 0; i < attr.size(); ++i) {
        const auto value = attr.at(i).dyn_cast<Int64Attribute>();
        if (!value) return false;
        values->push_back(value.data());
    }
    return true;
}

bool Axis(int64_t * axis, size_t rank) {
    const auto r = static_cast<int64_t>(rank);
    if (*axis < -r || *axis >= r) return false;
    if (*axis < 0) *axis += r;
    return true;
}

// Validate a canonical single-input Split and return its normalized axis and
// per-result section sizes. Rejects runtime section operands, conflicting
// section attributes, and mismatched declared result metadata.
bool SplitSpec(Operation * split, int64_t * axis_out, Dims * sections) {
    if (!IsNamed(split, "pd_op.split") || split->num_operands() != 1 || split->num_results() == 0 ||
        !PlainAttributes(split, ViewKind::kSplit)) {
        return false;
    }
    const auto input = split->operand_source(0);
    Dims       shape;
    if (!Tensor(input, &shape)) return false;

    int64_t axis = 0;
    if (const auto attr = split->attribute("axis")) {
        const auto integer = ReadIntegerAttr(attr);
        if (!integer) return false;
        axis = *integer;
    }
    if (!Axis(&axis, shape.size())) return false;

    const auto split_attr       = split->attribute("split");
    const auto sections_attr    = split->attribute("sections");
    const auto num_attr         = split->attribute("num");
    const auto num_outputs_attr = split->attribute("num_outputs");
    if ((split_attr || sections_attr) && (num_attr || num_outputs_attr)) return false;
    if (num_attr && num_outputs_attr) return false;

    sections->clear();
    const auto count = static_cast<int64_t>(split->num_results());
    if (split_attr || sections_attr) {
        std::optional<Dims> split_values;
        if (split_attr) {
            split_values = ReadIntegerArrayAttr(split_attr);
            if (!split_values || split_values->size() != split->num_results()) return false;
        }
        std::optional<Dims> sections_values;
        if (sections_attr) {
            sections_values = ReadIntegerArrayAttr(sections_attr);
            if (!sections_values || sections_values->size() != split->num_results()) return false;
        }
        if (split_values && sections_values && *split_values != *sections_values) return false;
        *sections = split_values ? std::move(*split_values) : std::move(*sections_values);
    } else if (num_outputs_attr) {
        const auto declared = ReadIntegerAttr(num_outputs_attr);
        if (!declared || *declared != count) return false;
        const int64_t chunk = (shape[axis] + count - 1) / count;
        int64_t       rem   = shape[axis];
        for (int64_t i = 0; i < count; ++i) {
            const int64_t part = std::min(chunk, rem);
            if (part <= 0) return false;
            sections->push_back(part);
            rem -= part;
        }
        if (rem != 0) return false;
    } else {
        if (num_attr) {
            const auto declared = ReadIntegerAttr(num_attr);
            if (!declared || *declared != count) return false;
        }
        if (shape[axis] % count != 0) return false;
        sections->assign(split->num_results(), shape[axis] / count);
    }

    int64_t offset = 0;
    for (uint32_t i = 0; i < split->num_results(); ++i) {
        const auto res = split->result(i);
        Dims       res_shape;
        if (!Tensor(res, &res_shape) || res_shape.size() != shape.size() || !SameMetadata(input, res)) return false;
        const int64_t part = (*sections)[i];
        if (part <= 0 || part > shape[axis] - offset) return false;
        for (size_t d = 0; d < shape.size(); ++d) {
            const int64_t expected = static_cast<int64_t>(d) == axis ? part : shape[d];
            if (res_shape[d] != expected) return false;
        }
        offset += part;
    }
    if (offset != shape[axis]) return false;
    *axis_out = axis;
    return true;
}

// Canonical imported Slice has one data operand and explicit normalized bounds.
// Do not reinterpret generic builder parameter operands or raw ONNX sentinels.
bool SliceRegion(Operation * slice, Dims * begin, Dims * end) {
    if (!IsNamed(slice,"pd_op.slice") || slice->num_operands() != 1 || slice->num_results() != 1 ||
        !PlainAttributes(slice, ViewKind::kSlice)) return false;
    const auto input = slice->operand_source(0), output = slice->result(0);
    Dims shape, result;
    if (!Tensor(input,&shape) || !Tensor(output,&result) || shape.size() != result.size() ||
        !SameMetadata(input,output)) return false;
    Dims starts, ends, axes, strides;
    if (!IntegerArray(slice,"starts",&starts) || !IntegerArray(slice,"ends",&ends) ||
        !IntegerArray(slice,"axes",&axes) || !IntegerArray(slice,"strides",&strides) ||
        starts.size() != axes.size() || ends.size() != axes.size() || strides.size() != axes.size()) return false;
    begin->assign(shape.size(),0);
    *end = shape;
    std::vector<bool> seen(shape.size());
    for (size_t i = 0; i < axes.size(); ++i) {
        auto axis = axes[i];
        if (!Axis(&axis,shape.size()) || seen[axis] || strides[i] != 1 ||
            starts[i] < 0 || starts[i] >= ends[i] || ends[i] > shape[axis]) return false;
        seen[axis] = true;
        (*begin)[axis] = starts[i];
        (*end)[axis] = ends[i];
    }
    for (size_t i = 0; i < shape.size(); ++i) if ((*end)[i]-(*begin)[i] != result[i]) return false;
    return true;
}

// Validate the whole Concat, including unselected operands, before translating
// the region into one containing operand. Offsets are checked before addition.
Value ContainingOperand(Value value, Dims * begin, Dims * end) {
    auto * concat = value.defining_op();
    if (!IsNamed(concat,"pd_op.concat") || concat->num_results() != 1 || concat->num_operands() == 0 ||
        !PlainAttributes(concat, ViewKind::kConcat)) return {};
    Dims output_shape;
    if (!Tensor(value,&output_shape) || output_shape.size() != begin->size()) return {};
    const auto attr = concat->attribute("axis").dyn_cast<Int64Attribute>();
    if (!attr) return {};
    auto axis = attr.data();
    if (!Axis(&axis,output_shape.size())) return {};
    int64_t offset = 0, selected_offset = 0;
    Value selected;
    for (auto operand : concat->operands_source()) {
        Dims shape;
        if (!Tensor(operand,&shape) || shape.size() != output_shape.size() || !SameMetadata(operand,value)) return {};
        for (size_t d = 0; d < shape.size(); ++d) if (static_cast<int64_t>(d) != axis && shape[d] != output_shape[d]) return {};
        if (shape[axis] > std::numeric_limits<int64_t>::max()-offset) return {};
        const auto limit = offset+shape[axis];
        if ((*begin)[axis] >= offset && (*end)[axis] <= limit) {
            selected = operand;
            selected_offset = offset;
        }
        offset = limit;
    }
    if (offset != output_shape[axis] || !selected) return {};
    (*begin)[axis] -= selected_offset;
    (*end)[axis] -= selected_offset;
    return selected;
}

// Resolve a sub-region [begin, end) of `source` through one or more nested
// Concats to a single complete operand of matching type.
Value ResolveWholeConcatOperand(Value source, Dims begin, Dims end, Type expected_type) {
    auto current = source;
    while ((current = ContainingOperand(current, &begin, &end))) {
        const auto shape = ValueDims(current);
        bool       whole = true;
        for (size_t d = 0; d < shape.size(); ++d) {
            whole &= begin[d] == 0 && end[d] == shape[d];
        }
        if (!whole) continue;
        return current.type() == expected_type ? current : Value{};
    }
    return {};
}

bool RewriteSlice(Operation * slice, std::vector<Value> * outputs) {
    Dims begin, end;
    if (!SliceRegion(slice, &begin, &end)) return false;
    const auto replacement =
        ResolveWholeConcatOperand(slice->operand_source(0), std::move(begin), std::move(end), slice->result(0).type());
    if (!replacement) return false;
    // The selected complete operand may itself be a shared/exported Concat.
    ReplaceValueAndOutputs(slice->result(0), replacement, outputs);
    slice->Erase();
    return true;
}

// Inverse rule: Concat(Split(X, axis=a), axis=a) -> X when all split results
// appear in exact order along the same axis and reconstruct the whole tensor.
bool RewriteConcatOfSplit(Operation * concat, std::vector<Value> * outputs) {
    if (!IsNamed(concat, "pd_op.concat") || concat->num_results() != 1 || concat->num_operands() == 0 ||
        !PlainAttributes(concat, ViewKind::kConcat)) {
        return false;
    }
    Dims out_shape;
    if (!Tensor(concat->result(0), &out_shape)) return false;
    const auto axis_attr = concat->attribute("axis").dyn_cast<Int64Attribute>();
    if (!axis_attr) return false;
    int64_t axis = axis_attr.data();
    if (!Axis(&axis, out_shape.size())) return false;

    const auto first = concat->operand_source(0);
    auto *     split = first ? first.defining_op() : nullptr;
    int64_t    split_axis = 0;
    Dims       sections;
    if (!SplitSpec(split, &split_axis, &sections) || split_axis != axis ||
        split->num_results() != concat->num_operands()) {
        return false;
    }
    for (uint32_t i = 0; i < concat->num_operands(); ++i) {
        if (concat->operand_source(i) != split->result(i)) return false;
    }
    const auto source = split->operand_source(0);
    if (source.type() != concat->result(0).type()) return false;
    ReplaceValueAndOutputs(concat->result(0), source, outputs);
    concat->Erase();
    return true;
}

// Inverse rule: Split(Concat(A0, A1, ..., axis=a), axis=a) -> (A0, A1, ...)
// when every split result selects a complete operand through one or more
// nested Concats.
bool RewriteSplitOfConcat(Operation * split, std::vector<Value> * outputs) {
    int64_t axis = 0;
    Dims    sections;
    if (!SplitSpec(split, &axis, &sections)) return false;

    const auto         source = split->operand_source(0);
    const Dims         shape  = ValueDims(source);
    std::vector<Value> replacements;
    replacements.reserve(split->num_results());

    int64_t offset = 0;
    for (uint32_t i = 0; i < split->num_results(); ++i) {
        Dims begin(shape.size(), 0);
        Dims end = shape;
        begin[axis] = offset;
        end[axis]   = offset + sections[i];
        offset += sections[i];
        const auto found = ResolveWholeConcatOperand(source, std::move(begin), std::move(end), split->result(i).type());
        if (!found) return false;
        replacements.push_back(found);
    }

    for (uint32_t i = 0; i < split->num_results(); ++i) {
        ReplaceValueAndOutputs(split->result(i), replacements[i], outputs);
    }
    split->Erase();
    return true;
}

class ConcatSliceEliminationPass : public Pass {
  public:
    ConcatSliceEliminationPass() : Pass("concat_slice_elimination_pass",2) {}
    void Run(Operation * module) override {
        auto & block = module->dyn_cast<ModuleOp>().block();
        auto * outputs = ::pir::GraphOutputs(*this);
        bool   changed = true;
        while (changed) {
            changed = false;
            for (auto it = block.begin(); it != block.end();) {
                auto * op = &*it++;
                changed |= RewriteSlice(op, outputs) || RewriteConcatOfSplit(op, outputs) ||
                           RewriteSplitOfConcat(op, outputs);
            }
        }
        // Producer liveness belongs to the existing output-aware DCE.
    }
};
}  // namespace
std::unique_ptr<Pass> CreateConcatSliceEliminationPass() { return std::make_unique<ConcatSliceEliminationPass>(); }
}  // namespace pir
