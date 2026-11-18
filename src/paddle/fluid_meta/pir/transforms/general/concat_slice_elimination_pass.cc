// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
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

bool PlainAttributes(Operation * op, bool slice) {
    for (const auto & item : op->attributes()) {
        const auto & name = item.first;
        if (name == "sym_shape_str" || name.rfind("spine.",0) == 0) continue;
        if (slice ? (name != "starts" && name != "ends" && name != "axes" && name != "strides") :
                    name != "axis") return false;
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

// Canonical imported Slice has one data operand and explicit normalized bounds.
// Do not reinterpret generic builder parameter operands or raw ONNX sentinels.
bool SliceRegion(Operation * slice, Dims * begin, Dims * end) {
    if (!IsNamed(slice,"pd_op.slice") || slice->num_operands() != 1 || slice->num_results() != 1 ||
        !PlainAttributes(slice,true)) return false;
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
        !PlainAttributes(concat,false)) return {};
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

bool Rewrite(Operation * slice, std::vector<Value> * outputs) {
    Dims begin, end;
    if (!SliceRegion(slice,&begin,&end)) return false;
    auto current = slice->operand_source(0);
    while ((current = ContainingOperand(current,&begin,&end))) {
        const auto shape = ValueDims(current);
        bool whole = true;
        for (size_t d = 0; d < shape.size(); ++d) whole &= begin[d] == 0 && end[d] == shape[d];
        if (!whole) continue;
        // The selected complete operand may itself be a shared/exported Concat.
        if (current.type() != slice->result(0).type()) return false;
        ReplaceValueAndOutputs(slice->result(0),current,outputs);
        slice->Erase();
        return true;
    }
    return false;
}

class ConcatSliceEliminationPass : public Pass {
  public:
    ConcatSliceEliminationPass() : Pass("concat_slice_elimination_pass",2) {}
    void Run(Operation * module) override {
        auto & block = module->dyn_cast<ModuleOp>().block();
        auto * outputs = Has(kGraphOutputsAttr) ? &Get<std::vector<Value>>(kGraphOutputsAttr) : nullptr;
        for (auto it = block.begin(); it != block.end();) {
            auto * op = &*it++;
            Rewrite(op,outputs);
        }
        // Producer liveness belongs to the existing output-aware DCE.
    }
};
}  // namespace
std::unique_ptr<Pass> CreateConcatSliceEliminationPass() { return std::make_unique<ConcatSliceEliminationPass>(); }
}  // namespace pir
