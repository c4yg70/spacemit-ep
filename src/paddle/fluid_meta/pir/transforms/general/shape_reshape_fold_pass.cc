// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/shape_reshape_fold_pass.h"

#include <cstring>
#include <vector>

#include "paddle/common/ddim.h"
#include "paddle/common/slice_geometry.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
namespace {

struct ShapeDimTerm {
    bool    is_const{ false };
    int64_t value{ 0 };
    Value   source;
    int64_t axis{ -1 };
};

bool EvalShapeVector(Value value, const QuantizationContext * constants, std::vector<ShapeDimTerm> & out,
                     int depth = 0);

bool ReadScalarInt(Value value, const QuantizationContext * constants, int64_t * out) {
    if (!constants || !constants->IsInitializer(value)) return false;
    const auto * bytes = constants->Find(value);
    const auto   dtype = ValueDtype(value);
    const auto   dims  = ValueDims(value);
    if (!bytes || (!dims.empty() && dims != std::vector<int64_t>{ 1 })) return false;
    if (dtype.isa<Int64Type>() && bytes->size() == sizeof(int64_t)) {
        std::memcpy(out, bytes->data(), sizeof(int64_t));
        return true;
    }
    if (dtype.isa<Int32Type>() && bytes->size() == sizeof(int32_t)) {
        int32_t small = 0;
        std::memcpy(&small, bytes->data(), sizeof(int32_t));
        *out = small;
        return true;
    }
    return false;
}

bool EvalShapeScalar(Value value, const QuantizationContext * constants, ShapeDimTerm & out, int depth) {
    if (!value || depth > 16 || !ValueDtype(value).isa<Int64Type>()) return false;
    const auto dims = ValueDims(value);
    if (!dims.empty()) return false;
    int64_t const_val = 0;
    if (ReadScalarInt(value, constants, &const_val)) {
        out = { true, const_val, {}, -1 };
        return true;
    }
    auto * op = value.defining_op();
    if (!op || op->name() != "pd_op.gather" || op->num_operands() != 2 || !op->operand_source(0) ||
        !op->operand_source(1)) {
        return false;
    }
    const auto scalar = op->attribute("index_is_scalar").dyn_cast<BoolAttribute>();
    if (!scalar || !scalar.data()) return false;
    const int64_t axis = IntAttr(op, "axis", 0);
    if (axis != 0 && axis != -1) return false;
    std::vector<ShapeDimTerm> base;
    if (!EvalShapeVector(op->operand_source(0), constants, base, depth + 1)) return false;
    int64_t idx = 0;
    if (!ReadScalarInt(op->operand_source(1), constants, &idx)) return false;
    const auto len = static_cast<int64_t>(base.size());
    if (idx < 0) idx += len;
    if (idx < 0 || idx >= len) return false;
    out = base[static_cast<size_t>(idx)];
    return true;
}

bool EvalShapeVector(Value value, const QuantizationContext * constants, std::vector<ShapeDimTerm> & out, int depth) {
    if (!value || depth > 16 || !ValueDtype(value).isa<Int64Type>()) return false;
    const auto dims = ValueDims(value);
    if (dims.size() != 1 || dims[0] < 0) return false;

    if (constants && constants->IsInitializer(value)) {
        const auto * bytes = constants->Find(value);
        if (!bytes || bytes->size() != static_cast<size_t>(dims[0]) * sizeof(int64_t)) return false;
        for (int64_t i = 0; i < dims[0]; ++i) {
            int64_t v = 0;
            std::memcpy(&v, bytes->data() + static_cast<size_t>(i) * sizeof(int64_t), sizeof(v));
            out.push_back({ true, v, {}, -1 });
        }
        return true;
    }

    auto * op = value.defining_op();
    if (!op) return false;
    const auto & name = op->name();
    if (name == "pd_op.shape64" && op->num_operands() == 1 && op->operand_source(0)) {
        const auto src      = op->operand_source(0);
        const auto src_dims = ValueDims(src);
        for (size_t axis = 0; axis < src_dims.size(); ++axis) {
            if (src_dims[axis] >= 0) {
                out.push_back({ true, src_dims[axis], {}, -1 });
            } else {
                out.push_back({ false, 0, src, static_cast<int64_t>(axis) });
            }
        }
        return true;
    }
    if (name == "pd_op.concat" && op->num_operands() > 0) {
        const int64_t axis = IntAttr(op, "axis", 0);
        if (axis != 0 && axis != -1) return false;
        for (uint32_t i = 0; i < op->num_operands(); ++i) {
            if (!EvalShapeVector(op->operand_source(i), constants, out, depth + 1)) return false;
        }
        return true;
    }
    if (name == "pd_op.slice" && op->num_operands() == 1 && op->operand_source(0)) {
        std::vector<ShapeDimTerm> base;
        if (!EvalShapeVector(op->operand_source(0), constants, base, depth + 1)) return false;
        const auto starts  = IntArrayAttr(op, "starts");
        const auto ends    = IntArrayAttr(op, "ends");
        const auto axes    = IntArrayAttr(op, "axes");
        auto       strides = IntArrayAttr(op, "strides");
        if (strides.empty()) strides = { 1 };
        if (starts.size() != 1 || ends.size() != 1 || axes.size() != 1 || strides.size() != 1 ||
            (axes[0] != 0 && axes[0] != -1) || strides[0] == 0) {
            return false;
        }
        const auto range = ::common::NormalizeSliceRange(static_cast<int64_t>(base.size()), starts[0], ends[0],
                                                         strides[0]);
        for (int64_t k = 0; k < range.size; ++k) {
            out.push_back(base[static_cast<size_t>(range.start + k * strides[0])]);
        }
        return true;
    }
    if (name == "pd_op.gather" && op->num_operands() == 2 && op->operand_source(0) && op->operand_source(1)) {
        const int64_t axis = IntAttr(op, "axis", 0);
        if (axis != 0 && axis != -1) return false;
        std::vector<ShapeDimTerm> base;
        if (!EvalShapeVector(op->operand_source(0), constants, base, depth + 1)) return false;
        const auto idx_val = op->operand_source(1);
        if (!constants || !constants->IsInitializer(idx_val)) return false;
        const auto * bytes = constants->Find(idx_val);
        const auto   dtype = ValueDtype(idx_val);
        const auto   idims = ValueDims(idx_val);
        if (!bytes || idims.size() != 1 || idims[0] < 0 || (!dtype.isa<Int64Type>() && !dtype.isa<Int32Type>())) {
            return false;
        }
        const size_t width = dtype.isa<Int64Type>() ? sizeof(int64_t) : sizeof(int32_t);
        if (bytes->size() != static_cast<size_t>(idims[0]) * width) return false;
        const auto len = static_cast<int64_t>(base.size());
        for (int64_t i = 0; i < idims[0]; ++i) {
            int64_t idx = 0;
            if (width == sizeof(int64_t)) {
                std::memcpy(&idx, bytes->data() + static_cast<size_t>(i) * width, width);
            } else {
                int32_t small = 0;
                std::memcpy(&small, bytes->data() + static_cast<size_t>(i) * width, width);
                idx = small;
            }
            if (idx < 0) idx += len;
            if (idx < 0 || idx >= len) return false;
            out.push_back(base[static_cast<size_t>(idx)]);
        }
        return true;
    }
    if (name == "pd_op.unsqueeze" && op->num_operands() >= 1 && op->operand_source(0)) {
        const auto axes = IntArrayAttr(op, "axis");
        if (axes.size() != 1 || (axes[0] != 0 && axes[0] != -1)) return false;
        ShapeDimTerm term;
        if (!EvalShapeScalar(op->operand_source(0), constants, term, depth + 1)) return false;
        out.push_back(term);
        return true;
    }
    return false;
}

std::pair<Value, int64_t> CanonicalizeDimSource(Value value, int64_t axis, int depth = 0) {
    while (value && depth++ < 8) {
        auto * op = value.defining_op();
        if (!op || !IsNamed(op, "pd_op.transpose") || op->num_operands() != 1 || !op->operand_source(0)) {
            break;
        }
        const auto perm = IntArrayAttr(op, "perm");
        if (axis < 0 || static_cast<size_t>(axis) >= perm.size()) {
            break;
        }
        axis  = perm[static_cast<size_t>(axis)];
        value = op->operand_source(0);
    }
    return { value, axis };
}

bool TryFoldReshape(Operation * op, Block & block, const QuantizationContext * constants,
                    std::vector<Value> * outputs) {
    if (!IsNamed(op, "pd_op.reshape") || op->HasAttribute("shape") || op->num_operands() != 2 ||
        !op->operand_source(0) || !op->operand_source(1) || op->num_results() != 1) {
        return false;
    }
    const auto data      = op->operand_source(0);
    const auto data_dims = ValueDims(data);
    const auto allow_attr = op->attribute("allowzero");
    const bool allowzero = allow_attr &&
                           (allow_attr.isa<BoolAttribute>() ? allow_attr.dyn_cast<BoolAttribute>().data() :
                                                              IntAttr(op, "allowzero", 0) != 0);

    std::vector<ShapeDimTerm> terms;
    if (!EvalShapeVector(op->operand_source(1), constants, terms) || terms.size() > ::common::DDim::kMaxRank) {
        return false;
    }

    std::vector<int64_t> shape;
    shape.reserve(terms.size());
    int infer_count = 0;
    for (size_t i = 0; i < terms.size(); ++i) {
        if (terms[i].is_const) {
            const int64_t v = terms[i].value;
            if (v < -1) return false;
            if (v == -1 && ++infer_count > 1) return false;
            if (v == 0 && !allowzero && (i >= data_dims.size() || data_dims[i] != 0)) return false;
            shape.push_back(v);
        } else {
            if (allowzero || i >= data_dims.size()) {
                return false;
            }
            const auto lhs = CanonicalizeDimSource(terms[i].source, terms[i].axis);
            const auto rhs = CanonicalizeDimSource(data, static_cast<int64_t>(i));
            if (lhs != rhs) {
                return false;
            }
            shape.push_back(0);
        }
    }

    auto * ctx = op->ir_context();
    std::vector<Attribute> dim_attrs;
    dim_attrs.reserve(shape.size());
    for (int64_t d : shape) dim_attrs.push_back(Int64Attribute::get(ctx, d));

    AttributeMap attrs = op->attributes();
    attrs["shape"]     = ArrayAttribute::get(ctx, dim_attrs);
    attrs.erase("sym_shape_str");

    Type       result_type = op->result(0).type();
    const auto inferred    = paddle::dialect::InferMetaForOp("pd_op.reshape", { data }, attrs);
    if (inferred.size() == 1 && inferred[0]) {
        result_type = inferred[0];
    }

    auto * replacement = CreateOpBefore(op, block, "pd_op.reshape", { data }, attrs, result_type);
    ReplaceValueAndOutputs(op->result(0), replacement->result(0), outputs);
    op->Erase();
    return true;
}

void PropagateBlockMeta(Block & block) {
    for (auto & op : block) {
        auto interface = op.dyn_cast<paddle::dialect::InferMetaInterface>();
        if (!interface) continue;
        AttributeMap attrs = op.attributes();
        const auto   types = interface.InferMeta(op.operands_source(), &attrs);
        for (uint32_t i = 0; i < op.num_results() && i < types.size(); ++i) {
            if (types[i]) op.result(i).set_type(types[i]);
        }
    }
}

class ShapeReshapeFoldPass : public Pass {
  public:
    ShapeReshapeFoldPass() : Pass("shape_reshape_fold_pass", 1) {}
    void Run(Operation * module) override {
        auto &       block     = module->dyn_cast<ModuleOp>().block();
        auto *       outputs   = Has(kGraphOutputsAttr) ? &Get<std::vector<Value>>(kGraphOutputsAttr) : nullptr;
        const auto * constants = Has(kQuantizationContextAttr) ? &Get<QuantizationContext>(kQuantizationContextAttr) :
                                                                 nullptr;
        bool changed = false;
        for (auto it = block.begin(); it != block.end();) {
            auto * op = &*it++;
            if (TryFoldReshape(op, block, constants, outputs)) {
                changed = true;
            }
        }
        if (changed) {
            PropagateBlockMeta(block);
        }
    }
};

}  // namespace

std::unique_ptr<::pir::Pass> CreateShapeReshapeFoldPass() {
    return std::make_unique<ShapeReshapeFoldPass>();
}

}  // namespace pir

REGISTER_IR_PASS(shape_reshape_fold_pass, pir::ShapeReshapeFoldPass);
