// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Shared matcher/safety helpers for gated activation fusion passes
// (GeGLUFusionPass, SwiGLUFusionPass).

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "paddle/common/slice_geometry.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"

namespace pir::glu_detail {

using Dims = std::vector<int64_t>;

inline bool IsFloatOrHalf(Type dtype) {
    return dtype.isa<Float32Type>() || dtype.isa<Float16Type>();
}

inline bool SameMetadata(DenseTensorType a, DenseTensorType b) {
    return a.dtype() == b.dtype() && a.data_layout() == b.data_layout() && a.lod() == b.lod() &&
           a.offset() == b.offset();
}

inline bool IsGraphOutput(const std::vector<Value> * outputs, Value value) {
    if (outputs == nullptr) {
        return false;
    }
    for (const auto & output : *outputs) {
        if (output == value) {
            return true;
        }
    }
    return false;
}

inline bool IntermediateIsPrivate(Value value, const std::vector<Value> * outputs) {
    return value && value.HasOneUse() && !IsGraphOutput(outputs, value);
}

inline bool IsNonSemanticAttr(const std::string & name) {
    return name == "sym_shape_str" || name == "source_name" || name == "source_domain" || name == "source_opset" ||
           name.rfind("spine.", 0) == 0;
}

inline bool IsIgnoredAttr(const std::string & name, const Attribute & attr) {
    if (IsNonSemanticAttr(name)) {
        return true;
    }
    if (name == "precision") {
        const auto str = attr.dyn_cast<StrAttribute>();
        return str && str.AsString() == "float";
    }
    return false;
}

inline bool PlainFloatOpAttributes(const Operation * op) {
    for (const auto & [name, attr] : op->attributes()) {
        if (!IsIgnoredAttr(name, attr)) {
            return false;
        }
    }
    return true;
}

inline std::optional<uint32_t> ResultIndexOf(const Operation * op, Value value) {
    for (uint32_t i = 0; i < op->num_results(); ++i) {
        if (op->result(i) == value) {
            return i;
        }
    }
    return std::nullopt;
}

inline bool PlainSliceAttributes(const Operation * op) {
    for (const auto & item : op->attributes()) {
        const auto & name = item.first;
        if (IsNonSemanticAttr(name)) {
            continue;
        }
        if (name != "starts" && name != "ends" && name != "axes" && name != "strides") {
            return false;
        }
    }
    return true;
}

inline bool SameSplitEqualSections(Value x, Value gate) {
    auto * op = x.defining_op();
    if (op == nullptr || op != gate.defining_op() || !IsNamed(op, "pd_op.split")) {
        return false;
    }
    const auto xi = ResultIndexOf(op, x);
    const auto gi = ResultIndexOf(op, gate);
    if (!xi || !gi) {
        return false;
    }
    if (*xi == *gi) {
        return true;
    }
    // A runtime section tensor operand cannot guarantee equal output lengths.
    if (op->num_operands() != 1) {
        return false;
    }
    const bool has_split           = op->HasAttribute("split");
    const bool has_sections        = op->HasAttribute("sections");
    const bool has_num             = op->HasAttribute("num");
    const bool has_num_outputs     = op->HasAttribute("num_outputs");
    const bool has_num_or_sections = op->HasAttribute("num_or_sections");
    // Reject ambiguous or conflicting split specifications (including ONNX
    // ceil-split `num_outputs`, where the final section may be shorter).
    const int spec_count = (has_split ? 1 : 0) + (has_sections ? 1 : 0) + (has_num ? 1 : 0) +
                           (has_num_outputs ? 1 : 0) + (has_num_or_sections ? 1 : 0);
    if (spec_count != 1 || has_num_outputs) {
        return false;
    }
    if (has_split || has_sections) {
        const auto sections = ReadIntegerArrayAttr(op->attribute(has_split ? "split" : "sections"));
        if (!sections || sections->size() != op->num_results()) {
            return false;
        }
        const int64_t sx = (*sections)[*xi];
        const int64_t sg = (*sections)[*gi];
        return sx > 0 && sx == sg;
    }
    // Equal-parts split: require a scalar integer matching the result count.
    const auto parts = ReadIntegerAttr(op->attribute(has_num ? "num" : "num_or_sections"));
    return parts && *parts == static_cast<int64_t>(op->num_results());
}

struct SimpleSliceInfo {
    Value   source;
    int64_t axis   = 0;
    int64_t length = 0;
};

inline std::optional<SimpleSliceInfo> ExtractSimpleSlice(Value value) {
    auto * op = value.defining_op();
    if (!IsNamed(op, "pd_op.slice") || op->num_operands() != 1 || op->num_results() != 1 || !PlainSliceAttributes(op)) {
        return std::nullopt;
    }
    const Value source   = op->operand_source(0);
    const auto  src_type = source ? source.type().dyn_cast<DenseTensorType>() : DenseTensorType{};
    if (!src_type || src_type.dims().size() <= 0) {
        return std::nullopt;
    }
    const auto starts = ReadIntegerArrayAttr(op->attribute("starts"));
    const auto ends   = ReadIntegerArrayAttr(op->attribute("ends"));
    const auto axes   = ReadIntegerArrayAttr(op->attribute("axes"));
    if (!starts || !ends || !axes || starts->size() != 1 || ends->size() != 1 || axes->size() != 1) {
        return std::nullopt;
    }
    if (op->HasAttribute("strides")) {
        const auto strides = ReadIntegerArrayAttr(op->attribute("strides"));
        if (!strides || strides->size() != 1 || (*strides)[0] != 1) {
            return std::nullopt;
        }
    }
    const Dims src_dims = ::common::vectorize<int64_t>(src_type.dims());
    const auto rank     = static_cast<int64_t>(src_dims.size());
    int64_t    axis     = (*axes)[0];
    if (axis < -rank || axis >= rank) {
        return std::nullopt;
    }
    if (axis < 0) {
        axis += rank;
    }
    const int64_t extent = src_dims[static_cast<size_t>(axis)];
    if (extent <= 0) {
        return std::nullopt;
    }
    const auto range = ::common::NormalizeSliceRange(extent, (*starts)[0], (*ends)[0], 1);
    if (range.size <= 0) {
        return std::nullopt;
    }
    return SimpleSliceInfo{ source, axis, range.size };
}

inline bool SameShapeProven(Value                       x,
                            Value                       gate,
                            const Dims &                x_dims,
                            const Dims &                gate_dims,
                            ShapeConstraintIRAnalysis * shape_analysis) {
    if (x_dims.size() != gate_dims.size()) {
        return false;
    }
    bool all_static_equal = true;
    for (size_t i = 0; i < x_dims.size(); ++i) {
        if (x_dims[i] >= 0 && gate_dims[i] >= 0) {
            if (x_dims[i] != gate_dims[i]) {
                return false;
            }
        } else {
            all_static_equal = false;
        }
    }
    if (x == gate || all_static_equal) {
        return true;
    }
    if (shape_analysis != nullptr) {
        const auto * xs = shape_analysis->TryGetShapeOrDataForValue(x);
        const auto * gs = shape_analysis->TryGetShapeOrDataForValue(gate);
        if (xs != nullptr && gs != nullptr && xs->isa<symbol::TensorShapeOrDataDimExprs>() &&
            gs->isa<symbol::TensorShapeOrDataDimExprs>() && xs->shape().size() == gs->shape().size() &&
            xs->shape().size() == x_dims.size()) {
            bool equal = true;
            for (size_t i = 0; i < xs->shape().size(); ++i) {
                if (!shape_analysis->IsEqual(xs->shape()[i], gs->shape()[i])) {
                    equal = false;
                    break;
                }
            }
            if (equal) {
                return true;
            }
        }
    }
    if (SameSplitEqualSections(x, gate)) {
        return true;
    }
    const auto sx = ExtractSimpleSlice(x);
    const auto sg = ExtractSimpleSlice(gate);
    if (sx && sg && sx->source == sg->source && sx->axis == sg->axis && sx->length == sg->length) {
        return true;
    }
    return false;
}

inline bool StaticDimsConsistent(const Dims & a, const Dims & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] >= 0 && b[i] >= 0 && a[i] != b[i]) {
            return false;
        }
    }
    return true;
}

// Match `pd_op.multiply(unary_op(x), gate)` (or commuted operand order) where
// `unary_op` is a private non-quantized activation in the same block and `x` /
// `gate` are proven to have identical FP32/FP16 shapes, replacing both ops with
// `fused_op(x, gate)`.
template <typename AttrExtractor>
bool TryFuseGatedActivation(Operation *                 mul,
                            Block &                     block,
                            std::vector<Value> *        outputs,
                            ShapeConstraintIRAnalysis * shape_analysis,
                            const char *                unary_op_name,
                            const char *                fused_op_name,
                            AttrExtractor &&            extract_attrs) {
    if (!IsNamed(mul, "pd_op.multiply") || mul->num_operands() != 2 || mul->num_results() != 1 ||
        !PlainFloatOpAttributes(mul)) {
        return false;
    }
    const Value mul_out  = mul->result(0);
    const auto  mul_type = mul_out ? mul_out.type().dyn_cast<DenseTensorType>() : DenseTensorType{};
    if (!mul_type || mul_type.dims().size() < 0 || !IsFloatOrHalf(mul_type.dtype())) {
        return false;
    }
    const Dims mul_dims = ::common::vectorize<int64_t>(mul_type.dims());

    for (int attempt = 0; attempt < 2; ++attempt) {
        const Value act_val = mul->operand_source(attempt);
        const Value gate    = mul->operand_source(1 - attempt);
        if (!act_val || !gate) {
            continue;
        }
        auto * act = act_val.defining_op();
        if (!IsNamed(act, unary_op_name) || act->GetParent() != &block || act->num_operands() != 1 ||
            act->num_results() != 1) {
            continue;
        }
        if (!IntermediateIsPrivate(act_val, outputs)) {
            continue;
        }
        const auto fused_attrs = extract_attrs(act);
        if (!fused_attrs) {
            continue;
        }
        const Value x = act->operand_source(0);
        if (!x) {
            continue;
        }
        const auto x_type    = x.type().dyn_cast<DenseTensorType>();
        const auto gate_type = gate.type().dyn_cast<DenseTensorType>();
        const auto act_type  = act_val.type().dyn_cast<DenseTensorType>();
        if (!x_type || !gate_type || !act_type || x_type.dims().size() < 0 || gate_type.dims().size() < 0 ||
            act_type.dims().size() < 0 || !SameMetadata(x_type, mul_type) || !SameMetadata(gate_type, mul_type) ||
            !SameMetadata(act_type, mul_type)) {
            continue;
        }
        const Dims x_dims    = ::common::vectorize<int64_t>(x_type.dims());
        const Dims gate_dims = ::common::vectorize<int64_t>(gate_type.dims());
        const Dims act_dims  = ::common::vectorize<int64_t>(act_type.dims());
        if (!StaticDimsConsistent(x_dims, act_dims) || !StaticDimsConsistent(x_dims, mul_dims) ||
            !StaticDimsConsistent(gate_dims, mul_dims) ||
            !SameShapeProven(x, gate, x_dims, gate_dims, shape_analysis)) {
            continue;
        }

        Dims out_dims = mul_dims;
        for (size_t i = 0; i < out_dims.size(); ++i) {
            if (out_dims[i] < 0) {
                out_dims[i] = x_dims[i] >= 0 ? x_dims[i] : gate_dims[i];
            }
        }
        const auto out_type = DenseTensorType::get(mul->ir_context(), mul_type.dtype(), ::common::make_ddim(out_dims),
                                                   mul_type.data_layout(), mul_type.lod(), mul_type.offset());
        auto *     fused    = CreateOpBefore(mul, block, fused_op_name, { x, gate }, *fused_attrs, out_type);
        if (fused == nullptr) {
            return false;
        }
        if (shape_analysis != nullptr) {
            shape_analysis->ShareShapeOrData(mul_out, fused->result(0));
        }
        ReplaceValueAndOutputs(mul_out, fused->result(0), outputs);
        mul->Erase();
        if (act->use_empty() && act->GetParent() != nullptr) {
            act->Erase();
        }
        return true;
    }
    return false;
}

}  // namespace pir::glu_detail
