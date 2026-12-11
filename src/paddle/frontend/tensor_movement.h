// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/common/ddim.h"
#include "paddle/common/pad_geometry.h"
#include "paddle/common/slice_geometry.h"
#include "paddle/common/tile_geometry.h"
#include "paddle/frontend/utils.h"

namespace onnxruntime::spacemit {

inline bool SupportsTensorMovement(const ::spacemit::framework::SpineNode & node) {
    const auto & domain = node.OpDomain();
    if ((!domain.empty() && domain != "ai.onnx" && domain != "com.ms.internal.nhwc") ||
        node.InputCount() == 0 || !node.InputPtr(0) || node.OutputCount() != 1 || !node.OutputPtr(0) ||
        !HasKnownLogicalRank(node.Input(0)) ||
        OnnxLogicalShape(node.Input(0)).size() > ::common::DDim::kMaxRank) {
        return false;
    }
    const auto * input = node.Input(0).GetDeclaredType();
    const auto * output = node.Output(0).GetDeclaredType();
    if (!input || !output || !input->has_tensor_type() || !output->has_tensor_type()) return false;
    const auto type = input->tensor_type().elem_type();
    return type == output->tensor_type().elem_type() &&
           (type == ONNX_NAMESPACE::TensorProto::FLOAT || type == ONNX_NAMESPACE::TensorProto::FLOAT16 ||
            type == ONNX_NAMESPACE::TensorProto::INT8 || type == ONNX_NAMESPACE::TensorProto::UINT8 ||
            type == ONNX_NAMESPACE::TensorProto::INT32 || type == ONNX_NAMESPACE::TensorProto::INT64 ||
            type == ONNX_NAMESPACE::TensorProto::BOOL);
}

struct PadConfig {
    std::vector<int64_t> paddings;
    std::string mode = "constant";
    const ONNX_NAMESPACE::TensorProto * value = nullptr;
};

inline bool ResolvePad(const ::spacemit::framework::SpineNode & node,
                       const ::spacemit::framework::SpineGraph & graph,
                       PadConfig * config = nullptr) {
    if (!SupportsTensorMovement(node) || node.InputCount() < 2 || node.InputCount() > 4 || !node.InputPtr(1) ||
        (node.SinceVersion() > 0 && node.SinceVersion() < 11)) {
        return false;
    }
    const auto input = OnnxLogicalShape(node.Input(0));
    PadConfig resolved;
    if (const auto mode = node.Attributes().find("mode"); mode != node.Attributes().end()) {
        if (mode->second.type() != ONNX_NAMESPACE::AttributeProto::STRING) return false;
        resolved.mode = mode->second.s();
    }
    std::vector<int64_t> pads, axes;
    if (!ReadInt64VectorInitializer(node.Input(1), graph, &pads)) return false;
    if (node.InputCount() == 4 && node.InputPtr(3)) {
        if (!ReadInt64VectorInitializer(node.Input(3), graph, &axes)) return false;
    } else {
        axes.resize(input.size());
        std::iota(axes.begin(), axes.end(), int64_t{ 0 });
    }
    if (axes.size() > input.size() || pads.size() != 2 * axes.size()) return false;
    const auto rank = static_cast<int64_t>(input.size());
    resolved.paddings.assign(2 * rank, 0);
    std::vector<bool> seen(rank);
    for (size_t i = 0; i < axes.size(); ++i) {
        const auto axis = axes[i] < 0 ? rank + axes[i] : axes[i];
        if (axis < 0 || axis >= rank || seen[axis]) return false;
        seen[axis] = true;
        resolved.paddings[2 * axis] = pads[i];
        resolved.paddings[2 * axis + 1] = pads[i + axes.size()];
    }
    const auto mode = ::common::ParsePadMode(resolved.mode);
    if (node.InputCount() > 2 && node.InputPtr(2)) {
        const auto & scalar = node.Input(2);
        resolved.value = graph.GetConstantInitializer(scalar.Name());
        const auto dtype = node.Input(0).GetDeclaredType()->tensor_type().elem_type();
        const auto * scalar_type = scalar.GetDeclaredType();
        if (!resolved.value || !scalar_type || !scalar_type->has_tensor_type() ||
            scalar_type->tensor_type().elem_type() != dtype || resolved.value->data_type() != dtype ||
            (resolved.value->dims_size() != 0 && (resolved.value->dims_size() != 1 || resolved.value->dims(0) != 1)) ||
            !resolved.value->has_raw_data() ||
            resolved.value->raw_data().size() !=
                static_cast<size_t>(::spacemit::core::DTypeBytes(node.Input(0).Type()))) {
            return false;
        }
    }
    std::vector<int64_t> output;
    if (!::common::PadOutputShape(input, resolved.paddings, mode, output) ||
        !MatchesLogicalShape(node.Output(0), output)) {
        return false;
    }
    if (config) *config = std::move(resolved);
    return true;
}

inline bool ResolveTile(const ::spacemit::framework::SpineNode & node,
                        const ::spacemit::framework::SpineGraph & graph,
                        std::vector<int64_t> * config = nullptr) {
    const bool expand = node.OpType() == "Expand";
    if (!SupportsTensorMovement(node) || node.InputCount() != 2 || !node.InputPtr(1) ||
        (node.SinceVersion() > 0 && node.SinceVersion() < (expand ? 8 : 6))) {
        return false;
    }
    const auto input = OnnxLogicalShape(node.Input(0));
    std::vector<int64_t> parameters, repeats, output;
    if (!ReadInt64VectorInitializer(node.Input(1), graph, &parameters)) return false;
    if (expand) {
        // ONNX aligns the requested shape from the right. A target extent of
        // one leaves the source extent alone, even when that extent is dynamic.
        if (parameters.size() > input.size()) return false;
        repeats.assign(input.size(), 1);
        const auto leading = input.size() - parameters.size();
        for (size_t i = 0; i < parameters.size(); ++i) {
            const auto extent = input[leading + i], target = parameters[i];
            if (target < 0 || (target != 1 && extent != 1 && extent != target)) return false;
            if (extent == 1) repeats[leading + i] = target;
        }
    } else {
        repeats = std::move(parameters);
    }
    if (!::common::TileOutputShape(input, repeats, output) || !MatchesLogicalShape(node.Output(0), output)) {
        return false;
    }
    if (config) *config = std::move(repeats);
    return true;
}

inline bool ResolveShape(const ::spacemit::framework::SpineNode & node,
                         int64_t *                                start_out = nullptr,
                         int64_t *                                end_out   = nullptr) {
    const auto & domain = node.OpDomain();
    if (node.OpType() != "Shape" || (!domain.empty() && domain != "ai.onnx") || node.InputCount() != 1 ||
        !node.InputPtr(0) || node.OutputCount() != 1 || !node.OutputPtr(0) || !HasKnownLogicalRank(node.Input(0))) {
        return false;
    }
    const auto input_dims = OnnxLogicalShape(node.Input(0));
    if (input_dims.size() > ::common::DDim::kMaxRank) {
        return false;
    }
    const auto * output_type = node.Output(0).GetDeclaredType();
    if (node.Output(0).Type() != ::spacemit::core::dtype::kInt64 ||
        (output_type && (!output_type->has_tensor_type() ||
                         output_type->tensor_type().elem_type() != ONNX_NAMESPACE::TensorProto_DataType_INT64))) {
        return false;
    }
    const auto rank  = static_cast<int64_t>(input_dims.size());
    int64_t    start = 0;
    int64_t    end   = rank;
    for (const auto & [name, attr] : node.Attributes()) {
        if (name == "start" && attr.type() == ONNX_NAMESPACE::AttributeProto::INT) {
            start = attr.i();
        } else if (name == "end" && attr.type() == ONNX_NAMESPACE::AttributeProto::INT) {
            end = attr.i();
        } else {
            return false;
        }
    }
    if (start < 0) start += rank;
    if (end < 0) end += rank;
    start = std::clamp<int64_t>(start, 0, rank);
    end   = std::clamp<int64_t>(end, 0, rank);
    const int64_t size = std::max<int64_t>(0, end - start);
    if (!MatchesLogicalShape(node.Output(0), { size })) {
        return false;
    }
    if (start_out) *start_out = start;
    if (end_out) *end_out = end;
    return true;
}

namespace detail {
struct ShapeDimTerm {
    bool                                       is_const{ false };
    int64_t                                    value{ 0 };
    const ::spacemit::framework::SpineTensor * source{ nullptr };
    int64_t                                    axis{ -1 };
};

inline bool ReadIntegerVectorInitializer(const ::spacemit::framework::SpineTensor & tensor,
                                         const ::spacemit::framework::SpineGraph &  graph,
                                         std::vector<int64_t> *                     values) {
    if (ReadInt64VectorInitializer(tensor, graph, values)) {
        return true;
    }
    const auto * data = graph.GetConstantInitializer(tensor.Name());
    if (!data || data->data_type() != ONNX_NAMESPACE::TensorProto_DataType_INT32 ||
        tensor.Type() != ::spacemit::core::dtype::kInt32 || data->dims_size() != 1 || data->dims(0) < 0 ||
        OnnxLogicalShape(tensor) != std::vector<int64_t>{ data->dims(0) }) {
        return false;
    }
    const auto size = static_cast<uint64_t>(data->dims(0));
    values->resize(static_cast<size_t>(size));
    if (data->has_raw_data()) {
        if (data->raw_data().size() != size * sizeof(int32_t)) return false;
        for (size_t i = 0; i < size; ++i) {
            int32_t v = 0;
            std::memcpy(&v, data->raw_data().data() + i * sizeof(int32_t), sizeof(v));
            (*values)[i] = v;
        }
        return true;
    }
    if (static_cast<uint64_t>(data->int32_data_size()) != size) return false;
    for (size_t i = 0; i < size; ++i) (*values)[i] = data->int32_data(static_cast<int>(i));
    return true;
}

inline bool ReadIntegerScalarInitializer(const ::spacemit::framework::SpineTensor & tensor,
                                         const ::spacemit::framework::SpineGraph &  graph,
                                         int64_t *                                  value) {
    const auto * data = graph.GetConstantInitializer(tensor.Name());
    if (!data || data->dims_size() != 0 || !OnnxLogicalShape(tensor).empty()) {
        return false;
    }
    if (data->data_type() == ONNX_NAMESPACE::TensorProto_DataType_INT64 &&
        tensor.Type() == ::spacemit::core::dtype::kInt64) {
        if (data->has_raw_data()) {
            if (data->raw_data().size() != sizeof(int64_t)) return false;
            std::memcpy(value, data->raw_data().data(), sizeof(int64_t));
            return true;
        }
        if (data->int64_data_size() != 1) return false;
        *value = data->int64_data(0);
        return true;
    }
    if (data->data_type() == ONNX_NAMESPACE::TensorProto_DataType_INT32 &&
        tensor.Type() == ::spacemit::core::dtype::kInt32) {
        int32_t v = 0;
        if (data->has_raw_data()) {
            if (data->raw_data().size() != sizeof(int32_t)) return false;
            std::memcpy(&v, data->raw_data().data(), sizeof(int32_t));
            *value = v;
            return true;
        }
        if (data->int32_data_size() != 1) return false;
        *value = data->int32_data(0);
        return true;
    }
    return false;
}

inline bool EvalShapeVector(const ::spacemit::framework::SpineTensor & tensor,
                            const ::spacemit::framework::SpineGraph &  graph,
                            std::vector<ShapeDimTerm> &                out,
                            int                                        depth = 0);

inline bool EvalShapeScalar(const ::spacemit::framework::SpineTensor & tensor,
                            const ::spacemit::framework::SpineGraph &  graph,
                            ShapeDimTerm &                             out,
                            int                                        depth) {
    if (depth > 16 || tensor.Type() != ::spacemit::core::dtype::kInt64 || !OnnxLogicalShape(tensor).empty()) {
        return false;
    }
    int64_t const_val = 0;
    if (graph.IsConstantInitializer(tensor.Name()) && ReadIntegerScalarInitializer(tensor, graph, &const_val)) {
        out = { true, const_val, nullptr, -1 };
        return true;
    }
    const auto * producer = tensor.GetProducer().GetNode();
    if (!producer || producer->OpType() != "Gather") return false;
    const auto & domain = producer->OpDomain();
    if ((!domain.empty() && domain != "ai.onnx") || producer->InputCount() != 2 || !producer->InputPtr(0) ||
        !producer->InputPtr(1)) {
        return false;
    }
    int64_t axis = 0;
    if (const auto it = producer->Attributes().find("axis"); it != producer->Attributes().end()) {
        if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT) return false;
        axis = it->second.i();
    }
    if (axis != 0 && axis != -1) return false;
    std::vector<ShapeDimTerm> base;
    if (!EvalShapeVector(producer->Input(0), graph, base, depth + 1)) return false;
    int64_t idx = 0;
    if (!ReadIntegerScalarInitializer(producer->Input(1), graph, &idx)) return false;
    const auto len = static_cast<int64_t>(base.size());
    if (idx < 0) idx += len;
    if (idx < 0 || idx >= len) return false;
    out = base[static_cast<size_t>(idx)];
    return true;
}

inline bool EvalShapeVector(const ::spacemit::framework::SpineTensor & tensor,
                            const ::spacemit::framework::SpineGraph &  graph,
                            std::vector<ShapeDimTerm> &                out,
                            int                                        depth) {
    if (depth > 16 || tensor.Type() != ::spacemit::core::dtype::kInt64) {
        return false;
    }
    if (graph.IsConstantInitializer(tensor.Name())) {
        std::vector<int64_t> vals;
        if (!ReadInt64VectorInitializer(tensor, graph, &vals)) return false;
        for (int64_t v : vals) out.push_back({ true, v, nullptr, -1 });
        return true;
    }
    const auto * producer = tensor.GetProducer().GetNode();
    if (!producer) return false;
    const auto & op = producer->OpType();
    if (op == "Shape") {
        int64_t start = 0, end = 0;
        if (!ResolveShape(*producer, &start, &end)) return false;
        const auto & src      = producer->Input(0);
        const auto   src_dims = OnnxLogicalShape(src);
        for (int64_t axis = start; axis < end; ++axis) {
            if (src_dims[axis] >= 0) {
                out.push_back({ true, src_dims[axis], nullptr, -1 });
            } else {
                out.push_back({ false, 0, &src, axis });
            }
        }
        return true;
    }
    if (op == "Concat") {
        const auto & domain = producer->OpDomain();
        if ((!domain.empty() && domain != "ai.onnx") || producer->InputCount() == 0) return false;
        const auto axis_it = producer->Attributes().find("axis");
        if (axis_it == producer->Attributes().end() ||
            axis_it->second.type() != ONNX_NAMESPACE::AttributeProto::INT ||
            (axis_it->second.i() != 0 && axis_it->second.i() != -1)) {
            return false;
        }
        for (size_t i = 0; i < producer->InputCount(); ++i) {
            if (!producer->InputPtr(i) || !EvalShapeVector(producer->Input(i), graph, out, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    if (op == "Slice") {
        const auto & domain = producer->OpDomain();
        if ((!domain.empty() && domain != "ai.onnx") || producer->InputCount() < 3 || producer->InputCount() > 5 ||
            !producer->InputPtr(0) || !producer->InputPtr(1) || !producer->InputPtr(2)) {
            return false;
        }
        std::vector<ShapeDimTerm> base;
        if (!EvalShapeVector(producer->Input(0), graph, base, depth + 1)) return false;
        std::vector<int64_t> starts, ends, axes, steps;
        if (!ReadIntegerVectorInitializer(producer->Input(1), graph, &starts) ||
            !ReadIntegerVectorInitializer(producer->Input(2), graph, &ends)) {
            return false;
        }
        if (producer->InputCount() > 3 && producer->InputPtr(3) && producer->Input(3).Exists()) {
            if (!ReadIntegerVectorInitializer(producer->Input(3), graph, &axes)) return false;
        } else {
            axes = { 0 };
        }
        if (producer->InputCount() > 4 && producer->InputPtr(4) && producer->Input(4).Exists()) {
            if (!ReadIntegerVectorInitializer(producer->Input(4), graph, &steps)) return false;
        } else {
            steps = { 1 };
        }
        if (starts.size() != 1 || ends.size() != 1 || axes.size() != 1 || steps.size() != 1 ||
            (axes[0] != 0 && axes[0] != -1) || steps[0] == 0) {
            return false;
        }
        const auto range = ::common::NormalizeSliceRange(static_cast<int64_t>(base.size()), starts[0], ends[0], steps[0]);
        for (int64_t k = 0; k < range.size; ++k) {
            out.push_back(base[static_cast<size_t>(range.start + k * steps[0])]);
        }
        return true;
    }
    if (op == "Gather") {
        const auto & domain = producer->OpDomain();
        if ((!domain.empty() && domain != "ai.onnx") || producer->InputCount() != 2 || !producer->InputPtr(0) ||
            !producer->InputPtr(1)) {
            return false;
        }
        int64_t axis = 0;
        if (const auto it = producer->Attributes().find("axis"); it != producer->Attributes().end()) {
            if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT) return false;
            axis = it->second.i();
        }
        if (axis != 0 && axis != -1) return false;
        std::vector<ShapeDimTerm> base;
        if (!EvalShapeVector(producer->Input(0), graph, base, depth + 1)) return false;
        std::vector<int64_t> indices;
        if (!ReadIntegerVectorInitializer(producer->Input(1), graph, &indices)) return false;
        const auto len = static_cast<int64_t>(base.size());
        for (int64_t idx : indices) {
            if (idx < 0) idx += len;
            if (idx < 0 || idx >= len) return false;
            out.push_back(base[static_cast<size_t>(idx)]);
        }
        return true;
    }
    if (op == "Unsqueeze") {
        const auto & domain = producer->OpDomain();
        if ((!domain.empty() && domain != "ai.onnx") || producer->InputCount() < 1 || producer->InputCount() > 2 ||
            !producer->InputPtr(0)) {
            return false;
        }
        std::vector<int64_t> axes;
        if (producer->InputCount() == 2 && producer->InputPtr(1) && producer->Input(1).Exists()) {
            if (!ReadInt64VectorInitializer(producer->Input(1), graph, &axes)) return false;
        } else if (const auto it = producer->Attributes().find("axes"); it != producer->Attributes().end()) {
            if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INTS) return false;
            axes.assign(it->second.ints().begin(), it->second.ints().end());
        } else {
            return false;
        }
        if (axes.size() != 1 || (axes[0] != 0 && axes[0] != -1)) return false;
        ShapeDimTerm term;
        if (!EvalShapeScalar(producer->Input(0), graph, term, depth + 1)) return false;
        out.push_back(term);
        return true;
    }
    return false;
}

inline std::pair<const ::spacemit::framework::SpineTensor *, int64_t> CanonicalizeDimSource(
    const ::spacemit::framework::SpineTensor * tensor,
    int64_t                                    axis,
    int                                        depth = 0) {
    while (tensor && depth++ < 8) {
        const auto * prod = tensor->GetProducer().GetNode();
        if (!prod || prod->OpType() != "Transpose" || prod->InputCount() != 1 || !prod->InputPtr(0)) {
            break;
        }
        const auto it = prod->Attributes().find("perm");
        if (it == prod->Attributes().end() || axis < 0 || axis >= it->second.ints_size()) {
            break;
        }
        axis   = it->second.ints(static_cast<int>(axis));
        tensor = prod->InputPtr(0);
    }
    return { tensor, axis };
}
}  // namespace detail

// Resolve an ONNX Reshape whose second operand is derived from Shape/Slice/Concat
// into an equivalent static Reshape shape vector (using 0 to copy matching input dims).
inline bool ResolveShapeDerivedReshape(const ::spacemit::framework::SpineNode &  node,
                                       const ::spacemit::framework::SpineGraph & graph,
                                       std::vector<int64_t> *                    resolved_shape = nullptr) {
    const auto & domain = node.OpDomain();
    if (node.OpType() != "Reshape" || (!domain.empty() && domain != "ai.onnx") || node.InputCount() != 2 ||
        !node.InputPtr(0) || !node.InputPtr(1) || node.OutputCount() != 1 || !node.OutputPtr(0) ||
        !HasKnownLogicalRank(node.Input(0))) {
        return false;
    }
    bool allowzero = false;
    if (const auto it = node.Attributes().find("allowzero"); it != node.Attributes().end()) {
        if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT) return false;
        allowzero = it->second.i() != 0;
    }
    std::vector<detail::ShapeDimTerm> terms;
    if (!detail::EvalShapeVector(node.Input(1), graph, terms) || terms.size() > ::common::DDim::kMaxRank) {
        return false;
    }
    const auto           data_dims = OnnxLogicalShape(node.Input(0));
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
            const auto lhs = detail::CanonicalizeDimSource(terms[i].source, terms[i].axis);
            const auto rhs = detail::CanonicalizeDimSource(&node.Input(0), static_cast<int64_t>(i));
            if (lhs != rhs) {
                return false;
            }
            shape.push_back(0);
        }
    }
    if (resolved_shape) *resolved_shape = std::move(shape);
    return true;
}

}  // namespace onnxruntime::spacemit
