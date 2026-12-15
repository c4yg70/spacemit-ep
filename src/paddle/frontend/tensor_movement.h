// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/common/ddim.h"
#include "paddle/common/pad_geometry.h"
#include "paddle/common/shape_expression.h"
#include "paddle/common/tile_geometry.h"
#include "paddle/frontend/utils.h"

namespace onnxruntime::spacemit {

inline bool SupportsTensorMovement(const ::spacemit::framework::SpineNode & node) {
    const auto & domain = node.OpDomain();
    if ((!domain.empty() && domain != "ai.onnx" && domain != "com.ms.internal.nhwc") ||
        node.InputCount() == 0 || !node.Input(0).Exists() || node.OutputCount() != 1 || !node.Output(0).Exists() ||
        !node.Input(0).HasKnownRank() ||
        node.Input(0).Dim().size() > ::common::DDim::kMaxRank) {
        return false;
    }
    const auto dtype = DTypeForCapability(node.Input(0));
    const auto out_dtype = DTypeForCapability(node.Output(0));
    namespace dt = ::spacemit::core::dtype;
    return dtype == out_dtype &&
           (dtype == dt::kFloat32 || dtype == dt::kFloat16 || dtype == dt::kInt8 || dtype == dt::kUInt8 ||
            dtype == dt::kInt32 || dtype == dt::kInt64 || dtype == dt::kBool);
}

inline bool ReadIntegerVectorInitializer(const ::spacemit::framework::SpineTensor & tensor,
                                         const ::spacemit::framework::SpineGraph &  graph,
                                         std::vector<int64_t> *                     values) {
    const auto dims = tensor.Dim();
    if (dims.size() != 1 || dims[0] < 0 || dims[0] > static_cast<int64_t>(::common::shape_expr::kMaxElements))
        return false;
    if (ReadInt64VectorInitializer(tensor, graph, values)) {
        return true;
    }
    const auto * data = graph.GetConstantInitializer(tensor.Name());
    if (!data || data->data_type() != ONNX_NAMESPACE::TensorProto_DataType_INT32 ||
        tensor.Type() != ::spacemit::core::dtype::kInt32 || data->dims_size() != 1 || data->dims(0) < 0 ||
        tensor.Dim() != std::vector<int64_t>{ data->dims(0) }) {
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

struct PadConfig {
    std::vector<int64_t> paddings;
    std::string mode = "constant";
    const ONNX_NAMESPACE::TensorProto * value = nullptr;
};

inline bool ResolvePad(const ::spacemit::framework::SpineNode & node,
                       const ::spacemit::framework::SpineGraph & graph,
                       PadConfig * config = nullptr) {
    if (!SupportsTensorMovement(node) || node.InputCount() < 2 || node.InputCount() > 4 || !node.Input(1).Exists() ||
        (node.SinceVersion() > 0 && node.SinceVersion() < 11)) {
        return false;
    }
    const auto input = node.Input(0).Dim();
    PadConfig resolved;
    if (const auto mode = node.Attributes().find("mode"); mode != node.Attributes().end()) {
        if (mode->second.type() != ONNX_NAMESPACE::AttributeProto::STRING) return false;
        resolved.mode = mode->second.s();
    }
    std::vector<int64_t> pads, axes;
    if (!ReadInt64VectorInitializer(node.Input(1), graph, &pads)) return false;
    if (node.InputCount() == 4 && node.Input(3).Exists()) {
        if (!ReadIntegerVectorInitializer(node.Input(3), graph, &axes)) return false;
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
    if (mode == ::common::PadMode::kUnsupported) return false;
    if (mode == ::common::PadMode::kConstant && node.InputCount() > 2 && node.Input(2).Exists()) {
        const auto & scalar = node.Input(2);
        resolved.value = graph.GetConstantInitializer(scalar.Name());
        const auto dtype = DTypeForCapability(node.Input(0));
        const auto expected_proto_dtype = [&]() -> int {
            namespace dt = ::spacemit::core::dtype;
            if (dtype == dt::kFloat32) return ONNX_NAMESPACE::TensorProto::FLOAT;
            if (dtype == dt::kFloat16) return ONNX_NAMESPACE::TensorProto::FLOAT16;
            if (dtype == dt::kInt8) return ONNX_NAMESPACE::TensorProto::INT8;
            if (dtype == dt::kUInt8) return ONNX_NAMESPACE::TensorProto::UINT8;
            if (dtype == dt::kInt32) return ONNX_NAMESPACE::TensorProto::INT32;
            if (dtype == dt::kInt64) return ONNX_NAMESPACE::TensorProto::INT64;
            if (dtype == dt::kBool) return ONNX_NAMESPACE::TensorProto::BOOL;
            return ONNX_NAMESPACE::TensorProto::UNDEFINED;
        }();
        if (!resolved.value || DTypeForCapability(scalar) != dtype ||
            resolved.value->data_type() != expected_proto_dtype ||
            (resolved.value->dims_size() != 0 && (resolved.value->dims_size() != 1 || resolved.value->dims(0) != 1)) ||
            !resolved.value->has_raw_data() ||
            resolved.value->raw_data().size() !=
                static_cast<size_t>(::spacemit::core::DTypeBytes(dtype))) {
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
    if (!SupportsTensorMovement(node) || node.InputCount() != 2 || !node.Input(1).Exists() ||
        (node.SinceVersion() > 0 && node.SinceVersion() < (expand ? 8 : 6))) {
        return false;
    }
    const auto input = node.Input(0).Dim();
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
        !node.InputPtr(0) || node.OutputCount() != 1 || !node.OutputPtr(0) || !node.Input(0).HasKnownRank()) {
        return false;
    }
    const auto input_dims = node.Input(0).Dim();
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
    return ::onnxruntime::spacemit::ReadIntegerVectorInitializer(tensor, graph, values);
}

inline bool ReadIntegerScalarInitializer(const ::spacemit::framework::SpineTensor & tensor,
                                         const ::spacemit::framework::SpineGraph &  graph,
                                         int64_t *                                  value) {
    const auto * data = graph.GetConstantInitializer(tensor.Name());
    if (!data || data->dims_size() != 0 || !tensor.Dim().empty()) {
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

inline std::optional<int64_t> Constant(const ShapeDimTerm & term) {
    return term.is_const ? std::optional<int64_t>(term.value) : std::nullopt;
}

inline bool IsShapePreservingOnnxOp(const std::string & op) {
    static const std::unordered_set<std::string> ops = {
        "Identity", "Cast", "Dropout", "Softmax", "LogSoftmax",
        "LayerNormalization", "RMSNormalization", "SimplifiedLayerNormalization",
        "SkipSimplifiedLayerNormalization", "InstanceNormalization", "BatchNormalization",
        "GroupNormalization", "Relu", "LeakyRelu", "Gelu", "Sigmoid", "Tanh", "Neg",
        "Abs", "Sqrt", "Exp", "Log", "Sin", "Cos", "Clip", "Erf", "Softplus", "Swish",
        "HardSwish", "HardSigmoid", "Elu", "Celu", "Selu", "Floor", "Ceil", "Reciprocal",
        "Softsign", "Tan", "Sinh", "Cosh", "Not", "BitwiseNot",
    };
    return ops.count(op) > 0;
}

struct DimKey {
    const ::spacemit::framework::SpineTensor * tensor;
    int64_t                                    axis;
    bool operator==(const DimKey & other) const { return tensor == other.tensor && axis == other.axis; }
};

struct DimKeyHash {
    size_t operator()(const DimKey & key) const {
        return std::hash<const void *>{}(key.tensor) ^ (std::hash<int64_t>{}(key.axis) * 0x9e3779b97f4a7c15ULL);
    }
};

struct DimMemoEntry {
    ShapeDimTerm term;
    int          depth;
};

struct ShapeVecMemoEntry {
    bool                      ok;
    std::vector<ShapeDimTerm> terms;
    int                       depth;
};

struct ShapeEvalMemo {
    std::unordered_map<DimKey, DimMemoEntry, DimKeyHash>                                dim;
    std::unordered_map<const ::spacemit::framework::SpineTensor *, ShapeVecMemoEntry>   vec;
};

inline bool EvalShapeVector(const ::spacemit::framework::SpineTensor & tensor,
                            const ::spacemit::framework::SpineGraph &  graph,
                            std::vector<ShapeDimTerm> &                out,
                            int                                        depth = 0,
                            ShapeEvalMemo *                            memo  = nullptr);

inline bool SameDimTerm(const ShapeDimTerm & lhs, const ShapeDimTerm & rhs) {
    if (lhs.is_const != rhs.is_const) return false;
    if (lhs.is_const) return lhs.value == rhs.value;
    if (!lhs.source || !rhs.source) return false;
    if (lhs.source == rhs.source && lhs.axis == rhs.axis) return true;
    const auto symbol = [](const ShapeDimTerm & term) -> std::string {
        const auto * shape = term.source->GetShape();
        if (!shape || term.axis < 0 || term.axis >= shape->dim_size() ||
            static_cast<size_t>(shape->dim_size()) != term.source->Dim().size()) return {};
        return shape->dim(static_cast<int>(term.axis)).dim_param();
    };
    const auto name = symbol(lhs);
    return !name.empty() && name != "?" && name != "*" && name != "None" && name == symbol(rhs);
}

inline ShapeDimTerm ResolveDimTerm(const ::spacemit::framework::SpineTensor * tensor,
                                   int64_t                                    axis,
                                   const ::spacemit::framework::SpineGraph &  graph,
                                   int                                        depth = 0,
                                   std::vector<ShapeDimTerm> *                trace = nullptr,
                                   ShapeEvalMemo *                            memo  = nullptr) {
    if (!tensor || axis < 0 || !tensor->HasKnownRank()) {
        return { false, 0, tensor, axis };
    }
    if (!trace && memo) {
        if (const auto it = memo->dim.find({ tensor, axis });
            it != memo->dim.end() && (it->second.term.is_const || it->second.depth <= depth)) {
            return it->second.term;
        }
    }
    const auto store = [&](const ShapeDimTerm & result) -> ShapeDimTerm {
        if (!trace && memo) {
            const DimKey key{ tensor, axis };
            const auto   it = memo->dim.find(key);
            if (it == memo->dim.end() || (!it->second.term.is_const && depth < it->second.depth)) {
                memo->dim[key] = { result, depth };
            }
        }
        return result;
    };
    const auto dims = tensor->Dim();
    const auto rank = static_cast<int64_t>(dims.size());
    if (axis >= rank) {
        return { false, 0, tensor, axis };
    }
    if (dims[static_cast<size_t>(axis)] >= 0) {
        const ShapeDimTerm c{ true, dims[static_cast<size_t>(axis)], nullptr, -1 };
        if (trace) trace->push_back(c);
        return store(c);
    }
    const ShapeDimTerm cur{ false, 0, tensor, axis };
    if (trace) trace->push_back(cur);
    if (depth > 24) {
        return store(cur);
    }
    const auto * prod = tensor->GetProducer().GetNode();
    if (!prod || prod->InputCount() == 0 || !prod->InputPtr(0)) {
        return store(cur);
    }
    const auto & op = prod->OpType();
    if (op == "Transpose") {
        std::vector<int64_t> perm;
        if (const auto it = prod->Attributes().find("perm"); it != prod->Attributes().end()) {
            perm.assign(it->second.ints().begin(), it->second.ints().end());
        } else {
            perm.resize(static_cast<size_t>(rank));
            for (int64_t i = 0; i < rank; ++i) perm[static_cast<size_t>(i)] = rank - 1 - i;
        }
        if (static_cast<int64_t>(perm.size()) == rank && perm[static_cast<size_t>(axis)] >= 0 &&
            perm[static_cast<size_t>(axis)] < rank) {
            return store(
                ResolveDimTerm(prod->InputPtr(0), perm[static_cast<size_t>(axis)], graph, depth + 1, trace, memo));
        }
        return store(cur);
    }
    if (IsShapePreservingOnnxOp(op)) {
        return store(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo));
    }
    if (op == "MatMul" || op == "Gemm") {
        if (prod->InputCount() >= 2 && prod->InputPtr(1) && prod->Input(0).HasKnownRank() &&
            prod->Input(1).HasKnownRank()) {
            const auto a_dims = prod->Input(0).Dim();
            const auto b_dims = prod->Input(1).Dim();
            bool       trans_a = false, trans_b = false;
            if (op == "Gemm") {
                if (const auto it = prod->Attributes().find("transA"); it != prod->Attributes().end())
                    trans_a = it->second.i() != 0;
                if (const auto it = prod->Attributes().find("transB"); it != prod->Attributes().end())
                    trans_b = it->second.i() != 0;
            }
            if (b_dims.size() == 2 && a_dims.size() >= 2 && static_cast<int64_t>(a_dims.size()) == rank) {
                if (axis + 1 < rank) {
                    const int64_t a_axis = (trans_a && rank == 2) ? 1 : axis;
                    return store(ResolveDimTerm(prod->InputPtr(0), a_axis, graph, depth + 1, trace, memo));
                }
                return store(ResolveDimTerm(prod->InputPtr(1), trans_b ? 0 : 1, graph, depth + 1, trace, memo));
            }
            if (a_dims.size() >= 3 && a_dims.size() == b_dims.size() && static_cast<int64_t>(a_dims.size()) == rank) {
                if (axis == rank - 2)
                    return store(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo));
                if (axis == rank - 1)
                    return store(ResolveDimTerm(prod->InputPtr(1), axis, graph, depth + 1, trace, memo));
                if (b_dims[static_cast<size_t>(axis)] == 1)
                    return store(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo));
                if (a_dims[static_cast<size_t>(axis)] == 1)
                    return store(ResolveDimTerm(prod->InputPtr(1), axis, graph, depth + 1, trace, memo));
                const auto ta = ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, nullptr, memo);
                const auto tb = ResolveDimTerm(prod->InputPtr(1), axis, graph, depth + 1, nullptr, memo);
                if (SameDimTerm(ta, tb)) {
                    return store(trace ? ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo) : ta);
                }
            }
        }
        return store(cur);
    }
    if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div" || op == "Pow" || op == "PRelu") {
        if (prod->InputCount() == 2 && prod->InputPtr(1) && prod->Input(0).HasKnownRank() &&
            prod->Input(1).HasKnownRank()) {
            if (op == "PRelu") return store(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo));
            const auto    a_dims = prod->Input(0).Dim();
            const auto    b_dims = prod->Input(1).Dim();
            const int64_t a_idx  = axis - (rank - static_cast<int64_t>(a_dims.size()));
            const int64_t b_idx  = axis - (rank - static_cast<int64_t>(b_dims.size()));
            const bool    a_one  = a_idx < 0 || a_dims[static_cast<size_t>(a_idx)] == 1;
            const bool    b_one  = b_idx < 0 || b_dims[static_cast<size_t>(b_idx)] == 1;
            if (b_one && a_idx >= 0)
                return store(ResolveDimTerm(prod->InputPtr(0), a_idx, graph, depth + 1, trace, memo));
            if (a_one && b_idx >= 0)
                return store(ResolveDimTerm(prod->InputPtr(1), b_idx, graph, depth + 1, trace, memo));
            if (a_idx >= 0 && b_idx >= 0) {
                const auto ta = ResolveDimTerm(prod->InputPtr(0), a_idx, graph, depth + 1, nullptr, memo);
                const auto tb = ResolveDimTerm(prod->InputPtr(1), b_idx, graph, depth + 1, nullptr, memo);
                if (SameDimTerm(ta, tb)) {
                    return store(trace ? ResolveDimTerm(prod->InputPtr(0), a_idx, graph, depth + 1, trace, memo) : ta);
                }
            }
        }
        return store(cur);
    }
    if (op == "Split") {
        int64_t split_axis = 0;
        if (const auto it = prod->Attributes().find("axis"); it != prod->Attributes().end()) split_axis = it->second.i();
        if (split_axis < 0) split_axis += rank;
        if (split_axis >= 0 && split_axis < rank) {
            if (axis != split_axis)
                return store(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo));
            size_t out_slot = 0;
            bool   found    = false;
            for (size_t i = 0; i < prod->OutputCount(); ++i) {
                if (prod->OutputPtr(i) == tensor) {
                    out_slot = i;
                    found    = true;
                    break;
                }
            }
            if (found) {
                std::vector<int64_t> sections;
                if (prod->InputCount() == 2 && prod->InputPtr(1) &&
                    ReadInt64VectorInitializer(prod->Input(1), graph, &sections) && out_slot < sections.size()) {
                    const ShapeDimTerm c{ true, sections[out_slot], nullptr, -1 };
                    if (trace) trace->push_back(c);
                    return store(c);
                }
                if (const auto it = prod->Attributes().find("split");
                    it != prod->Attributes().end() && static_cast<size_t>(it->second.ints_size()) > out_slot) {
                    const ShapeDimTerm c{ true, it->second.ints(static_cast<int>(out_slot)), nullptr, -1 };
                    if (trace) trace->push_back(c);
                    return store(c);
                }
                const auto src_dim = ResolveDimTerm(prod->InputPtr(0), split_axis, graph, depth + 1, nullptr, memo);
                if (src_dim.is_const && src_dim.value >= 0 && prod->OutputCount() > 0) {
                    const int64_t num_outputs = static_cast<int64_t>(prod->OutputCount());
                    const bool    has_num     = prod->Attributes().count("num_outputs") > 0;
                    if (has_num) {
                        const int64_t chunk = src_dim.value / num_outputs + (src_dim.value % num_outputs != 0);
                        if (chunk && num_outputs - 1 > src_dim.value / chunk) return store(cur);
                        const int64_t start = static_cast<int64_t>(out_slot) * chunk;
                        const int64_t len   = std::max<int64_t>(0, std::min(chunk, src_dim.value - start));
                        const ShapeDimTerm c{ true, len, nullptr, -1 };
                        if (trace) trace->push_back(c);
                        return store(c);
                    }
                    if (src_dim.value % num_outputs == 0) {
                        const ShapeDimTerm c{ true, src_dim.value / num_outputs, nullptr, -1 };
                        if (trace) trace->push_back(c);
                        return store(c);
                    }
                }
            }
        }
        return store(cur);
    }
    if (op == "Squeeze" && prod->Input(0).HasKnownRank()) {
        const auto           in_rank = static_cast<int64_t>(prod->Input(0).Dim().size());
        std::vector<int64_t> axes;
        bool                 ok = false;
        if (prod->InputCount() == 2 && prod->InputPtr(1) && prod->Input(1).Exists()) {
            ok = ReadInt64VectorInitializer(prod->Input(1), graph, &axes);
        } else if (const auto it = prod->Attributes().find("axes"); it != prod->Attributes().end()) {
            axes.assign(it->second.ints().begin(), it->second.ints().end());
            ok = true;
        }
        if (ok && !axes.empty()) {
            std::vector<bool> squeezed(static_cast<size_t>(in_rank), false);
            for (int64_t a : axes) {
                if (a < 0) a += in_rank;
                if (a < 0 || a >= in_rank) {
                    ok = false;
                    break;
                }
                squeezed[static_cast<size_t>(a)] = true;
            }
            if (ok) {
                int64_t cur_axis = 0;
                for (int64_t in_axis = 0; in_axis < in_rank; ++in_axis) {
                    if (squeezed[static_cast<size_t>(in_axis)]) continue;
                    if (cur_axis == axis)
                        return store(ResolveDimTerm(prod->InputPtr(0), in_axis, graph, depth + 1, trace, memo));
                    ++cur_axis;
                }
            }
        }
        return store(cur);
    }
    if (op == "Unsqueeze" && prod->Input(0).HasKnownRank()) {
        std::vector<int64_t> axes;
        bool                 ok = false;
        if (prod->InputCount() == 2 && prod->InputPtr(1) && prod->Input(1).Exists()) {
            ok = ReadInt64VectorInitializer(prod->Input(1), graph, &axes);
        } else if (const auto it = prod->Attributes().find("axes"); it != prod->Attributes().end()) {
            axes.assign(it->second.ints().begin(), it->second.ints().end());
            ok = true;
        }
        if (ok && !axes.empty()) {
            int64_t before = 0;
            for (int64_t a : axes) {
                if (a < 0) a += rank;
                if (a < 0 || a >= rank) {
                    ok = false;
                    break;
                }
                if (a == axis) {
                    const ShapeDimTerm c{ true, 1, nullptr, -1 };
                    if (trace) trace->push_back(c);
                    return store(c);
                }
                if (a < axis) ++before;
            }
            if (ok) return store(ResolveDimTerm(prod->InputPtr(0), axis - before, graph, depth + 1, trace, memo));
        }
        return store(cur);
    }
    if (op == "Concat") {
        if (const auto it = prod->Attributes().find("axis"); it != prod->Attributes().end()) {
            int64_t concat_axis = it->second.i();
            if (concat_axis < 0) concat_axis += rank;
            if (concat_axis >= 0 && concat_axis < rank && axis != concat_axis) {
                return store(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo));
            }
        }
        return store(cur);
    }
    if (op == "Slice") {
        std::vector<int64_t> slice_axes;
        bool                 ok = false;
        if (prod->InputCount() > 3 && prod->InputPtr(3) && prod->Input(3).Exists()) {
            ok = ReadIntegerVectorInitializer(prod->Input(3), graph, &slice_axes);
        } else if (prod->InputCount() >= 2 && prod->InputPtr(1)) {
            const auto s_dims = prod->Input(1).Dim();
            if (s_dims.size() == 1 && s_dims[0] >= 0) {
                for (int64_t i = 0; i < s_dims[0]; ++i) slice_axes.push_back(i);
                ok = true;
            }
        }
        if (ok) {
            bool touched = false;
            for (int64_t a : slice_axes) {
                if (a < 0) a += rank;
                if (a == axis) touched = true;
            }
            if (!touched) return store(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo));
        }
        return store(cur);
    }
    if (op == "Reshape") {
        bool allowzero = false;
        if (const auto it = prod->Attributes().find("allowzero"); it != prod->Attributes().end()) {
            allowzero = it->second.i() != 0;
        }
        if (prod->InputCount() == 1) {
            if (const auto it = prod->Attributes().find("shape");
                it != prod->Attributes().end() && axis < it->second.ints_size()) {
                const int64_t v = it->second.ints(static_cast<int>(axis));
                if (v > 0) {
                    const ShapeDimTerm c{ true, v, nullptr, -1 };
                    if (trace) trace->push_back(c);
                    return store(c);
                }
                if (v == 0 && !allowzero)
                    return store(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo));
            }
            return store(cur);
        }
        if (prod->InputCount() == 2 && prod->InputPtr(1)) {
            std::vector<ShapeDimTerm> terms;
            if (EvalShapeVector(prod->Input(1), graph, terms, depth + 1, memo) &&
                static_cast<size_t>(axis) < terms.size()) {
                const auto & t = terms[static_cast<size_t>(axis)];
                if (t.is_const) {
                    if (t.value > 0) {
                        if (trace) trace->push_back(t);
                        return store(t);
                    }
                    if (t.value == 0 && !allowzero)
                        return store(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo));
                } else if (t.source) {
                    // If this value becomes zero, the inner Reshape may
                    // instead expose its own input axis. Prove both paths.
                    const auto rhs_term = ResolveDimTerm(t.source, t.axis, graph, depth + 1, nullptr, memo);
                    if (!allowzero &&
                        !SameDimTerm(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, nullptr, memo),
                                     rhs_term)) {
                        return store(cur);
                    }
                    return store(trace ? ResolveDimTerm(t.source, t.axis, graph, depth + 1, trace, memo) : rhs_term);
                }
            }
        }
        return store(cur);
    }
    return store(cur);
}

inline bool SameResolvedDim(const ::spacemit::framework::SpineTensor * lhs_src,
                            int64_t                                    lhs_axis,
                            const ::spacemit::framework::SpineTensor * rhs_src,
                            int64_t                                    rhs_axis,
                            const ::spacemit::framework::SpineGraph &  graph,
                            ShapeEvalMemo *                            memo = nullptr) {
    ShapeEvalMemo local_memo;
    if (!memo) memo = &local_memo;
    std::vector<ShapeDimTerm> lhs_trace, rhs_trace;
    const auto                lhs = ResolveDimTerm(lhs_src, lhs_axis, graph, 0, &lhs_trace, memo);
    const auto                rhs = ResolveDimTerm(rhs_src, rhs_axis, graph, 0, &rhs_trace, memo);
    if (SameDimTerm(lhs, rhs)) return true;
    for (const auto & a : lhs_trace) {
        for (const auto & b : rhs_trace) {
            if (SameDimTerm(a, b)) return true;
        }
    }
    return false;
}

// This reader runs before PIR import. It follows only the shape-expression
// operators supported by the source graph and never consults a backend.
inline bool EvalShapeData(const ::spacemit::framework::SpineTensor & tensor,
                          const ::spacemit::framework::SpineGraph &  graph,
                          std::vector<ShapeDimTerm> &                out,
                          int                                        depth = 0,
                          ShapeEvalMemo *                            memo  = nullptr) {
    namespace expr = ::common::shape_expr;
    const bool int32 = tensor.Type() == ::spacemit::core::dtype::kInt32;
    if (depth > 16 || (!int32 && tensor.Type() != ::spacemit::core::dtype::kInt64) ||
        !tensor.HasKnownRank()) return false;
    if (memo) {
        if (const auto it = memo->vec.find(&tensor); it != memo->vec.end() && it->second.depth <= depth) {
            if (it->second.ok) {
                out.insert(out.end(), it->second.terms.begin(), it->second.terms.end());
            }
            return it->second.ok;
        }
    }
    const auto dims = tensor.Dim();
    const bool scalar = dims.empty();
    if (dims.size() > 1 || (!scalar && dims[0] > static_cast<int64_t>(expr::kMaxElements))) return false;
    std::vector<ShapeDimTerm> local;
    const auto finish = [&](bool ok) {
        if (memo) {
            const auto it = memo->vec.find(&tensor);
            if (it == memo->vec.end() || depth < it->second.depth) {
                memo->vec[&tensor] = { ok, ok ? local : std::vector<ShapeDimTerm>{}, depth };
            }
        }
        if (ok) {
            out.insert(out.end(), local.begin(), local.end());
        }
        return ok;
    };
    if (graph.IsConstantInitializer(tensor.Name())) {
        if (scalar) {
            int64_t value;
            if (!ReadIntegerScalarInitializer(tensor, graph, &value)) return finish(false);
            local.push_back({ true, value });
        } else {
            std::vector<int64_t> values;
            if (!ReadIntegerVectorInitializer(tensor, graph, &values)) return finish(false);
            for (auto value : values) local.push_back({ true, value });
        }
        return finish(true);
    }
    const auto * producer = tensor.GetProducer().GetNode();
    if (!producer || (!producer->OpDomain().empty() && producer->OpDomain() != "ai.onnx") ||
        !producer->InputCount() || !producer->InputPtr(0)) return finish(false);
    const auto & op = producer->OpType();
    const auto & input = producer->Input(0);
    const size_t count = producer->InputCount();
    if (op == "Cast" || op == "Identity") {
        if (count != 1 || input.Dim().empty() != scalar ||
            !EvalShapeData(input, graph, local, depth + 1, memo)) return finish(false);
        if (op == "Cast" && int32 && input.Type() == ::spacemit::core::dtype::kInt64) {
            for (auto & term : local) {
                if (term.is_const && !expr::FitsInt32(term.value)) return finish(false);
                if (!term.is_const) term = {};  // narrowing may change the value
            }
        }
        return finish(true);
    }
    if (op == "Shape" && !scalar) {
        int64_t start, end;
        if (!ResolveShape(*producer, &start, &end)) return finish(false);
        for (int64_t axis = start; axis < end; ++axis) {
            const auto term = ResolveDimTerm(&input, axis, graph, depth + 1, nullptr, memo);
            local.push_back(term.is_const ? term : ShapeDimTerm{ false, 0, &input, axis });
        }
        return finish(true);
    }
    if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div") {
        if (count != 2 || !producer->InputPtr(1)) return finish(false);
        if (scalar && (!input.Dim().empty() || !producer->Input(1).Dim().empty())) return finish(false);
        std::vector<ShapeDimTerm> lhs, rhs;
        if (!EvalShapeData(input, graph, lhs, depth + 1, memo) ||
            !EvalShapeData(producer->Input(1), graph, rhs, depth + 1, memo)) return finish(false);
        auto result = expr::BroadcastBinary(op, lhs, rhs, int32, Constant);
        if (!result) return finish(false);
        for (int64_t value : *result) local.push_back({ true, value });
        return finish(true);
    }
    if (op == "Concat" && !scalar) {
        const auto axis = producer->Attributes().find("axis");
        if (axis == producer->Attributes().end() || axis->second.type() != ONNX_NAMESPACE::AttributeProto::INT ||
            (axis->second.i() != 0 && axis->second.i() != -1)) return finish(false);
        for (size_t i = 0; i < count; ++i) {
            std::vector<ShapeDimTerm> part;
            if (!producer->InputPtr(i) || !EvalShapeVector(producer->Input(i), graph, part, depth + 1, memo) ||
                local.size() + part.size() > expr::kMaxElements) return finish(false);
            local.insert(local.end(), part.begin(), part.end());
        }
        return finish(true);
    }
    if (op == "Slice" && !scalar) {
        if (count < 3 || count > 5 || !producer->InputPtr(1) || !producer->InputPtr(2)) return finish(false);
        std::vector<ShapeDimTerm> base;
        std::vector<int64_t> starts, ends, axes{ 0 }, steps{ 1 };
        if (!EvalShapeVector(input, graph, base, depth + 1, memo) ||
            !ReadIntegerVectorInitializer(producer->Input(1), graph, &starts) ||
            !ReadIntegerVectorInitializer(producer->Input(2), graph, &ends)) return finish(false);
        if (count > 3 && producer->InputPtr(3) && producer->Input(3).Exists() &&
            !ReadIntegerVectorInitializer(producer->Input(3), graph, &axes)) return finish(false);
        if (count > 4 && producer->InputPtr(4) && producer->Input(4).Exists() &&
            !ReadIntegerVectorInitializer(producer->Input(4), graph, &steps)) return finish(false);
        return finish(starts.size() == 1 && ends.size() == 1 && axes.size() == 1 && steps.size() == 1 &&
                      (axes[0] == 0 || axes[0] == -1) && expr::AppendSlice(base, starts[0], ends[0], steps[0], local));
    }
    if (op == "Gather") {
        if (count != 2 || !producer->InputPtr(1)) return finish(false);
        if (const auto it = producer->Attributes().find("axis"); it != producer->Attributes().end()) {
            if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT ||
                (it->second.i() != 0 && it->second.i() != -1)) return finish(false);
        }
        std::vector<ShapeDimTerm> base;
        if (!EvalShapeVector(input, graph, base, depth + 1, memo)) return finish(false);
        std::vector<int64_t> indices;
        if (scalar) {
            indices.resize(1);
            if (!ReadIntegerScalarInitializer(producer->Input(1), graph, &indices[0])) return finish(false);
        } else if (!ReadIntegerVectorInitializer(producer->Input(1), graph, &indices)) return finish(false);
        for (auto index : indices) {
            const auto at = expr::Index(index, base.size());
            if (!at) return finish(false);
            local.push_back(base[*at]);
        }
        return finish(true);
    }
    if ((op == "Squeeze" && scalar) || (op == "Unsqueeze" && !scalar)) {
        if (count > 2 || input.Dim().empty() == scalar) return finish(false);
        std::vector<int64_t> axes;
        if (count == 2 && producer->InputPtr(1) && producer->Input(1).Exists()) {
            if (!ReadInt64VectorInitializer(producer->Input(1), graph, &axes)) return finish(false);
        } else if (const auto it = producer->Attributes().find("axes"); it != producer->Attributes().end()) {
            if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INTS) return finish(false);
            axes.assign(it->second.ints().begin(), it->second.ints().end());
        }
        if ((!scalar || !axes.empty()) && (axes.size() != 1 || (axes[0] != 0 && axes[0] != -1))) return finish(false);
        return finish(EvalShapeData(input, graph, local, depth + 1, memo) && local.size() == 1);
    }
    return finish(false);
}

inline bool EvalShapeVector(const ::spacemit::framework::SpineTensor & tensor,
                            const ::spacemit::framework::SpineGraph &  graph,
                            std::vector<ShapeDimTerm> &                out,
                            int                                        depth,
                            ShapeEvalMemo *                            memo) {
    return tensor.Dim().size() == 1 && EvalShapeData(tensor, graph, out, depth, memo);
}

}  // namespace detail

// Resolve an ONNX Reshape whose second operand is derived from Shape/Slice/Concat
// into an equivalent static Reshape shape vector (using 0 to copy matching input dims).
// When allow_runtime_shape is true, also accepts valid shape-expression vectors whose
// dynamic elements cannot be statically mapped to input axes (leaving resolved_shape
// untouched for runtime shape inference).
inline bool ResolveShapeDerivedReshape(const ::spacemit::framework::SpineNode &  node,
                                       const ::spacemit::framework::SpineGraph & graph,
                                       std::vector<int64_t> *                    resolved_shape      = nullptr,
                                       bool                                      allow_runtime_shape = false) {
    const auto & domain = node.OpDomain();
    if (node.OpType() != "Reshape" || (!domain.empty() && domain != "ai.onnx") || node.InputCount() != 2 ||
        !node.InputPtr(0) || !node.InputPtr(1) || node.OutputCount() != 1 || !node.OutputPtr(0) ||
        node.Input(1).Type() != ::spacemit::core::dtype::kInt64 || !node.Input(0).HasKnownRank()) {
        return false;
    }
    bool allowzero = false;
    if (const auto it = node.Attributes().find("allowzero"); it != node.Attributes().end()) {
        if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT) return false;
        allowzero = it->second.i() != 0;
    }
    detail::ShapeEvalMemo             memo;
    std::vector<detail::ShapeDimTerm> terms;
    if (!detail::EvalShapeVector(node.Input(1), graph, terms, 0, &memo) || terms.size() > ::common::DDim::kMaxRank) {
        return false;
    }
    namespace expr = ::common::shape_expr;
    std::vector<int64_t> shape;
    const auto same_axis = [&](const detail::ShapeDimTerm & term, size_t axis) {
        return term.source && detail::SameResolvedDim(term.source, term.axis, &node.Input(0), axis, graph, &memo);
    };
    const auto resolved = expr::ReshapeTarget(terms, node.Input(0).Dim().size(), allowzero,
                                              detail::Constant, same_axis, shape);
    if (resolved == expr::Resolution::kStatic && resolved_shape) *resolved_shape = std::move(shape);
    return resolved == expr::Resolution::kStatic || (allow_runtime_shape && resolved == expr::Resolution::kRuntime);
}

// Resolve an ONNX Slice (opset >= 10) whose starts/ends/axes/steps inputs are
// constant initializers or statically constant Shape-derived integer expressions.
inline bool ResolveShapeDerivedSlice(const ::spacemit::framework::SpineNode &  node,
                                     const ::spacemit::framework::SpineGraph & graph,
                                     std::vector<int64_t> *                    starts_out = nullptr,
                                     std::vector<int64_t> *                    ends_out   = nullptr,
                                     std::vector<int64_t> *                    axes_out   = nullptr,
                                     std::vector<int64_t> *                    steps_out  = nullptr) {
    const auto & domain = node.OpDomain();
    if (node.OpType() != "Slice" || (!domain.empty() && domain != "ai.onnx") || node.InputCount() < 3 ||
        node.InputCount() > 5 || !node.InputPtr(0) || !node.InputPtr(1) || !node.InputPtr(2) ||
        node.OutputCount() != 1 || !node.OutputPtr(0) || !node.Input(0).HasKnownRank() ||
        !node.Output(0).HasKnownRank()) {
        return false;
    }
    detail::ShapeEvalMemo memo;
    const auto eval_const_vec = [&](const ::spacemit::framework::SpineTensor & tensor,
                                    std::vector<int64_t> *                     values) {
        std::vector<detail::ShapeDimTerm> terms;
        if (!detail::EvalShapeVector(tensor, graph, terms, 0, &memo)) return false;
        values->clear();
        values->reserve(terms.size());
        for (const auto & t : terms) {
            if (!t.is_const) return false;
            values->push_back(t.value);
        }
        return true;
    };
    std::vector<int64_t> starts, ends, axes, steps;
    if (!eval_const_vec(node.Input(1), &starts) || !eval_const_vec(node.Input(2), &ends)) {
        return false;
    }
    if (node.InputCount() > 3 && node.InputPtr(3) && node.Input(3).Exists()) {
        if (!eval_const_vec(node.Input(3), &axes)) return false;
    } else {
        axes.reserve(starts.size());
        for (size_t i = 0; i < starts.size(); ++i) axes.push_back(static_cast<int64_t>(i));
    }
    if (node.InputCount() > 4 && node.InputPtr(4) && node.Input(4).Exists()) {
        if (!eval_const_vec(node.Input(4), &steps)) return false;
    } else {
        steps.assign(starts.size(), 1);
    }
    if (starts.size() != ends.size() || axes.size() != starts.size() || steps.size() != starts.size()) {
        return false;
    }
    const auto data_shape = node.Input(0).Dim();
    const auto declared   = node.Output(0).Dim();
    if (data_shape.size() != declared.size()) {
        return false;
    }
    auto                        output = data_shape;
    std::unordered_set<int64_t> seen;
    const auto                  rank = static_cast<int64_t>(data_shape.size());
    for (size_t i = 0; i < axes.size(); ++i) {
        int64_t axis = axes[i];
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank || !seen.insert(axis).second || steps[i] == 0) {
            return false;
        }
        if (data_shape[static_cast<size_t>(axis)] >= 0) {
            const auto range = ::common::NormalizeSliceRange(data_shape[static_cast<size_t>(axis)], starts[i], ends[i],
                                                             steps[i]);
            output[static_cast<size_t>(axis)] = range.size;
        } else {
            output[static_cast<size_t>(axis)] = -1;
        }
    }
    for (size_t d = 0; d < output.size(); ++d) {
        if (output[d] >= 0 && declared[d] >= 0 && output[d] != declared[d]) {
            return false;
        }
    }
    if (starts_out) *starts_out = std::move(starts);
    if (ends_out) *ends_out = std::move(ends);
    if (axes_out) *axes_out = std::move(axes);
    if (steps_out) *steps_out = std::move(steps);
    return true;
}

}  // namespace onnxruntime::spacemit
