// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "backend/spine_graph_validation.h"
#include "paddle/common/einsum_contraction.h"
#include "paddle/common/matmul_integer.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/layer_norm_utils.h"
#include "paddle/frontend/bitwise.h"
#include "paddle/frontend/compare.h"
#include "paddle/frontend/constant_of_shape.h"
#include "paddle/frontend/grid_sample.h"
#include "paddle/frontend/logical.h"
#include "paddle/frontend/lstm.h"
#include "paddle/frontend/tensor_movement.h"
#include "paddle/frontend/utils.h"
#include "paddle/frontend/where.h"
#include "paddle/frontend/yolo_decode.h"
#include "paddle/phi_meta/core/dim_utils.h"
#include "utils/spine_node_attributes.h"

namespace spacemit::operator_impl {
namespace {

bool IsScalarDType(DLDataType dtype) {
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kBool):
        case core::DTypeKey(core::dtype::kInt8):
        case core::DTypeKey(core::dtype::kUInt8):
        case core::DTypeKey(core::dtype::kInt16):
        case core::DTypeKey(core::dtype::kUInt16):
        case core::DTypeKey(core::dtype::kInt32):
        case core::DTypeKey(core::dtype::kUInt32):
        case core::DTypeKey(core::dtype::kInt64):
        case core::DTypeKey(core::dtype::kUInt64):
        case core::DTypeKey(core::dtype::kFloat16):
        case core::DTypeKey(core::dtype::kFloat32):
        case core::DTypeKey(core::dtype::kFloat64):
            return true;
        default:
            return false;
    }
}

bool IsNumericDType(DLDataType dtype) {
    return IsScalarDType(dtype) && dtype != core::dtype::kBool;
}

bool SupportsCast(DLDataType input, DLDataType output) {
    return IsScalarDType(input) && IsScalarDType(output);
}

bool ConstantInput(const framework::SpineNode & node, size_t index, const framework::SpineGraph & graph) {
    const auto * weight = index < node.InputCount() ? node.InputPtr(index) : nullptr;
    const bool   gemm   = node.OpType() == "Gemm";
    while (weight && !graph.IsConstantInitializer(weight->Name())) {
        const auto * producer = weight->GetProducer().GetNode();
        if (!producer || !producer->Input(0).Exists() ||
            (!producer->OpDomain().empty() && producer->OpDomain() != framework::kOnnxDomainAlias)) {
            return false;
        }
        if (producer->OpType() == "DequantizeLinear") {
            if (!producer->Input(1).Exists()) {
                return false;
            }
        } else if (!gemm || producer->OpType() != "Unsqueeze") {
            return false;
        }
        // A vector initializer can be presented to ONNX Gemm as a matrix
        // through Unsqueeze. Its axes and any DQ parameters must be immutable.
        for (size_t slot = 1; slot < producer->InputCount(); ++slot) {
            const auto * parameter = producer->InputPtr(slot);
            if (parameter && parameter->Exists() && !graph.IsConstantInitializer(parameter->Name())) {
                return false;
            }
        }
        weight = producer->InputPtr(0);
        if (!gemm) {
            return graph.IsConstantInitializer(weight->Name());
        }
    }
    return weight != nullptr;
}

bool SupportsEinsum(const framework::SpineNode & node) {
    namespace dtype = core::dtype;
    if (node.OpType() != "Einsum" || (!node.OpDomain().empty() && node.OpDomain() != "ai.onnx") ||
        (node.SinceVersion() > 0 && node.SinceVersion() < 12) || node.InputCount() != 2 || node.OutputCount() != 1 ||
        !node.Input(0).Exists() || !node.Input(1).Exists() || !node.OutputPtr(0)) {
        return false;
    }
    const auto float_width = [](const framework::SpineTensor & tensor) {
        const auto type = onnxruntime::spacemit::DTypeForCapability(tensor);
        return type == dtype::kFloat32 ? 4 : type == dtype::kFloat16 ? 2 : 0;
    };
    const auto width = float_width(node.Input(0));
    if (!width || float_width(node.Input(1)) != width || !node.Output(0).Exists() ||
        float_width(node.Output(0)) != width) {
        return false;
    }
    const auto attr = node.Attributes().find("equation");
    if (node.Attributes().size() != 1 || attr == node.Attributes().end() ||
        attr->second.type() != ONNX_NAMESPACE::AttributeProto::STRING) {
        return false;
    }
    auto plan = ::common::PlanEinsumContraction(attr->second.s(), { node.Input(0).Dim(), node.Input(1).Dim() }, width);
    return plan && node.Output(0).HasKnownRank() &&
           onnxruntime::spacemit::MatchesLogicalShape(node.Output(0), plan->output_shape);
}

// Admit a node independently of its consumers when the PIR legalization has an exact fallback.
bool SupportsMatMulInteger(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    namespace dtype = core::dtype;
    if (node.OpType() != "MatMulInteger" ||
        (!node.OpDomain().empty() && node.OpDomain() != framework::kOnnxDomainAlias) ||
        (node.SinceVersion() > 0 && node.SinceVersion() < 10) || !node.Attributes().empty() || node.InputCount() < 2 ||
        node.InputCount() > 4 || !node.Input(0).Exists() || !node.Input(1).Exists() || node.OutputCount() != 1 ||
        !node.OutputPtr(0) || !node.Output(0).Exists() || node.Output(0).Type() != dtype::kInt32) {
        return false;
    }

    const auto lhs = node.Input(0).Dim(), rhs = node.Input(1).Dim();
    if (lhs.size() < 2 || lhs.size() > ::common::DDim::kMaxRank || rhs.size() != 2 || rhs[0] <= 0 || rhs[1] <= 0 ||
        (lhs.back() >= 0 && lhs.back() != rhs[0])) {
        return false;
    }
    auto result   = lhs;
    result.back() = rhs[1];
    if (!onnxruntime::spacemit::MatchesLogicalShape(node.Output(0), result)) {
        return false;
    }

    const auto constant_bytes = [&](const std::string & name) -> std::string_view {
        // SpineGraph normalizes TensorProto's typed fields to raw bytes.
        const auto * initializer = graph.GetConstantInitializer(name);
        return initializer ? std::string_view(initializer->raw_data()) : std::string_view{};
    };

    int max_product = 1;
    for (int slot = 0; slot < 2; ++slot) {
        const auto type = node.Input(slot).Type();
        if (type != dtype::kUInt8 && type != dtype::kInt8) {
            return false;
        }
        const auto &     zero = node.Input(slot + 2);
        std::string_view bytes;
        if (zero.Exists()) {
            if (zero.Type() != type || !zero.HasKnownRank()) {
                return false;
            }
            const auto shape    = zero.Dim();
            const bool constant = graph.IsConstantInitializer(zero.Name());
            // The DQ dispatch accepts runtime scalar and immutable per-column encodings.
            if (shape.size() > 1 ||
                (!shape.empty() && shape[0] != 1 && (slot == 0 || shape[0] != rhs[1] || !constant))) {
                return false;
            }
            bytes = constant ? constant_bytes(zero.Name()) : std::string_view{};
            if (!bytes.empty() && bytes.size() != static_cast<uint64_t>(shape.empty() ? 1 : shape.front())) {
                return false;
            }
        }
        max_product *= ::common::matmul_integer::Magnitude(type == dtype::kInt8, zero.Exists(), bytes);
    }
    if (::common::matmul_integer::ExactInFloat(rhs[0], max_product)) {
        return true;
    }
    // Larger K exceeds FP32 exact integer fallback, so admit only the dynamic
    // quantized pattern that MatmulIntegerLegalizePass::FuseScaledDot lowers to
    // exact INT32 accumulation (DynamicQuantizeLinear -> MatMulInteger(const I8 W)
    // -> Cast(f32) -> Mul(Mul(act_scale, const weight_scale))).
    constexpr int64_t kMaxSafeInt32K = std::numeric_limits<int32_t>::max() / (255 * 128);
    if (rhs[0] > kMaxSafeInt32K || node.Input(1).Type() != dtype::kInt8 ||
        !graph.IsConstantInitializer(node.Input(1).Name()) || !node.Input(2).Exists()) {
        return false;
    }
    if (node.Input(3).Exists()) {
        const auto zero_bytes = constant_bytes(node.Input(3).Name());
        if (zero_bytes.empty() || !std::all_of(zero_bytes.begin(), zero_bytes.end(), [](char c) { return c == 0; })) {
            return false;
        }
    }
    const auto & lhs_prod = node.Input(0).GetProducer();
    const auto & zp_prod  = node.Input(2).GetProducer();
    const auto * dql      = lhs_prod.GetNode();
    if (!dql || dql != zp_prod.GetNode() || lhs_prod.GetIndex() != 0 || zp_prod.GetIndex() != 2 ||
        dql->OpType() != "DynamicQuantizeLinear" ||
        (!dql->OpDomain().empty() && dql->OpDomain() != framework::kOnnxDomainAlias) || dql->OutputCount() != 3 ||
        !dql->Output(1).Exists() || dql->Output(1).Type() != dtype::kFloat32) {
        return false;
    }
    auto * dot_out = node.Outputs()[0];
    if (!dot_out || dot_out->IsGraphOutput() || dot_out->GetConsumers().size() != 1) {
        return false;
    }
    const auto * cast = dot_out->GetConsumers()[0].GetNode();
    if (!cast || cast->OpType() != "Cast" ||
        (!cast->OpDomain().empty() && cast->OpDomain() != framework::kOnnxDomainAlias) || cast->InputCount() != 1 ||
        cast->OutputCount() != 1 || !cast->Output(0).Exists() || cast->Output(0).Type() != dtype::kFloat32) {
        return false;
    }
    auto * cast_out = cast->Outputs()[0];
    if (!cast_out || cast_out->IsGraphOutput() || cast_out->GetConsumers().size() != 1) {
        return false;
    }
    const auto other_mul_input = [&](const framework::SpineNode *   op,
                                     const framework::SpineTensor * known) -> const framework::SpineTensor * {
        if (!op || op->OpType() != "Mul" ||
            (!op->OpDomain().empty() && op->OpDomain() != framework::kOnnxDomainAlias) || op->InputCount() != 2 ||
            op->OutputCount() != 1 || !op->Output(0).Exists() || op->Output(0).Type() != dtype::kFloat32) {
            return nullptr;
        }
        if (op->InputPtr(0) == known) {
            return op->InputPtr(1);
        }
        if (op->InputPtr(1) == known) {
            return op->InputPtr(0);
        }
        return nullptr;
    };
    const auto * scaled     = cast_out->GetConsumers()[0].GetNode();
    const auto * multiplier = other_mul_input(scaled, cast_out);
    if (!multiplier || !onnxruntime::spacemit::MatchesLogicalShape(scaled->Output(0), result)) {
        return false;
    }
    const auto * w_scale = other_mul_input(multiplier->GetProducer().GetNode(), dql->OutputPtr(1));
    if (!w_scale || w_scale->Type() != dtype::kFloat32 || !graph.IsConstantInitializer(w_scale->Name())) {
        return false;
    }
    const auto scale_shape = w_scale->Dim();
    return scale_shape.empty() || (scale_shape.size() == 1 && (scale_shape[0] == 1 || scale_shape[0] == rhs[1]));
}
}  // namespace

bool IsDefaultNodeSupported(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    if (node.OpType() == "Einsum") {
        return SupportsEinsum(node);
    }
    if (onnxruntime::spacemit::IsYoloDecodeSource(node)) {
        return onnxruntime::spacemit::ResolveYoloDecode(node);
    }
    if (node.OpType() == "Where") {
        return onnxruntime::spacemit::ResolveWhere(node);
    }
    if (onnxruntime::spacemit::IsCompareOp(node.OpType())) {
        return onnxruntime::spacemit::ResolveCompare(node);
    }
    if (onnxruntime::spacemit::IsLogicalOp(node.OpType())) {
        return onnxruntime::spacemit::ResolveLogical(node);
    }
    if (onnxruntime::spacemit::IsBitwiseOp(node.OpType())) {
        return onnxruntime::spacemit::ResolveBitwise(node);
    }
    if (node.OpType() == "ConstantOfShape") {
        return onnxruntime::spacemit::ResolveConstantOfShape(node, graph);
    }
    if (node.OpType() == "GatherElements") {
        return onnxruntime::spacemit::ResolveGatherElements(node, nullptr, /*allow_dynamic=*/true);
    }
    if (node.OpType() == "GridSample") {
        return onnxruntime::spacemit::ResolveGridSample(node);
    }
    if (onnxruntime::spacemit::IsLstmSource(node)) {
        return onnxruntime::spacemit::ResolveDefaultLstm(node, graph);
    }
    if (node.OpType() == "DynamicQuantizeMatMul") {
        return onnxruntime::spacemit::SupportsDefaultDynamicQuantizeMatMul(node);
    }
    if (node.OpType() == "MatMulInteger") {
        return SupportsMatMulInteger(node, graph);
    }
    if (node.OpType() != "Gelu" &&
        !(node.OpType() == "SkipSimplifiedLayerNormalization" && node.OpDomain() == "com.microsoft") &&
        !node.OpDomain().empty() && node.OpDomain() != "ai.onnx" && node.OpDomain() != "com.ms.internal.nhwc") {
        return false;
    }
    static const std::unordered_set<std::string> ops{ "ReduceMean",
                                                      "ReduceMax",
                                                      "ReduceSum",
                                                      "ArgMax",
                                                      "ArgMin",
                                                      "DynamicQuantizeLinear",
                                                      "DepthToSpace",
                                                      "RotaryEmbedding",
                                                      "Resize",
                                                      "Conv",
                                                      "ConvTranspose",
                                                      "MatMul",
                                                      "Gemm",
                                                      "Relu",
                                                      "LeakyRelu",
                                                      "HardSigmoid",
                                                      "HardSwish",
                                                      "Sigmoid",
                                                      "Swish",
                                                      "Gelu",
                                                      "Elu",
                                                      "Celu",
                                                      "Selu",
                                                      "Clip",
                                                      "Sqrt",
                                                      "Abs",
                                                      "Neg",
                                                      "Log",
                                                      "Erf",
                                                      "Reciprocal",
                                                      "Softplus",
                                                      "Softsign",
                                                      "Sin",
                                                      "Cos",
                                                      "Tan",
                                                      "Sinh",
                                                      "Cosh",
                                                      "Tanh",
                                                      "Floor",
                                                      "Ceil",
                                                      "Add",
                                                      "Sub",
                                                      "Mul",
                                                      "Div",
                                                      "Pow",
                                                      "PRelu",
                                                      "QuantizeLinear",
                                                      "DequantizeLinear",
                                                      "Cast",
                                                      "Shape",
                                                      "Flatten",
                                                      "Reshape",
                                                      "Squeeze",
                                                      "Unsqueeze",
                                                      "Identity",
                                                      "Transpose",
                                                      "Split",
                                                      "Concat",
                                                      "Slice",
                                                      "Pad",
                                                      "Tile",
                                                      "Expand",
                                                      "Softmax",
                                                      "LogSoftmax",
                                                      "LayerNormalization",
                                                      "RMSNormalization",
                                                      "SimplifiedLayerNormalization",
                                                      "SkipSimplifiedLayerNormalization",
                                                      "InstanceNormalization",
                                                      "BatchNormalization",
                                                      "GroupNormalization",
                                                      "Gather",
                                                      "MaxPool",
                                                      "AveragePool",
                                                      "GlobalAveragePool",
                                                      "GlobalMaxPool" };
    if (!ops.count(node.OpType())) {
        return false;
    }
    if (node.InputCount() == 0 || !node.InputPtr(0) || node.OutputCount() == 0 || !node.OutputPtr(0)) {
        return false;
    }
    const auto & op    = node.OpType();
    const auto & attrs = node.Attributes();
    if (attrs.count("activation") || attrs.count("fused_activation")) {
        return false;
    }
    const bool binary = op == "Add" || op == "Mul" || op == "Sub" || op == "Div" || op == "Pow" || op == "PRelu";
    if (binary && (attrs.count("axis") || attrs.count("broadcast") ||
                   (op != "PRelu" && node.SinceVersion() > 0 && node.SinceVersion() < 7))) {
        return false;
    }
    if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div") {
        if (node.InputCount() != 2 || !node.InputPtr(1) || node.OutputCount() != 1) {
            return false;
        }
        const auto dtype = node.Output(0).Type();
        if (node.Input(0).Type() != dtype || node.Input(1).Type() != dtype) {
            return false;
        }
        if (dtype != core::dtype::kFloat32 && dtype != core::dtype::kFloat16 && dtype != core::dtype::kInt32 &&
            dtype != core::dtype::kInt64) {
            return false;
        }
    }
    if (op == "Shape") {
        return onnxruntime::spacemit::ResolveShape(node);
    }
    if (op == "ReduceMean" || op == "ReduceMax" || op == "ReduceSum") {
        return onnxruntime::spacemit::ResolveReduction(node, nullptr, &graph);
    }
    if (op == "ArgMax" || op == "ArgMin") {
        return onnxruntime::spacemit::ResolveArgReduction(node);
    }
    if (op == "Softmax" || op == "LogSoftmax") {
        return onnxruntime::spacemit::ResolveSoftmaxAxis(node);
    }
    if (op == "QuantizeLinear" || op == "DequantizeLinear") {
        return onnxruntime::spacemit::SupportsQdq(node, onnxruntime::spacemit::kDefaultQdqFormat);
    }
    if (op == "DynamicQuantizeLinear") {
        return onnxruntime::spacemit::ResolveDynamicQuantizeLinear(node);
    }
    if (op == "DepthToSpace") {
        return onnxruntime::spacemit::ResolveDepthToSpace(node);
    }
    if (op == "RotaryEmbedding") {
        return onnxruntime::spacemit::ResolveRotaryEmbedding(node);
    }
    if (op == "ConvTranspose") {
        return ::onnxruntime::spacemit::ResolveConvTranspose(node, nullptr, &graph, /*allow_half_weight_scale=*/true,
                                                             /*allow_dynamic=*/true);
    }
    if (op == "Resize") {
        const auto & in   = node.Input(0).Dim();
        const auto & out  = node.Output(0).Dim();
        const auto   rank = in.size();
        if (rank < 3 || rank > 5 || out.size() != rank || node.InputCount() != 3 || !node.InputPtr(2) ||
            !graph.IsConstantInitializer(node.Input(2).Name()) || node.Input(2).Type() != core::dtype::kFloat32 ||
            node.Input(2).Dim() != core::SpineDims{ int64_t(rank) } || node.OutputCount() != 1 ||
            node.Input(0).Type() != node.Output(0).Type() ||
            (node.Input(0).Type() != core::dtype::kFloat32 && node.Input(0).Type() != core::dtype::kFloat16 &&
             node.Input(0).Type() != core::dtype::kInt8) ||
            in.front() != out.front() || in.back() != out.back()) {
            return false;
        }
        for (size_t axis = 0; axis < rank; ++axis) {
            if (in[axis] <= 0 || out[axis] < in[axis] || out[axis] % in[axis]) {
                return false;
            }
        }
        const auto text = [&](const char * key, const char * fallback) -> std::string {
            const auto it = attrs.find(key);
            return it == attrs.end()                                           ? fallback :
                   it->second.type() == ONNX_NAMESPACE::AttributeProto::STRING ? it->second.s() :
                                                                                 "";
        };
        const auto mode = text("mode", "nearest"), coord = text("coordinate_transformation_mode", "half_pixel");
        const auto nearest = text("nearest_mode", "round_prefer_floor");
        if ((mode != "nearest" && mode != "linear") || (coord != "asymmetric" && coord != "half_pixel") ||
            (mode == "nearest" && nearest != "floor" && nearest != "round_prefer_floor") ||
            text("data_format", rank == 3 ? "NWC" :
                                rank == 4 ? "NHWC" :
                                            "NDHWC") != (rank == 3 ? "NWC" :
                                                         rank == 4 ? "NHWC" :
                                                                     "NDHWC") ||
            attrs.count("axes") || text("keep_aspect_ratio_policy", "stretch") != "stretch") {
            return false;
        }
        for (const char * key : { "antialias", "exclude_outside" }) {
            const auto it = attrs.find(key);
            if (it != attrs.end() && (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT || it->second.i())) {
                return false;
            }
        }
        // The capability view reorders shapes before layout propagation; scales
        // still have their ONNX axis order. The importer validates their bytes
        // after layout propagation has transformed the constant as well.
        return true;
    }
    if (op == "Flatten") {
        return onnxruntime::spacemit::ResolveFlatten(node);
    }
    if (op == "Gather") {
        return onnxruntime::spacemit::ResolveGather(node, nullptr, /*allow_dynamic=*/true);
    }
    if (onnxruntime::spacemit::IsExtendedNormalization(op)) {
        return onnxruntime::spacemit::SupportsExtendedNormalization(node);
    }
    if (op == "BatchNormalization") {
        return onnxruntime::spacemit::SupportsBatchNormalization(node);
    }
    if (op == "LayerNormalization") {
        if (node.InputCount() < 2 || node.InputCount() > 3 || !node.InputPtr(1) || node.OutputCount() != 1 ||
            (node.Input(0).Type() != core::dtype::kFloat32 && node.Input(0).Type() != core::dtype::kFloat16) ||
            node.Output(0).Type() != node.Input(0).Type()) {
            return false;
        }
        const auto & shape     = node.Input(0).Dim();
        const auto & out_shape = node.Output(0).Dim();
        if (shape.size() != out_shape.size()) {
            return false;
        }
        for (size_t d = 0; d < shape.size(); ++d) {
            if (shape[d] == 0 || out_shape[d] == 0 || (shape[d] > 0 && out_shape[d] > 0 && shape[d] != out_shape[d])) {
                return false;
            }
        }
        int64_t axis = -1;
        for (const auto & [key, attr] : attrs) {
            if (key == "axis" || key == "stash_type") {
                if (attr.type() != ONNX_NAMESPACE::AttributeProto::INT) {
                    return false;
                }
                if (key == "axis") {
                    axis = attr.i();
                } else if (attr.i() != 0 && attr.i() != 1) {
                    return false;
                }
            } else if (key == "epsilon") {
                if (attr.type() != ONNX_NAMESPACE::AttributeProto::FLOAT || !std::isfinite(attr.f()) || attr.f() < 0) {
                    return false;
                }
            } else {
                return false;
            }
        }
        const auto rank = static_cast<int64_t>(shape.size());
        if (axis < -rank || axis >= rank) {
            return false;
        }
        if (axis < 0) {
            axis += rank;
        }
        int64_t known_channels = 1;
        for (int64_t d = axis; d < rank; ++d) {
            if (shape[d] > 0) {
                if (known_channels > INT64_MAX / shape[d]) {
                    return false;
                }
                known_channels *= shape[d];
            }
        }
        core::SpineDims first_suffix;
        for (size_t slot = 1; slot < node.InputCount(); ++slot) {
            if (node.InputPtr(slot)) {
                if (node.Input(slot).Type() != node.Input(0).Type()) {
                    return false;
                }
                const auto & affine_dim = node.Input(slot).Dim();
                if (!paddle::dialect::LayerNormAffineMatches(shape, axis, affine_dim, /*require_static=*/false)) {
                    return false;
                }
                int64_t count = 1;
                for (auto extent : affine_dim) {
                    if (extent <= 0 || count > INT64_MAX / extent) {
                        return false;
                    }
                    count *= extent;
                }
                const auto            suffix_rank = static_cast<size_t>(rank - axis);
                const core::SpineDims affine_suffix(affine_dim.end() - suffix_rank, affine_dim.end());
                if (first_suffix.empty()) {
                    first_suffix = affine_suffix;
                } else if (affine_suffix != first_suffix) {
                    return false;
                }
            }
        }
        return true;
    }
    if (op == "Abs" || op == "Clip") {
        const auto in_dtype  = node.Input(0).Type();
        const auto out_dtype = node.Output(0).Type();
        if (!IsNumericDType(in_dtype) || out_dtype != in_dtype || node.OutputCount() != 1) {
            return false;
        }
        if (op == "Abs") {
            return node.InputCount() == 1;
        }
        if (node.InputCount() > 3) {
            return false;
        }
        for (size_t i = 1; i < node.InputCount(); ++i) {
            if (!node.InputPtr(i) || !node.Input(i).Exists()) {
                continue;
            }
            if (node.Input(i).Type() != in_dtype || !node.Input(i).HasKnownRank()) {
                return false;
            }
            const auto shape = node.Input(i).Dim();
            if (!shape.empty() && shape != core::SpineDims{ 1 }) {
                return false;
            }
        }
        return true;
    }
    if (op == "Transpose") {
        const auto width = core::DTypeBytes(node.Input(0).Type());
        return node.InputCount() == 1 && node.OutputCount() == 1 && node.Input(0).Type() == node.Output(0).Type() &&
               (width == 1 || width == 2 || width == 4 || width == 8);
    }
    if (op == "Cast") {
        if (node.OutputCount() != 1) {
            return false;
        }
        return SupportsCast(node.Input(0).Type(), node.Output(0).Type());
    }
    if (op == "Pad") {
        return onnxruntime::spacemit::ResolvePad(node, graph);
    }
    if (op == "Tile" || op == "Expand") {
        return onnxruntime::spacemit::ResolveTile(node, graph);
    }
    if (op == "MatMul") {
        if (node.InputCount() != 2 || !node.InputPtr(1) || node.OutputCount() != 1) {
            return false;
        }
        const auto dtype = node.Input(0).Type();
        if ((dtype != core::dtype::kFloat16 && dtype != core::dtype::kFloat32) || node.Input(1).Type() != dtype ||
            node.Output(0).Type() != dtype) {
            return false;
        }
        try {
            const auto output = phi::MatMulOutputDims(node.Input(0).Dim(), node.Input(1).Dim(), false, false);
            return onnxruntime::spacemit::MatchesLogicalShape(node.Output(0), output);
        } catch (const std::invalid_argument &) {
            return false;
        }
    }
    if (op == "Conv" || op == "Gemm") {
        if (!ConstantInput(node, 1, graph)) {
            return false;
        }
        const auto weight = node.Input(1).Dim();
        const auto input  = node.Input(0).Dim();
        if (op == "Conv") {
            return input.size() >= 3 && input.size() <= 5 && weight.size() == input.size();
        }
        if (weight.size() != 2 || input.size() < 2) {
            return false;
        }
        const auto trans_a = attrs.find("transA");
        if (trans_a != attrs.end() && trans_a->second.i() != 0) {
            return false;
        }
        const auto trans_b = attrs.find("transB");
        const auto columns = weight[trans_b != attrs.end() && trans_b->second.i() ? 0 : 1];
        return !node.Input(2).Exists() || node.Input(2).Dim() == core::SpineDims{ columns };
    }
    if (op == "Reshape" || op == "Squeeze" || op == "Unsqueeze" || op == "Split" || op == "Slice") {
        const bool runtime_shape_input =
            op == "Reshape" && node.InputCount() == 2 && node.InputPtr(1) && !node.Input(1).GetProducer().Exists() &&
            (node.Input(1).Type() == core::dtype::kInt64 || node.Input(1).Type() == core::dtype::kInt32) &&
            node.Input(1).Dim().size() == 1 && node.Input(1).Dim()[0] >= 0 &&
            node.Input(1).Dim()[0] <= ::common::DDim::kMaxRank;
        const bool shape_derived_reshape =
            op == "Reshape" &&
            (onnxruntime::spacemit::ResolveShapeDerivedReshape(node, graph, nullptr, /*allow_runtime_shape=*/true) ||
             runtime_shape_input);
        const bool shape_derived_slice = op == "Slice" && onnxruntime::spacemit::ResolveShapeDerivedSlice(node, graph);
        if (!shape_derived_slice) {
            for (size_t i = 1; i < node.InputCount(); ++i) {
                if (shape_derived_reshape && i == 1) {
                    continue;
                }
                if (node.InputPtr(i) && !graph.IsConstantInitializer(node.Input(i).Name())) {
                    return false;
                }
            }
        }
    }
    if (op == "Split" || op == "Slice" || op == "Concat") {
        const auto width = core::DTypeBytes(node.Input(0).Type());
        if (width != 1 && width != 2 && width != 4 && width != 8) {
            return false;
        }
    }
    if (op == "MaxPool" || op == "AveragePool" || op == "GlobalAveragePool" || op == "GlobalMaxPool") {
        const auto rank = node.Input(0).Dim().size();
        if (rank < 3 || rank > 5 || node.OutputCount() != 1) {
            return false;
        }
    }
    return true;
}

void CheckAndLegalizeDefaultGraph(framework::SpineGraph & graph) {
    backend::detail::CheckGraphNodes(graph, "default", [&](const framework::SpineNode & node) {
        return backend::detail::IsNodeSupportedInChannelLast(
            node, [&](const framework::SpineNode & view) { return IsDefaultNodeSupported(view, graph); });
    });
}
}  // namespace spacemit::operator_impl
