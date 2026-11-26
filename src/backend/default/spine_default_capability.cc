// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "backend/spine_graph_validation.h"
#include "paddle/frontend/grid_sample.h"
#include "paddle/frontend/lstm.h"
#include "paddle/frontend/tensor_movement.h"
#include "paddle/frontend/utils.h"
#include "utils/spine_node_attributes.h"

namespace spacemit::operator_impl {
namespace {

bool SupportsCast(DLDataType input, DLDataType output) {
    switch (core::DTypeKey(input)) {
        case core::DTypeKey(core::dtype::kBool):
        case core::DTypeKey(core::dtype::kUInt8):
            return output == core::dtype::kFloat32 || output == core::dtype::kFloat16 ||
                   output == core::dtype::kInt32 || output == core::dtype::kInt64;
        case core::DTypeKey(core::dtype::kInt32):
            return output == core::dtype::kFloat32 || output == core::dtype::kFloat16 ||
                   output == core::dtype::kUInt8 || output == core::dtype::kBool || output == core::dtype::kInt64;
        case core::DTypeKey(core::dtype::kInt64):
            return output == core::dtype::kFloat32 || output == core::dtype::kFloat16 ||
                   output == core::dtype::kUInt8 || output == core::dtype::kBool || output == core::dtype::kInt32;
        case core::DTypeKey(core::dtype::kFloat32):
            return output == core::dtype::kFloat16 || output == core::dtype::kInt32 || output == core::dtype::kInt64;
        case core::DTypeKey(core::dtype::kFloat16):
            return output == core::dtype::kFloat32 || output == core::dtype::kInt32 || output == core::dtype::kInt64;
        default:
            return false;
    }
}

bool ConstantInput(const framework::SpineNode & node, size_t index, const framework::SpineGraph & graph) {
    const auto * tensor = index < node.InputCount() ? node.InputPtr(index) : nullptr;
    if (!tensor) {
        return false;
    }
    if (graph.IsConstantInitializer(tensor->Name())) {
        return true;
    }
    const auto & producer = tensor->GetProducer();
    const auto * dq       = producer.Exists() ? producer.GetNode() : nullptr;
    if (!dq || dq->OpType() != "DequantizeLinear" || dq->InputCount() < 2 || !dq->InputPtr(0) || !dq->InputPtr(1)) {
        return false;
    }
    for (const auto * input : dq->Inputs()) {
        if (input && !graph.IsConstantInitializer(input->Name())) {
            return false;
        }
    }
    return dq->InputCount() >= 2;
}
}  // namespace

bool IsDefaultNodeSupported(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    if (node.OpType() == "GridSample") {
        return onnxruntime::spacemit::ResolveGridSample(node);
    }
    if (onnxruntime::spacemit::IsLstmSource(node)) {
        return onnxruntime::spacemit::ResolveDefaultLstm(node, graph);
    }
    if (node.OpType() == "DynamicQuantizeMatMul") {
        return onnxruntime::spacemit::SupportsDefaultDynamicQuantizeMatMul(node);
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
        return onnxruntime::spacemit::SupportsQdq(node, true);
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
        return ::onnxruntime::spacemit::ResolveConvTranspose(node, nullptr, &graph);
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
        return onnxruntime::spacemit::ResolveGather(node);
    }
    if (onnxruntime::spacemit::IsExtendedNormalization(op)) {
        return onnxruntime::spacemit::SupportsExtendedNormalization(node);
    }
    if (op == "LayerNormalization") {
        if (node.InputCount() < 2 || node.InputCount() > 3 || !node.InputPtr(1) || node.OutputCount() != 1 ||
            (node.Input(0).Type() != core::dtype::kFloat32 && node.Input(0).Type() != core::dtype::kFloat16) ||
            node.Output(0).Type() != node.Input(0).Type() || node.Input(0).Dim() != node.Output(0).Dim()) {
            return false;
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
        const auto shape = node.Input(0).Dim();
        const auto rank  = static_cast<int64_t>(shape.size());
        if (axis < -rank || axis >= rank) {
            return false;
        }
        if (axis < 0) {
            axis += rank;
        }
        int64_t channels = 1;
        for (int64_t d = axis; d < rank; ++d) {
            if (shape[d] <= 0 || channels > INT64_MAX / shape[d]) {
                return false;
            }
            channels *= shape[d];
        }
        for (size_t slot = 1; slot < node.InputCount(); ++slot) {
            if (node.InputPtr(slot)) {
                if (node.Input(slot).Type() != node.Input(0).Type()) {
                    return false;
                }
                int64_t count = 1;
                for (auto extent : node.Input(slot).Dim()) {
                    if (extent <= 0 || count > INT64_MAX / extent) {
                        return false;
                    }
                    count *= extent;
                }
                if (count != channels) {
                    return false;
                }
                auto                  affine = node.Input(slot).Dim();
                const core::SpineDims suffix(shape.begin() + axis, shape.end());
                while (affine.size() > suffix.size() && affine.front() == 1) {
                    affine.erase(affine.begin());
                }
                if (affine != suffix) {
                    return false;
                }
            }
        }
        return true;
    }
    if (op == "Cast") {
        return node.OutputCount() == 1 && SupportsCast(node.Input(0).Type(), node.Output(0).Type());
    }
    if (op == "Pad") {
        return onnxruntime::spacemit::ResolvePad(node, graph);
    }
    if (op == "Tile" || op == "Expand") {
        return onnxruntime::spacemit::ResolveTile(node, graph);
    }
    if (op == "Conv" || op == "MatMul" || op == "Gemm") {
        if (op != "MatMul" && !ConstantInput(node, 1, graph)) {
            return false;
        }
        const auto weight = node.Input(1).Dim();
        const auto input  = node.Input(0).Dim();
        if (op == "Conv") {
            return input.size() >= 3 && input.size() <= 5 && weight.size() == input.size();
        }
        if (op == "MatMul") {
            if (input.size() < 2 || weight.size() < 2) {
                return false;
            }
            if (input.back() >= 0 && weight[weight.size() - 2] >= 0 && input.back() != weight[weight.size() - 2]) {
                return false;
            }
            const auto batch_rank = std::max(input.size(), weight.size()) - 2;
            for (size_t rev = 0; rev < batch_rank; ++rev) {
                const auto a = rev + 2 < input.size() ? input[input.size() - 3 - rev] : 1;
                const auto b = rev + 2 < weight.size() ? weight[weight.size() - 3 - rev] : 1;
                if (a >= 0 && b >= 0 && a != b && a != 1 && b != 1) {
                    return false;
                }
            }
            return true;
        }
        if (weight.size() != 2 || input.size() < 2) {
            return false;
        }
        if (op == "Gemm") {
            const auto trans_a = attrs.find("transA");
            if (trans_a != attrs.end() && trans_a->second.i() != 0) {
                return false;
            }
            const auto trans_b = attrs.find("transB");
            const auto columns = weight[trans_b != attrs.end() && trans_b->second.i() ? 0 : 1];
            if (node.InputCount() > 2 && node.InputPtr(2) && node.Input(2).Dim() != core::SpineDims{ columns }) {
                return false;
            }
        }
        return true;
    }
    if (op == "Reshape" || op == "Squeeze" || op == "Unsqueeze" || op == "Split" || op == "Slice") {
        for (size_t i = 1; i < node.InputCount(); ++i) {
            if (node.InputPtr(i) && !graph.IsConstantInitializer(node.Input(i).Name())) {
                return false;
            }
        }
    }
    if (op == "Split" || op == "Slice" || op == "Concat") {
        const auto width = core::DTypeBytes(node.Input(0).Type());
        if (width != 1 && width != 2 && width != 4) {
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
