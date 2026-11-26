// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/mlir/spine_mlir_capability.h"
#include "backend/spine_graph_validation.h"
#include "paddle/frontend/utils.h"
#include "utils/spine_node_attributes.h"

namespace spacemit::backend {
namespace {
using Attr = utils::SpineNodeAttributes;
using framework::SpineNode;

bool Float(DLDataType type) {
    return type == core::dtype::kFloat32 || type == core::dtype::kFloat16;
}

bool SignedCastType(DLDataType type) {
    return Float(type) || type == core::dtype::kFloat64 || type == core::dtype::kInt8 || type == core::dtype::kInt16 ||
           type == core::dtype::kInt32 || type == core::dtype::kInt64;
}

bool KnownMismatch(int64_t a, int64_t b) {
    return a >= 0 && b >= 0 && a != b;
}

}  // namespace

bool ReadMlirScalarInitializer(const framework::SpineGraph &  graph,
                               const framework::SpineTensor * tensor,
                               int64_t &                      value) {
    if (!tensor) {
        return false;
    }
    const auto * proto = graph.GetConstantInitializer(tensor->Name());
    const auto   shape = tensor->Dim();
    if (!proto || (shape.size() != 0 && shape != core::SpineDims{ 1 })) {
        return false;
    }
    if (tensor->Type() == core::dtype::kInt64) {
        if (proto->has_raw_data() && proto->raw_data().size() == sizeof(int64_t)) {
            std::memcpy(&value, proto->raw_data().data(), sizeof(int64_t));
            return true;
        }
        if (proto->int64_data_size() == 1) {
            value = proto->int64_data(0);
            return true;
        }
    } else if (tensor->Type() == core::dtype::kInt32) {
        if (proto->has_raw_data() && proto->raw_data().size() == sizeof(int32_t)) {
            int32_t small;
            std::memcpy(&small, proto->raw_data().data(), sizeof(int32_t));
            value = small;
            return true;
        }
        if (proto->int32_data_size() == 1) {
            value = proto->int32_data(0);
            return true;
        }
    }
    return false;
}

namespace {

bool Check(const SpineNode & node, const framework::SpineGraph & graph) {
    static const std::unordered_set<std::string> ops{ "Conv",
                                                      "Relu",
                                                      "Sigmoid",
                                                      "Softmax",
                                                      "Div",
                                                      "Clip",
                                                      "Add",
                                                      "Mul",
                                                      "HardSigmoid",
                                                      "MaxPool",
                                                      "Transpose",
                                                      "GlobalAveragePool",
                                                      "Flatten",
                                                      "Gemm",
                                                      "BatchGemm",
                                                      "Cast",
                                                      "MatMul",
                                                      "Reshape",
                                                      "Concat",
                                                      "Split",
                                                      "Gather",
                                                      "Gelu",
                                                      "LayerNormalization",
                                                      "Sub",
                                                      "Resize",
                                                      "Slice" };
    const auto &                                 op = node.OpType();
    if (!ops.count(op) || node.InputCount() == 0 || !node.InputPtr(0) || node.OutputCount() == 0 ||
        !node.OutputPtr(0)) {
        return false;
    }
    if (!node.OpDomain().empty() && node.OpDomain() != "ai.onnx" && node.OpDomain() != "com.ms.internal.nhwc" &&
        node.OpDomain() != "com.microsoft") {
        return false;
    }
    auto *     mutable_node = const_cast<SpineNode *>(&node);
    const auto input        = onnxruntime::spacemit::OnnxLogicalShape(node.Input(0));
    const auto output       = onnxruntime::spacemit::OnnxLogicalShape(node.Output(0));
    if (op == "Cast") {
        return node.OutputCount() == 1 && SignedCastType(node.Input(0).Type()) && SignedCastType(node.Output(0).Type());
    }
    if (!Float(node.Input(0).Type()) || node.Output(0).Type() != node.Input(0).Type()) {
        return false;
    }
    if (op == "Conv" || op == "MaxPool") {
        if (input.size() != 4 || output.size() != 4 || node.OutputCount() != 1) {
            return false;
        }
        const auto pad = Attr::GetAutoPad(mutable_node);
        if (pad != utils::AutoPadType::NOTSET && pad != utils::AutoPadType::VALID) {
            return false;
        }
        const auto kernel    = Attr::GetKernelShape(mutable_node);
        const auto strides   = Attr::GetStrides(mutable_node, 2);
        const auto dilations = Attr::GetDilations(mutable_node, 2);
        const auto pads      = Attr::GetPads(mutable_node, 2);
        if (kernel.size() != 2 || strides.size() != 2 || dilations.size() != 2 || pads.size() != 4) {
            return false;
        }
        for (size_t i = 0; i < 2; ++i) {
            if (kernel[i] <= 0 || strides[i] <= 0 || dilations[i] <= 0 || pads[i] < 0 || pads[i + 2] < 0) {
                return false;
            }
        }
        if (op == "MaxPool") {
            return node.InputCount() == 1 &&
                   Attr::GetAttributes(mutable_node, "ceil_mode", std::optional<int64_t>{ 0 }) == 0 &&
                   Attr::GetAttributes(mutable_node, "storage_order", std::optional<int64_t>{ 0 }) == 0;
        }
        if (node.InputCount() < 2 || !node.InputPtr(1) || node.Input(1).Dim().size() != 4 ||
            node.Input(1).Type() != node.Input(0).Type()) {
            return false;
        }
        const auto weights = node.Input(1).Dim();
        const auto group   = Attr::GetGroup(mutable_node);
        if (group <= 0 || (input[3] >= 0 && input[3] % group) || weights[0] <= 0 || weights[0] % group ||
            (input[3] >= 0 && weights[1] != input[3] / group)) {
            return false;
        }
        const auto activation = Attr::GetAttributes(mutable_node, "activation", std::optional<std::string>{ "" });
        return activation.empty() || activation == "Relu" || activation == "Clip" || activation == "Swish" ||
               activation == "HardSwish";
    }
    if (op == "GlobalAveragePool") {
        return input.size() == 4 && output.size() == 4 && !KnownMismatch(output[1], 1) && !KnownMismatch(output[2], 1);
    }
    if (op == "Flatten") {
        auto axis = Attr::GetAxis(mutable_node, 1);
        if (axis < 0) {
            axis += input.size();
        }
        return input.size() == 4 && output.size() == 2 && axis == 1;
    }
    if (op == "Resize") {
        if (input.size() != 4 || output.size() != 4 || node.OutputCount() != 1) {
            return false;
        }
        const auto mode  = Attr::GetAttributes(mutable_node, "mode", std::optional<std::string>{ "nearest" });
        const auto coord = Attr::GetAttributes(mutable_node, "coordinate_transformation_mode",
                                               std::optional<std::string>{ "half_pixel" });
        if (mode != "nearest" || (coord != "nearest" && coord != "asymmetric" && coord != "half_pixel")) {
            return false;
        }
        // The lowering implements floor(index / 2), including its nearest mode.
        const auto nearest =
            Attr::GetAttributes(mutable_node, "nearest_mode", std::optional<std::string>{ "round_prefer_floor" });
        if ((coord == "asymmetric" && nearest != "floor") ||
            (coord == "half_pixel" && nearest != "round_prefer_floor")) {
            return false;
        }
        if (std::any_of(input.begin(), input.end(), [](int64_t dim) { return dim > INT64_MAX / 2; })) {
            return false;
        }
        const bool nhwc = !KnownMismatch(output[0], input[0]) && !KnownMismatch(output[3], input[3]) &&
                          (input[1] < 0 || !KnownMismatch(output[1], input[1] * 2)) &&
                          (input[2] < 0 || !KnownMismatch(output[2], input[2] * 2));
        const bool nchw = !KnownMismatch(output[0], input[0]) && !KnownMismatch(output[1], input[1]) &&
                          (input[2] < 0 || !KnownMismatch(output[2], input[2] * 2)) &&
                          (input[3] < 0 || !KnownMismatch(output[3], input[3] * 2));
        return nhwc || nchw;
    }
    if (op == "Slice") {
        if (node.InputCount() < 3 || node.InputCount() > 4 || input.size() != output.size()) {
            return false;
        }
        int64_t start, end, axis = 1;
        if (!ReadMlirScalarInitializer(graph, node.InputPtr(1), start) ||
            !ReadMlirScalarInitializer(graph, node.InputPtr(2), end) ||
            (node.InputCount() == 4 && node.InputPtr(3) && !ReadMlirScalarInitializer(graph, node.InputPtr(3), axis))) {
            return false;
        }
        if (axis < 0) {
            axis += input.size();
        }
        if (axis != 1 || input.size() < 2 || input[1] != 4 || output[1] != 2 || start < 0 || start > 2 ||
            end != start + 2) {
            return false;
        }
        for (size_t i = 0; i < input.size(); ++i) {
            if (i != 1 && KnownMismatch(input[i], output[i])) {
                return false;
            }
        }
    }
    if (op == "Gather") {
        if (node.InputCount() != 2 || !node.InputPtr(1)) {
            return false;
        }
        int64_t index;
        if (!onnxruntime::spacemit::OnnxLogicalShape(node.Input(1)).empty() ||
            !ReadMlirScalarInitializer(graph, node.InputPtr(1), index) || output.empty() ||
            output.size() + 1 != input.size()) {
            return false;
        }
        const auto rank = static_cast<int64_t>(input.size());
        auto       axis = Attr::GetAxis(mutable_node, 0);
        if (axis < 0) {
            axis += rank;
        }
        return axis >= 0 && axis < rank && (input[axis] < 0 || (index >= -input[axis] && index < input[axis]));
    }
    if (op == "Gemm" || op == "MatMul" || op == "BatchGemm") {
        if (node.InputCount() < 2 || !node.InputPtr(1) || input.size() < 2 || node.Input(1).Dim().size() < 2 ||
            node.Input(1).Type() != node.Input(0).Type()) {
            return false;
        }
        if (op == "Gemm" && (input.size() != 2 || node.Input(1).Dim().size() != 2 || output.size() != 2 ||
                             Attr::GetAttributes(mutable_node, "alpha", std::optional<float>{ 1.f }) != 1.f ||
                             Attr::GetAttributes(mutable_node, "beta", std::optional<float>{ 1.f }) != 1.f ||
                             Attr::GetAttributes(mutable_node, "transA", std::optional<int64_t>{ 0 }) != 0)) {
            return false;
        }
        if (node.InputCount() > 2 && node.InputPtr(2)) {
            const auto bias = node.Input(2).Dim();
            if (bias.size() != 1 || output.empty() || KnownMismatch(bias[0], output.back()) ||
                node.Input(2).Type() != node.Output(0).Type()) {
                return false;
            }
        }
    }
    if (op == "Clip") {
        if (input.empty()) {
            return false;
        }
        for (size_t i = 1; i < node.InputCount(); ++i) {
            if (!node.InputPtr(i)) {
                continue;
            }
            const auto shape = node.Input(i).Dim();
            if (!shape.empty() && shape != core::SpineDims{ 1 }) {
                return false;
            }
        }
    }
    if (op == "Softmax" || op == "Div") {
        if (output.empty() || std::any_of(output.begin(), output.end(), [](int64_t d) { return d == 0; })) {
            return false;
        }
    }
    if (op == "Gelu") {
        const auto approximate = Attr::GetAttributes(mutable_node, "approximate", std::optional<std::string>{ "none" });
        if (approximate != "none" && approximate != "tanh") {
            return false;
        }
    }
    if (op == "LayerNormalization" && node.OutputCount() != 1) {
        return false;
    }
    return true;
}
}  // namespace

bool IsMlirNodeSupported(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    try {
        return Check(node, graph);
    } catch (const std::exception &) {
        return false;
    }
}

void CheckAndLegalizeMlirGraph(framework::SpineGraph & graph) {
    detail::CheckGraphNodes(graph, "mlir", [&](const SpineNode & node) {
        return detail::IsNodeSupportedInChannelLast(
            node, [&](const SpineNode & view) { return IsMlirNodeSupported(view, graph); });
    });
}
}  // namespace spacemit::backend
