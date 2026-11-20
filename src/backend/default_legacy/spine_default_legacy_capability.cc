// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default_legacy/spine_default_legacy_capability.h"

#include "backend/spine_graph_validation.h"
#include "framework/spacemit_plugin_registry.h"

namespace spacemit::operators {
using namespace detail;

namespace {
bool IsDefaultLegacyNodeSupported(const SpineNode & node) {
    const auto plugins = framework::PluginRegistry::Instance().Registrations();
    if (std::any_of(plugins.begin(), plugins.end(), [&](const auto & registration) {
            return registration.kind == plugin::PluginOperatorKind::FullOperator &&
                   registration.domain == node.OpDomain() && registration.op_type == node.OpType();
        })) {
        return true;
    }
    if (node.OpType() == "AveragePool") {
        const auto & attrs   = node.Attributes();
        const auto   include = attrs.find("count_include_pad");
        if (include == attrs.end() || include->second.i() == 0) {
            const auto pads = attrs.find("pads");
            if (pads != attrs.end() && std::any_of(pads->second.ints().begin(), pads->second.ints().end(),
                                                   [](int64_t pad) { return pad != 0; })) {
                return false;
            }
            const auto auto_pad = attrs.find("auto_pad");
            if (auto_pad != attrs.end() &&
                (auto_pad->second.s() == "SAME_UPPER" || auto_pad->second.s() == "SAME_LOWER")) {
                return false;
            }
        }
    }
    if (node.OpType() == "DepthToSpace") {
        return false;
    }
    if (node.OpType() == "QuantizeLinear" || node.OpType() == "DynamicQuantizeLinear") {
        return node.InputCount() && node.InputPtr(0) && node.Input(0).Type() == core::dtype::kFloat32;
    }
    if (node.OpType() == "DequantizeLinear") {
        return node.OutputCount() && node.OutputPtr(0) && node.Output(0).Type() == core::dtype::kFloat32;
    }
    if (node.OpType() == "ReduceMax") {
        return node.InputCount() && node.InputPtr(0) &&
               (node.Input(0).Type() == core::dtype::kFloat32 || node.Input(0).Type() == core::dtype::kFloat16);
    }
    const auto & op = node.OpType();
    if (op == "Pad" || op == "Tile" || op == "Expand") {
        // Keep the legacy dtype limits at its own compile boundary.
        const auto supports = [&](int type) {
            return type != ONNX_NAMESPACE::TensorProto::INT64 &&
                   (op != "Pad" || type != ONNX_NAMESPACE::TensorProto::BOOL);
        };
        return supports(InputElemType(&node, 0)) && supports(OutputElemType(&node, 0));
    }
    return true;
}
}  // namespace

void CheckAndLegalizeDefaultLegacyGraph(SpineGraph & graph) {
    backend::detail::CheckGraphNodes(graph, "default_legacy", IsDefaultLegacyNodeSupported);
}

bool IsLstmSupported(const SpineNode * node, const SpineGraph & graph) {
    if (node == nullptr || !LstmAttributesSupported(node)) {
        return false;
    }
    if (IsOptionalInputPresent(node, 4) || IsOptionalInputPresent(node, 7)) {
        return false;
    }
    const int w_type = InputElemType(node, 1);
    const int r_type = InputElemType(node, 2);
    if (!IsOnnxFloat(w_type) || w_type != r_type) {
        return false;
    }
    if (!IsConstantWeight(node, graph, 1, w_type) || !IsConstantWeight(node, graph, 2, r_type)) {
        return false;
    }
    const int x_type = InputElemType(node, 0);
    if (x_type != ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED && x_type != w_type) {
        return false;
    }
    const int y_type = OutputElemType(node, 0);
    if (y_type != ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED && y_type != w_type) {
        return false;
    }
    return HasY(node);
}

bool IsDynamicQuantizeLstmSupported(const SpineNode * node, const SpineGraph & graph) {
    if (node == nullptr || !LstmAttributesSupported(node)) {
        return false;
    }

    const auto & inputs = node->Inputs();
    if (inputs.size() < 12) {
        return false;
    }
    if (IsOptionalInputPresent(node, 4) || IsOptionalInputPresent(node, 7)) {
        return false;
    }
    if (!IsConstantInt8Weight(node, graph, 1) || !IsConstantInt8Weight(node, graph, 2)) {
        return false;
    }
    if (!IsOptionalInputPresent(node, 8) || !graph.IsConstantInitializer(inputs[8]->Name()) ||
        !IsOptionalInputPresent(node, 9) || !graph.IsConstantInitializer(inputs[9]->Name()) ||
        !IsOptionalInputPresent(node, 10) || !graph.IsConstantInitializer(inputs[10]->Name()) ||
        !IsOptionalInputPresent(node, 11) || !graph.IsConstantInitializer(inputs[11]->Name())) {
        return false;
    }
    return HasY(node);
}

bool IsEinsumOuterProductEquation(const std::string & equation) {
    const auto eq    = StripWhitespace(equation);
    const auto arrow = eq.find("->");
    if (arrow == std::string::npos) {
        return false;
    }

    const auto lhs   = eq.substr(0, arrow);
    const auto rhs   = eq.substr(arrow + 2);
    const auto comma = lhs.find(',');
    if (comma == std::string::npos || lhs.find(',', comma + 1) != std::string::npos) {
        return false;
    }
    if (eq.find("...") != std::string::npos) {
        return false;
    }

    const auto term0 = lhs.substr(0, comma);
    const auto term1 = lhs.substr(comma + 1);
    return term0.size() == 1 && term1.size() == 1 && term0 != term1 && rhs.size() == 2 && rhs[0] == term0[0] &&
           rhs[1] == term1[0];
}

}  // namespace spacemit::operators
