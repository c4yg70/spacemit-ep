// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "framework/spine_graph.h"

namespace spacemit::operators {
using core::SpineDType;
using framework::SpineGraph;
using framework::SpineNode;

namespace detail {

inline bool IsOptionalInputPresent(const SpineNode * node, size_t index) {
    const auto & inputs = node->Inputs();
    return index < inputs.size() && inputs[index] != nullptr && inputs[index]->Exists();
}

inline bool LstmAttributesSupported(const SpineNode * node) {
    const auto & attrs  = node->Attributes();
    auto         dir_it = attrs.find("direction");
    if (dir_it != attrs.end() && dir_it->second.s() != "forward") {
        return false;
    }

    auto forget_it = attrs.find("input_forget");
    if (forget_it != attrs.end() && forget_it->second.i() != 0) {
        return false;
    }

    auto layout_it = attrs.find("layout");
    if (layout_it != attrs.end() && layout_it->second.i() != 0) {
        return false;
    }

    auto clip_it = attrs.find("clip");
    if (clip_it != attrs.end() && clip_it->second.f() != 0.0f) {
        return false;
    }

    auto hidden_it = attrs.find("hidden_size");
    if (hidden_it == attrs.end() || hidden_it->second.i() <= 0) {
        return false;
    }

    auto act_it = attrs.find("activations");
    if (act_it != attrs.end() && act_it->second.strings_size() > 0) {
        if (act_it->second.strings_size() != 3 || act_it->second.strings(0) != "Sigmoid" ||
            act_it->second.strings(1) != "Tanh" || act_it->second.strings(2) != "Tanh") {
            return false;
        }
    }
    return true;
}

inline bool IsConstantWeight(const SpineNode * node, const SpineGraph & graph, size_t index, int elem_type) {
    const auto & inputs = node->Inputs();
    if (index >= inputs.size() || inputs[index] == nullptr || !inputs[index]->Exists()) {
        return false;
    }
    if (!graph.IsConstantInitializer(inputs[index]->Name())) {
        return false;
    }
    const auto * type_proto = inputs[index]->GetDeclaredType();
    if (type_proto == nullptr || !type_proto->has_tensor_type()) {
        return false;
    }
    return type_proto->tensor_type().elem_type() == elem_type;
}

inline bool IsConstantInt8Weight(const SpineNode * node, const SpineGraph & graph, size_t index) {
    return IsConstantWeight(node, graph, index, ONNX_NAMESPACE::TensorProto_DataType_INT8) ||
           IsConstantWeight(node, graph, index, ONNX_NAMESPACE::TensorProto_DataType_UINT8);
}

inline int InputElemType(const SpineNode * node, size_t index) {
    const auto & inputs = node->Inputs();
    if (index >= inputs.size() || inputs[index] == nullptr || !inputs[index]->Exists()) {
        return ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED;
    }
    const auto * type_proto = inputs[index]->GetDeclaredType();
    if (type_proto == nullptr || !type_proto->has_tensor_type()) {
        return ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED;
    }
    return type_proto->tensor_type().elem_type();
}

inline int OutputElemType(const SpineNode * node, size_t index) {
    const auto & outputs = node->Outputs();
    if (index >= outputs.size() || outputs[index] == nullptr || !outputs[index]->Exists()) {
        return ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED;
    }
    const auto * type_proto = outputs[index]->GetDeclaredType();
    if (type_proto == nullptr || !type_proto->has_tensor_type()) {
        return ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED;
    }
    return type_proto->tensor_type().elem_type();
}

inline bool IsOnnxFloat(int elem_type) {
    return elem_type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT ||
           elem_type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
}

inline bool IsLstmFloat(SpineDType t) {
    return t == SpineDType::kFloat32 || t == SpineDType::kFloat16;
}

inline bool HasY(const SpineNode * node) {
    const auto & outputs = node->Outputs();
    return !outputs.empty() && outputs[0] != nullptr && outputs[0]->Exists();
}

}  // namespace detail

namespace detail {

inline std::string StripWhitespace(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
            out.push_back(c);
        }
    }
    return out;
}

}  // namespace detail

void CheckAndLegalizeDefaultLegacyGraph(SpineGraph & graph);

bool IsLstmSupported(const SpineNode *, const SpineGraph &);
bool IsDynamicQuantizeLstmSupported(const SpineNode *, const SpineGraph &);
bool IsEinsumOuterProductEquation(const std::string &);
}  // namespace spacemit::operators
