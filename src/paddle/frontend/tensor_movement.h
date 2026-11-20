// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/common/ddim.h"
#include "paddle/common/pad_geometry.h"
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

}  // namespace onnxruntime::spacemit
