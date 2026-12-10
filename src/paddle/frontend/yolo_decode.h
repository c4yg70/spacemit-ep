// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/common/yolo_decode_geometry.h"
#include "paddle/frontend/utils.h"

namespace onnxruntime::spacemit {

inline bool IsYoloDecodeSource(const ::spacemit::framework::SpineNode & node) {
    return node.OpDomain() == "spacemit_functions" && node.OpType() == "YoloDecode";
}

inline bool ResolveYoloDecode(const ::spacemit::framework::SpineNode & node) {
    namespace dtype = ::spacemit::core::dtype;
    int64_t classes, bins;
    if (!IsYoloDecodeSource(node) || node.SinceVersion() != 1 || node.InputCount() != 5 ||
        node.OutputCount() != 1 || !node.OutputPtr(0) || !node.Output(0).Exists() ||
        node.Attributes().size() != 2 || !ReadOnnxInteger(node, "num_class", 0, &classes) ||
        !ReadOnnxInteger(node, "reg_max", 0, &bins) || classes <= 0 || bins <= 0) return false;

    const auto is_float = [](const ::spacemit::framework::SpineTensor & tensor) {
        if (const auto * declared = tensor.GetDeclaredType()) {
            const auto type = declared->tensor_type().elem_type();
            return type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 || type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
        }
        return tensor.Type() == dtype::kFloat16 || tensor.Type() == dtype::kFloat32;
    };
    for (const auto * input : node.Inputs()) {
        if (!input || !input->Exists() || !is_float(*input)) return false;
    }
    if (!is_float(node.Output(0)) || node.Input(0).Type() != node.Output(0).Type()) return false;
    const auto flat = OnnxLogicalShape(node.Input(1));
    if (flat.size() != 1 || (flat[0] >= 0 && flat[0] != bins)) return false;

    // The ONNX function reshapes its flat DFL projection and uses two as
    // the center divisor. Check those canonical operands against the PIR geometry.
    const std::array<std::vector<int64_t>, 6> shapes{OnnxLogicalShape(node.Input(0)), {1, bins, 1, 1},
        OnnxLogicalShape(node.Input(2)), OnnxLogicalShape(node.Input(3)), {1}, OnnxLogicalShape(node.Input(4))};
    try {
        return MatchesLogicalShape(node.Output(0), ::common::YoloDecodeOutputShape(shapes, classes, 4, false, false));
    } catch (const std::invalid_argument &) {
        return false;
    }
}

}  // namespace onnxruntime::spacemit
