// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/common/grid_sample_geometry.h"
#include "paddle/frontend/utils.h"

namespace onnxruntime::spacemit {

struct GridSampleConfig {
    std::string mode{"bilinear"};
    bool align_corners{false};
    bool channels_last{false};
};

inline bool ResolveGridSample(const ::spacemit::framework::SpineNode & node, GridSampleConfig * config = nullptr,
                              bool require_static = false) {
    using namespace ::spacemit::framework;
    if (node.InputCount() != 2 || node.OutputCount() != 1 || !node.InputPtr(0) || !node.InputPtr(1) ||
        !node.OutputPtr(0)) return false;
    const auto & domain = node.OpDomain();
    const int version = node.SinceVersion();
    GridSampleConfig result;
    result.channels_last = domain == kMSInternalNHWCDomain;
    const bool microsoft = domain == kMSDomain || (result.channels_last && version == 1);
    if (!domain.empty() && domain != kOnnxDomainAlias && !result.channels_last && !microsoft) return false;
    if (version > 0 && (microsoft ? version != 1 : version < 16)) return false;
    if (!ReadOnnxFlag(node, "align_corners", false, &result.align_corners)) return false;
    const char * linear_mode = version >= 20 ? "linear" : "bilinear";
    for (const auto & [name, attr] : node.Attributes()) {
        if (name == "align_corners") continue;
        if (attr.type() != ONNX_NAMESPACE::AttributeProto::STRING) return false;
        if (name == "mode") {
            if (attr.s() == "nearest") {
                result.mode = "nearest";
            } else if (attr.s() != linear_mode && !(version == 0 && !microsoft && attr.s() == "linear")) {
                return false;
            }
        } else if (name != "padding_mode" || attr.s() != "zeros") {
            return false;
        }
    }

    // Capability sees the original ONNX type, including types that SpineTensor::Type
    // cannot represent. Generated graph nodes can carry only internal metadata.
    const auto element_bytes = [](const SpineTensor & tensor) {
        if (const auto * declared = tensor.GetDeclaredType()) {
            if (!declared->has_tensor_type()) return 0;
            const auto type = declared->tensor_type().elem_type();
            return type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 ? 2 :
                   type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT ? 4 : 0;
        }
        if (tensor.Dim().empty()) return 0;
        const auto dtype = tensor.Type();
        return dtype == ::spacemit::core::dtype::kFloat16 ? 2 : dtype == ::spacemit::core::dtype::kFloat32 ? 4 : 0;
    };
    const auto x_bytes = element_bytes(node.Input(0));
    const auto grid_bytes = element_bytes(node.Input(1));
    if (element_bytes(node.Output(0)) != x_bytes || (microsoft && grid_bytes != x_bytes)) return false;
    const auto expected = ::common::ResolveGridSampleShape(node.Input(0).Dim(), node.Input(1).Dim(),
                                                           result.channels_last, x_bytes, grid_bytes, require_static);
    if (expected.empty()) return false;
    const auto output = OnnxLogicalShape(node.Output(0));
    if (require_static || !output.empty() || node.Output(0).GetShape()) {
        if (!::common::GridSampleShapeFits(output, x_bytes, require_static) ||
            !MatchesLogicalShape(node.Output(0), expected)) return false;
    }
    if (config) *config = std::move(result);
    return true;
}

}  // namespace onnxruntime::spacemit
