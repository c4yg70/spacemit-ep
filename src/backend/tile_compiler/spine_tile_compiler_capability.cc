// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/tile_compiler/spine_tile_compiler_capability.h"
#include "backend/spine_graph_validation.h"
#include "core/env.h"
#include "framework/spine_graph.h"
#include "optimizer/spine_graph_transformer.h"
#include "paddle/frontend/grid_sample.h"
#include "paddle/frontend/utils.h"

namespace spacemit::backend {

using ::onnxruntime::spacemit::ResolveConvTranspose;
using ::onnxruntime::spacemit::ResolveDepthToSpace;
using ::onnxruntime::spacemit::ResolveGather;
using ::onnxruntime::spacemit::ResolveReduceMean;
using ::onnxruntime::spacemit::ResolveRotaryEmbedding;
using ::onnxruntime::spacemit::ResolveShapeView;
using ::onnxruntime::spacemit::SupportsQdq;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

namespace {

bool HasTypedUnaryIo(const SpineNode & op) {
    return op.InputCount() == 1U && op.OutputCount() == 1U && op.InputPtr(0) != nullptr && op.OutputPtr(0) != nullptr;
}

bool SupportsHardUnary(const SpineNode & op) {
    if (!HasTypedUnaryIo(op) || op.Input(0).Type() != op.Output(0).Type()) {
        return false;
    }
    const auto dtype = op.Input(0).Type();
    return dtype == core::dtype::kFloat16 || dtype == core::dtype::kFloat32;
}

bool SupportsFloatPrimitive(const SpineNode & op, bool binary) {
    if (op.InputCount() != (binary ? 2U : 1U) || op.OutputCount() != 1U || !op.OutputPtr(0)) {
        return false;
    }
    const auto dtype = op.Output(0).Type();
    if (dtype != core::dtype::kFloat16 && dtype != core::dtype::kFloat32) {
        return false;
    }
    const auto output = op.Output(0).Dim();
    if (output.empty() || output.size() > 4) {
        return false;
    }
    size_t output_rank = 0;
    for (size_t slot = 0; slot < op.InputCount(); ++slot) {
        if (!op.InputPtr(slot)) {
            return false;
        }
        output_rank = std::max(output_rank, op.Input(slot).Dim().size());
    }
    if (output.size() != output_rank) {
        return false;
    }
    auto expected = output;
    std::fill(expected.begin(), expected.end(), 1);
    for (size_t slot = 0; slot < op.InputCount(); ++slot) {
        if (!op.InputPtr(slot) || op.Input(slot).Type() != dtype) {
            return false;
        }
        const auto shape = op.Input(slot).Dim();
        if (shape.size() > output.size() || (!binary && shape != output)) {
            return false;
        }
        int64_t bytes = ::spacemit::core::DTypeBytes(dtype);
        for (size_t axis = 0; axis < shape.size(); ++axis) {
            const auto dim      = shape[axis];
            const auto out_axis = output.size() - shape.size() + axis;
            if (dim <= 0 || dim > std::numeric_limits<int64_t>::max() / bytes ||
                (dim != 1 && dim != output[out_axis])) {
                return false;
            }
            bytes *= dim;
            expected[out_axis] = std::max(expected[out_axis], dim);
        }
    }
    int64_t bytes = ::spacemit::core::DTypeBytes(dtype);
    for (auto dim : output) {
        if (dim <= 0 || dim > std::numeric_limits<int64_t>::max() / bytes) {
            return false;
        }
        bytes *= dim;
    }
    return expected == output;
}

bool SupportsCast(const SpineNode & op) {
    if (!HasTypedUnaryIo(op)) {
        return false;
    }
    const auto in_dtype  = op.Input(0).Type();
    const auto out_dtype = op.Output(0).Type();
    switch (core::DTypeKey(in_dtype)) {
        case core::DTypeKey(core::dtype::kFloat32):
            return out_dtype == core::dtype::kFloat16 || out_dtype == core::dtype::kInt32 ||
                   out_dtype == core::dtype::kInt64;
        case core::DTypeKey(core::dtype::kFloat16):
            return out_dtype == core::dtype::kFloat32 || out_dtype == core::dtype::kInt32 ||
                   out_dtype == core::dtype::kInt64;
        case core::DTypeKey(core::dtype::kUInt8):
            return out_dtype == core::dtype::kFloat32 || out_dtype == core::dtype::kInt32 ||
                   out_dtype == core::dtype::kInt64;
        case core::DTypeKey(core::dtype::kInt32):
            return out_dtype == core::dtype::kFloat32 || out_dtype == core::dtype::kInt64 ||
                   out_dtype == core::dtype::kUInt8;
        case core::DTypeKey(core::dtype::kInt64):
            return out_dtype == core::dtype::kFloat32 || out_dtype == core::dtype::kFloat16 ||
                   out_dtype == core::dtype::kInt32 || out_dtype == core::dtype::kUInt8;
        default:
            return false;
    }
}

bool SupportsResize(const SpineNode & op) {
    if (op.InputCount() != 3 || op.OutputCount() != 1 || !op.InputPtr(0) || !op.InputPtr(2) || !op.OutputPtr(0) ||
        !op.Input(2).IsConstant() || op.Input(2).Type() != core::dtype::kFloat32 ||
        op.Input(2).Dim() != SpineDims{ 4 }) {
        return false;
    }
    const auto dtype = op.Input(0).Type();
    if ((dtype != core::dtype::kFloat32 && dtype != core::dtype::kFloat16) || op.Output(0).Type() != dtype) {
        return false;
    }
    const auto & in  = op.Input(0).Dim();
    const auto & out = op.Output(0).Dim();
    if (in.size() != 4 || out.size() != 4 || in[0] != out[0] || in[3] != out[3]) {
        return false;
    }
    for (size_t i = 0; i < 4; ++i) {
        if (in[i] <= 0 || out[i] < in[i] || out[i] % in[i] != 0) {
            return false;
        }
    }
    const auto text = [&](const char * key, const char * fallback) -> std::string {
        const auto it = op.Attributes().find(key);
        return it == op.Attributes().end()                                 ? fallback :
               it->second.type() == ONNX_NAMESPACE::AttributeProto::STRING ? it->second.s() :
                                                                             "";
    };
    if (text("data_format", "NHWC") != "NHWC") {
        return false;
    }
    const auto mode    = text("mode", "nearest");
    const auto coord   = text("coordinate_transformation_mode", "half_pixel");
    const auto nearest = text("nearest_mode", "round_prefer_floor");
    if ((mode != "linear" && mode != "nearest") || (coord != "asymmetric" && coord != "half_pixel") ||
        (mode == "nearest" && nearest != "floor" && nearest != "round_prefer_floor")) {
        return false;
    }
    // The kernel ABI implements ordinary 2-D interpolation, without antialias,
    // extrapolation, or an axes-subset remapping of the ONNX scale vector.
    for (const char * key : { "antialias", "exclude_outside" }) {
        const auto it = op.Attributes().find(key);
        if (it != op.Attributes().end() &&
            (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT || it->second.i() != 0)) {
            return false;
        }
    }
    return op.Attributes().count("axes") == 0 && text("keep_aspect_ratio_policy", "stretch") == "stretch";
}

bool SupportsSlice(const SpineNode & op) {
    // Static positive-step Slice. Explicit steps are folded from initializer
    // bytes before partitioning; reverse views remain outside this contract.
    if ((op.InputCount() < 3 || op.InputCount() > 5) || op.OutputCount() != 1 || !op.InputPtr(0) || !op.OutputPtr(0) ||
        op.Input(0).Type() != op.Output(0).Type() || op.Input(0).Dim().size() != op.Output(0).Dim().size()) {
        return false;
    }
    for (const auto extent : op.Input(0).Dim()) {
        if (extent <= 0) {
            return false;
        }
    }
    for (const auto extent : op.Output(0).Dim()) {
        if (extent <= 0) {
            return false;
        }
    }
    for (size_t i = 1; i < op.InputCount(); ++i) {
        if (i >= 3 && (!op.InputPtr(i) || op.Input(i).Name().empty())) {
            continue;
        }
        if (!op.InputPtr(i) || !op.Input(i).IsConstant() || op.Input(i).Dim().size() != 1 ||
            (op.Input(i).Type() != core::dtype::kInt64 && op.Input(i).Type() != core::dtype::kInt32) ||
            op.Input(i).Dim() != op.Input(1).Dim()) {
            return false;
        }
    }
    if (op.InputCount() == 5 && op.InputPtr(4) && !op.Input(4).Name().empty()) {
        const auto steps = op.Attributes().find("steps");
        if (steps == op.Attributes().end() || steps->second.type() != ONNX_NAMESPACE::AttributeProto::INTS ||
            steps->second.ints_size() != op.Input(4).Dim()[0]) {
            return false;
        }
        for (auto step : steps->second.ints()) {
            if (step <= 0) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

void SpineTileCompilerCapability::CheckAndLegalizeGraph(framework::SpineGraph & graph) {
    optimizer::SpineGraphTransformer::FoldShapeOpConstantAttrs(graph);
    detail::CheckGraphNodes(graph, "tile_compiler",
                            [](const SpineNode & node) { return detail::IsNodeSupportedInChannelLast(node, Support); });
}

bool SpineTileCompilerCapability::Support(const SpineNode & op) {
    if (op.OpType() == "AveragePool") {
        const auto & attrs   = op.Attributes();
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

    if (op.OpType() == "AveragePool" || op.OpType() == "MaxPool") {
        // Local 1D/3D semantic ops execute in Default; TC lowers only Pool2D.
        return op.InputCount() > 0 && op.InputPtr(0) && op.Input(0).Dim().size() == 4;
    }
    if (op.OpType() == "ConvTranspose") {
        return op.InputCount() >= 2 && op.Input(0).Dim().size() == 4 && ResolveConvTranspose(op);
    }
    if (op.OpType() == "Neg" || op.OpType() == "Softplus") {
        return (op.OpDomain().empty() || op.OpDomain() == "ai.onnx") && op.Attributes().empty() &&
               SupportsFloatPrimitive(op, false);
    }
    if (op.OpType() == "PRelu") {
        // ONNX broadcasts the slope to the data, never the data to the slope.
        return SupportsFloatPrimitive(op, true) && op.Input(0).Dim() == op.Output(0).Dim();
    }
    if (op.OpType() == "Erf" || op.OpType() == "Sqrt" || op.OpType() == "Log" || op.OpType() == "Sin" ||
        op.OpType() == "Cos" || op.OpType() == "Pow") {
        return SupportsFloatPrimitive(op, op.OpType() == "Pow");
    }
    if (op.OpType() == "GridSample") {
        return ::onnxruntime::spacemit::ResolveGridSample(op, nullptr, true);
    }
    if (op.OpType() == "RotaryEmbedding") {
        return ResolveRotaryEmbedding(op);
    }
    if (op.OpType() == "Softmax" || op.OpType() == "LogSoftmax") {
        if (!::onnxruntime::spacemit::ResolveSoftmaxAxis(op)) {
            return false;
        }
        if (op.SinceVersion() > 0 && op.SinceVersion() < 13) {
            // Dynamic restoration requires Shape64, which has no TC lowering.
            // Empty views also remain outside the compiler geometry contract.
            const auto shape = op.Input(0).Dim();
            return std::all_of(shape.begin(), shape.end(), [](int64_t dim) { return dim > 0; });
        }
        return true;
    }
    if (op.OpType() == "ReduceMean" || op.OpType() == "ReduceSum") {
        return ResolveReduceMean(op);
    }
    if (op.OpType() == "Squeeze" || op.OpType() == "Unsqueeze") {
        return ResolveShapeView(op);
    }
    if (op.OpType() == "Gather") {
        return ResolveGather(op);
    }
    if (op.OpType() == "Cast") {
        return SupportsCast(op);
    }
    if (op.OpType() == "QuantizeLinear" || op.OpType() == "DequantizeLinear") {
        return SupportsQdq(op);
    }
    if (op.OpType() == "DepthToSpace") {
        return ResolveDepthToSpace(op);
    }
    if (op.OpType() == "Resize") {
        return SupportsResize(op);
    }
    if (op.OpType() == "Slice") {
        return SupportsSlice(op);
    }
    if (op.OpType() == "HardSigmoid" || op.OpType() == "HardSwish") {
        return SupportsHardUnary(op);
    }
    return SupportedOpTypes().count(op.OpType()) > 0;
}

const std::unordered_set<std::string> & SpineTileCompilerCapability::SupportedOpTypes() {
    // The claim set normally closes over import -> specialization -> lowering.
    // Native Gather preserves logical index rank through import and lowering.
    // An incomplete claim would pass ORT capability selection but fail when
    // lowering the complete graph, far from the decision. Entries were
    // audited one by one; the false ones removed:
    //   ConvInteger / ReduceMin        — not importable (no importer mapping)
    //   LeakyRelu / BatchNormalization / InstanceNormalization /
    //   ReduceMax
    //                                 — importable but no spine-kernel lowering
    // tile_compiler_op_test.cc checks the remaining capability closure.
    static const std::unordered_set<std::string> kSupportedOps = {
        "DepthToSpace",
        "GridSample",
        // Convolution (im2col+mmt4d / direct)
        "Conv",
        "ConvTranspose",

        // Elementwise activation (unary lowering family)
        "Relu",
        "Sigmoid",
        "HardSigmoid",
        "HardSwish",
        "Tanh",
        "Clip",
        "Gelu",

        // Guarded standalone primitives also keep unfused normalization/GELU
        // decompositions executable when their intermediates are observable.
        "Log",
        "Neg",
        "Softplus",
        "Sin",
        "Cos",
        "RotaryEmbedding",
        "Erf",
        "Pow",
        "Sqrt",
        "ReduceMean",
        "ReduceSum",
        "LayerNormalization",

        // Unary dtype conversion (guarded by the registered pair matrix)
        "Cast",

        // Signed QDQ boundaries; dtype and constant parameter checks above.
        "QuantizeLinear",
        "DequantizeLinear",

        // Elementwise binary (broadcast lowering family)
        "Add",
        "Sub",
        "Mul",
        "Div",
        "PRelu",

        // Matrix operations
        "MatMul",
        "Gemm",

        // Pooling (window + global row-table family)
        "MaxPool",
        "AveragePool",
        "GlobalAveragePool",
        "GlobalMaxPool",

        // Static NHWC integer upsampling, guarded by SupportsResize.
        "Resize",

        // Constant-index Gather lowers through explicit output-axis maps and a strided kernel.
        "Gather",

        // Shape operations (atomic boundaries)
        "Reshape",
        "Transpose",
        "Flatten",
        "Squeeze",
        "Unsqueeze",
        "Split",
        "Concat",
        "Slice",

        // Softmax family (atomic reduce-with-extent)
        "Softmax",
        "LogSoftmax",
    };
    return kSupportedOps;
}

}  // namespace spacemit::backend
