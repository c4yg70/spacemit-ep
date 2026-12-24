// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/tile_compiler/spine_tile_compiler_capability.h"
#include "backend/spine_graph_validation.h"
#include "core/env.h"
#include "core/spine_exception.h"
#include "framework/spine_graph.h"
#include "optimizer/spine_graph_transformer.h"
#include "paddle/frontend/op_utils.h"

#include <string_view>
#include <unordered_map>

namespace spacemit::backend {

using ::onnxruntime::spacemit::ResolveBitwise;
using ::onnxruntime::spacemit::ResolveConstantOfShape;
using ::onnxruntime::spacemit::ResolveConvTranspose;
using ::onnxruntime::spacemit::ResolveDepthToSpace;
using ::onnxruntime::spacemit::ResolveGather;
using ::onnxruntime::spacemit::ResolveGatherElements;
using ::onnxruntime::spacemit::ResolveLogical;
using ::onnxruntime::spacemit::ResolveReduceMean;
using ::onnxruntime::spacemit::ResolveRotaryEmbedding;
using ::onnxruntime::spacemit::ResolveShapeView;
using ::onnxruntime::spacemit::SupportsQdq;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

namespace {

using TileSupportFn = bool (*)(const SpineNode &, const framework::SpineGraph *);

bool AlwaysSupported(const SpineNode &, const framework::SpineGraph *) {
    return true;
}

bool HasTypedUnaryIo(const SpineNode & op) {
    return op.InputCount() == 1U && op.OutputCount() == 1U && op.InputPtr(0) != nullptr && op.OutputPtr(0) != nullptr;
}

bool SupportsHardUnary(const SpineNode & op, const framework::SpineGraph *) {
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

bool IsSupportedScalarDType(DLDataType dtype) {
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kFloat16):
        case core::DTypeKey(core::dtype::kFloat32):
        case core::DTypeKey(core::dtype::kFloat64):
        case core::DTypeKey(core::dtype::kInt8):
        case core::DTypeKey(core::dtype::kUInt8):
        case core::DTypeKey(core::dtype::kInt16):
        case core::DTypeKey(core::dtype::kUInt16):
        case core::DTypeKey(core::dtype::kInt32):
        case core::DTypeKey(core::dtype::kUInt32):
        case core::DTypeKey(core::dtype::kInt64):
        case core::DTypeKey(core::dtype::kUInt64):
        case core::DTypeKey(core::dtype::kBool):
            return true;
        default:
            return false;
    }
}

bool IsSupportedNumericTensor(const framework::SpineTensor & tensor) {
    return IsSupportedScalarDType(tensor.Type()) && tensor.Type() != core::dtype::kBool;
}

bool HasStaticPositiveRank4Shape(const SpineDims & shape, DLDataType dtype) {
    if (shape.empty() || shape.size() > 4) {
        return false;
    }
    int64_t bytes = ::spacemit::core::DTypeBytes(dtype);
    if (bytes <= 0) {
        return false;
    }
    for (auto dim : shape) {
        if (dim <= 0 || dim > std::numeric_limits<int64_t>::max() / bytes) {
            return false;
        }
        bytes *= dim;
    }
    return true;
}

bool SupportsCast(const SpineNode & op, const framework::SpineGraph *) {
    if (!HasTypedUnaryIo(op)) {
        return false;
    }
    return IsSupportedScalarDType(op.Input(0).Type()) && IsSupportedScalarDType(op.Output(0).Type());
}

bool SupportsNumericAbs(const SpineNode & op, const framework::SpineGraph *) {
    if (!HasTypedUnaryIo(op) || !IsSupportedNumericTensor(op.Input(0)) || !IsSupportedNumericTensor(op.Output(0)) ||
        op.Input(0).Type() != op.Output(0).Type() || op.Input(0).Dim() != op.Output(0).Dim()) {
        return false;
    }
    return HasStaticPositiveRank4Shape(op.Output(0).Dim(), op.Output(0).Type());
}

bool SupportsNumericClip(const SpineNode & op, const framework::SpineGraph *) {
    if (op.InputCount() < 1 || op.InputCount() > 3 || op.OutputCount() != 1 || !op.InputPtr(0) || !op.OutputPtr(0)) {
        return false;
    }
    const auto dtype = op.Input(0).Type();
    if (!IsSupportedNumericTensor(op.Input(0)) || !IsSupportedNumericTensor(op.Output(0)) ||
        op.Output(0).Type() != dtype || op.Input(0).Dim() != op.Output(0).Dim() ||
        !HasStaticPositiveRank4Shape(op.Output(0).Dim(), dtype)) {
        return false;
    }
    for (size_t i = 1; i < op.InputCount(); ++i) {
        if (!op.InputPtr(i) || op.Input(i).Name().empty()) {
            continue;
        }
        if (op.Input(i).Type() != dtype || !op.Input(i).HasKnownRank()) {
            return false;
        }
        const auto shape = op.Input(i).Dim();
        if (!(shape.empty() || shape == SpineDims{ 1 })) {
            return false;
        }
    }
    return true;
}

bool SupportsConstantOfShape(const SpineNode & op, const framework::SpineGraph * graph) {
    if (graph != nullptr) {
        ::onnxruntime::spacemit::ConstantOfShapeConfig config;
        return ResolveConstantOfShape(op, *graph, &config, /*require_static_positive=*/true) && !config.shape.empty() &&
               config.shape.size() <= 4;
    }
    const auto & domain = op.OpDomain();
    if ((domain != framework::kOnnxDomain && domain != framework::kOnnxDomainAlias) ||
        (op.SinceVersion() != 0 && op.SinceVersion() < 9) || op.InputCount() != 1 || op.OutputCount() != 1 ||
        !op.InputPtr(0) || !op.Input(0).Exists() || !op.Input(0).IsConstant() ||
        op.Input(0).Type() != core::dtype::kInt64 || !op.OutputPtr(0) || !op.Output(0).Exists()) {
        return false;
    }
    DLDataType value_dtype = core::dtype::kFloat32;
    for (const auto & [name, attr] : op.Attributes()) {
        if (name != "value" || attr.type() != ONNX_NAMESPACE::AttributeProto::TENSOR ||
            !::onnxruntime::spacemit::DecodeConstantOfShapeValue(attr.t(), &value_dtype, nullptr)) {
            return false;
        }
    }
    const auto & out = op.Output(0);
    return ::onnxruntime::spacemit::DTypeForCapability(out) == value_dtype &&
           HasStaticPositiveRank4Shape(out.Dim(), value_dtype);
}

bool SupportsStaticRank4Broadcast(const SpineNode & op) {
    const auto out_dtype = op.Output(0).Type();
    if (!HasStaticPositiveRank4Shape(op.Output(0).Dim(), out_dtype)) {
        return false;
    }
    for (size_t i = 0; i < op.InputCount(); ++i) {
        const auto & shape = op.Input(i).Dim();
        if (shape.size() > 4) {
            return false;
        }
        int64_t bytes = ::spacemit::core::DTypeBytes(op.Input(i).Type());
        for (auto dim : shape) {
            if (dim <= 0 || dim > std::numeric_limits<int64_t>::max() / bytes) {
                return false;
            }
            bytes *= dim;
        }
    }
    return true;
}

bool SupportsLogicalOrBitwise(const SpineNode & op, bool logical) {
    if (logical ? !ResolveLogical(op) : !ResolveBitwise(op)) {
        return false;
    }
    return SupportsStaticRank4Broadcast(op);
}

bool SupportsResize(const SpineNode & op, const framework::SpineGraph *) {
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

bool SupportsSlice(const SpineNode & op, const framework::SpineGraph *) {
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

bool SupportsPool2d(const SpineNode & op, const framework::SpineGraph *) {
    // Local 1D/3D semantic ops execute in Default; TC lowers only Pool2D.
    return op.InputCount() > 0 && op.InputPtr(0) && op.Input(0).Dim().size() == 4;
}

bool SupportsAveragePool(const SpineNode & op, const framework::SpineGraph * graph) {
    const auto & attrs   = op.Attributes();
    const auto   include = attrs.find("count_include_pad");
    if (include == attrs.end() || include->second.i() == 0) {
        const auto pads = attrs.find("pads");
        if (pads != attrs.end() &&
            std::any_of(pads->second.ints().begin(), pads->second.ints().end(), [](int64_t pad) { return pad != 0; })) {
            return false;
        }
        const auto auto_pad = attrs.find("auto_pad");
        if (auto_pad != attrs.end() && (auto_pad->second.s() == "SAME_UPPER" || auto_pad->second.s() == "SAME_LOWER")) {
            return false;
        }
    }
    return SupportsPool2d(op, graph);
}

bool SupportsConvTranspose(const SpineNode & op, const framework::SpineGraph *) {
    return op.InputCount() >= 2 && op.Input(0).Dim().size() == 4 && ResolveConvTranspose(op);
}

bool SupportsStandardUnaryFloatPrimitive(const SpineNode & op, const framework::SpineGraph *) {
    return (op.OpDomain().empty() || op.OpDomain() == "ai.onnx") && op.Attributes().empty() &&
           SupportsFloatPrimitive(op, false);
}

bool SupportsUnaryFloatPrimitive(const SpineNode & op, const framework::SpineGraph *) {
    return SupportsFloatPrimitive(op, false);
}

bool SupportsBinaryFloatPrimitive(const SpineNode & op, const framework::SpineGraph *) {
    return SupportsFloatPrimitive(op, true);
}

bool SupportsRound(const SpineNode & op, const framework::SpineGraph *) {
    return ::onnxruntime::spacemit::ResolveRound(op) && SupportsFloatPrimitive(op, false);
}

bool SupportsMish(const SpineNode & op, const framework::SpineGraph *) {
    return ::onnxruntime::spacemit::ResolveMish(op) && SupportsFloatPrimitive(op, false);
}

bool SupportsThresholdedRelu(const SpineNode & op, const framework::SpineGraph *) {
    return ::onnxruntime::spacemit::ResolveThresholdedRelu(op) && SupportsFloatPrimitive(op, false);
}

bool SupportsExpm1(const SpineNode & op, const framework::SpineGraph *) {
    return ::onnxruntime::spacemit::ResolveExpm1(op) && SupportsFloatPrimitive(op, false);
}

bool SupportsLog1p(const SpineNode & op, const framework::SpineGraph *) {
    return ::onnxruntime::spacemit::ResolveLog1p(op) && SupportsFloatPrimitive(op, false);
}

bool HasMatchingStaticPositiveRank4Shape(const SpineNode & op) {
    return op.Input(0).Dim() == op.Output(0).Dim() &&
           HasStaticPositiveRank4Shape(op.Output(0).Dim(), op.Output(0).Type());
}

bool SupportsSign(const SpineNode & op, const framework::SpineGraph *) {
    return ::onnxruntime::spacemit::ResolveSign(op) && HasMatchingStaticPositiveRank4Shape(op);
}

bool SupportsShrink(const SpineNode & op, const framework::SpineGraph *) {
    return ::onnxruntime::spacemit::ResolveShrink(op) && HasMatchingStaticPositiveRank4Shape(op);
}

bool SupportsFloatBinaryArithmetic(const SpineNode & op, const framework::SpineGraph *) {
    if (op.InputCount() != 2U || op.OutputCount() != 1U || !op.InputPtr(0) || !op.InputPtr(1) || !op.OutputPtr(0)) {
        return false;
    }
    const auto dtype = op.Output(0).Type();
    return (dtype == core::dtype::kFloat16 || dtype == core::dtype::kFloat32) && op.Input(0).Type() == dtype &&
           op.Input(1).Type() == dtype;
}

bool SupportsGlu(const SpineNode & op, const framework::SpineGraph *) {
    return ::onnxruntime::spacemit::ResolveGlu(op) && SupportsFloatPrimitive(op, true);
}

bool SupportsPRelu(const SpineNode & op, const framework::SpineGraph *) {
    // ONNX broadcasts the slope to the data, never the data to the slope.
    return SupportsFloatPrimitive(op, true) && op.Input(0).Dim() == op.Output(0).Dim();
}

bool SupportsGridSample(const SpineNode & op, const framework::SpineGraph *) {
    return ::onnxruntime::spacemit::ResolveGridSample(op, nullptr, true);
}

bool SupportsRotaryEmbedding(const SpineNode & op, const framework::SpineGraph *) {
    return ResolveRotaryEmbedding(op);
}

bool SupportsSoftmax(const SpineNode & op, const framework::SpineGraph *) {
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

bool SupportsReduce(const SpineNode & op, const framework::SpineGraph *) {
    return ResolveReduceMean(op);
}

bool SupportsShapeView(const SpineNode & op, const framework::SpineGraph *) {
    return ResolveShapeView(op);
}

bool SupportsGather(const SpineNode & op, const framework::SpineGraph *) {
    return ResolveGather(op);
}

bool SupportsGatherElements(const SpineNode & op, const framework::SpineGraph *) {
    return ResolveGatherElements(op, nullptr, /*allow_dynamic=*/false) && op.Output(0).Dim().size() <= 4;
}

bool SupportsTranspose(const SpineNode & op, const framework::SpineGraph *) {
    return HasTypedUnaryIo(op) && op.Input(0).Type() == op.Output(0).Type() &&
           IsSupportedScalarDType(op.Input(0).Type()) &&
           HasStaticPositiveRank4Shape(op.Input(0).Dim(), op.Input(0).Type()) &&
           op.Input(0).Dim().size() == op.Output(0).Dim().size();
}

bool SupportsLogical(const SpineNode & op, const framework::SpineGraph *) {
    return SupportsLogicalOrBitwise(op, /*logical=*/true);
}

bool SupportsBitwise(const SpineNode & op, const framework::SpineGraph *) {
    return SupportsLogicalOrBitwise(op, /*logical=*/false);
}

bool SupportsBitShift(const SpineNode & op, const framework::SpineGraph *) {
    return ::onnxruntime::spacemit::ResolveBitShift(op) && SupportsStaticRank4Broadcast(op);
}

bool SupportsMod(const SpineNode & op, const framework::SpineGraph *) {
    return ::onnxruntime::spacemit::ResolveMod(op) && SupportsStaticRank4Broadcast(op);
}

bool SupportsTileQdq(const SpineNode & op, const framework::SpineGraph *) {
    return SupportsQdq(op, onnxruntime::spacemit::kTileQdqFormat);
}

bool SupportsDepthToSpace(const SpineNode & op, const framework::SpineGraph *) {
    return ResolveDepthToSpace(op);
}

bool SupportsReshape(const SpineNode & op, const framework::SpineGraph *) {
    if (op.InputCount() == 1U) {
        return op.InputPtr(0) != nullptr && op.Attributes().count("shape") > 0;
    }
    return op.InputCount() == 2U && op.InputPtr(0) != nullptr && op.InputPtr(1) != nullptr && op.Input(1).IsConstant();
}

std::unordered_map<std::string_view, TileSupportFn> BuildTileCapabilityRegistry() {
    // The claim set closes over import -> specialization -> lowering.
    // Native Gather preserves logical index rank through import and lowering.
    // Entries were audited one by one; unsupported ops omitted:
    //   ConvInteger / ReduceMin        — not importable (no importer mapping)
    //   LeakyRelu / BatchNormalization / InstanceNormalization / ReduceMax
    //                                 — importable but no spine-kernel lowering
    std::unordered_map<std::string_view, TileSupportFn> registry;
    registry.reserve(96);

    const auto add = [&](const char * op_type, TileSupportFn check) {
        if (op_type == nullptr || op_type[0] == '\0' || check == nullptr) {
            SPINE_THROW_LOGIC_ERROR("TileCompiler capability entry requires non-empty op type and predicate");
        }
        const auto [it, inserted] = registry.emplace(op_type, check);
        if (!inserted) {
            SPINE_THROW_LOGIC_ERROR("Duplicate TileCompiler capability entry for '{}'", op_type);
        }
    };

    // Spatial & convolution
    add("DepthToSpace", &SupportsDepthToSpace);
    add("GridSample", &SupportsGridSample);
    add("Conv", &AlwaysSupported);
    add("ConvTranspose", &SupportsConvTranspose);

    // Elementwise activation (unary lowering family)
    add("Relu", &AlwaysSupported);
    add("Sigmoid", &AlwaysSupported);
    add("HardSigmoid", &SupportsHardUnary);
    add("HardSwish", &SupportsHardUnary);
    add("Tanh", &AlwaysSupported);
    add("Clip", &SupportsNumericClip);
    add("Gelu", &AlwaysSupported);
    add("Mish", &SupportsMish);
    add("ThresholdedRelu", &SupportsThresholdedRelu);

    // Guarded standalone primitives also keep unfused normalization/GELU
    // decompositions executable when their intermediates are observable.
    add("Abs", &SupportsNumericAbs);
    add("Exp", &SupportsStandardUnaryFloatPrimitive);
    add("Expm1", &SupportsExpm1);
    add("Round", &SupportsRound);
    add("Sign", &SupportsSign);
    add("Shrink", &SupportsShrink);
    add("Log", &SupportsUnaryFloatPrimitive);
    add("Log1p", &SupportsLog1p);
    add("Neg", &SupportsStandardUnaryFloatPrimitive);
    add("Softplus", &SupportsStandardUnaryFloatPrimitive);
    add("Sin", &SupportsUnaryFloatPrimitive);
    add("Cos", &SupportsUnaryFloatPrimitive);
    add("RotaryEmbedding", &SupportsRotaryEmbedding);
    add("Erf", &SupportsUnaryFloatPrimitive);
    add("Pow", &SupportsBinaryFloatPrimitive);
    add("Sqrt", &SupportsUnaryFloatPrimitive);
    add("ReduceMean", &SupportsReduce);
    add("ReduceSum", &SupportsReduce);
    add("LayerNormalization", &AlwaysSupported);

    // Logical and bitwise elementwise families
    add("Not", &SupportsLogical);
    add("And", &SupportsLogical);
    add("Or", &SupportsLogical);
    add("Xor", &SupportsLogical);
    add("BitwiseNot", &SupportsBitwise);
    add("BitwiseAnd", &SupportsBitwise);
    add("BitwiseOr", &SupportsBitwise);
    add("BitwiseXor", &SupportsBitwise);
    add("BitShift", &SupportsBitShift);

    // Unary dtype conversion (guarded by the registered pair matrix)
    add("Cast", &SupportsCast);

    // Signed QDQ boundaries
    add("QuantizeLinear", &SupportsTileQdq);
    add("DequantizeLinear", &SupportsTileQdq);

    // Elementwise binary (broadcast lowering family)
    add("Add", &SupportsFloatBinaryArithmetic);
    add("Sub", &SupportsFloatBinaryArithmetic);
    add("Mul", &SupportsFloatBinaryArithmetic);
    add("Div", &SupportsFloatBinaryArithmetic);
    add("Mod", &SupportsMod);
    add("PRelu", &SupportsPRelu);
    add("SwiGLU", &SupportsGlu);
    add("GeGLU", &SupportsGlu);

    // Matrix operations
    add("MatMul", &AlwaysSupported);
    add("Gemm", &AlwaysSupported);

    // Pooling (window + global row-table family)
    add("MaxPool", &SupportsPool2d);
    add("AveragePool", &SupportsAveragePool);
    add("GlobalAveragePool", &AlwaysSupported);
    add("GlobalMaxPool", &AlwaysSupported);

    // Static NHWC integer upsampling
    add("Resize", &SupportsResize);

    // Constant-index Gather and GatherElements
    add("Gather", &SupportsGather);
    add("GatherElements", &SupportsGatherElements);

    // Compile-time constant ConstantOfShape lowers through pd_op.assign_value
    add("ConstantOfShape", &SupportsConstantOfShape);

    // Shape operations (atomic boundaries)
    add("Reshape", &SupportsReshape);
    add("Transpose", &SupportsTranspose);
    add("Flatten", &AlwaysSupported);
    add("Squeeze", &SupportsShapeView);
    add("Unsqueeze", &SupportsShapeView);
    add("Split", &AlwaysSupported);
    add("Concat", &AlwaysSupported);
    add("Slice", &SupportsSlice);

    // Softmax family (atomic reduce-with-extent)
    add("Softmax", &SupportsSoftmax);
    add("LogSoftmax", &SupportsSoftmax);

    return registry;
}

const std::unordered_map<std::string_view, TileSupportFn> & TileCapabilityRegistry() {
    static const auto kRegistry = BuildTileCapabilityRegistry();
    return kRegistry;
}

}  // namespace

void SpineTileCompilerCapability::CheckAndLegalizeGraph(framework::SpineGraph & graph) {
    optimizer::SpineGraphTransformer::FoldShapeOpConstantAttrs(graph);
    detail::CheckGraphNodes(graph, "tile_compiler", [&graph](const SpineNode & node) {
        return detail::IsNodeSupportedInChannelLast(node,
                                                    [&](const SpineNode & view) { return Support(view, &graph); });
    });
}

bool SpineTileCompilerCapability::Support(const SpineNode & op) {
    return Support(op, nullptr);
}

bool SpineTileCompilerCapability::Support(const SpineNode & op, const framework::SpineGraph * graph) {
    const auto & registry = TileCapabilityRegistry();
    const auto   it       = registry.find(op.OpType());
    return it != registry.end() && it->second(op, graph);
}

const std::unordered_set<std::string> & SpineTileCompilerCapability::SupportedOpTypes() {
    static const auto kSupportedOps = [] {
        const auto &                    registry = TileCapabilityRegistry();
        std::unordered_set<std::string> ops;
        ops.reserve(registry.size());
        for (const auto & [op_type, _] : registry) {
            ops.emplace(op_type);
        }
        return ops;
    }();
    return kSupportedOps;
}

}  // namespace spacemit::backend
