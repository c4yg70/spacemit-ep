// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Shared frontend helpers for ONNX semantic validation and import.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "framework/spine_graph.h"
#include "paddle/common/conv_transpose_geometry.h"

namespace onnxruntime::spacemit {

// Unsupported ONNX types must fail admission without aborting partitioning.
inline DLDataType DTypeForCapability(const ::spacemit::framework::SpineTensor & tensor) {
    try {
        return tensor.Type();
    } catch (const std::runtime_error &) {
        return ::spacemit::core::dtype::kUndefined;
    }
}

inline bool MatchesLogicalShape(const ::spacemit::framework::SpineTensor & tensor,
                                 const std::vector<int64_t> & expected) {
    if (!tensor.HasKnownRank()) return true;
    const auto actual = tensor.Dim();
    if (actual.size() != expected.size()) return false;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] >= 0 && expected[i] >= 0 && actual[i] != expected[i]) return false;
    }
    return true;
}

inline bool IsExtendedNormalization(const std::string & op) {
    return op == "RMSNormalization" || op == "SimplifiedLayerNormalization" ||
           op == "SkipSimplifiedLayerNormalization" || op == "InstanceNormalization" || op == "GroupNormalization";
}

inline int64_t NormalizationChannelAxis(const ::spacemit::framework::SpineNode & node) {
    const auto & attrs = node.Attributes();
    if (auto it = attrs.find("channel_axis"); it != attrs.end()) return it->second.i();
    if (auto it = attrs.find("data_format"); it != attrs.end()) {
        const auto & f = it->second.s();
        return f == "NHWC" || f == "NWC" || f == "NDHWC" ? node.Input(0).Dim().size() - 1 : 1;
    }
    return node.OpDomain() == "com.ms.internal.nhwc" ? node.Input(0).Dim().size() - 1 : 1;
}

inline int64_t BatchNormChannelAxis(const ::spacemit::framework::SpineNode & node) {
    const int64_t rank  = static_cast<int64_t>(node.Input(0).Dim().size());
    const auto &  attrs = node.Attributes();
    if (auto it = attrs.find("channel_axis"); it != attrs.end()) {
        int64_t axis = it->second.i();
        if (axis < 0) axis += rank;
        return axis;
    }
    if (rank == 1) return 0;
    if (rank == 2) return 1;
    if (auto it = attrs.find("data_format"); it != attrs.end()) {
        const auto & f = it->second.s();
        return f == "NHWC" || f == "NWC" || f == "NDHWC" ? rank - 1 : 1;
    }
    return node.OpDomain() == "com.ms.internal.nhwc" ? rank - 1 : 1;
}

inline bool SupportsBatchNormalization(const ::spacemit::framework::SpineNode & node) {
    const auto floating = [](DLDataType t) {
        return t == ::spacemit::core::dtype::kFloat32 || t == ::spacemit::core::dtype::kFloat16;
    };
    if (node.OpType() != "BatchNormalization" ||
        (!node.OpDomain().empty() && node.OpDomain() != "ai.onnx" && node.OpDomain() != "com.ms.internal.nhwc") ||
        (node.SinceVersion() > 0 && node.SinceVersion() < 7) || node.InputCount() != 5 || !node.OutputCount() ||
        !node.OutputPtr(0) || !node.Output(0).Exists()) {
        return false;
    }
    for (size_t i = 0; i < 5; ++i) {
        if (!node.InputPtr(i) || !node.Input(i).Exists()) return false;
    }
    for (size_t i = 1; i < node.OutputCount(); ++i) {
        if (node.OutputPtr(i) && !node.Output(i).Name().empty()) return false;
    }
    const auto &  dims = node.Input(0).Dim();
    const int64_t rank = static_cast<int64_t>(dims.size());
    if (rank < 1) return false;
    const auto x_dtype     = node.Input(0).Type();
    const auto y_dtype     = node.Output(0).Type();
    const auto scale_dtype = node.Input(1).Type();
    const auto bias_dtype  = node.Input(2).Type();
    const auto mean_dtype  = node.Input(3).Type();
    const auto var_dtype   = node.Input(4).Type();
    if (!floating(x_dtype) || x_dtype != y_dtype || !floating(scale_dtype) || scale_dtype != bias_dtype ||
        !floating(mean_dtype) || mean_dtype != var_dtype) {
        return false;
    }
    if (node.SinceVersion() > 0 && node.SinceVersion() < 14 && (scale_dtype != x_dtype || mean_dtype != x_dtype)) {
        return false;
    }
    if (!MatchesLogicalShape(node.Output(0), dims)) return false;
    for (const auto & [key, attr] : node.Attributes()) {
        if (key == "epsilon") {
            if (attr.type() != ONNX_NAMESPACE::AttributeProto::FLOAT || !std::isfinite(attr.f()) || attr.f() < 0.f) {
                return false;
            }
        } else if (key == "momentum") {
            if (attr.type() != ONNX_NAMESPACE::AttributeProto::FLOAT || !std::isfinite(attr.f())) return false;
        } else if (key == "training_mode") {
            if (attr.type() != ONNX_NAMESPACE::AttributeProto::INT || attr.i() != 0) return false;
        } else if (key == "spatial") {
            if (attr.type() != ONNX_NAMESPACE::AttributeProto::INT || attr.i() != 1) return false;
        } else if (key == "channel_axis") {
            if (attr.type() != ONNX_NAMESPACE::AttributeProto::INT) return false;
        } else if (key == "data_format") {
            if (attr.type() != ONNX_NAMESPACE::AttributeProto::STRING || rank < 3) return false;
            const auto & f = attr.s();
            if (f != "NCW" && f != "NCHW" && f != "NCDHW" && f != "NWC" && f != "NHWC" && f != "NDHWC") return false;
        } else {
            return false;
        }
    }
    const int64_t channel = BatchNormChannelAxis(node);
    const bool valid_axis = (rank == 1 && channel == 0) || (rank == 2 && channel == 1) ||
                            (rank >= 3 && (channel == 1 || channel == rank - 1));
    if (!valid_axis) return false;
    int64_t expected_c = dims[channel];
    for (size_t i = 1; i < 5; ++i) {
        const auto & pdims = node.Input(i).Dim();
        if (pdims.size() != 1) return false;
        if (pdims[0] >= 0) {
            if (expected_c >= 0 && pdims[0] != expected_c) return false;
            expected_c = pdims[0];
        }
    }
    return true;
}

inline bool SupportsExtendedNormalization(const ::spacemit::framework::SpineNode & node) {
    const auto floating = [](DLDataType t) {
        return t == ::spacemit::core::dtype::kFloat32 || t == ::spacemit::core::dtype::kFloat16;
    };
    const auto & op = node.OpType();
    const bool skip = op == "SkipSimplifiedLayerNormalization";
    const bool spatial = op == "InstanceNormalization" || op == "GroupNormalization";
    const size_t required = skip ? 3 : spatial ? 3 : 2;
    if (!IsExtendedNormalization(op) || node.InputCount() < required || node.InputCount() > (skip ? 4 : required) ||
        !node.InputPtr(0) || !node.InputPtr(skip ? 2 : 1) || !node.OutputCount() || !node.OutputPtr(0)) return false;
    const auto & dims = node.Input(0).Dim();
    const int64_t rank = dims.size();
    if (!rank || !floating(node.Input(0).Type()) || !floating(node.Output(0).Type()) ||
        node.Input(skip ? 2 : 1).Type() != node.Output(0).Type()) return false;
    // Context-dependent ONNX functions (for example GroupNormalization-21)
    // may have a typed output with unknown rank. Infer that shape from X;
    // an explicitly declared scalar/rank/extent must still be compatible.
    if (!MatchesLogicalShape(node.Output(0), dims)) return false;
    const auto & attrs = node.Attributes();
    const auto integer = [&](const char * name, int64_t fallback) {
        auto it = attrs.find(name);
        return it == attrs.end() ? fallback : it->second.type() == ONNX_NAMESPACE::AttributeProto::INT ? it->second.i() : INT64_MIN;
    };
    if (integer("stash_type", 1) != 1) return false;
    if (auto it = attrs.find("epsilon"); it != attrs.end()) {
        if (it->second.type() != ONNX_NAMESPACE::AttributeProto::FLOAT || !std::isfinite(it->second.f()) || it->second.f() < 0) return false;
    }
    const auto broadcast = [](const auto & target, const auto & source) {
        if (source.size() > target.size()) return false;
        for (size_t i = 0; i < source.size(); ++i) {
            auto a = source[i], b = target[target.size() - source.size() + i];
            if (a >= 0 && b >= 0 && a != 1 && a != b) return false;
        }
        return true;
    };
    int64_t axis = integer("axis", -1);
    if (axis < -rank || axis >= rank || (skip && axis != -1 && axis != rank - 1)) return false;
    if (axis < 0) axis += rank;
    for (int64_t i = axis; i < rank; ++i) if (dims[i] == 0) return false;
    if (spatial) {
        const auto channel = NormalizationChannelAxis(node);
        if (rank < 3 || (channel != 1 && channel != rank - 1) || !node.InputPtr(2) ||
            node.Input(0).Type() != node.Output(0).Type() || node.Input(2).Type() != node.Output(0).Type()) return false;
        const int64_t groups = op == "InstanceNormalization" ? dims[channel] : integer("num_groups", -1);
        if (groups == 0 || (groups < 0 && op != "InstanceNormalization") ||
            (dims[channel] >= 0 && groups > 0 && dims[channel] % groups)) return false;
        const int64_t affine = op == "GroupNormalization" && node.SinceVersion() > 0 && node.SinceVersion() < 21 ? groups : dims[channel];
        for (size_t i : {size_t(1),size_t(2)}) if (node.Input(i).Dim().size() != 1 ||
            (affine >= 0 && node.Input(i).Dim()[0] >= 0 && node.Input(i).Dim()[0] != affine)) return false;
    } else {
        if (!broadcast(dims, node.Input(skip ? 2 : 1).Dim())) return false;
        if (skip) {
            if ((rank != 2 && rank != 3) || !node.InputPtr(1) || node.Input(1).Type() != node.Input(0).Type() ||
                node.Input(0).Type() != node.Output(0).Type() || !broadcast(dims, node.Input(1).Dim()) ||
                node.Input(2).Dim().size() != 1) return false;
            if (node.InputCount() > 3 && node.Input(3).Exists() &&
                (node.Input(3).Type() != node.Input(0).Type() || node.Input(3).Dim() != node.Input(2).Dim())) return false;
        }
    }
    const size_t max_outputs = skip ? 4 : op == "SimplifiedLayerNormalization" ? 2 : 1;
    if (node.OutputCount() > max_outputs) return false;
    auto stats = dims;
    for (size_t i = axis; i < stats.size(); ++i) stats[i] = 1;
    for (size_t i = 1; i < node.OutputCount(); ++i) if (node.OutputPtr(i) && !node.Output(i).Name().empty()) {
            if (node.Output(i).Type() != (i == 3 ? node.Input(0).Type() : ::spacemit::core::dtype::kFloat32)) {
                return false;
            }
        // ONNX Runtime's old SimplifiedLayerNorm shape inferencer only clears
        // one suffix dimension. The importer emits the actual reduced shape.
        if (i == 3 && node.Output(i).Dim() != dims) return false;
    }
    return true;
}

// ONNX division precision is independent of PIR's computation mode.
// ONNX19/21 half storage divides in half; ONNX23 adds mixed storage and
// explicit precision. Manual/older F32 graphs retain their existing ABI.
inline int QuantizeDivisionDtype(const ::spacemit::framework::SpineNode & op) {
    if (op.OpType() != "QuantizeLinear") return ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED;
    const auto found = op.Attributes().find("precision");
    if (found != op.Attributes().end() && found->second.type() == ONNX_NAMESPACE::AttributeProto::INT &&
        found->second.i() != 0) return static_cast<int>(found->second.i());
    if (op.SinceVersion() < 19) return ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED;
    if (op.InputCount() < 2 || !op.InputPtr(1)) return -1;
    if (op.SinceVersion() < 23 && op.Input(1).Type() != ::spacemit::core::dtype::kFloat16) {
        return ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED;
    }
    return op.Input(1).Type() == ::spacemit::core::dtype::kFloat16 ? ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 :
           op.Input(1).Type() == ::spacemit::core::dtype::kFloat32 ? ONNX_NAMESPACE::TensorProto_DataType_FLOAT :
                                                                     -1;
}

// Consume ONNX-only attributes only after checking their complete contract.
inline bool SupportsQdqAttributes(const ::spacemit::framework::SpineNode & op) {
    const auto & attrs = op.Attributes();
    const bool quantize = op.OpType() == "QuantizeLinear";
    for (const auto * key : { "precision", "output_dtype", "saturate", "block_size" }) {
        const auto found = attrs.find(key);
        if (found == attrs.end()) continue;
        if (found->second.type() != ONNX_NAMESPACE::AttributeProto::INT) return false;
        const auto value = found->second.i();
        if (std::string(key) == "precision") {
            if (!quantize || (value != 0 && value != ONNX_NAMESPACE::TensorProto_DataType_FLOAT &&
                              value != ONNX_NAMESPACE::TensorProto_DataType_FLOAT16)) return false;
        } else if (std::string(key) == "saturate") {
            // This attribute only changes float8 output; integer Q always clips.
            if (!quantize || (value != 0 && value != 1)) return false;
        } else if (std::string(key) == "block_size") {
            if (value != 0) return false;
        } else if (value != 0) {
            const auto dtype =
                op.OutputCount() && op.OutputPtr(0) ? op.Output(0).Type() : ::spacemit::core::dtype::kUndefined;
            const int expected =
                dtype == ::spacemit::core::dtype::kInt8    ? ONNX_NAMESPACE::TensorProto_DataType_INT8 :
                dtype == ::spacemit::core::dtype::kUInt8   ? ONNX_NAMESPACE::TensorProto_DataType_UINT8 :
                dtype == ::spacemit::core::dtype::kFloat16 ? ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 :
                dtype == ::spacemit::core::dtype::kFloat32 ? ONNX_NAMESPACE::TensorProto_DataType_FLOAT :
                                                             -1;
            if (value != expected) return false;
        }
    }
    if (!quantize && op.SinceVersion() >= 23) {
        const auto dtype = attrs.find("output_dtype");
        if ((dtype == attrs.end() || dtype->second.i() == 0) &&
            (op.InputCount() < 2 || !op.InputPtr(1) || !op.OutputCount() || !op.OutputPtr(0) ||
             op.Input(1).Type() != op.Output(0).Type())) return false;
    }
    const auto division = QuantizeDivisionDtype(op);
    return division == ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED ||
           division == ONNX_NAMESPACE::TensorProto_DataType_FLOAT ||
           division == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
}

// Source-format admission is independent of the PIR fusion policy.
struct QdqFormat {
    enum class Storage { kSigned8OrConstantI32, kByteOrWideToF32 };
    Storage storage;
    bool fp16_scale;
    bool explicit_division;
    bool runtime_dequantize;
};

inline constexpr QdqFormat kTileQdqFormat{QdqFormat::Storage::kSigned8OrConstantI32, false, false, false};
inline constexpr QdqFormat kDefaultQdqFormat{QdqFormat::Storage::kByteOrWideToF32, true, true, true};

inline bool SupportsQdq(const ::spacemit::framework::SpineNode & op, QdqFormat format) {
    if ((op.InputCount() != 2U && op.InputCount() != 3U) || op.OutputCount() != 1U || !op.Input(0).Exists() ||
        !op.Input(1).Exists() || !op.Output(0).Exists()) {
        return false;
    }
    const bool quantize = op.OpType() == "QuantizeLinear";
    if (!format.explicit_division && quantize && QuantizeDivisionDtype(op) != ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED)
        return false;
    const bool has_zp = op.InputCount() == 3U && op.Input(2).Exists();
    // ONNX DQ defaults the optional zero point to zero in the input dtype.
    // Q requires an explicit zero-point operand in the current PIR contract.
    if (quantize && !has_zp) {
        return false;
    }
    const auto real_type    = quantize ? op.Input(0).Type() : op.Output(0).Type();
    const auto integer_type = quantize ? op.Output(0).Type() : op.Input(0).Type();
    using namespace ::spacemit::core::dtype;
    const bool signed_only = format.storage == QdqFormat::Storage::kSigned8OrConstantI32;
    const bool integer_supported = integer_type == kInt8 ||
        (signed_only ? (!quantize && integer_type == kInt32 && op.Input(0).IsConstant()) :
                       (integer_type == kUInt8 ||
                        (!quantize && real_type == kFloat32 && (integer_type == kInt16 || integer_type == kInt32))));
    const bool scale_supported = op.Input(1).Type() == kFloat32 ||
                                 (format.fp16_scale && op.Input(1).Type() == kFloat16);
    const bool constant_encoding = op.Input(1).IsConstant() && (!has_zp || op.Input(2).IsConstant());
    if (!((real_type == kFloat32 || real_type == kFloat16) && integer_supported &&
          scale_supported && (constant_encoding || (!quantize && format.runtime_dequantize)) &&
          (!has_zp || op.Input(2).Type() == integer_type)) ||
        !op.Input(1).HasKnownRank() || (has_zp && !op.Input(2).HasKnownRank()) ||
        !SupportsQdqAttributes(op)) {
        return false;
    }
    const auto & attributes = op.Attributes();
    const auto   block      = attributes.find("block_size");
    if (block != attributes.end() &&
        (block->second.type() != ONNX_NAMESPACE::AttributeProto::INT || block->second.i() != 0)) {
        return false;
    }
    const auto & scale_shape = op.Input(1).Dim();
    if ((has_zp && scale_shape != op.Input(2).Dim()) || scale_shape.size() > 1 ||
        (!scale_shape.empty() && scale_shape[0] <= 0)) {
        return false;
    }
    const auto axis_attr = attributes.find("axis");
    if (axis_attr != attributes.end() && axis_attr->second.type() != ONNX_NAMESPACE::AttributeProto::INT) {
        return false;
    }
    const bool scalar_parameters = scale_shape.empty() || scale_shape[0] == 1;
    bool       per_channel       = axis_attr != attributes.end() && !scalar_parameters;
    if (const auto type = attributes.find("quantize_type"); type != attributes.end()) {
        if (type->second.type() != ONNX_NAMESPACE::AttributeProto::STRING ||
            (type->second.s() != "pertensor" && type->second.s() != "perchannel")) {
            return false;
        }
        per_channel = type->second.s() == "perchannel";
    }
    if (!per_channel) {
        return scalar_parameters;
    }
    if (!constant_encoding) {
        return false;
    }
    const auto & shape = op.Input(0).Dim();
    if (axis_attr == attributes.end() || scale_shape.size() != 1) {
        return false;  // Missing axis denotes per-tensor encoding, not axis 1.
    }
    int64_t axis = axis_attr->second.i();
    if (axis < 0) {
        axis += static_cast<int64_t>(shape.size());
    }
    return axis >= 0 && axis < static_cast<int64_t>(shape.size()) && shape[axis] == scale_shape[0];
}

// Capability runs before partitioning; import also has the real initializer
// list. Boundary inputs may be marked IsConstant, so that flag is not proof
// once graph context is available. Only the existing init-time DQ preparation
// is admitted here, not arbitrary producer chains or runtime weight packing.
inline bool IsConstantOrDequantizedInitializer(const ::spacemit::framework::SpineTensor & weight,
                                               const ::spacemit::framework::SpineGraph * graph = nullptr,
                                               bool allow_half_weight_scale = false) {
    const auto initializer = [graph](const ::spacemit::framework::SpineTensor & tensor) {
        return graph ? graph->IsInitializer(tensor.Name()) : tensor.IsConstant();
    };
    const auto * producer = weight.GetProducer().GetNode();
    if (!producer) return initializer(weight);
    if (producer->OpType() != "DequantizeLinear" ||
        (!producer->OpDomain().empty() && producer->OpDomain() != ::spacemit::framework::kOnnxDomainAlias) ||
        producer->OutputCount() != 1 || producer->OutputPtr(0) != &weight || producer->InputCount() < 2) return false;
    auto format = kTileQdqFormat;
    format.fp16_scale = allow_half_weight_scale && producer->Input(0).Type() == ::spacemit::core::dtype::kInt8;
    if (!SupportsQdq(*producer, format) || producer->Input(0).Dim() != weight.Dim()) return false;
    for (size_t i = 0; i < producer->InputCount(); ++i) {
        const auto * input = producer->InputPtr(i);
        if (input && !input->Name().empty() && !initializer(*input)) return false;
    }
    return true;
}

inline bool ResolveConvTranspose(const ::spacemit::framework::SpineNode & op, ::common::ConvTransposeGeometry * resolved = nullptr,
                                 const ::spacemit::framework::SpineGraph * graph = nullptr, bool allow_half_weight_scale = false,
                                 bool allow_dynamic = false) {
    const bool ort_nhwc = op.OpDomain() == ::spacemit::framework::kMSInternalNHWCDomain;
    if ((op.InputCount() != 2 && op.InputCount() != 3) || op.OutputCount() != 1 ||
        !op.InputPtr(0) || !op.InputPtr(1) || !op.OutputPtr(0) ||
        !IsConstantOrDequantizedInitializer(op.Input(1), graph, allow_half_weight_scale) ||
        (!ort_nhwc && !op.OpDomain().empty() && op.OpDomain() != ::spacemit::framework::kOnnxDomainAlias)) return false;
    const auto dtype = op.Input(0).Type();
    if ((dtype != ::spacemit::core::dtype::kFloat16 && dtype != ::spacemit::core::dtype::kFloat32) ||
        op.Input(1).Type() != dtype || op.Output(0).Type() != dtype) {
        return false;
    }
    const auto text = [&](const char * name, const std::string & fallback) {
        const auto it = op.Attributes().find(name);
        return it == op.Attributes().end() ? fallback :
               it->second.type() == ONNX_NAMESPACE::AttributeProto::STRING ? it->second.s() : std::string();
    };
    const auto rank = op.Input(0).Dim().size();
    if (rank < 3 || rank > 5) return false;
    const auto format = text("data_format", ort_nhwc ? "NHWC" : "NCHW");
    if (format != "NHWC" && format != "NWC" && format != "NDHWC") return false;
    std::vector<int64_t> strides, dilations, pads, adjustment, output, kernel;
    const auto array = [&](const char * name, std::vector<int64_t> * values) {
        const auto it = op.Attributes().find(name);
        if (it == op.Attributes().end()) return true;
        if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INTS) return false;
        values->assign(it->second.ints().begin(), it->second.ints().end());
        return true;
    };
    if (!array("strides", &strides) || !array("dilations", &dilations) || !array("pads", &pads) ||
        !array("output_padding", &adjustment) || !array("output_shape", &output) ||
        !array("kernel_shape", &kernel)) return false;
    if ((!pads.empty() && pads.size() != 2 * (rank - 2)) ||
        std::any_of(pads.begin(), pads.end(), [](int64_t x) { return x < 0; })) return false;
    const auto auto_pad = text("auto_pad", "NOTSET");
    if (auto_pad.empty() || (auto_pad != "NOTSET" && op.Attributes().count("pads"))) return false;
    int64_t groups = 1;
    if (const auto it = op.Attributes().find("group"); it != op.Attributes().end()) {
        if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT) return false;
        groups = it->second.i();
    }
    ::common::ConvTransposeGeometry geometry;
    if (!::common::ResolveConvTransposeGeometry(op.Input(0).Dim(), op.Input(1).Dim(), strides, dilations,
                                                  pads, adjustment, output, groups, auto_pad, &geometry,
                                                  allow_dynamic)) return false;
    if (!kernel.empty() && kernel != std::vector<int64_t>(geometry.kernel.begin(), geometry.kernel.end())) return false;
    const ::spacemit::core::SpineDims expected_output(geometry.output_shape.begin(), geometry.output_shape.end());
    if (allow_dynamic ? !MatchesLogicalShape(op.Output(0), expected_output) : op.Output(0).Dim() != expected_output) {
        return false;
    }
    for (const auto * tensor : { &op.Input(0), &op.Input(1), &op.Output(0) }) {
        int64_t bytes = ::spacemit::core::DTypeBytes(dtype);
        for (auto dim : tensor->Dim()) {
            if (dim < 0) {
                if (!allow_dynamic) return false;
                continue;
            }
            if (dim > std::numeric_limits<int64_t>::max() / bytes) return false;
            bytes *= dim;
        }
    }
    if (op.InputCount() == 3 && op.InputPtr(2) && !op.Input(2).Name().empty()) {
        if (op.Input(2).Type() != dtype || op.Input(2).Dim() != ::spacemit::core::SpineDims{ geometry.output_shape.back() }) return false;
    }
    if (const auto it = op.Attributes().find("activation"); it != op.Attributes().end() &&
        it->second.type() != ONNX_NAMESPACE::AttributeProto::STRING) return false;
    const auto activation = text("activation", "");
    if (!activation.empty() && activation != "None" && activation != "Relu" && activation != "Clip") return false;
    if (resolved) *resolved = geometry;
    return true;
}

// Flatten needs a known logical rank even for axis zero.
inline bool ResolveFlatten(const ::spacemit::framework::SpineNode & node,
                           int64_t * normalized_axis = nullptr, int64_t * input_rank = nullptr) {
    if (node.InputCount() != 1 || node.OutputCount() != 1 || !node.InputPtr(0) || !node.OutputPtr(0)) return false;
    const auto shape = node.Input(0).Dim();
    if (!node.Input(0).HasKnownRank()) return false;
    const auto rank = static_cast<int64_t>(shape.size());
    int64_t axis = 1;
    if (const auto it = node.Attributes().find("axis"); it != node.Attributes().end()) {
        if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT) return false;
        axis = it->second.i();
    }
    if (axis < -rank || axis > rank) return false;
    if (axis < 0) axis += rank;
    if (normalized_axis) *normalized_axis = axis;
    if (input_rank) *input_rank = rank;
    return true;
}

inline bool ResolveShapeView(const ::spacemit::framework::SpineNode & op) {
    if ((op.InputCount() != 1U && op.InputCount() != 2U) || op.OutputCount() != 1U || !op.InputPtr(0) ||
        !op.OutputPtr(0) || op.Input(0).Type() != op.Output(0).Type()) {
        return false;
    }
    // Shape views preserve storage bytes and reuse bufferization/LowerFlatten.
    const auto dtype = op.Input(0).Type();
    switch (::spacemit::core::DTypeKey(dtype)) {
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kFloat16):
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kFloat32):
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kFloat64):
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kInt8):
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kUInt8):
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kBool):
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kInt16):
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kInt32):
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kInt64):
            break;
        default:
            return false;
    }
    if (!op.Input(0).HasKnownRank() || !op.Output(0).HasKnownRank()) return false;
    const auto input = op.Input(0).Dim();
    const auto output = op.Output(0).Dim();
    for (const auto * shape : { &input, &output }) {
        if (shape->size() > 4) {
            return false;
        }
        int64_t bytes = ::spacemit::core::DTypeBytes(dtype);
        for (const auto dim : *shape) {
            if (dim <= 0 || dim > std::numeric_limits<int64_t>::max() / bytes) {
                return false;
            }
            bytes *= dim;
        }
    }
    const auto axes_attr = op.Attributes().find("axes");
    const bool has_axes  = axes_attr != op.Attributes().end();
    if (has_axes && axes_attr->second.type() != ONNX_NAMESPACE::AttributeProto::INTS) {
        return false;
    }
    // The importer consumes folded metadata, never a runtime axes tensor.
    if (op.InputCount() == 2U && op.InputPtr(1) && !op.Input(1).Name().empty()) {
        const auto & axes = op.Input(1);
        if (!has_axes || !axes.IsConstant() || axes.Type() != ::spacemit::core::dtype::kInt64 ||
            axes.Dim() != ::spacemit::core::SpineDims{ axes_attr->second.ints_size() }) {
            return false;
        }
    }
    const bool squeeze = op.OpType() == "Squeeze";
    if (!squeeze && !has_axes) {
        return false;
    }
    const int64_t     rank = squeeze ? input.size() : output.size();
    std::vector<bool> selected(static_cast<size_t>(rank), false);
    if (has_axes) {
        for (auto axis : axes_attr->second.ints()) {
            if (axis < -rank || axis >= rank) {
                return false;
            }
            axis = axis < 0 ? axis + rank : axis;
            if (selected[axis] || (squeeze && input[axis] != 1)) {
                return false;
            }
            selected[axis] = true;
        }
    }
    ::spacemit::core::SpineDims expected;
    if (squeeze) {
        const bool all_singletons = !has_axes || axes_attr->second.ints_size() == 0;
        for (size_t axis = 0; axis < input.size(); ++axis) {
            if (!(all_singletons ? input[axis] == 1 : selected[axis])) {
                expected.push_back(input[axis]);
            }
        }
    } else {
        if (input.size() + static_cast<size_t>(axes_attr->second.ints_size()) != output.size()) {
            return false;
        }
        size_t input_axis = 0;
        for (const auto insert : selected) {
            expected.push_back(insert ? 1 : input[input_axis++]);
        }
    }
    return expected == output;
}

// Gather geometry is validated before partitioning; initializer bytes are
// decoded during import. Rank-one indices retain their axis even at length one.
// Static callers (TileCompiler) require constant indices, positive shapes and
// non-scalar output; Default also accepts dynamic shapes, runtime indices and
// rank-zero scalar outputs.
inline bool ResolveGather(const ::spacemit::framework::SpineNode & node, int64_t * normalized_axis = nullptr,
                          bool allow_dynamic = false) {
    if (node.InputCount() != 2 || node.OutputCount() != 1 || !node.InputPtr(0) ||
        !node.InputPtr(1) || !node.OutputPtr(0)) return false;
    if (!allow_dynamic && !node.Input(1).IsConstant()) return false;
    const auto dtype = node.Input(0).Type();
    const bool static_dtype =
        dtype == ::spacemit::core::dtype::kFloat16 || dtype == ::spacemit::core::dtype::kFloat32 ||
        dtype == ::spacemit::core::dtype::kInt8 || dtype == ::spacemit::core::dtype::kUInt8 ||
        dtype == ::spacemit::core::dtype::kInt32 || dtype == ::spacemit::core::dtype::kInt64 ||
        dtype == ::spacemit::core::dtype::kBool;
    const bool dynamic_only_dtype =
        dtype == ::spacemit::core::dtype::kFloat64 || dtype == ::spacemit::core::dtype::kInt16 ||
        dtype == ::spacemit::core::dtype::kUInt16 || dtype == ::spacemit::core::dtype::kUInt32 ||
        dtype == ::spacemit::core::dtype::kUInt64;
    if ((!static_dtype && !(allow_dynamic && dynamic_only_dtype)) || node.Output(0).Type() != dtype) {
        return false;
    }
    if (node.Input(1).Type() != ::spacemit::core::dtype::kInt32 &&
        node.Input(1).Type() != ::spacemit::core::dtype::kInt64) {
        return false;
    }
    if (!node.Input(0).HasKnownRank() || !node.Input(1).HasKnownRank()) return false;
    const auto input = node.Input(0).Dim();
    const auto indices = node.Input(1).Dim();
    const auto output = node.Output(0).Dim();
    if (input.empty()) return false;
    if (!allow_dynamic && output.empty()) return false;
    for (const auto * tensor : {&node.Input(0), &node.Input(1), &node.Output(0)}) {
        const auto shape = tensor->Dim();
        int64_t    bytes = ::spacemit::core::DTypeBytes(tensor->Type());
        for (auto extent : shape) {
            if (allow_dynamic) {
                if (extent < 0) continue;
                if (extent > 0 && extent > std::numeric_limits<int64_t>::max() / bytes) return false;
                if (extent > 0) bytes *= extent;
            } else {
                if (extent <= 0 || extent > std::numeric_limits<int64_t>::max() / bytes) return false;
                bytes *= extent;
            }
        }
    }
    int64_t axis = 0;
    if (const auto it = node.Attributes().find("axis"); it != node.Attributes().end()) {
        if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT) return false;
        axis = it->second.i();
    }
    const auto rank = static_cast<int64_t>(input.size());
    if (axis < -rank || axis >= rank) return false;
    if (axis < 0) axis += rank;
    auto expected = input;
    expected.erase(expected.begin() + axis);
    expected.insert(expected.begin() + axis, indices.begin(), indices.end());
    if (allow_dynamic ? !MatchesLogicalShape(node.Output(0), expected) : expected != output) return false;
    if (normalized_axis) *normalized_axis = axis;
    return true;
}

// Width-dispatched GatherElements across all 1/2/4/8-byte scalar dtypes.
inline bool ResolveGatherElements(const ::spacemit::framework::SpineNode & node,
                                  int64_t *                                normalized_axis = nullptr,
                                  bool                                     allow_dynamic   = false) {
    using namespace ::spacemit::framework;
    namespace dtype     = ::spacemit::core::dtype;
    const auto & domain = node.OpDomain();
    if (node.OpType() != "GatherElements" || (domain != kOnnxDomain && domain != kOnnxDomainAlias) ||
        (node.SinceVersion() != 0 && node.SinceVersion() < 11) || node.InputCount() != 2 || node.OutputCount() != 1 ||
        !node.InputPtr(0) || !node.InputPtr(1) || !node.OutputPtr(0) || !node.Input(0).Exists() ||
        !node.Input(1).Exists() || !node.Output(0).Exists()) {
        return false;
    }
    int64_t axis = 0;
    for (const auto & [name, attr] : node.Attributes()) {
        if (name != "axis" || attr.type() != ONNX_NAMESPACE::AttributeProto::INT) {
            return false;
        }
        axis = attr.i();
    }
    const auto data_dtype = DTypeForCapability(node.Input(0));
    const auto out_dtype  = DTypeForCapability(node.Output(0));
    const bool valid_data_dtype =
        data_dtype == dtype::kFloat16 || data_dtype == dtype::kFloat32 || data_dtype == dtype::kFloat64 ||
        data_dtype == dtype::kInt8 || data_dtype == dtype::kUInt8 || data_dtype == dtype::kInt16 ||
        data_dtype == dtype::kUInt16 || data_dtype == dtype::kInt32 || data_dtype == dtype::kUInt32 ||
        data_dtype == dtype::kInt64 || data_dtype == dtype::kUInt64 || data_dtype == dtype::kBool;
    if (!valid_data_dtype || out_dtype != data_dtype) {
        return false;
    }
    const auto index_dtype = DTypeForCapability(node.Input(1));
    if (index_dtype != dtype::kInt32 && index_dtype != dtype::kInt64) {
        return false;
    }
    if (!node.Input(0).HasKnownRank() || !node.Input(1).HasKnownRank()) return false;
    const auto input   = node.Input(0).Dim();
    const auto indices = node.Input(1).Dim();
    const auto output  = node.Output(0).Dim();
    constexpr size_t kMaxGatherElementsRank = 9;
    if (input.empty() || input.size() != indices.size() || input.size() > kMaxGatherElementsRank) {
        return false;
    }
    const auto rank = static_cast<int64_t>(input.size());
    if (axis < -rank || axis >= rank) {
        return false;
    }
    if (axis < 0) {
        axis += rank;
    }
    for (const auto * tensor : { &node.Input(0), &node.Input(1), &node.Output(0) }) {
        const auto shape = tensor->Dim();
        int64_t    bytes = ::spacemit::core::DTypeBytes(tensor->Type());
        if (bytes <= 0) return false;
        for (auto extent : shape) {
            if (allow_dynamic) {
                if (extent < 0) continue;
                if (extent > 0 && extent > std::numeric_limits<int64_t>::max() / bytes) return false;
                if (extent > 0) bytes *= extent;
            } else {
                if (extent <= 0 || extent > std::numeric_limits<int64_t>::max() / bytes) return false;
                bytes *= extent;
            }
        }
    }
    if (allow_dynamic ? !MatchesLogicalShape(node.Output(0), indices) : indices != output) {
        return false;
    }
    const bool empty_index = std::any_of(indices.begin(), indices.end(), [](int64_t d) { return d == 0; });
    if (!empty_index) {
        for (int64_t d = 0; d < rank; ++d) {
            if (d != axis && input[d] >= 0 && indices[d] >= 0 && indices[d] > input[d]) {
                return false;
            }
        }
    }
    if (normalized_axis) {
        *normalized_axis = axis;
    }
    return true;
}

// Position-free RotaryEmbedding admission mirrors the shared PIR validator.
inline bool ResolveRotaryEmbedding(const ::spacemit::framework::SpineNode & node) {
    if (node.InputCount() != 3 || node.OutputCount() != 1 || !node.OutputPtr(0)) return false;
    for (size_t i = 0; i < 3; ++i) if (!node.InputPtr(i)) return false;
    const auto dtype = node.Input(0).Type();
    if ((dtype != ::spacemit::core::dtype::kFloat16 && dtype != ::spacemit::core::dtype::kFloat32) ||
        node.Input(1).Type() != dtype || node.Input(2).Type() != dtype || node.Output(0).Type() != dtype) {
        return false;
    }
    const auto x = node.Input(0).Dim();
    if ((x.size() != 3 && x.size() != 4) || node.Output(0).Dim() != x) return false;
    for (size_t i = 0; i < 3; ++i) {
        int64_t bytes = ::spacemit::core::DTypeBytes(dtype);
        for (auto dim : node.Input(i).Dim()) {
            if (dim <= 0 || dim > std::numeric_limits<int64_t>::max() / bytes) return false;
            bytes *= dim;
        }
    }
    int64_t heads = 0, rotary = 0, interleaved = 0;
    for (const auto & [name, attr] : node.Attributes()) {
        if (attr.type() != ONNX_NAMESPACE::AttributeProto::INT) return false;
        if (name == "num_heads") heads = attr.i();
        else if (name == "rotary_embedding_dim") rotary = attr.i();
        else if (name == "interleaved") interleaved = attr.i();
        else return false;
    }
    if (heads < 0 || rotary < 0 || (interleaved != 0 && interleaved != 1)) return false;
    if (x.size() == 3 ? (heads <= 0 || x[2] % heads != 0) : (heads != 0 && heads != x[1])) return false;
    const int64_t dimension = x.size() == 3 ? x[2] / heads : x[3];
    if (rotary == 0) rotary = dimension;
    if (rotary <= 0 || rotary > dimension || rotary % 2) return false;
    const ::spacemit::core::SpineDims cache{ x[0], x[x.size() == 3 ? 1 : 2], rotary / 2 };
    return node.Input(1).Dim() == cache && node.Input(2).Dim() == cache;
}

inline bool ReadOnnxInteger(const ::spacemit::framework::SpineNode & node, const char * key,
                            int64_t fallback, int64_t * value) {
    const auto it = node.Attributes().find(key);
    if (it == node.Attributes().end()) { *value = fallback; return true; }
    if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT) return false;
    *value = it->second.i();
    return true;
}

inline bool ReadOnnxFlag(const ::spacemit::framework::SpineNode & node, const char * key,
                         bool fallback, bool * value) {
    int64_t integer;
    if (!ReadOnnxInteger(node, key, fallback, &integer) || (integer != 0 && integer != 1)) return false;
    *value = integer != 0;
    return true;
}

inline bool ReadInt64VectorInitializer(const ::spacemit::framework::SpineTensor & tensor,
                                        const ::spacemit::framework::SpineGraph & graph,
                                        std::vector<int64_t> * values) {
    const auto * data = graph.GetConstantInitializer(tensor.Name());
    const auto * type = tensor.GetDeclaredType();
    if (!data || data->data_type() != ONNX_NAMESPACE::TensorProto_DataType_INT64 ||
        (type && (!type->has_tensor_type() ||
                  type->tensor_type().elem_type() != ONNX_NAMESPACE::TensorProto_DataType_INT64)) ||
        tensor.Type() != ::spacemit::core::dtype::kInt64 || data->dims_size() != 1 ||
        data->dims(0) < 0 || tensor.Dim() != std::vector<int64_t>{ data->dims(0) }) {
        return false;
    }
    const auto size = static_cast<uint64_t>(data->dims(0));
    if (size > std::numeric_limits<size_t>::max() / sizeof(int64_t)) return false;
    if (data->has_raw_data()) {
        if (data->raw_data().size() != size * sizeof(int64_t)) return false;
        values->resize(static_cast<size_t>(size));
        if (size) std::memcpy(values->data(), data->raw_data().data(), data->raw_data().size());
    } else {
        if (static_cast<uint64_t>(data->int64_data_size()) != size) return false;
        values->assign(data->int64_data().begin(), data->int64_data().end());
    }
    return true;
}

struct ReductionConfig {
    std::vector<int64_t> axes, output_shape;
    bool keepdims{true}, noop{false};
};

// Target-independent rank/axis semantics. Supplying axes_payload means the
// caller proved immutable initializer membership and decoded the complete bytes.
inline bool ResolveReduction(const ::spacemit::framework::SpineNode & node,
                              ReductionConfig * config = nullptr,
                              const ::spacemit::framework::SpineGraph * graph = nullptr,
                              const std::vector<int64_t> * axes_payload = nullptr) {
    if (node.OpType() != "ReduceMean" && node.OpType() != "ReduceMax" && node.OpType() != "ReduceSum") return false;
    if (node.InputCount() < 1 || node.InputCount() > 2 || node.OutputCount() != 1 ||
        !node.InputPtr(0) || !node.OutputPtr(0) || !node.Input(0).HasKnownRank()) return false;
    const auto dtype = node.Input(0).Type();
    const auto is_reduce_sum_dtype = [](DLDataType t) {
        return t == ::spacemit::core::dtype::kFloat16 || t == ::spacemit::core::dtype::kFloat32 ||
               t == ::spacemit::core::dtype::kFloat64 || t == ::spacemit::core::dtype::kInt8 ||
               t == ::spacemit::core::dtype::kUInt8 || t == ::spacemit::core::dtype::kInt16 ||
               t == ::spacemit::core::dtype::kUInt16 || t == ::spacemit::core::dtype::kInt32 ||
               t == ::spacemit::core::dtype::kUInt32 || t == ::spacemit::core::dtype::kInt64 ||
               t == ::spacemit::core::dtype::kUInt64;
    };
    const bool dtype_ok =
        node.OpType() == "ReduceSum"
            ? is_reduce_sum_dtype(dtype)
            : (dtype == ::spacemit::core::dtype::kFloat16 || dtype == ::spacemit::core::dtype::kFloat32 ||
               (node.OpType() == "ReduceMax" && dtype == ::spacemit::core::dtype::kInt8));
    if (!dtype_ok || node.Output(0).Type() != dtype) {
        return false;
    }
    const auto input = node.Input(0).Dim();
    ReductionConfig result;
    bool noop_empty;
    if (!ReadOnnxFlag(node, "keepdims", true, &result.keepdims) ||
        !ReadOnnxFlag(node, "noop_with_empty_axes", false, &noop_empty)) return false;
    const auto attr = node.Attributes().find("axes");
    if (attr != node.Attributes().end()) {
        if (attr->second.type() != ONNX_NAMESPACE::AttributeProto::INTS) return false;
        result.axes.assign(attr->second.ints().begin(), attr->second.ints().end());
    }
    if (node.InputCount() == 2 && node.InputPtr(1) && !node.Input(1).Name().empty()) {
        const auto & tensor = node.Input(1);
        const int input_axes_version = node.OpType() == "ReduceSum" ? 13 : 18;
        if ((node.SinceVersion() > 0 && node.SinceVersion() < input_axes_version) ||
            tensor.Type() != ::spacemit::core::dtype::kInt64 || tensor.Dim().size() != 1) {
            return false;
        }
        std::vector<int64_t> values;
        if (axes_payload) values = *axes_payload;
        else if (!graph || !ReadInt64VectorInitializer(tensor, *graph, &values)) return false;
        if (tensor.Dim()[0] != static_cast<int64_t>(values.size()) ||
            (attr != node.Attributes().end() && result.axes != values)) return false;
        result.axes = std::move(values);
    }
    result.noop = result.axes.empty() && noop_empty;
    if (result.axes.empty() && !result.noop) {
        result.axes.resize(input.size());
        std::iota(result.axes.begin(), result.axes.end(), 0);
    }
    const auto rank = static_cast<int64_t>(input.size());
    for (auto & axis : result.axes) {
        if (axis < -rank || axis >= rank) return false;
        if (axis < 0) axis += rank;
    }
    std::sort(result.axes.begin(), result.axes.end());
    if (std::adjacent_find(result.axes.begin(), result.axes.end()) != result.axes.end()) return false;
    for (size_t axis = 0; axis < input.size(); ++axis) {
        const bool reduced = std::binary_search(result.axes.begin(), result.axes.end(), int64_t(axis));
        if (reduced && input[axis] == 0) return false;
        if (!reduced) result.output_shape.push_back(input[axis]);
        else if (result.keepdims) result.output_shape.push_back(1);
    }
    if (!MatchesLogicalShape(node.Output(0), result.output_shape)) return false;
    if (config) *config = std::move(result);
    return true;
}

struct ArgReductionConfig {
    int64_t axis{0};
    bool keepdims{true}, select_last_index{false};
};

inline bool ResolveArgReduction(const ::spacemit::framework::SpineNode & node,
                                 ArgReductionConfig * config = nullptr) {
    if (node.InputCount() != 1 || node.OutputCount() != 1 || !node.InputPtr(0) || !node.OutputPtr(0) ||
        !node.Input(0).HasKnownRank()) {
        return false;
    }
    const auto dtype = node.Input(0).Type();
    if ((dtype != ::spacemit::core::dtype::kFloat32 && dtype != ::spacemit::core::dtype::kFloat16 &&
         dtype != ::spacemit::core::dtype::kInt8) ||
        node.Output(0).Type() != ::spacemit::core::dtype::kInt64) {
        return false;
    }
    auto expected = node.Input(0).Dim();
    const auto rank = static_cast<int64_t>(expected.size());
    ArgReductionConfig result;
    if (!ReadOnnxInteger(node, "axis", 0, &result.axis) ||
        !ReadOnnxFlag(node, "keepdims", true, &result.keepdims) ||
        !ReadOnnxFlag(node, "select_last_index", false, &result.select_last_index) ||
        result.axis < -rank || result.axis >= rank) return false;
    if (result.axis < 0) result.axis += rank;
    if (expected[result.axis] == 0) return false;
    if (result.keepdims) expected[result.axis] = 1;
    else expected.erase(expected.begin() + result.axis);
    if (!MatchesLogicalShape(node.Output(0), expected)) return false;
    if (config) *config = result;
    return true;
}

inline bool ResolveSoftmaxAxis(const ::spacemit::framework::SpineNode & node, int64_t * axis = nullptr) {
    if (node.InputCount() != 1 || node.OutputCount() != 1 || !node.InputPtr(0) || !node.OutputPtr(0) ||
        !node.Input(0).HasKnownRank() ||
        (node.Input(0).Type() != ::spacemit::core::dtype::kFloat32 &&
         node.Input(0).Type() != ::spacemit::core::dtype::kFloat16) ||
        node.Input(0).Type() != node.Output(0).Type()) {
        return false;
    }
    const auto shape = node.Input(0).Dim();
    const auto rank = int64_t(shape.size());
    int64_t resolved;
    const bool legacy_schema = node.SinceVersion() > 0 && node.SinceVersion() < 13;
    if (!ReadOnnxInteger(node, "axis", legacy_schema ? 1 : -1, &resolved) ||
        resolved < -rank || resolved >= rank || !MatchesLogicalShape(node.Output(0), shape)) return false;
    if (axis) *axis = resolved < 0 ? resolved + rank : resolved;
    return true;
}

inline bool ResolveDynamicQuantizeLinear(const ::spacemit::framework::SpineNode & node) {
    if (node.InputCount() != 1 || node.OutputCount() != 3 || !node.InputPtr(0) || !node.OutputPtr(0) ||
        !node.OutputPtr(1) || !node.OutputPtr(2) ||
        (node.Input(0).Type() != ::spacemit::core::dtype::kFloat32 &&
         node.Input(0).Type() != ::spacemit::core::dtype::kFloat16) ||
        !node.Input(0).HasKnownRank()) {
        return false;
    }
    int64_t dtype;
    if (!ReadOnnxInteger(node, "dtype", ONNX_NAMESPACE::TensorProto_DataType_UINT8, &dtype)) return false;
    if (dtype != ONNX_NAMESPACE::TensorProto_DataType_UINT8 && dtype != ONNX_NAMESPACE::TensorProto_DataType_INT8) return false;
    const auto output_type = dtype == ONNX_NAMESPACE::TensorProto_DataType_INT8 ? ::spacemit::core::dtype::kInt8 :
                                                                                  ::spacemit::core::dtype::kUInt8;
    const auto shape = node.Input(0).Dim();
    return std::find(shape.begin(), shape.end(), 0) == shape.end() && node.Output(0).Type() == output_type &&
           node.Output(1).Type() == ::spacemit::core::dtype::kFloat32 && node.Output(2).Type() == output_type &&
           MatchesLogicalShape(node.Output(0), shape) && MatchesLogicalShape(node.Output(1), {}) &&
           MatchesLogicalShape(node.Output(2), {});
}

inline bool ResolveDynamicQuantizeMatMul(const ::spacemit::framework::SpineNode & node) {
    namespace dtype    = ::spacemit::core::dtype;
    const auto & a     = node.Input(0);
    const auto & b     = node.Input(1);
    const auto & scale = node.Input(2);
    const auto & zero  = node.Input(3);
    const auto & bias  = node.Input(4);
    if (node.OpDomain() != ::spacemit::framework::kMSDomain || node.SinceVersion() != 1 || node.InputCount() < 3 ||
        node.InputCount() > 5 || node.OutputCount() != 1 || !node.Attributes().empty() || !a.Exists() || !b.Exists() ||
        !scale.Exists() || !node.OutputPtr(0) || !node.Output(0).Exists() || a.Type() != dtype::kFloat32 ||
        (b.Type() != dtype::kInt8 && b.Type() != dtype::kUInt8) || scale.Type() != dtype::kFloat32 ||
        node.Output(0).Type() != dtype::kFloat32) {
        return false;
    }
    const auto lhs = a.Dim();
    const auto rhs = b.Dim();
    if (lhs.size() < 2 || rhs.size() < 2 || std::find(lhs.begin(), lhs.end(), 0) != lhs.end()) {
        return false;
    }
    const auto k     = rhs[rhs.size() - 2];
    const auto n     = rhs.back();
    const auto shape = scale.Dim();
    return (lhs.back() < 0 || k < 0 || lhs.back() == k) && scale.HasKnownRank() &&
           (shape.empty() || (shape.size() == 1 && shape[0] > 0 && (shape[0] == 1 || n < 0 || shape[0] == n))) &&
           (!zero.Exists() ||
            (zero.Type() == b.Type() && zero.HasKnownRank() && zero.Dim() == shape)) &&
           (!bias.Exists() ||
            (bias.Type() == dtype::kFloat32 && bias.Dim().size() == 1 && MatchesLogicalShape(bias, { n })));
}

inline bool SupportsDefaultDynamicQuantizeMatMul(const ::spacemit::framework::SpineNode & node) {
    if (!ResolveDynamicQuantizeMatMul(node) || !node.Input(2).IsConstant() ||
        (node.Input(3).Exists() && !node.Input(3).IsConstant())) {
        return false;
    }
    const auto & weight = node.Input(1);
    const auto   shape  = weight.Dim();
    // The packed constant-weight path consumes a matrix with fixed K and N.
    if (shape.size() != 2 || (weight.IsConstant() && (shape[0] <= 0 || shape[1] <= 0))) {
        return false;
    }
    const auto & bias = node.Input(4);
    return !bias.Exists() || (shape[1] >= 0 && bias.Dim() == ::spacemit::core::SpineDims{ shape[1] });
}

// TileCompiler admission retains its static rank/consecutive-axis boundary.
// Its transformer folds initializer axes before this legacy admission adapter.
struct ReduceMeanConfig {
    std::vector<int64_t> axes;
    bool keepdims{ true };
    bool noop{ false };
};

inline bool ResolveReduceMean(const ::spacemit::framework::SpineNode & node, ReduceMeanConfig * config = nullptr) {
    if (node.InputCount() < 1 || node.InputCount() > 2 || node.OutputCount() != 1 ||
        !node.InputPtr(0) || !node.OutputPtr(0)) return false;
    const auto dtype = node.Input(0).Type();
    const auto is_reduce_sum_dtype = [](DLDataType t) {
        return t == ::spacemit::core::dtype::kFloat16 || t == ::spacemit::core::dtype::kFloat32 ||
               t == ::spacemit::core::dtype::kFloat64 || t == ::spacemit::core::dtype::kInt8 ||
               t == ::spacemit::core::dtype::kUInt8 || t == ::spacemit::core::dtype::kInt16 ||
               t == ::spacemit::core::dtype::kUInt16 || t == ::spacemit::core::dtype::kInt32 ||
               t == ::spacemit::core::dtype::kUInt32 || t == ::spacemit::core::dtype::kInt64 ||
               t == ::spacemit::core::dtype::kUInt64;
    };
    const bool dtype_ok =
        node.OpType() == "ReduceSum"
            ? is_reduce_sum_dtype(dtype)
            : (dtype == ::spacemit::core::dtype::kFloat16 || dtype == ::spacemit::core::dtype::kFloat32 ||
               (node.OpType() == "ReduceMax" && dtype == ::spacemit::core::dtype::kInt8));
    if (!dtype_ok || node.Output(0).Type() != dtype) {
        return false;
    }
    const auto input = node.Input(0).Dim(), output = node.Output(0).Dim();
    if (input.empty() || input.size() > 4 || output.empty()) return false;
    for (const auto & shape : { input, output }) {
        int64_t elements = ::spacemit::core::DTypeBytes(dtype);
        for (auto dim : shape) {
            if (dim <= 0 || dim > std::numeric_limits<int64_t>::max() / elements) return false;
            elements *= dim;
        }
    }
    ReduceMeanConfig result;
    const auto & attrs = node.Attributes();
    const auto read_bool = [&](const char * name, bool fallback, bool * value) {
        const auto it = attrs.find(name);
        if (it == attrs.end()) { *value = fallback; return true; }
        if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT ||
            (it->second.i() != 0 && it->second.i() != 1)) return false;
        *value = it->second.i() != 0;
        return true;
    };
    bool noop_empty = false;
    if (!read_bool("keepdims", true, &result.keepdims) ||
        !read_bool("noop_with_empty_axes", false, &noop_empty)) return false;
    const auto axes = attrs.find("axes");
    if (node.InputCount() == 2 && node.InputPtr(1) && !node.Input(1).Name().empty()) {
        const int input_axes_version = node.OpType() == "ReduceSum" ? 13 : 18;
        if ((node.SinceVersion() > 0 && node.SinceVersion() < input_axes_version) ||
            !node.Input(1).IsConstant() || axes == attrs.end() ||
            node.Input(1).Type() != ::spacemit::core::dtype::kInt64 ||
            node.Input(1).Dim().size() != 1) {
            return false;
        }
        if (node.Input(1).Dim()[0] != axes->second.ints_size()) return false;
    }
    if (axes != attrs.end()) {
        if (axes->second.type() != ONNX_NAMESPACE::AttributeProto::INTS) return false;
        result.axes.assign(axes->second.ints().begin(), axes->second.ints().end());
    }
    result.noop = result.axes.empty() && noop_empty;
    if (result.axes.empty() && !result.noop) {
        result.axes.resize(input.size());
        std::iota(result.axes.begin(), result.axes.end(), 0);
    }
    for (auto & axis : result.axes) {
        if (axis < 0) axis += static_cast<int64_t>(input.size());
        if (axis < 0 || axis >= static_cast<int64_t>(input.size())) return false;
    }
    std::sort(result.axes.begin(), result.axes.end());
    for (size_t i = 1; i < result.axes.size(); ++i) {
        if (result.axes[i] != result.axes[i - 1] + 1) return false;
    }
    ::spacemit::core::SpineDims expected;
    for (size_t i = 0; i < input.size(); ++i) {
        const bool reduced = std::binary_search(result.axes.begin(), result.axes.end(), static_cast<int64_t>(i));
        if (!reduced) expected.push_back(input[i]);
        else if (result.keepdims) expected.push_back(1);
    }
    if (output != expected) return false;
    if (config) *config = std::move(result);
    return true;
}

// One static semantic contract shared by EP capability, backend dispatch and import.
struct DepthToSpaceConfig {
    int64_t     blocksize{ 0 };
    std::string mode{ "DCR" };
    std::string data_format;
};

template <typename Attributes>
bool ResolveDepthToSpace(const Attributes &           attrs,
                         const std::string &          domain,
                         const std::vector<int64_t> & input,
                         const std::vector<int64_t> & output,
                         int64_t                      element_bytes,
                         DepthToSpaceConfig *         config) {
    DepthToSpaceConfig result;
    if (domain.empty() || domain == "ai.onnx") {
        result.data_format = "NCHW";
    } else if (domain == "com.ms.internal.nhwc") {
        result.data_format = "NHWC";
    } else {
        return false;
    }
    const auto format = attrs.find("data_format");
    if (format != attrs.end() &&
        (format->second.type() != ONNX_NAMESPACE::AttributeProto::STRING || format->second.s() != result.data_format)) {
        return false;
    }
    const auto block = attrs.find("blocksize");
    if (block == attrs.end() || block->second.type() != ONNX_NAMESPACE::AttributeProto::INT) {
        return false;
    }
    result.blocksize = block->second.i();
    const auto mode  = attrs.find("mode");
    if (mode != attrs.end()) {
        if (mode->second.type() != ONNX_NAMESPACE::AttributeProto::STRING) {
            return false;
        }
        result.mode = mode->second.s();
    }
    if (result.mode != "DCR" && result.mode != "CRD") {
        return false;
    }
    const int64_t b = result.blocksize, maximum = std::numeric_limits<int64_t>::max();
    if (input.size() != 4 || output.size() != 4 || element_bytes <= 0 || b <= 0 || b > maximum / b) {
        return false;
    }
    for (const auto * shape : { &input, &output }) {
        int64_t size = element_bytes;
        for (auto dim : *shape) {
            if (dim <= 0 || dim > maximum / size) {
                return false;
            }
            size *= dim;
        }
    }
    const size_t c = result.data_format == "NHWC" ? 3 : 1;
    const size_t h = result.data_format == "NHWC" ? 1 : 2, w = h + 1;
    if (input[c] % (b * b) || input[h] > maximum / b || input[w] > maximum / b || output[0] != input[0] ||
        output[c] != input[c] / (b * b) || output[h] != input[h] * b || output[w] != input[w] * b) {
        return false;
    }
    if (config) {
        *config = std::move(result);
    }
    return true;
}

inline bool ResolveDepthToSpace(const ::spacemit::framework::SpineNode & node, DepthToSpaceConfig * config = nullptr) {
    if (node.InputCount() != 1 || node.OutputCount() != 1 || !node.InputPtr(0) || !node.OutputPtr(0) ||
        node.Input(0).Type() != node.Output(0).Type()) {
        return false;
    }
    const auto type = node.Input(0).Type();
    if (type != ::spacemit::core::dtype::kFloat16 && type != ::spacemit::core::dtype::kFloat32 &&
        type != ::spacemit::core::dtype::kInt8 && type != ::spacemit::core::dtype::kUInt8 &&
        type != ::spacemit::core::dtype::kInt32) {
        return false;
    }
    return ResolveDepthToSpace(node.Attributes(), node.OpDomain(), node.Input(0).Dim(), node.Output(0).Dim(),
                               ::spacemit::core::DTypeBytes(type), config);
}

}  // namespace onnxruntime::spacemit
