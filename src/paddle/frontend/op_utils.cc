// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/frontend/op_utils.h"

#include "paddle/common/ddim.h"
#include "paddle/common/grid_sample_geometry.h"
#include "paddle/common/pad_geometry.h"
#include "paddle/common/shape_expression.h"
#include "paddle/common/tile_geometry.h"
#include "paddle/common/yolo_decode_geometry.h"
#include "paddle/phi_meta/core/dim_utils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace onnxruntime::spacemit {

// Tensor metadata

// Unsupported ONNX types must fail admission without aborting partitioning.
DLDataType DTypeForCapability(const ::spacemit::framework::SpineTensor & tensor) {
    try {
        return tensor.Type();
    } catch (const std::runtime_error &) {
        return ::spacemit::core::dtype::kUndefined;
    }
}

bool MatchesLogicalShape(const ::spacemit::framework::SpineTensor & tensor, const std::vector<int64_t> & expected) {
    if (!tensor.HasKnownRank()) {
        return true;
    }
    const auto actual = tensor.Dim();
    if (actual.size() != expected.size()) {
        return false;
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] >= 0 && expected[i] >= 0 && actual[i] != expected[i]) {
            return false;
        }
    }
    return true;
}

// Normalization

bool IsExtendedNormalization(const std::string & op) {
    return op == "RMSNormalization" || op == "SimplifiedLayerNormalization" ||
           op == "SkipSimplifiedLayerNormalization" || op == "InstanceNormalization" || op == "GroupNormalization";
}

int64_t NormalizationChannelAxis(const ::spacemit::framework::SpineNode & node) {
    const auto & attrs = node.Attributes();
    if (auto it = attrs.find("channel_axis"); it != attrs.end()) {
        return it->second.i();
    }
    if (auto it = attrs.find("data_format"); it != attrs.end()) {
        const auto & f = it->second.s();
        return f == "NHWC" || f == "NWC" || f == "NDHWC" ? node.Input(0).Dim().size() - 1 : 1;
    }
    return node.OpDomain() == "com.ms.internal.nhwc" ? node.Input(0).Dim().size() - 1 : 1;
}

int64_t BatchNormChannelAxis(const ::spacemit::framework::SpineNode & node) {
    const int64_t rank  = static_cast<int64_t>(node.Input(0).Dim().size());
    const auto &  attrs = node.Attributes();
    if (auto it = attrs.find("channel_axis"); it != attrs.end()) {
        int64_t axis = it->second.i();
        if (axis < 0) {
            axis += rank;
        }
        return axis;
    }
    if (rank == 1) {
        return 0;
    }
    if (rank == 2) {
        return 1;
    }
    if (auto it = attrs.find("data_format"); it != attrs.end()) {
        const auto & f = it->second.s();
        return f == "NHWC" || f == "NWC" || f == "NDHWC" ? rank - 1 : 1;
    }
    return node.OpDomain() == "com.ms.internal.nhwc" ? rank - 1 : 1;
}

bool SupportsBatchNormalization(const ::spacemit::framework::SpineNode & node) {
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
        if (!node.InputPtr(i) || !node.Input(i).Exists()) {
            return false;
        }
    }
    for (size_t i = 1; i < node.OutputCount(); ++i) {
        if (node.OutputPtr(i) && !node.Output(i).Name().empty()) {
            return false;
        }
    }
    const auto &  dims = node.Input(0).Dim();
    const int64_t rank = static_cast<int64_t>(dims.size());
    if (rank < 1) {
        return false;
    }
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
    if (!MatchesLogicalShape(node.Output(0), dims)) {
        return false;
    }
    for (const auto & [key, attr] : node.Attributes()) {
        if (key == "epsilon") {
            if (attr.type() != ONNX_NAMESPACE::AttributeProto::FLOAT || !std::isfinite(attr.f()) || attr.f() < 0.f) {
                return false;
            }
        } else if (key == "momentum") {
            if (attr.type() != ONNX_NAMESPACE::AttributeProto::FLOAT || !std::isfinite(attr.f())) {
                return false;
            }
        } else if (key == "training_mode") {
            if (attr.type() != ONNX_NAMESPACE::AttributeProto::INT || attr.i() != 0) {
                return false;
            }
        } else if (key == "spatial") {
            if (attr.type() != ONNX_NAMESPACE::AttributeProto::INT || attr.i() != 1) {
                return false;
            }
        } else if (key == "channel_axis") {
            if (attr.type() != ONNX_NAMESPACE::AttributeProto::INT) {
                return false;
            }
        } else if (key == "data_format") {
            if (attr.type() != ONNX_NAMESPACE::AttributeProto::STRING || rank < 3) {
                return false;
            }
            const auto & f = attr.s();
            if (f != "NCW" && f != "NCHW" && f != "NCDHW" && f != "NWC" && f != "NHWC" && f != "NDHWC") {
                return false;
            }
        } else {
            return false;
        }
    }
    const int64_t channel    = BatchNormChannelAxis(node);
    const bool    valid_axis = (rank == 1 && channel == 0) || (rank == 2 && channel == 1) ||
                            (rank >= 3 && (channel == 1 || channel == rank - 1));
    if (!valid_axis) {
        return false;
    }
    int64_t expected_c = dims[channel];
    for (size_t i = 1; i < 5; ++i) {
        const auto & pdims = node.Input(i).Dim();
        if (pdims.size() != 1) {
            return false;
        }
        if (pdims[0] >= 0) {
            if (expected_c >= 0 && pdims[0] != expected_c) {
                return false;
            }
            expected_c = pdims[0];
        }
    }
    return true;
}

bool SupportsExtendedNormalization(const ::spacemit::framework::SpineNode & node) {
    const auto floating = [](DLDataType t) {
        return t == ::spacemit::core::dtype::kFloat32 || t == ::spacemit::core::dtype::kFloat16;
    };
    const auto & op       = node.OpType();
    const bool   skip     = op == "SkipSimplifiedLayerNormalization";
    const bool   spatial  = op == "InstanceNormalization" || op == "GroupNormalization";
    const size_t required = skip ? 3 : spatial ? 3 : 2;
    if (!IsExtendedNormalization(op) || node.InputCount() < required || node.InputCount() > (skip ? 4 : required) ||
        !node.InputPtr(0) || !node.InputPtr(skip ? 2 : 1) || !node.OutputCount() || !node.OutputPtr(0)) {
        return false;
    }
    const auto &  dims = node.Input(0).Dim();
    const int64_t rank = dims.size();
    if (!rank || !floating(node.Input(0).Type()) || !floating(node.Output(0).Type()) ||
        node.Input(skip ? 2 : 1).Type() != node.Output(0).Type()) {
        return false;
    }
    // Context-dependent ONNX functions (for example GroupNormalization-21)
    // may have a typed output with unknown rank. Infer that shape from X;
    // an explicitly declared scalar/rank/extent must still be compatible.
    if (!MatchesLogicalShape(node.Output(0), dims)) {
        return false;
    }
    const auto & attrs   = node.Attributes();
    const auto   integer = [&](const char * name, int64_t fallback) {
        auto it = attrs.find(name);
        return it == attrs.end()                                        ? fallback :
                 it->second.type() == ONNX_NAMESPACE::AttributeProto::INT ? it->second.i() :
                                                                            INT64_MIN;
    };
    if (integer("stash_type", 1) != 1) {
        return false;
    }
    if (auto it = attrs.find("epsilon"); it != attrs.end()) {
        if (it->second.type() != ONNX_NAMESPACE::AttributeProto::FLOAT || !std::isfinite(it->second.f()) ||
            it->second.f() < 0) {
            return false;
        }
    }
    const auto broadcast = [](const auto & target, const auto & source) {
        if (source.size() > target.size()) {
            return false;
        }
        for (size_t i = 0; i < source.size(); ++i) {
            auto a = source[i], b = target[target.size() - source.size() + i];
            if (a >= 0 && b >= 0 && a != 1 && a != b) {
                return false;
            }
        }
        return true;
    };
    int64_t axis = integer("axis", -1);
    if (axis < -rank || axis >= rank || (skip && axis != -1 && axis != rank - 1)) {
        return false;
    }
    if (axis < 0) {
        axis += rank;
    }
    for (int64_t i = axis; i < rank; ++i) {
        if (dims[i] == 0) {
            return false;
        }
    }
    if (spatial) {
        const auto channel = NormalizationChannelAxis(node);
        if (rank < 3 || (channel != 1 && channel != rank - 1) || !node.InputPtr(2) ||
            node.Input(0).Type() != node.Output(0).Type() || node.Input(2).Type() != node.Output(0).Type()) {
            return false;
        }
        const int64_t groups = op == "InstanceNormalization" ? dims[channel] : integer("num_groups", -1);
        if (groups == 0 || (groups < 0 && op != "InstanceNormalization") ||
            (dims[channel] >= 0 && groups > 0 && dims[channel] % groups)) {
            return false;
        }
        const int64_t affine =
            op == "GroupNormalization" && node.SinceVersion() > 0 && node.SinceVersion() < 21 ? groups : dims[channel];
        for (size_t i : { size_t(1), size_t(2) }) {
            if (node.Input(i).Dim().size() != 1 ||
                (affine >= 0 && node.Input(i).Dim()[0] >= 0 && node.Input(i).Dim()[0] != affine)) {
                return false;
            }
        }
    } else {
        if (!broadcast(dims, node.Input(skip ? 2 : 1).Dim())) {
            return false;
        }
        if (skip) {
            if ((rank != 2 && rank != 3) || !node.InputPtr(1) || node.Input(1).Type() != node.Input(0).Type() ||
                node.Input(0).Type() != node.Output(0).Type() || !broadcast(dims, node.Input(1).Dim()) ||
                node.Input(2).Dim().size() != 1) {
                return false;
            }
            if (node.InputCount() > 3 && node.Input(3).Exists() &&
                (node.Input(3).Type() != node.Input(0).Type() || node.Input(3).Dim() != node.Input(2).Dim())) {
                return false;
            }
        }
    }
    const size_t max_outputs = skip ? 4 : op == "SimplifiedLayerNormalization" ? 2 : 1;
    if (node.OutputCount() > max_outputs) {
        return false;
    }
    auto stats = dims;
    for (size_t i = axis; i < stats.size(); ++i) {
        stats[i] = 1;
    }
    for (size_t i = 1; i < node.OutputCount(); ++i) {
        if (node.OutputPtr(i) && !node.Output(i).Name().empty()) {
            if (node.Output(i).Type() != (i == 3 ? node.Input(0).Type() : ::spacemit::core::dtype::kFloat32)) {
                return false;
            }
            // ONNX Runtime's old SimplifiedLayerNorm shape inferencer only clears
            // one suffix dimension. The importer emits the actual reduced shape.
            if (i == 3 && node.Output(i).Dim() != dims) {
                return false;
            }
        }
    }
    return true;
}

// Quantization and transposed convolution

// ONNX division precision is independent of PIR's computation mode.
// ONNX19/21 half storage divides in half; ONNX23 adds mixed storage and
// explicit precision. Manual/older F32 graphs retain their existing ABI.
int QuantizeDivisionDtype(const ::spacemit::framework::SpineNode & op) {
    if (op.OpType() != "QuantizeLinear") {
        return ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED;
    }
    const auto found = op.Attributes().find("precision");
    if (found != op.Attributes().end() && found->second.type() == ONNX_NAMESPACE::AttributeProto::INT &&
        found->second.i() != 0) {
        return static_cast<int>(found->second.i());
    }
    if (op.SinceVersion() < 19) {
        return ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED;
    }
    if (op.InputCount() < 2 || !op.InputPtr(1)) {
        return -1;
    }
    if (op.SinceVersion() < 23 && op.Input(1).Type() != ::spacemit::core::dtype::kFloat16) {
        return ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED;
    }
    return op.Input(1).Type() == ::spacemit::core::dtype::kFloat16 ? ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 :
           op.Input(1).Type() == ::spacemit::core::dtype::kFloat32 ? ONNX_NAMESPACE::TensorProto_DataType_FLOAT :
                                                                     -1;
}

// Consume ONNX-only attributes only after checking their complete contract.
bool SupportsQdqAttributes(const ::spacemit::framework::SpineNode & op) {
    const auto & attrs    = op.Attributes();
    const bool   quantize = op.OpType() == "QuantizeLinear";
    for (const auto * key : { "precision", "output_dtype", "saturate", "block_size" }) {
        const auto found = attrs.find(key);
        if (found == attrs.end()) {
            continue;
        }
        if (found->second.type() != ONNX_NAMESPACE::AttributeProto::INT) {
            return false;
        }
        const auto value = found->second.i();
        if (std::string(key) == "precision") {
            if (!quantize || (value != 0 && value != ONNX_NAMESPACE::TensorProto_DataType_FLOAT &&
                              value != ONNX_NAMESPACE::TensorProto_DataType_FLOAT16)) {
                return false;
            }
        } else if (std::string(key) == "saturate") {
            // This attribute only changes float8 output; integer Q always clips.
            if (!quantize || (value != 0 && value != 1)) {
                return false;
            }
        } else if (std::string(key) == "block_size") {
            if (value != 0) {
                return false;
            }
        } else if (value != 0) {
            const auto dtype =
                op.OutputCount() && op.OutputPtr(0) ? op.Output(0).Type() : ::spacemit::core::dtype::kUndefined;
            const int expected =
                dtype == ::spacemit::core::dtype::kInt8    ? ONNX_NAMESPACE::TensorProto_DataType_INT8 :
                dtype == ::spacemit::core::dtype::kUInt8   ? ONNX_NAMESPACE::TensorProto_DataType_UINT8 :
                dtype == ::spacemit::core::dtype::kFloat16 ? ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 :
                dtype == ::spacemit::core::dtype::kFloat32 ? ONNX_NAMESPACE::TensorProto_DataType_FLOAT :
                                                             -1;
            if (value != expected) {
                return false;
            }
        }
    }
    if (!quantize && op.SinceVersion() >= 23) {
        const auto dtype = attrs.find("output_dtype");
        if ((dtype == attrs.end() || dtype->second.i() == 0) &&
            (op.InputCount() < 2 || !op.InputPtr(1) || !op.OutputCount() || !op.OutputPtr(0) ||
             op.Input(1).Type() != op.Output(0).Type())) {
            return false;
        }
    }
    const auto division = QuantizeDivisionDtype(op);
    return division == ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED ||
           division == ONNX_NAMESPACE::TensorProto_DataType_FLOAT ||
           division == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
}

// Source-format admission is independent of the PIR fusion policy.
bool SupportsQdq(const ::spacemit::framework::SpineNode & op, QdqFormat format) {
    if ((op.InputCount() != 2U && op.InputCount() != 3U) || op.OutputCount() != 1U || !op.Input(0).Exists() ||
        !op.Input(1).Exists() || !op.Output(0).Exists()) {
        return false;
    }
    const bool quantize = op.OpType() == "QuantizeLinear";
    if (!format.explicit_division && quantize &&
        QuantizeDivisionDtype(op) != ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED) {
        return false;
    }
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
    const bool integer_supported =
        integer_type == kInt8 ||
        (signed_only ? (!quantize && integer_type == kInt32 && op.Input(0).IsConstant()) :
                       (integer_type == kUInt8 ||
                        (!quantize && real_type == kFloat32 && (integer_type == kInt16 || integer_type == kInt32))));
    const bool scale_supported =
        op.Input(1).Type() == kFloat32 || (format.fp16_scale && op.Input(1).Type() == kFloat16);
    const bool constant_encoding = op.Input(1).IsConstant() && (!has_zp || op.Input(2).IsConstant());
    if (!((real_type == kFloat32 || real_type == kFloat16) && integer_supported && scale_supported &&
          (constant_encoding || (!quantize && format.runtime_dequantize)) &&
          (!has_zp || op.Input(2).Type() == integer_type)) ||
        !op.Input(1).HasKnownRank() || (has_zp && !op.Input(2).HasKnownRank()) || !SupportsQdqAttributes(op)) {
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
static bool IsConstantOrDequantizedInitializer(const ::spacemit::framework::SpineTensor & weight,
                                               const ::spacemit::framework::SpineGraph *  graph = nullptr,
                                               bool allow_half_weight_scale                     = false) {
    const auto initializer = [graph](const ::spacemit::framework::SpineTensor & tensor) {
        return graph ? graph->IsInitializer(tensor.Name()) : tensor.IsConstant();
    };
    const auto * producer = weight.GetProducer().GetNode();
    if (!producer) {
        return initializer(weight);
    }
    if (producer->OpType() != "DequantizeLinear" ||
        (!producer->OpDomain().empty() && producer->OpDomain() != ::spacemit::framework::kOnnxDomainAlias) ||
        producer->OutputCount() != 1 || producer->OutputPtr(0) != &weight || producer->InputCount() < 2) {
        return false;
    }
    auto format       = kTileQdqFormat;
    format.fp16_scale = allow_half_weight_scale && producer->Input(0).Type() == ::spacemit::core::dtype::kInt8;
    if (!SupportsQdq(*producer, format) || producer->Input(0).Dim() != weight.Dim()) {
        return false;
    }
    for (size_t i = 0; i < producer->InputCount(); ++i) {
        const auto * input = producer->InputPtr(i);
        if (input && !input->Name().empty() && !initializer(*input)) {
            return false;
        }
    }
    return true;
}

bool ResolveConvTranspose(const ::spacemit::framework::SpineNode &  op,
                          ::common::ConvTransposeGeometry *         resolved,
                          const ::spacemit::framework::SpineGraph * graph,
                          bool                                      allow_half_weight_scale,
                          bool                                      allow_dynamic) {
    const bool ort_nhwc = op.OpDomain() == ::spacemit::framework::kMSInternalNHWCDomain;
    if ((op.InputCount() != 2 && op.InputCount() != 3) || op.OutputCount() != 1 || !op.InputPtr(0) || !op.InputPtr(1) ||
        !op.OutputPtr(0) || !IsConstantOrDequantizedInitializer(op.Input(1), graph, allow_half_weight_scale) ||
        (!ort_nhwc && !op.OpDomain().empty() && op.OpDomain() != ::spacemit::framework::kOnnxDomainAlias)) {
        return false;
    }
    const auto dtype = op.Input(0).Type();
    if ((dtype != ::spacemit::core::dtype::kFloat16 && dtype != ::spacemit::core::dtype::kFloat32) ||
        op.Input(1).Type() != dtype || op.Output(0).Type() != dtype) {
        return false;
    }
    const auto text = [&](const char * name, const std::string & fallback) {
        const auto it = op.Attributes().find(name);
        return it == op.Attributes().end()                                 ? fallback :
               it->second.type() == ONNX_NAMESPACE::AttributeProto::STRING ? it->second.s() :
                                                                             std::string();
    };
    const auto rank = op.Input(0).Dim().size();
    if (rank < 3 || rank > 5) {
        return false;
    }
    const auto format = text("data_format", ort_nhwc ? "NHWC" : "NCHW");
    if (format != "NHWC" && format != "NWC" && format != "NDHWC") {
        return false;
    }
    std::vector<int64_t> strides, dilations, pads, adjustment, output, kernel;
    const auto           array = [&](const char * name, std::vector<int64_t> * values) {
        const auto it = op.Attributes().find(name);
        if (it == op.Attributes().end()) {
            return true;
        }
        if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INTS) {
            return false;
        }
        values->assign(it->second.ints().begin(), it->second.ints().end());
        return true;
    };
    if (!array("strides", &strides) || !array("dilations", &dilations) || !array("pads", &pads) ||
        !array("output_padding", &adjustment) || !array("output_shape", &output) || !array("kernel_shape", &kernel)) {
        return false;
    }
    if ((!pads.empty() && pads.size() != 2 * (rank - 2)) ||
        std::any_of(pads.begin(), pads.end(), [](int64_t x) { return x < 0; })) {
        return false;
    }
    const auto auto_pad = text("auto_pad", "NOTSET");
    if (auto_pad.empty() || (auto_pad != "NOTSET" && op.Attributes().count("pads"))) {
        return false;
    }
    int64_t groups = 1;
    if (const auto it = op.Attributes().find("group"); it != op.Attributes().end()) {
        if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT) {
            return false;
        }
        groups = it->second.i();
    }
    ::common::ConvTransposeGeometry geometry;
    if (!::common::ResolveConvTransposeGeometry(op.Input(0).Dim(), op.Input(1).Dim(), strides, dilations, pads,
                                                adjustment, output, groups, auto_pad, &geometry, allow_dynamic)) {
        return false;
    }
    if (!kernel.empty() && kernel != std::vector<int64_t>(geometry.kernel.begin(), geometry.kernel.end())) {
        return false;
    }
    const ::spacemit::core::SpineDims expected_output(geometry.output_shape.begin(), geometry.output_shape.end());
    if (allow_dynamic ? !MatchesLogicalShape(op.Output(0), expected_output) : op.Output(0).Dim() != expected_output) {
        return false;
    }
    for (const auto * tensor : { &op.Input(0), &op.Input(1), &op.Output(0) }) {
        int64_t bytes = ::spacemit::core::DTypeBytes(dtype);
        for (auto dim : tensor->Dim()) {
            if (dim < 0) {
                if (!allow_dynamic) {
                    return false;
                }
                continue;
            }
            if (dim > std::numeric_limits<int64_t>::max() / bytes) {
                return false;
            }
            bytes *= dim;
        }
    }
    if (op.InputCount() == 3 && op.InputPtr(2) && !op.Input(2).Name().empty()) {
        if (op.Input(2).Type() != dtype ||
            op.Input(2).Dim() != ::spacemit::core::SpineDims{ geometry.output_shape.back() }) {
            return false;
        }
    }
    if (const auto it = op.Attributes().find("activation");
        it != op.Attributes().end() && it->second.type() != ONNX_NAMESPACE::AttributeProto::STRING) {
        return false;
    }
    const auto activation = text("activation", "");
    if (!activation.empty() && activation != "None" && activation != "Relu" && activation != "Clip") {
        return false;
    }
    if (resolved) {
        *resolved = geometry;
    }
    return true;
}

// Views, gathering and rotary embedding

// Flatten needs a known logical rank even for axis zero.
bool ResolveFlatten(const ::spacemit::framework::SpineNode & node, int64_t * normalized_axis, int64_t * input_rank) {
    if (node.InputCount() != 1 || node.OutputCount() != 1 || !node.InputPtr(0) || !node.OutputPtr(0)) {
        return false;
    }
    const auto shape = node.Input(0).Dim();
    if (!node.Input(0).HasKnownRank()) {
        return false;
    }
    const auto rank = static_cast<int64_t>(shape.size());
    int64_t    axis = 1;
    if (const auto it = node.Attributes().find("axis"); it != node.Attributes().end()) {
        if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT) {
            return false;
        }
        axis = it->second.i();
    }
    if (axis < -rank || axis > rank) {
        return false;
    }
    if (axis < 0) {
        axis += rank;
    }
    if (normalized_axis) {
        *normalized_axis = axis;
    }
    if (input_rank) {
        *input_rank = rank;
    }
    return true;
}

bool ResolveShapeView(const ::spacemit::framework::SpineNode & op) {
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
    if (!op.Input(0).HasKnownRank() || !op.Output(0).HasKnownRank()) {
        return false;
    }
    const auto input  = op.Input(0).Dim();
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
bool ResolveGather(const ::spacemit::framework::SpineNode & node, int64_t * normalized_axis, bool allow_dynamic) {
    if (node.InputCount() != 2 || node.OutputCount() != 1 || !node.InputPtr(0) || !node.InputPtr(1) ||
        !node.OutputPtr(0)) {
        return false;
    }
    if (!allow_dynamic && !node.Input(1).IsConstant()) {
        return false;
    }
    const auto dtype        = node.Input(0).Type();
    const bool static_dtype = dtype == ::spacemit::core::dtype::kFloat16 ||
                              dtype == ::spacemit::core::dtype::kFloat32 || dtype == ::spacemit::core::dtype::kInt8 ||
                              dtype == ::spacemit::core::dtype::kUInt8 || dtype == ::spacemit::core::dtype::kInt32 ||
                              dtype == ::spacemit::core::dtype::kInt64 || dtype == ::spacemit::core::dtype::kBool;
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
    if (!node.Input(0).HasKnownRank() || !node.Input(1).HasKnownRank()) {
        return false;
    }
    const auto input   = node.Input(0).Dim();
    const auto indices = node.Input(1).Dim();
    const auto output  = node.Output(0).Dim();
    if (input.empty()) {
        return false;
    }
    if (!allow_dynamic && output.empty()) {
        return false;
    }
    for (const auto * tensor : { &node.Input(0), &node.Input(1), &node.Output(0) }) {
        const auto shape = tensor->Dim();
        int64_t    bytes = ::spacemit::core::DTypeBytes(tensor->Type());
        for (auto extent : shape) {
            if (allow_dynamic) {
                if (extent < 0) {
                    continue;
                }
                if (extent > 0 && extent > std::numeric_limits<int64_t>::max() / bytes) {
                    return false;
                }
                if (extent > 0) {
                    bytes *= extent;
                }
            } else {
                if (extent <= 0 || extent > std::numeric_limits<int64_t>::max() / bytes) {
                    return false;
                }
                bytes *= extent;
            }
        }
    }
    int64_t axis = 0;
    if (const auto it = node.Attributes().find("axis"); it != node.Attributes().end()) {
        if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT) {
            return false;
        }
        axis = it->second.i();
    }
    const auto rank = static_cast<int64_t>(input.size());
    if (axis < -rank || axis >= rank) {
        return false;
    }
    if (axis < 0) {
        axis += rank;
    }
    auto expected = input;
    expected.erase(expected.begin() + axis);
    expected.insert(expected.begin() + axis, indices.begin(), indices.end());
    if (allow_dynamic ? !MatchesLogicalShape(node.Output(0), expected) : expected != output) {
        return false;
    }
    if (normalized_axis) {
        *normalized_axis = axis;
    }
    return true;
}

// Width-dispatched GatherElements across all 1/2/4/8-byte scalar dtypes.
bool ResolveGatherElements(const ::spacemit::framework::SpineNode & node,
                           int64_t *                                normalized_axis,
                           bool                                     allow_dynamic) {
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
    if (!node.Input(0).HasKnownRank() || !node.Input(1).HasKnownRank()) {
        return false;
    }
    const auto       input                  = node.Input(0).Dim();
    const auto       indices                = node.Input(1).Dim();
    const auto       output                 = node.Output(0).Dim();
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
        if (bytes <= 0) {
            return false;
        }
        for (auto extent : shape) {
            if (allow_dynamic) {
                if (extent < 0) {
                    continue;
                }
                if (extent > 0 && extent > std::numeric_limits<int64_t>::max() / bytes) {
                    return false;
                }
                if (extent > 0) {
                    bytes *= extent;
                }
            } else {
                if (extent <= 0 || extent > std::numeric_limits<int64_t>::max() / bytes) {
                    return false;
                }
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
bool ResolveRotaryEmbedding(const ::spacemit::framework::SpineNode & node) {
    if (node.InputCount() != 3 || node.OutputCount() != 1 || !node.OutputPtr(0)) {
        return false;
    }
    for (size_t i = 0; i < 3; ++i) {
        if (!node.InputPtr(i)) {
            return false;
        }
    }
    const auto dtype = node.Input(0).Type();
    if ((dtype != ::spacemit::core::dtype::kFloat16 && dtype != ::spacemit::core::dtype::kFloat32) ||
        node.Input(1).Type() != dtype || node.Input(2).Type() != dtype || node.Output(0).Type() != dtype) {
        return false;
    }
    const auto x = node.Input(0).Dim();
    if ((x.size() != 3 && x.size() != 4) || node.Output(0).Dim() != x) {
        return false;
    }
    for (size_t i = 0; i < 3; ++i) {
        int64_t bytes = ::spacemit::core::DTypeBytes(dtype);
        for (auto dim : node.Input(i).Dim()) {
            if (dim <= 0 || dim > std::numeric_limits<int64_t>::max() / bytes) {
                return false;
            }
            bytes *= dim;
        }
    }
    int64_t heads = 0, rotary = 0, interleaved = 0;
    for (const auto & [name, attr] : node.Attributes()) {
        if (attr.type() != ONNX_NAMESPACE::AttributeProto::INT) {
            return false;
        }
        if (name == "num_heads") {
            heads = attr.i();
        } else if (name == "rotary_embedding_dim") {
            rotary = attr.i();
        } else if (name == "interleaved") {
            interleaved = attr.i();
        } else {
            return false;
        }
    }
    if (heads < 0 || rotary < 0 || (interleaved != 0 && interleaved != 1)) {
        return false;
    }
    if (x.size() == 3 ? (heads <= 0 || x[2] % heads != 0) : (heads != 0 && heads != x[1])) {
        return false;
    }
    const int64_t dimension = x.size() == 3 ? x[2] / heads : x[3];
    if (rotary == 0) {
        rotary = dimension;
    }
    if (rotary <= 0 || rotary > dimension || rotary % 2) {
        return false;
    }
    const ::spacemit::core::SpineDims cache{ x[0], x[x.size() == 3 ? 1 : 2], rotary / 2 };
    return node.Input(1).Dim() == cache && node.Input(2).Dim() == cache;
}

// Reductions and softmax

static bool ReadOnnxInteger(const ::spacemit::framework::SpineNode & node,
                            const char *                             key,
                            int64_t                                  fallback,
                            int64_t *                                value) {
    const auto it = node.Attributes().find(key);
    if (it == node.Attributes().end()) {
        *value = fallback;
        return true;
    }
    if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT) {
        return false;
    }
    *value = it->second.i();
    return true;
}

static bool ReadOnnxFlag(const ::spacemit::framework::SpineNode & node, const char * key, bool fallback, bool * value) {
    int64_t integer;
    if (!ReadOnnxInteger(node, key, fallback, &integer) || (integer != 0 && integer != 1)) {
        return false;
    }
    *value = integer != 0;
    return true;
}

static bool ReadInt64VectorInitializer(const ::spacemit::framework::SpineTensor & tensor,
                                       const ::spacemit::framework::SpineGraph &  graph,
                                       std::vector<int64_t> *                     values) {
    const auto * data = graph.GetConstantInitializer(tensor.Name());
    const auto * type = tensor.GetDeclaredType();
    if (!data || data->data_type() != ONNX_NAMESPACE::TensorProto_DataType_INT64 ||
        (type &&
         (!type->has_tensor_type() || type->tensor_type().elem_type() != ONNX_NAMESPACE::TensorProto_DataType_INT64)) ||
        tensor.Type() != ::spacemit::core::dtype::kInt64 || data->dims_size() != 1 || data->dims(0) < 0 ||
        tensor.Dim() != std::vector<int64_t>{ data->dims(0) }) {
        return false;
    }
    const auto size = static_cast<uint64_t>(data->dims(0));
    if (size > std::numeric_limits<size_t>::max() / sizeof(int64_t)) {
        return false;
    }
    if (data->has_raw_data()) {
        if (data->raw_data().size() != size * sizeof(int64_t)) {
            return false;
        }
        values->resize(static_cast<size_t>(size));
        if (size) {
            std::memcpy(values->data(), data->raw_data().data(), data->raw_data().size());
        }
    } else {
        if (static_cast<uint64_t>(data->int64_data_size()) != size) {
            return false;
        }
        values->assign(data->int64_data().begin(), data->int64_data().end());
    }
    return true;
}

// Target-independent rank/axis semantics. Supplying axes_payload means the
// caller proved immutable initializer membership and decoded the complete bytes.
bool ResolveReduction(const ::spacemit::framework::SpineNode &  node,
                      ReductionConfig *                         config,
                      const ::spacemit::framework::SpineGraph * graph,
                      const std::vector<int64_t> *              axes_payload) {
    if (node.OpType() != "ReduceMean" && node.OpType() != "ReduceMax" && node.OpType() != "ReduceSum" &&
        node.OpType() != "ReduceL2") {
        return false;
    }
    if (node.InputCount() < 1 || node.InputCount() > 2 || node.OutputCount() != 1 || !node.InputPtr(0) ||
        !node.OutputPtr(0) || !node.Input(0).HasKnownRank()) {
        return false;
    }
    const auto dtype               = node.Input(0).Type();
    const auto is_reduce_sum_dtype = [](DLDataType t) {
        return t == ::spacemit::core::dtype::kFloat16 || t == ::spacemit::core::dtype::kFloat32 ||
               t == ::spacemit::core::dtype::kFloat64 || t == ::spacemit::core::dtype::kInt8 ||
               t == ::spacemit::core::dtype::kUInt8 || t == ::spacemit::core::dtype::kInt16 ||
               t == ::spacemit::core::dtype::kUInt16 || t == ::spacemit::core::dtype::kInt32 ||
               t == ::spacemit::core::dtype::kUInt32 || t == ::spacemit::core::dtype::kInt64 ||
               t == ::spacemit::core::dtype::kUInt64;
    };
    const bool dtype_ok =
        node.OpType() == "ReduceSum" ?
            is_reduce_sum_dtype(dtype) :
            (dtype == ::spacemit::core::dtype::kFloat16 || dtype == ::spacemit::core::dtype::kFloat32 ||
             (node.OpType() == "ReduceMax" && dtype == ::spacemit::core::dtype::kInt8));
    if (!dtype_ok || node.Output(0).Type() != dtype) {
        return false;
    }
    const auto      input = node.Input(0).Dim();
    ReductionConfig result;
    bool            noop_empty;
    if (!ReadOnnxFlag(node, "keepdims", true, &result.keepdims) ||
        !ReadOnnxFlag(node, "noop_with_empty_axes", false, &noop_empty)) {
        return false;
    }
    const auto attr = node.Attributes().find("axes");
    if (attr != node.Attributes().end()) {
        if (attr->second.type() != ONNX_NAMESPACE::AttributeProto::INTS) {
            return false;
        }
        result.axes.assign(attr->second.ints().begin(), attr->second.ints().end());
    }
    if (node.InputCount() == 2 && node.InputPtr(1) && !node.Input(1).Name().empty()) {
        const auto & tensor             = node.Input(1);
        const int    input_axes_version = node.OpType() == "ReduceSum" ? 13 : 18;
        if ((node.SinceVersion() > 0 && node.SinceVersion() < input_axes_version) ||
            tensor.Type() != ::spacemit::core::dtype::kInt64 || tensor.Dim().size() != 1) {
            return false;
        }
        std::vector<int64_t> values;
        if (axes_payload) {
            values = *axes_payload;
        } else if (!graph || !ReadInt64VectorInitializer(tensor, *graph, &values)) {
            return false;
        }
        if (tensor.Dim()[0] != static_cast<int64_t>(values.size()) ||
            (attr != node.Attributes().end() && result.axes != values)) {
            return false;
        }
        result.axes = std::move(values);
    }
    result.noop = result.axes.empty() && noop_empty;
    if (result.axes.empty() && !result.noop) {
        result.axes.resize(input.size());
        std::iota(result.axes.begin(), result.axes.end(), 0);
    }
    const auto rank = static_cast<int64_t>(input.size());
    for (auto & axis : result.axes) {
        if (axis < -rank || axis >= rank) {
            return false;
        }
        if (axis < 0) {
            axis += rank;
        }
    }
    std::sort(result.axes.begin(), result.axes.end());
    if (std::adjacent_find(result.axes.begin(), result.axes.end()) != result.axes.end()) {
        return false;
    }
    for (size_t axis = 0; axis < input.size(); ++axis) {
        const bool reduced = std::binary_search(result.axes.begin(), result.axes.end(), int64_t(axis));
        if (reduced && input[axis] == 0) {
            return false;
        }
        if (!reduced) {
            result.output_shape.push_back(input[axis]);
        } else if (result.keepdims) {
            result.output_shape.push_back(1);
        }
    }
    if (!MatchesLogicalShape(node.Output(0), result.output_shape)) {
        return false;
    }
    if (config) {
        *config = std::move(result);
    }
    return true;
}

bool ResolveArgReduction(const ::spacemit::framework::SpineNode & node, ArgReductionConfig * config) {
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
    auto               expected = node.Input(0).Dim();
    const auto         rank     = static_cast<int64_t>(expected.size());
    ArgReductionConfig result;
    if (!ReadOnnxInteger(node, "axis", 0, &result.axis) || !ReadOnnxFlag(node, "keepdims", true, &result.keepdims) ||
        !ReadOnnxFlag(node, "select_last_index", false, &result.select_last_index) || result.axis < -rank ||
        result.axis >= rank) {
        return false;
    }
    if (result.axis < 0) {
        result.axis += rank;
    }
    if (expected[result.axis] == 0) {
        return false;
    }
    if (result.keepdims) {
        expected[result.axis] = 1;
    } else {
        expected.erase(expected.begin() + result.axis);
    }
    if (!MatchesLogicalShape(node.Output(0), expected)) {
        return false;
    }
    if (config) {
        *config = result;
    }
    return true;
}

bool ResolveSoftmaxAxis(const ::spacemit::framework::SpineNode & node, int64_t * axis) {
    if (node.InputCount() != 1 || node.OutputCount() != 1 || !node.InputPtr(0) || !node.OutputPtr(0) ||
        !node.Input(0).HasKnownRank() ||
        (node.Input(0).Type() != ::spacemit::core::dtype::kFloat32 &&
         node.Input(0).Type() != ::spacemit::core::dtype::kFloat16) ||
        node.Input(0).Type() != node.Output(0).Type()) {
        return false;
    }
    const auto shape = node.Input(0).Dim();
    const auto rank  = int64_t(shape.size());
    int64_t    resolved;
    const bool legacy_schema = node.SinceVersion() > 0 && node.SinceVersion() < 13;
    if (!ReadOnnxInteger(node, "axis", legacy_schema ? 1 : -1, &resolved) || resolved < -rank || resolved >= rank ||
        !MatchesLogicalShape(node.Output(0), shape)) {
        return false;
    }
    if (axis) {
        *axis = resolved < 0 ? resolved + rank : resolved;
    }
    return true;
}

// Dynamic quantization

bool ResolveDynamicQuantizeLinear(const ::spacemit::framework::SpineNode & node) {
    if (node.InputCount() != 1 || node.OutputCount() != 3 || !node.InputPtr(0) || !node.OutputPtr(0) ||
        !node.OutputPtr(1) || !node.OutputPtr(2) ||
        (node.Input(0).Type() != ::spacemit::core::dtype::kFloat32 &&
         node.Input(0).Type() != ::spacemit::core::dtype::kFloat16) ||
        !node.Input(0).HasKnownRank()) {
        return false;
    }
    int64_t dtype;
    if (!ReadOnnxInteger(node, "dtype", ONNX_NAMESPACE::TensorProto_DataType_UINT8, &dtype)) {
        return false;
    }
    if (dtype != ONNX_NAMESPACE::TensorProto_DataType_UINT8 && dtype != ONNX_NAMESPACE::TensorProto_DataType_INT8) {
        return false;
    }
    const auto output_type = dtype == ONNX_NAMESPACE::TensorProto_DataType_INT8 ? ::spacemit::core::dtype::kInt8 :
                                                                                  ::spacemit::core::dtype::kUInt8;
    const auto shape       = node.Input(0).Dim();
    return std::find(shape.begin(), shape.end(), 0) == shape.end() && node.Output(0).Type() == output_type &&
           node.Output(1).Type() == ::spacemit::core::dtype::kFloat32 && node.Output(2).Type() == output_type &&
           MatchesLogicalShape(node.Output(0), shape) && MatchesLogicalShape(node.Output(1), {}) &&
           MatchesLogicalShape(node.Output(2), {});
}

bool ResolveDynamicQuantizeMatMul(const ::spacemit::framework::SpineNode & node) {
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
           (!zero.Exists() || (zero.Type() == b.Type() && zero.HasKnownRank() && zero.Dim() == shape)) &&
           (!bias.Exists() ||
            (bias.Type() == dtype::kFloat32 && bias.Dim().size() == 1 && MatchesLogicalShape(bias, { n })));
}

bool SupportsDefaultDynamicQuantizeMatMul(const ::spacemit::framework::SpineNode & node) {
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

// Static ReduceMean and DepthToSpace

// TileCompiler admission retains its static rank/consecutive-axis boundary.
// Its transformer folds initializer axes before this legacy admission adapter.

bool ResolveReduceMean(const ::spacemit::framework::SpineNode & node, ReduceMeanConfig * config) {
    if (node.InputCount() < 1 || node.InputCount() > 2 || node.OutputCount() != 1 || !node.InputPtr(0) ||
        !node.OutputPtr(0)) {
        return false;
    }
    const auto dtype               = node.Input(0).Type();
    const auto is_reduce_sum_dtype = [](DLDataType t) {
        return t == ::spacemit::core::dtype::kFloat16 || t == ::spacemit::core::dtype::kFloat32 ||
               t == ::spacemit::core::dtype::kFloat64 || t == ::spacemit::core::dtype::kInt8 ||
               t == ::spacemit::core::dtype::kUInt8 || t == ::spacemit::core::dtype::kInt16 ||
               t == ::spacemit::core::dtype::kUInt16 || t == ::spacemit::core::dtype::kInt32 ||
               t == ::spacemit::core::dtype::kUInt32 || t == ::spacemit::core::dtype::kInt64 ||
               t == ::spacemit::core::dtype::kUInt64;
    };
    const bool dtype_ok =
        node.OpType() == "ReduceSum" ?
            is_reduce_sum_dtype(dtype) :
            (dtype == ::spacemit::core::dtype::kFloat16 || dtype == ::spacemit::core::dtype::kFloat32 ||
             (node.OpType() == "ReduceMax" && dtype == ::spacemit::core::dtype::kInt8));
    if (!dtype_ok || node.Output(0).Type() != dtype) {
        return false;
    }
    const auto input = node.Input(0).Dim(), output = node.Output(0).Dim();
    if (input.empty() || input.size() > 4 || output.empty()) {
        return false;
    }
    for (const auto & shape : { input, output }) {
        int64_t elements = ::spacemit::core::DTypeBytes(dtype);
        for (auto dim : shape) {
            if (dim <= 0 || dim > std::numeric_limits<int64_t>::max() / elements) {
                return false;
            }
            elements *= dim;
        }
    }
    ReduceMeanConfig result;
    const auto &     attrs     = node.Attributes();
    const auto       read_bool = [&](const char * name, bool fallback, bool * value) {
        const auto it = attrs.find(name);
        if (it == attrs.end()) {
            *value = fallback;
            return true;
        }
        if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT || (it->second.i() != 0 && it->second.i() != 1)) {
            return false;
        }
        *value = it->second.i() != 0;
        return true;
    };
    bool noop_empty = false;
    if (!read_bool("keepdims", true, &result.keepdims) || !read_bool("noop_with_empty_axes", false, &noop_empty)) {
        return false;
    }
    const auto axes = attrs.find("axes");
    if (node.InputCount() == 2 && node.InputPtr(1) && !node.Input(1).Name().empty()) {
        const int input_axes_version = node.OpType() == "ReduceSum" ? 13 : 18;
        if ((node.SinceVersion() > 0 && node.SinceVersion() < input_axes_version) || !node.Input(1).IsConstant() ||
            axes == attrs.end() || node.Input(1).Type() != ::spacemit::core::dtype::kInt64 ||
            node.Input(1).Dim().size() != 1) {
            return false;
        }
        if (node.Input(1).Dim()[0] != axes->second.ints_size()) {
            return false;
        }
    }
    if (axes != attrs.end()) {
        if (axes->second.type() != ONNX_NAMESPACE::AttributeProto::INTS) {
            return false;
        }
        result.axes.assign(axes->second.ints().begin(), axes->second.ints().end());
    }
    result.noop = result.axes.empty() && noop_empty;
    if (result.axes.empty() && !result.noop) {
        result.axes.resize(input.size());
        std::iota(result.axes.begin(), result.axes.end(), 0);
    }
    for (auto & axis : result.axes) {
        if (axis < 0) {
            axis += static_cast<int64_t>(input.size());
        }
        if (axis < 0 || axis >= static_cast<int64_t>(input.size())) {
            return false;
        }
    }
    std::sort(result.axes.begin(), result.axes.end());
    for (size_t i = 1; i < result.axes.size(); ++i) {
        if (result.axes[i] != result.axes[i - 1] + 1) {
            return false;
        }
    }
    ::spacemit::core::SpineDims expected;
    for (size_t i = 0; i < input.size(); ++i) {
        const bool reduced = std::binary_search(result.axes.begin(), result.axes.end(), static_cast<int64_t>(i));
        if (!reduced) {
            expected.push_back(input[i]);
        } else if (result.keepdims) {
            expected.push_back(1);
        }
    }
    if (output != expected) {
        return false;
    }
    if (config) {
        *config = std::move(result);
    }
    return true;
}

// One static semantic contract shared by EP capability, backend dispatch and import.

bool ResolveDepthToSpace(const ::spacemit::framework::NodeAttributes & attrs,
                         const std::string &                           domain,
                         const std::vector<int64_t> &                  input,
                         const std::vector<int64_t> &                  output,
                         int64_t                                       element_bytes,
                         DepthToSpaceConfig *                          config) {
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

bool ResolveDepthToSpace(const ::spacemit::framework::SpineNode & node, DepthToSpaceConfig * config) {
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

// Elementwise operators

namespace {
bool IsElementwiseInteger(DLDataType type) {
    namespace dtype = ::spacemit::core::dtype;
    return type == dtype::kInt8 || type == dtype::kUInt8 || type == dtype::kInt16 || type == dtype::kUInt16 ||
           type == dtype::kInt32 || type == dtype::kUInt32 || type == dtype::kInt64 || type == dtype::kUInt64;
}

bool HasElementwiseInputs(const ::spacemit::framework::SpineNode & node, size_t count, int min_opset,
                          const char * optional_attr = nullptr) {
    using namespace ::spacemit::framework;
    const auto & attrs = node.Attributes();
    if ((node.OpDomain() != kOnnxDomain && node.OpDomain() != kOnnxDomainAlias) ||
        (node.SinceVersion() != 0 && node.SinceVersion() < min_opset) ||
        (!attrs.empty() && (!optional_attr || attrs.size() != 1 || !attrs.count(optional_attr))) ||
        node.InputCount() != count || node.OutputCount() != 1 || !node.OutputPtr(0) || !node.Output(0).Exists()) {
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        const auto * input = node.InputPtr(i);
        if (!input || !input->Exists() || !input->HasKnownRank()) {
            return false;
        }
    }
    return true;
}

bool MatchesBroadcastOutput(const ::spacemit::framework::SpineNode & node) {
    auto shape = node.Input(0).Dim();
    if (shape.size() > ::common::DDim::kMaxRank) {
        return false;
    }
    // Use the same right-aligned broadcast as infermeta. Resolving a known
    // extent against a symbol must keep it for the next Where operand.
    for (size_t i = 1; i < node.InputCount(); ++i) {
        const auto dims = node.Input(i).Dim();
        if (dims.size() > ::common::DDim::kMaxRank) {
            return false;
        }
        try {
            shape = ::phi::BroadcastDims(shape, dims);
        } catch (const std::invalid_argument &) {
            return false;
        }
    }
    return MatchesLogicalShape(node.Output(0), shape);
}
}  // namespace

bool ResolveGlu(const ::spacemit::framework::SpineNode & node) {
    namespace dtype = ::spacemit::core::dtype;
    const bool swish = node.OpType() == "SwiGLU";
    if ((!swish && node.OpType() != "GeGLU") ||
        !HasElementwiseInputs(node, 2, swish ? 28 : 29, swish ? "alpha" : "approximate")) {
        return false;
    }
    if (!node.Attributes().empty()) {
        const auto & attr = node.Attributes().begin()->second;
        if (swish) {
            // Both backends implement x * sigmoid(x) * gate with a fixed coefficient.
            if (attr.type() != ONNX_NAMESPACE::AttributeProto::FLOAT || attr.f() != 1.f) {
                return false;
            }
        } else if (attr.type() != ONNX_NAMESPACE::AttributeProto::STRING ||
                   (attr.s() != "none" && attr.s() != "tanh")) {
            return false;
        }
    }
    const auto & a = node.Input(0);
    const auto & b = node.Input(1);
    const auto & y = node.Output(0);
    const auto type = DTypeForCapability(a);
    if ((type != dtype::kFloat16 && type != dtype::kFloat32) || DTypeForCapability(b) != type ||
        DTypeForCapability(y) != type) {
        return false;
    }
    // No broadcasting. A symbolic extent in one tensor cannot hide a conflict between the other two.
    const auto shape = a.Dim();
    return shape.size() <= ::common::DDim::kMaxRank && MatchesLogicalShape(b, shape) &&
           MatchesLogicalShape(y, shape) && MatchesLogicalShape(y, b.Dim());
}

bool ResolveRound(const ::spacemit::framework::SpineNode & node) {
    namespace dtype = ::spacemit::core::dtype;
    if (node.OpType() != "Round" || !HasElementwiseInputs(node, 1, 11)) {
        return false;
    }
    const auto elem = DTypeForCapability(node.Input(0));
    if ((elem != dtype::kFloat16 && elem != dtype::kFloat32) || DTypeForCapability(node.Output(0)) != elem) {
        return false;
    }
    return MatchesBroadcastOutput(node);
}

bool ResolveSign(const ::spacemit::framework::SpineNode & node) {
    namespace dtype = ::spacemit::core::dtype;
    if (node.OpType() != "Sign" || !HasElementwiseInputs(node, 1, 9)) {
        return false;
    }
    const auto elem = DTypeForCapability(node.Input(0));
    if ((elem != dtype::kFloat16 && elem != dtype::kFloat32 && !IsElementwiseInteger(elem)) ||
        DTypeForCapability(node.Output(0)) != elem) {
        return false;
    }
    return MatchesBroadcastOutput(node);
}

bool ResolveMish(const ::spacemit::framework::SpineNode & node) {
    namespace dtype = ::spacemit::core::dtype;
    if (node.OpType() != "Mish" || !HasElementwiseInputs(node, 1, 18)) {
        return false;
    }
    const auto elem = DTypeForCapability(node.Input(0));
    if ((elem != dtype::kFloat16 && elem != dtype::kFloat32) || DTypeForCapability(node.Output(0)) != elem) {
        return false;
    }
    return MatchesBroadcastOutput(node);
}

bool ResolveShrink(const ::spacemit::framework::SpineNode & node, float * bias, float * lambd) {
    namespace dtype = ::spacemit::core::dtype;
    using namespace ::spacemit::framework;
    if (node.OpType() != "Shrink" || (node.OpDomain() != kOnnxDomain && node.OpDomain() != kOnnxDomainAlias) ||
        (node.SinceVersion() != 0 && node.SinceVersion() < 9) || node.InputCount() != 1 || node.OutputCount() != 1 ||
        !node.InputPtr(0) || !node.Input(0).Exists() || !node.Input(0).HasKnownRank() || !node.OutputPtr(0) ||
        !node.Output(0).Exists()) {
        return false;
    }
    float bias_val  = 0.0f;
    float lambd_val = 0.5f;
    for (const auto & [name, attr] : node.Attributes()) {
        if (attr.type() != ONNX_NAMESPACE::AttributeProto::FLOAT || !std::isfinite(attr.f())) {
            return false;
        }
        if (name == "bias") {
            bias_val = attr.f();
        } else if (name == "lambd") {
            lambd_val = attr.f();
        } else {
            return false;
        }
    }
    const auto elem = DTypeForCapability(node.Input(0));
    if ((elem != dtype::kFloat16 && elem != dtype::kFloat32 && !IsElementwiseInteger(elem)) ||
        DTypeForCapability(node.Output(0)) != elem || !MatchesBroadcastOutput(node)) {
        return false;
    }
    if (bias) {
        *bias = bias_val;
    }
    if (lambd) {
        *lambd = lambd_val;
    }
    return true;
}

bool ResolveThresholdedRelu(const ::spacemit::framework::SpineNode & node, float * alpha) {
    namespace dtype = ::spacemit::core::dtype;
    if (node.OpType() != "ThresholdedRelu" || !HasElementwiseInputs(node, 1, 10, "alpha")) {
        return false;
    }
    float alpha_val = 1.0f;
    if (!node.Attributes().empty()) {
        const auto & attr = node.Attributes().begin()->second;
        if (attr.type() != ONNX_NAMESPACE::AttributeProto::FLOAT || !std::isfinite(attr.f())) {
            return false;
        }
        alpha_val = attr.f();
    }
    const auto elem = DTypeForCapability(node.Input(0));
    if ((elem != dtype::kFloat16 && elem != dtype::kFloat32) || DTypeForCapability(node.Output(0)) != elem ||
        !MatchesBroadcastOutput(node)) {
        return false;
    }
    if (alpha) {
        *alpha = alpha_val;
    }
    return true;
}

bool ResolveExpm1(const ::spacemit::framework::SpineNode & node) {
    namespace dtype = ::spacemit::core::dtype;
    if (node.OpType() != "Expm1" || !HasElementwiseInputs(node, 1, 29)) {
        return false;
    }
    const auto elem = DTypeForCapability(node.Input(0));
    if ((elem != dtype::kFloat16 && elem != dtype::kFloat32) || DTypeForCapability(node.Output(0)) != elem) {
        return false;
    }
    return MatchesBroadcastOutput(node);
}

bool ResolveLog1p(const ::spacemit::framework::SpineNode & node) {
    namespace dtype = ::spacemit::core::dtype;
    if (node.OpType() != "Log1p" || !HasElementwiseInputs(node, 1, 29)) {
        return false;
    }
    const auto elem = DTypeForCapability(node.Input(0));
    if ((elem != dtype::kFloat16 && elem != dtype::kFloat32) || DTypeForCapability(node.Output(0)) != elem) {
        return false;
    }
    return MatchesBroadcastOutput(node);
}

bool IsNaryElementwiseOp(const std::string & op_type) {
    return op_type == "Sum" || op_type == "Mean" || op_type == "Max" || op_type == "Min";
}

bool ResolveNaryElementwise(const ::spacemit::framework::SpineNode & node) {
    namespace dtype = ::spacemit::core::dtype;
    using namespace ::spacemit::framework;
    const auto & op = node.OpType();
    if (!IsNaryElementwiseOp(op) || (node.OpDomain() != kOnnxDomain && node.OpDomain() != kOnnxDomainAlias) ||
        !node.Attributes().empty() || node.InputCount() == 0 || node.OutputCount() != 1 || !node.OutputPtr(0) ||
        !node.Output(0).Exists()) {
        return false;
    }
    const int since = node.SinceVersion();
    if (since != 0 && since < 6) {
        return false;
    }
    for (size_t i = 0; i < node.InputCount(); ++i) {
        const auto * input = node.InputPtr(i);
        if (!input || !input->Exists() || !input->HasKnownRank()) {
            return false;
        }
    }
    const auto elem_dtype = DTypeForCapability(node.Input(0));
    const bool is_float   = elem_dtype == dtype::kFloat16 || elem_dtype == dtype::kFloat32;
    const bool is_int     = IsElementwiseInteger(elem_dtype);
    const bool allow_int  = (op == "Max" || op == "Min") && (since == 0 || since >= 12);
    if (!is_float && !(allow_int && is_int)) {
        return false;
    }
    if (DTypeForCapability(node.Output(0)) != elem_dtype) {
        return false;
    }
    for (size_t i = 1; i < node.InputCount(); ++i) {
        if (DTypeForCapability(node.Input(i)) != elem_dtype) {
            return false;
        }
    }
    if (since != 0 && since < 8) {
        // ONNX opset 6-7 Sum/Mean/Max/Min require identical shapes without broadcasting.
        const auto shape = node.Input(0).Dim();
        if (shape.size() > ::common::DDim::kMaxRank || !MatchesLogicalShape(node.Output(0), shape)) {
            return false;
        }
        for (size_t i = 1; i < node.InputCount(); ++i) {
            const auto dims = node.Input(i).Dim();
            if (dims.size() != shape.size() || !MatchesLogicalShape(node.Input(i), shape) ||
                !MatchesLogicalShape(node.Output(0), dims)) {
                return false;
            }
        }
        return true;
    }
    return MatchesBroadcastOutput(node);
}

bool ResolveMod(const ::spacemit::framework::SpineNode & node, int64_t * fmod) {
    namespace dtype = ::spacemit::core::dtype;
    if (node.OpType() != "Mod" || !HasElementwiseInputs(node, 2, 10, "fmod")) {
        return false;
    }
    int64_t fmod_val = 0;
    if (!node.Attributes().empty()) {
        const auto & attr = node.Attributes().begin()->second;
        if (attr.type() != ONNX_NAMESPACE::AttributeProto::INT || (attr.i() != 0 && attr.i() != 1)) {
            return false;
        }
        fmod_val = attr.i();
    }
    const auto lhs_dtype = DTypeForCapability(node.Input(0));
    const auto rhs_dtype = DTypeForCapability(node.Input(1));
    const auto out_dtype = DTypeForCapability(node.Output(0));
    if (lhs_dtype != rhs_dtype || out_dtype != lhs_dtype) {
        return false;
    }
    const bool is_int   = IsElementwiseInteger(lhs_dtype);
    const bool is_float = lhs_dtype == dtype::kFloat16 || lhs_dtype == dtype::kFloat32;
    if (!is_int && !(fmod_val == 1 && is_float)) {
        return false;
    }
    if (!MatchesBroadcastOutput(node)) {
        return false;
    }
    if (fmod) {
        *fmod = fmod_val;
    }
    return true;
}

bool ResolveBitShift(const ::spacemit::framework::SpineNode & node, std::string * direction) {
    namespace dtype = ::spacemit::core::dtype;
    if (node.OpType() != "BitShift" || !HasElementwiseInputs(node, 2, 11, "direction") || node.Attributes().empty()) {
        return false;
    }
    const auto & attr = node.Attributes().begin()->second;
    if (attr.type() != ONNX_NAMESPACE::AttributeProto::STRING || (attr.s() != "LEFT" && attr.s() != "RIGHT")) {
        return false;
    }
    const auto lhs_dtype = DTypeForCapability(node.Input(0));
    const auto rhs_dtype = DTypeForCapability(node.Input(1));
    const auto out_dtype = DTypeForCapability(node.Output(0));
    const bool is_uint   = lhs_dtype == dtype::kUInt8 || lhs_dtype == dtype::kUInt16 || lhs_dtype == dtype::kUInt32 ||
                           lhs_dtype == dtype::kUInt64;
    if (!is_uint || rhs_dtype != lhs_dtype || out_dtype != lhs_dtype || !MatchesBroadcastOutput(node)) {
        return false;
    }
    if (direction) {
        *direction = attr.s();
    }
    return true;
}

bool IsBitwiseOp(const std::string & op_type) {
    return op_type == "BitwiseNot" || op_type == "BitwiseAnd" || op_type == "BitwiseOr" || op_type == "BitwiseXor";
}

bool ResolveBitwise(const ::spacemit::framework::SpineNode & node) {
    const auto & op    = node.OpType();
    const bool   unary = op == "BitwiseNot";
    if (!IsBitwiseOp(op) || !HasElementwiseInputs(node, unary ? 1 : 2, 18)) {
        return false;
    }

    const auto lhs_dtype = DTypeForCapability(node.Input(0));
    const auto out_dtype = DTypeForCapability(node.Output(0));
    if (!IsElementwiseInteger(lhs_dtype) || out_dtype != lhs_dtype ||
        (!unary && DTypeForCapability(node.Input(1)) != lhs_dtype)) {
        return false;
    }
    return MatchesBroadcastOutput(node);
}

bool IsCompareOp(const std::string & op_type) {
    return op_type == "Equal" || op_type == "Greater" || op_type == "GreaterOrEqual" || op_type == "Less" ||
           op_type == "LessOrEqual";
}

bool ResolveCompare(const ::spacemit::framework::SpineNode & node) {
    namespace dtype        = ::spacemit::core::dtype;
    const auto & op        = node.OpType();
    const int    min_opset = (op == "GreaterOrEqual" || op == "LessOrEqual") ? 12 : 7;
    if (!IsCompareOp(op) || !HasElementwiseInputs(node, 2, min_opset)) {
        return false;
    }

    const auto lhs_dtype = DTypeForCapability(node.Input(0));
    const auto rhs_dtype = DTypeForCapability(node.Input(1));
    const auto out_dtype = DTypeForCapability(node.Output(0));
    if (lhs_dtype != rhs_dtype) {
        return false;
    }
    const bool numeric = IsElementwiseInteger(lhs_dtype) || lhs_dtype == dtype::kFloat32 ||
                         lhs_dtype == dtype::kFloat16 || lhs_dtype == dtype::kFloat64;
    if (!numeric && !(op == "Equal" && lhs_dtype == dtype::kBool)) {
        return false;
    }
    if (out_dtype != dtype::kBool) {
        return false;
    }
    return MatchesBroadcastOutput(node);
}

bool IsLogicalOp(const std::string & op_type) {
    return op_type == "Not" || op_type == "And" || op_type == "Or" || op_type == "Xor";
}

bool ResolveLogical(const ::spacemit::framework::SpineNode & node) {
    namespace dtype    = ::spacemit::core::dtype;
    const auto & op    = node.OpType();
    const bool   unary = op == "Not";
    if (!IsLogicalOp(op) || !HasElementwiseInputs(node, unary ? 1 : 2, unary ? 1 : 7)) {
        return false;
    }

    if (DTypeForCapability(node.Input(0)) != dtype::kBool ||
        (!unary && DTypeForCapability(node.Input(1)) != dtype::kBool) ||
        DTypeForCapability(node.Output(0)) != dtype::kBool) {
        return false;
    }
    return MatchesBroadcastOutput(node);
}

bool ResolveWhere(const ::spacemit::framework::SpineNode & node) {
    namespace dtype = ::spacemit::core::dtype;
    if (!HasElementwiseInputs(node, 3, 9)) {
        return false;
    }

    const auto data_dtype = DTypeForCapability(node.Input(1));
    if (DTypeForCapability(node.Input(0)) != dtype::kBool || DTypeForCapability(node.Input(2)) != data_dtype ||
        DTypeForCapability(node.Output(0)) != data_dtype ||
        (data_dtype != dtype::kBool && data_dtype != dtype::kInt8 && data_dtype != dtype::kUInt8 &&
         data_dtype != dtype::kInt16 && data_dtype != dtype::kInt32 && data_dtype != dtype::kInt64 &&
         data_dtype != dtype::kFloat16 && data_dtype != dtype::kFloat32)) {
        return false;
    }
    return MatchesBroadcastOutput(node);
}

bool ResolveDeformConv(const ::spacemit::framework::SpineNode & node,
                       const ::spacemit::framework::SpineGraph & graph,
                       ::common::DeformConvGeometry * geometry) {
    if ((!node.OpDomain().empty() && node.OpDomain() != ::spacemit::framework::kOnnxDomainAlias) ||
        (node.SinceVersion() > 0 && node.SinceVersion() < 19) || node.InputCount() < 3 || node.InputCount() > 5 ||
        node.OutputCount() != 1 || !node.OutputPtr(0) || !node.Output(0).Exists()) {
        return false;
    }
    const auto present = [&](size_t i) {
        return i < node.InputCount() && node.InputPtr(i) && node.Input(i).Exists();
    };
    if (!present(0) || !present(1) || !present(2) || present(4) ||
        !graph.IsConstantInitializer(node.Input(1).Name())) {
        return false;
    }
    const auto dtype = DTypeForCapability(node.Input(0));
    if ((dtype != ::spacemit::core::dtype::kFloat16 && dtype != ::spacemit::core::dtype::kFloat32) ||
        DTypeForCapability(node.Input(1)) != dtype || DTypeForCapability(node.Input(2)) != dtype ||
        DTypeForCapability(node.Output(0)) != dtype) {
        return false;
    }
    const auto x = node.Input(0).Dim(), w = node.Input(1).Dim();
    if (x.size() != 4 || w.size() != 4 || w[1] != x[1] ||
        (present(3) && (!graph.IsConstantInitializer(node.Input(3).Name()) ||
                        DTypeForCapability(node.Input(3)) != dtype ||
                        node.Input(3).Dim() != std::vector<int64_t>{ w[0] }))) {
        return false;
    }
    ::common::DeformConvGeometry cfg;
    cfg.kernel = { w[2], w[3] };
    for (const auto & [name, attr] : node.Attributes()) {
        if (name == "group" || name == "offset_group") {
            if (attr.type() != ONNX_NAMESPACE::AttributeProto::INT || attr.i() != 1) return false;
            continue;
        }
        if (attr.type() != ONNX_NAMESPACE::AttributeProto::INTS) return false;
        const std::vector<int64_t> values(attr.ints().begin(), attr.ints().end());
        if (name == "kernel_shape") {
            if (values != cfg.kernel) return false;
        } else if (name == "strides") {
            cfg.strides = values;
        } else if (name == "pads") {
            cfg.pads = values;
        } else if (name == "dilations") {
            cfg.dilations = values;
        } else {
            return false;
        }
    }
    const auto expected = cfg.Output(x, node.Input(2).Dim(), w[0], false);
    if (expected.empty() || node.Output(0).Dim() != expected) return false;
    if (geometry) *geometry = std::move(cfg);
    return true;
}

// GridSample

bool ResolveGridSample(const ::spacemit::framework::SpineNode & node, GridSampleConfig * config, bool require_static) {
    using namespace ::spacemit::framework;
    if (node.InputCount() != 2 || node.OutputCount() != 1 || !node.InputPtr(0) || !node.InputPtr(1) ||
        !node.OutputPtr(0)) {
        return false;
    }
    const auto &     domain  = node.OpDomain();
    const int        version = node.SinceVersion();
    GridSampleConfig result;
    result.channels_last = domain == kMSInternalNHWCDomain;
    const bool microsoft = domain == kMSDomain || (result.channels_last && version == 1);
    if (!domain.empty() && domain != kOnnxDomainAlias && !result.channels_last && !microsoft) {
        return false;
    }
    if (version > 0 && (microsoft ? version != 1 : version < 16)) {
        return false;
    }
    if (!ReadOnnxFlag(node, "align_corners", false, &result.align_corners)) {
        return false;
    }
    const char * linear_mode = version >= 20 ? "linear" : "bilinear";
    for (const auto & [name, attr] : node.Attributes()) {
        if (name == "align_corners") {
            continue;
        }
        if (attr.type() != ONNX_NAMESPACE::AttributeProto::STRING) {
            return false;
        }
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
            if (!declared->has_tensor_type()) {
                return 0;
            }
            const auto type = declared->tensor_type().elem_type();
            return type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 ? 2 :
                   type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT   ? 4 :
                                                                          0;
        }
        if (tensor.Dim().empty()) {
            return 0;
        }
        const auto dtype = tensor.Type();
        return dtype == ::spacemit::core::dtype::kFloat16 ? 2 : dtype == ::spacemit::core::dtype::kFloat32 ? 4 : 0;
    };
    const auto x_bytes    = element_bytes(node.Input(0));
    const auto grid_bytes = element_bytes(node.Input(1));
    if (element_bytes(node.Output(0)) != x_bytes || (microsoft && grid_bytes != x_bytes)) {
        return false;
    }
    const auto expected = ::common::ResolveGridSampleShape(node.Input(0).Dim(), node.Input(1).Dim(),
                                                           result.channels_last, x_bytes, grid_bytes, require_static);
    if (expected.empty()) {
        return false;
    }
    const auto output = node.Output(0).Dim();
    if (require_static || node.Output(0).HasKnownRank()) {
        if (!::common::GridSampleShapeFits(output, x_bytes, require_static) ||
            !MatchesLogicalShape(node.Output(0), expected)) {
            return false;
        }
    }
    if (config) {
        *config = std::move(result);
    }
    return true;
}

// ConstantOfShape

bool DecodeConstantOfShapeValue(const ONNX_NAMESPACE::TensorProto & tensor,
                                DLDataType *                        out_dtype,
                                ::phi::Scalar *                     out_value) {
    namespace dtype = ::spacemit::core::dtype;
    if (tensor.has_data_location() && tensor.data_location() == ONNX_NAMESPACE::TensorProto::EXTERNAL) {
        return false;
    }
    for (int i = 0; i < tensor.dims_size(); ++i) {
        if (tensor.dims(i) != 1) {
            return false;
        }
    }
    const auto dt       = tensor.data_type();
    const auto read_raw = [&](auto * dst) -> bool {
        if (tensor.raw_data().size() != sizeof(*dst)) {
            return false;
        }
        std::memcpy(dst, tensor.raw_data().data(), sizeof(*dst));
        return true;
    };

    switch (dt) {
        case ONNX_NAMESPACE::TensorProto_DataType_FLOAT:
            {
                float v = 0.0f;
                if (tensor.has_raw_data()) {
                    if (!read_raw(&v)) {
                        return false;
                    }
                } else if (tensor.float_data_size() == 1) {
                    v = tensor.float_data(0);
                } else {
                    return false;
                }
                if (out_dtype) {
                    *out_dtype = dtype::kFloat32;
                }
                if (out_value) {
                    *out_value = ::phi::Scalar(v);
                }
                return true;
            }
        case ONNX_NAMESPACE::TensorProto_DataType_DOUBLE:
            {
                double v = 0.0;
                if (tensor.has_raw_data()) {
                    if (!read_raw(&v)) {
                        return false;
                    }
                } else if (tensor.double_data_size() == 1) {
                    v = tensor.double_data(0);
                } else {
                    return false;
                }
                if (out_dtype) {
                    *out_dtype = dtype::kFloat64;
                }
                if (out_value) {
                    *out_value = ::phi::Scalar(v);
                }
                return true;
            }
        case ONNX_NAMESPACE::TensorProto_DataType_FLOAT16:
            {
                uint16_t bits = 0;
                if (tensor.has_raw_data()) {
                    if (!read_raw(&bits)) {
                        return false;
                    }
                } else if (tensor.int32_data_size() == 1) {
                    const int32_t raw = tensor.int32_data(0);
                    if (raw < 0 || raw > 0xFFFF) {
                        return false;
                    }
                    bits = static_cast<uint16_t>(raw);
                } else {
                    return false;
                }
                if (out_dtype) {
                    *out_dtype = dtype::kFloat16;
                }
                if (out_value) {
                    *out_value = ::phi::Scalar(::phi::dtype::raw_uint16_to_float16(bits));
                }
                return true;
            }
        case ONNX_NAMESPACE::TensorProto_DataType_BOOL:
            {
                bool v = false;
                if (tensor.has_raw_data()) {
                    uint8_t b = 0;
                    if (!read_raw(&b)) {
                        return false;
                    }
                    v = b != 0;
                } else if (tensor.int32_data_size() == 1) {
                    v = tensor.int32_data(0) != 0;
                } else {
                    return false;
                }
                if (out_dtype) {
                    *out_dtype = dtype::kBool;
                }
                if (out_value) {
                    *out_value = ::phi::Scalar(v);
                }
                return true;
            }
        case ONNX_NAMESPACE::TensorProto_DataType_INT8:
            {
                int8_t v = 0;
                if (tensor.has_raw_data()) {
                    if (!read_raw(&v)) {
                        return false;
                    }
                } else if (tensor.int32_data_size() == 1) {
                    const int32_t raw = tensor.int32_data(0);
                    if (raw < std::numeric_limits<int8_t>::min() || raw > std::numeric_limits<int8_t>::max()) {
                        return false;
                    }
                    v = static_cast<int8_t>(raw);
                } else {
                    return false;
                }
                if (out_dtype) {
                    *out_dtype = dtype::kInt8;
                }
                if (out_value) {
                    *out_value = ::phi::Scalar(v);
                }
                return true;
            }
        case ONNX_NAMESPACE::TensorProto_DataType_UINT8:
            {
                uint8_t v = 0;
                if (tensor.has_raw_data()) {
                    if (!read_raw(&v)) {
                        return false;
                    }
                } else if (tensor.int32_data_size() == 1) {
                    const int32_t raw = tensor.int32_data(0);
                    if (raw < 0 || raw > std::numeric_limits<uint8_t>::max()) {
                        return false;
                    }
                    v = static_cast<uint8_t>(raw);
                } else {
                    return false;
                }
                if (out_dtype) {
                    *out_dtype = dtype::kUInt8;
                }
                if (out_value) {
                    *out_value = ::phi::Scalar(v);
                }
                return true;
            }
        case ONNX_NAMESPACE::TensorProto_DataType_INT16:
            {
                int16_t v = 0;
                if (tensor.has_raw_data()) {
                    if (!read_raw(&v)) {
                        return false;
                    }
                } else if (tensor.int32_data_size() == 1) {
                    const int32_t raw = tensor.int32_data(0);
                    if (raw < std::numeric_limits<int16_t>::min() || raw > std::numeric_limits<int16_t>::max()) {
                        return false;
                    }
                    v = static_cast<int16_t>(raw);
                } else {
                    return false;
                }
                if (out_dtype) {
                    *out_dtype = dtype::kInt16;
                }
                if (out_value) {
                    *out_value = ::phi::Scalar(v);
                }
                return true;
            }
        case ONNX_NAMESPACE::TensorProto_DataType_UINT16:
            {
                uint16_t v = 0;
                if (tensor.has_raw_data()) {
                    if (!read_raw(&v)) {
                        return false;
                    }
                } else if (tensor.int32_data_size() == 1) {
                    const int32_t raw = tensor.int32_data(0);
                    if (raw < 0 || raw > std::numeric_limits<uint16_t>::max()) {
                        return false;
                    }
                    v = static_cast<uint16_t>(raw);
                } else {
                    return false;
                }
                if (out_dtype) {
                    *out_dtype = dtype::kUInt16;
                }
                if (out_value) {
                    *out_value = ::phi::Scalar(v);
                }
                return true;
            }
        case ONNX_NAMESPACE::TensorProto_DataType_INT32:
            {
                int32_t v = 0;
                if (tensor.has_raw_data()) {
                    if (!read_raw(&v)) {
                        return false;
                    }
                } else if (tensor.int32_data_size() == 1) {
                    v = tensor.int32_data(0);
                } else {
                    return false;
                }
                if (out_dtype) {
                    *out_dtype = dtype::kInt32;
                }
                if (out_value) {
                    *out_value = ::phi::Scalar(v);
                }
                return true;
            }
        case ONNX_NAMESPACE::TensorProto_DataType_UINT32:
            {
                uint32_t v = 0;
                if (tensor.has_raw_data()) {
                    if (!read_raw(&v)) {
                        return false;
                    }
                } else if (tensor.uint64_data_size() == 1) {
                    const uint64_t raw = tensor.uint64_data(0);
                    if (raw > std::numeric_limits<uint32_t>::max()) {
                        return false;
                    }
                    v = static_cast<uint32_t>(raw);
                } else {
                    return false;
                }
                if (out_dtype) {
                    *out_dtype = dtype::kUInt32;
                }
                if (out_value) {
                    *out_value = ::phi::Scalar(v);
                }
                return true;
            }
        case ONNX_NAMESPACE::TensorProto_DataType_INT64:
            {
                int64_t v = 0;
                if (tensor.has_raw_data()) {
                    if (!read_raw(&v)) {
                        return false;
                    }
                } else if (tensor.int64_data_size() == 1) {
                    v = tensor.int64_data(0);
                } else {
                    return false;
                }
                if (out_dtype) {
                    *out_dtype = dtype::kInt64;
                }
                if (out_value) {
                    *out_value = ::phi::Scalar(v);
                }
                return true;
            }
        case ONNX_NAMESPACE::TensorProto_DataType_UINT64:
            {
                uint64_t v = 0;
                if (tensor.has_raw_data()) {
                    if (!read_raw(&v)) {
                        return false;
                    }
                } else if (tensor.uint64_data_size() == 1) {
                    v = tensor.uint64_data(0);
                } else {
                    return false;
                }
                if (out_dtype) {
                    *out_dtype = dtype::kUInt64;
                }
                if (out_value) {
                    *out_value = ::phi::Scalar(v);
                }
                return true;
            }
        default:
            return false;
    }
}

bool ResolveConstantOfShape(const ::spacemit::framework::SpineNode &  node,
                            const ::spacemit::framework::SpineGraph & graph,
                            ConstantOfShapeConfig *                   config,
                            bool                                      require_static_positive) {
    using namespace ::spacemit::framework;
    const auto & domain = node.OpDomain();
    if (node.OpType() != "ConstantOfShape" || (domain != kOnnxDomain && domain != kOnnxDomainAlias) ||
        (node.SinceVersion() != 0 && node.SinceVersion() < 9) || node.InputCount() != 1 || node.OutputCount() != 1 ||
        !node.InputPtr(0) || !node.Input(0).Exists() || !node.OutputPtr(0) || !node.Output(0).Exists()) {
        return false;
    }

    ConstantOfShapeConfig resolved;
    for (const auto & [name, attr] : node.Attributes()) {
        if (name != "value" || attr.type() != ONNX_NAMESPACE::AttributeProto::TENSOR) {
            return false;
        }
        if (!DecodeConstantOfShapeValue(attr.t(), &resolved.dtype, &resolved.value)) {
            return false;
        }
    }

    if (!ReadInt64VectorInitializer(node.Input(0), graph, &resolved.shape)) {
        return false;
    }
    if (resolved.shape.size() > ::common::DDim::kMaxRank) {
        return false;
    }
    const int64_t elem_bytes = ::spacemit::core::DTypeBytes(resolved.dtype);
    if (elem_bytes <= 0) {
        return false;
    }
    int64_t count = 1;
    for (const int64_t dim : resolved.shape) {
        if (dim < 0 || (require_static_positive && dim == 0)) {
            return false;
        }
        if (dim == 0) {
            count = 0;
        } else if (count > 0) {
            if (dim > std::numeric_limits<int64_t>::max() / count) {
                return false;
            }
            count *= dim;
        }
    }
    if (count > std::numeric_limits<int64_t>::max() / elem_bytes ||
        static_cast<uint64_t>(count) > std::numeric_limits<size_t>::max() / static_cast<size_t>(elem_bytes)) {
        return false;
    }

    const auto & out = node.Output(0);
    if (DTypeForCapability(out) != resolved.dtype || !MatchesLogicalShape(out, resolved.shape)) {
        return false;
    }
    if (config) {
        *config = std::move(resolved);
    }
    return true;
}

// LSTM

bool IsLstmSource(const ::spacemit::framework::SpineNode & node) {
    using namespace ::spacemit::framework;
    const auto & domain = node.OpDomain();
    return (node.OpType() == "LSTM" && (domain == kOnnxDomain || domain == kOnnxDomainAlias)) ||
           (node.OpType() == "DynamicQuantizeLSTM" && domain == kMSDomain);
}

bool ResolveDefaultLstm(const ::spacemit::framework::SpineNode &  node,
                        const ::spacemit::framework::SpineGraph & graph) {
    namespace dtype = ::spacemit::core::dtype;
    using ::spacemit::core::SpineDims;
    using Attr           = ONNX_NAMESPACE::AttributeProto;
    const bool quantized = node.OpType() == "DynamicQuantizeLSTM";
    if (!IsLstmSource(node) || node.OutputCount() == 0 || node.OutputCount() > 3 ||
        (quantized ?
             node.InputCount() != 12 || node.SinceVersion() > 1 :
             node.InputCount() < 3 || node.InputCount() > 8 || (node.SinceVersion() > 0 && node.SinceVersion() < 7))) {
        return false;
    }

    int64_t hidden = 0;
    for (const auto & [name, value] : node.Attributes()) {
        if (name == "hidden_size") {
            if (value.type() != Attr::INT) {
                return false;
            }
            hidden = value.i();
        } else if (name == "direction") {
            if (value.type() != Attr::STRING || value.s() != "forward") {
                return false;
            }
        } else if (name == "input_forget" || name == "layout") {
            if (value.type() != Attr::INT || value.i() != 0) {
                return false;
            }
        } else if (name == "activations") {
            if (value.type() != Attr::STRINGS || value.strings_size() != 3 || value.strings(0) != "Sigmoid" ||
                value.strings(1) != "Tanh" || value.strings(2) != "Tanh") {
                return false;
            }
        } else {
            return false;
        }
    }
    if (hidden <= 0 || hidden > std::numeric_limits<int64_t>::max() / 8) {
        return false;
    }
    const int64_t gates   = hidden * 4;
    const auto    present = [&](size_t slot) {
        const auto * input = slot < node.InputCount() ? node.InputPtr(slot) : nullptr;
        return input && input->Exists();
    };
    if (!present(0) || !present(1) || !present(2) || present(4) || present(7)) {
        return false;
    }
    const auto & x  = node.Input(0);
    const auto & w  = node.Input(1);
    const auto & r  = node.Input(2);
    const auto   io = x.Type();
    const auto   xd = x.Dim(), wd = w.Dim(), rd = r.Dim();
    if ((io != dtype::kFloat32 && (quantized || io != dtype::kFloat16)) || xd.size() != 3 || xd[0] == 0 || xd[1] == 0 ||
        wd.size() != 3 || !graph.IsConstantInitializer(w.Name()) || !graph.IsConstantInitializer(r.Name())) {
        return false;
    }
    const auto width = wd[quantized ? 1 : 2];
    if (width <= 0 || (xd[2] >= 0 && xd[2] != width) ||
        wd != (quantized ? SpineDims{ 1, width, gates } : SpineDims{ 1, gates, width }) ||
        rd != (quantized ? SpineDims{ 1, hidden, gates } : SpineDims{ 1, gates, hidden })) {
        return false;
    }
    if (quantized) {
        const auto type = w.Type();
        if ((type != dtype::kInt8 && type != dtype::kUInt8) || r.Type() != type) {
            return false;
        }
        for (size_t slot : { 8, 10 }) {
            if (!present(slot) || !present(slot + 1)) {
                return false;
            }
            const auto & scale  = node.Input(slot);
            const auto & zero   = node.Input(slot + 1);
            const auto   dims   = scale.Dim();
            const auto * scales = graph.GetConstantInitializer(scale.Name());
            const auto * zeros  = graph.GetConstantInitializer(zero.Name());
            if (!scales || !zeros || scale.Type() != dtype::kFloat32 || zero.Type() != type ||
                (dims != SpineDims{ 1 } && dims != (SpineDims{ 1, gates })) || zero.Dim() != dims) {
                return false;
            }
            const auto   count       = static_cast<size_t>(dims.back());
            const auto & scale_bytes = scales->raw_data();
            const auto & zero_bytes  = zeros->raw_data();
            if (count > SIZE_MAX / sizeof(float) || scale_bytes.size() != count * sizeof(float) ||
                zero_bytes.size() != count) {
                return false;
            }
            for (size_t i = 0; i < count; ++i) {
                float value;
                std::memcpy(&value, scale_bytes.data() + i * sizeof(float), sizeof(float));
                // The float projection materializes (weight - zero) * scale.
                // Every 8-bit code difference must fit in that representation.
                constexpr double max_scale = std::numeric_limits<float>::max() / 255.0;
                if (!std::isfinite(value) || value <= 0.0f || value > max_scale) {
                    return false;
                }
                if (dims.size() == 2 && zero_bytes[i] != (type == dtype::kInt8 ? 0 : zero_bytes.front())) {
                    return false;
                }
            }
        }
    } else if (w.Type() != io || r.Type() != io) {
        return false;
    }

    if (present(3) && (node.Input(3).Type() != io || node.Input(3).Dim() != (SpineDims{ 1, hidden * 8 }))) {
        return false;
    }
    auto batch = xd[1];
    for (size_t slot : { 5, 6 }) {
        if (!present(slot)) {
            continue;
        }
        const auto & state = node.Input(slot);
        const auto   dims  = state.Dim();
        if (state.Type() != io || dims.size() != 3 || dims[0] != 1 || dims[1] == 0 || dims[2] != hidden ||
            (batch >= 0 && dims[1] >= 0 && dims[1] != batch)) {
            return false;
        }
        if (batch < 0) {
            batch = dims[1];
        }
    }
    bool has_output = false;
    for (size_t slot = 0; slot < node.OutputCount(); ++slot) {
        const auto * output = node.OutputPtr(slot);
        if (!output || !output->Exists()) {
            continue;
        }
        const auto expected = slot == 0 ? SpineDims{ xd[0], 1, batch, hidden } : SpineDims{ 1, batch, hidden };
        if (output->Type() != io || !MatchesLogicalShape(*output, expected)) {
            return false;
        }
        has_output = true;
    }
    return has_output;
}

// Returns true when every possible 8-bit decoded value of DynamicQuantizeLSTM's
// recurrent weight R fits in full-precision normal FP16 without overflow or
// subnormal underflow. Callers must already have validated the node via
// ResolveDefaultLstm.
bool CanDecodeLstmRecurrentWeightAsFp16(const ::spacemit::framework::SpineNode &  node,
                                        const ::spacemit::framework::SpineGraph & graph) {
    if (node.OpType() != "DynamicQuantizeLSTM" || node.InputCount() <= 10) {
        return false;
    }
    const auto * scale = node.InputPtr(10);
    if (!scale || !scale->Exists() || scale->Type() != ::spacemit::core::dtype::kFloat32) {
        return false;
    }
    const auto * scales = graph.GetConstantInitializer(scale->Name());
    if (!scales) {
        return false;
    }
    const auto dims = scale->Dim();
    if (dims.empty()) {
        return false;
    }
    const auto   count = static_cast<size_t>(dims.back());
    const auto & bytes = scales->raw_data();
    if (count == 0 || count > SIZE_MAX / sizeof(float) || bytes.size() != count * sizeof(float)) {
        return false;
    }
    constexpr double kFp16NormalMin = 6.103515625e-5;  // 2^-14
    constexpr double kFp16MaxScale  = 65504.0 / 255.0;
    for (size_t i = 0; i < count; ++i) {
        float value;
        std::memcpy(&value, bytes.data() + i * sizeof(float), sizeof(float));
        if (!std::isfinite(value) || value < kFp16NormalMin || value > kFp16MaxScale) {
            return false;
        }
    }
    return true;
}

// YoloDecode

bool IsYoloDecodeSource(const ::spacemit::framework::SpineNode & node) {
    return node.OpDomain() == "spacemit_functions" && node.OpType() == "YoloDecode";
}

bool ResolveYoloDecode(const ::spacemit::framework::SpineNode & node) {
    namespace dtype = ::spacemit::core::dtype;
    int64_t classes, bins;
    if (!IsYoloDecodeSource(node) || node.SinceVersion() != 1 || node.InputCount() != 5 || node.OutputCount() != 1 ||
        !node.OutputPtr(0) || !node.Output(0).Exists() || node.Attributes().size() != 2 ||
        !ReadOnnxInteger(node, "num_class", 0, &classes) || !ReadOnnxInteger(node, "reg_max", 0, &bins) ||
        classes <= 0 || bins <= 0) {
        return false;
    }

    const auto is_float = [](const ::spacemit::framework::SpineTensor & tensor) {
        if (const auto * declared = tensor.GetDeclaredType()) {
            const auto type = declared->tensor_type().elem_type();
            return type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 ||
                   type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
        }
        return tensor.Type() == dtype::kFloat16 || tensor.Type() == dtype::kFloat32;
    };
    for (const auto * input : node.Inputs()) {
        if (!input || !input->Exists() || !is_float(*input)) {
            return false;
        }
    }
    if (!is_float(node.Output(0)) || node.Input(0).Type() != node.Output(0).Type()) {
        return false;
    }
    const auto flat = node.Input(1).Dim();
    if (flat.size() != 1 || (flat[0] >= 0 && flat[0] != bins)) {
        return false;
    }

    // The ONNX function reshapes its flat DFL projection and uses two as
    // the center divisor. Check those canonical operands against the PIR geometry.
    const std::array<std::vector<int64_t>, 6> shapes{
        node.Input(0).Dim(), { 1, bins, 1, 1 },
         node.Input(2).Dim(), node.Input(3).Dim(), { 1 },
         node.Input(4).Dim()
    };
    try {
        return MatchesLogicalShape(node.Output(0), ::common::YoloDecodeOutputShape(shapes, classes, 4, false, false));
    } catch (const std::invalid_argument &) {
        return false;
    }
}

// Tensor movement and shape operations

static bool SupportsTensorMovement(const ::spacemit::framework::SpineNode & node) {
    const auto & domain = node.OpDomain();
    if ((!domain.empty() && domain != "ai.onnx" && domain != "com.ms.internal.nhwc") || node.InputCount() == 0 ||
        !node.Input(0).Exists() || node.OutputCount() != 1 || !node.Output(0).Exists() ||
        !node.Input(0).HasKnownRank() || node.Input(0).Dim().size() > ::common::DDim::kMaxRank) {
        return false;
    }
    const auto dtype     = DTypeForCapability(node.Input(0));
    const auto out_dtype = DTypeForCapability(node.Output(0));
    namespace dt         = ::spacemit::core::dtype;
    return dtype == out_dtype &&
           (dtype == dt::kFloat32 || dtype == dt::kFloat16 || dtype == dt::kInt8 || dtype == dt::kUInt8 ||
            dtype == dt::kInt32 || dtype == dt::kInt64 || dtype == dt::kBool);
}

static bool ReadIntegerVectorInitializer(const ::spacemit::framework::SpineTensor & tensor,
                                         const ::spacemit::framework::SpineGraph &  graph,
                                         std::vector<int64_t> *                     values) {
    const auto dims = tensor.Dim();
    if (dims.size() != 1 || dims[0] < 0 || dims[0] > static_cast<int64_t>(::common::shape_expr::kMaxElements)) {
        return false;
    }
    if (ReadInt64VectorInitializer(tensor, graph, values)) {
        return true;
    }
    const auto * data = graph.GetConstantInitializer(tensor.Name());
    if (!data || data->data_type() != ONNX_NAMESPACE::TensorProto_DataType_INT32 ||
        tensor.Type() != ::spacemit::core::dtype::kInt32 || data->dims_size() != 1 || data->dims(0) < 0 ||
        tensor.Dim() != std::vector<int64_t>{ data->dims(0) }) {
        return false;
    }
    const auto size = static_cast<uint64_t>(data->dims(0));
    values->resize(static_cast<size_t>(size));
    if (data->has_raw_data()) {
        if (data->raw_data().size() != size * sizeof(int32_t)) {
            return false;
        }
        for (size_t i = 0; i < size; ++i) {
            int32_t v = 0;
            std::memcpy(&v, data->raw_data().data() + i * sizeof(int32_t), sizeof(v));
            (*values)[i] = v;
        }
        return true;
    }
    if (static_cast<uint64_t>(data->int32_data_size()) != size) {
        return false;
    }
    for (size_t i = 0; i < size; ++i) {
        (*values)[i] = data->int32_data(static_cast<int>(i));
    }
    return true;
}

bool ResolvePad(const ::spacemit::framework::SpineNode &  node,
                const ::spacemit::framework::SpineGraph & graph,
                PadConfig *                               config) {
    if (!SupportsTensorMovement(node) || node.InputCount() < 2 || node.InputCount() > 4 || !node.Input(1).Exists() ||
        (node.SinceVersion() > 0 && node.SinceVersion() < 11)) {
        return false;
    }
    const auto input = node.Input(0).Dim();
    PadConfig  resolved;
    if (const auto mode = node.Attributes().find("mode"); mode != node.Attributes().end()) {
        if (mode->second.type() != ONNX_NAMESPACE::AttributeProto::STRING) {
            return false;
        }
        resolved.mode = mode->second.s();
    }
    std::vector<int64_t> pads, axes;
    if (!ReadInt64VectorInitializer(node.Input(1), graph, &pads)) {
        return false;
    }
    if (node.InputCount() == 4 && node.Input(3).Exists()) {
        if (!ReadIntegerVectorInitializer(node.Input(3), graph, &axes)) {
            return false;
        }
    } else {
        axes.resize(input.size());
        std::iota(axes.begin(), axes.end(), int64_t{ 0 });
    }
    if (axes.size() > input.size() || pads.size() != 2 * axes.size()) {
        return false;
    }
    const auto rank = static_cast<int64_t>(input.size());
    resolved.paddings.assign(2 * rank, 0);
    std::vector<bool> seen(rank);
    for (size_t i = 0; i < axes.size(); ++i) {
        const auto axis = axes[i] < 0 ? rank + axes[i] : axes[i];
        if (axis < 0 || axis >= rank || seen[axis]) {
            return false;
        }
        seen[axis]                      = true;
        resolved.paddings[2 * axis]     = pads[i];
        resolved.paddings[2 * axis + 1] = pads[i + axes.size()];
    }
    const auto mode = ::common::ParsePadMode(resolved.mode);
    if (mode == ::common::PadMode::kUnsupported) {
        return false;
    }
    if (mode == ::common::PadMode::kConstant && node.InputCount() > 2 && node.Input(2).Exists()) {
        const auto & scalar             = node.Input(2);
        resolved.value                  = graph.GetConstantInitializer(scalar.Name());
        const auto dtype                = DTypeForCapability(node.Input(0));
        const auto expected_proto_dtype = [&]() -> int {
            namespace dt = ::spacemit::core::dtype;
            if (dtype == dt::kFloat32) {
                return ONNX_NAMESPACE::TensorProto::FLOAT;
            }
            if (dtype == dt::kFloat16) {
                return ONNX_NAMESPACE::TensorProto::FLOAT16;
            }
            if (dtype == dt::kInt8) {
                return ONNX_NAMESPACE::TensorProto::INT8;
            }
            if (dtype == dt::kUInt8) {
                return ONNX_NAMESPACE::TensorProto::UINT8;
            }
            if (dtype == dt::kInt32) {
                return ONNX_NAMESPACE::TensorProto::INT32;
            }
            if (dtype == dt::kInt64) {
                return ONNX_NAMESPACE::TensorProto::INT64;
            }
            if (dtype == dt::kBool) {
                return ONNX_NAMESPACE::TensorProto::BOOL;
            }
            return ONNX_NAMESPACE::TensorProto::UNDEFINED;
        }();
        if (!resolved.value || DTypeForCapability(scalar) != dtype ||
            resolved.value->data_type() != expected_proto_dtype ||
            (resolved.value->dims_size() != 0 && (resolved.value->dims_size() != 1 || resolved.value->dims(0) != 1)) ||
            !resolved.value->has_raw_data() ||
            resolved.value->raw_data().size() != static_cast<size_t>(::spacemit::core::DTypeBytes(dtype))) {
            return false;
        }
    }
    std::vector<int64_t> output;
    if (!::common::PadOutputShape(input, resolved.paddings, mode, output) ||
        !MatchesLogicalShape(node.Output(0), output)) {
        return false;
    }
    if (config) {
        *config = std::move(resolved);
    }
    return true;
}

bool ResolveTile(const ::spacemit::framework::SpineNode &  node,
                 const ::spacemit::framework::SpineGraph & graph,
                 std::vector<int64_t> *                    config) {
    const bool expand = node.OpType() == "Expand";
    if (!SupportsTensorMovement(node) || node.InputCount() != 2 || !node.Input(1).Exists() ||
        (node.SinceVersion() > 0 && node.SinceVersion() < (expand ? 8 : 6))) {
        return false;
    }
    const auto           input = node.Input(0).Dim();
    std::vector<int64_t> parameters, repeats, output;
    if (!ReadInt64VectorInitializer(node.Input(1), graph, &parameters)) {
        return false;
    }
    if (expand) {
        // ONNX aligns the requested shape from the right. A target extent of
        // one leaves the source extent alone, even when that extent is dynamic.
        if (parameters.size() > input.size()) {
            return false;
        }
        repeats.assign(input.size(), 1);
        const auto leading = input.size() - parameters.size();
        for (size_t i = 0; i < parameters.size(); ++i) {
            const auto extent = input[leading + i], target = parameters[i];
            if (target < 0 || (target != 1 && extent != 1 && extent != target)) {
                return false;
            }
            if (extent == 1) {
                repeats[leading + i] = target;
            }
        }
    } else {
        repeats = std::move(parameters);
    }
    if (!::common::TileOutputShape(input, repeats, output) || !MatchesLogicalShape(node.Output(0), output)) {
        return false;
    }
    if (config) {
        *config = std::move(repeats);
    }
    return true;
}

bool ResolveShape(const ::spacemit::framework::SpineNode & node, int64_t * start_out, int64_t * end_out) {
    const auto & domain = node.OpDomain();
    if (node.OpType() != "Shape" || (!domain.empty() && domain != "ai.onnx") || node.InputCount() != 1 ||
        !node.InputPtr(0) || node.OutputCount() != 1 || !node.OutputPtr(0) || !node.Input(0).HasKnownRank()) {
        return false;
    }
    const auto rank = static_cast<int64_t>(node.Input(0).Rank());
    if (rank > ::common::DDim::kMaxRank) {
        return false;
    }
    const auto * output_type = node.Output(0).GetDeclaredType();
    if (node.Output(0).Type() != ::spacemit::core::dtype::kInt64 ||
        (output_type && (!output_type->has_tensor_type() ||
                         output_type->tensor_type().elem_type() != ONNX_NAMESPACE::TensorProto_DataType_INT64))) {
        return false;
    }
    int64_t    start = 0;
    int64_t    end   = rank;
    for (const auto & [name, attr] : node.Attributes()) {
        if (name == "start" && attr.type() == ONNX_NAMESPACE::AttributeProto::INT) {
            start = attr.i();
        } else if (name == "end" && attr.type() == ONNX_NAMESPACE::AttributeProto::INT) {
            end = attr.i();
        } else {
            return false;
        }
    }
    if (start < 0) {
        start += rank;
    }
    if (end < 0) {
        end += rank;
    }
    start              = std::clamp<int64_t>(start, 0, rank);
    end                = std::clamp<int64_t>(end, 0, rank);
    const int64_t size = std::max<int64_t>(0, end - start);
    if (!MatchesLogicalShape(node.Output(0), { size })) {
        return false;
    }
    if (start_out) {
        *start_out = start;
    }
    if (end_out) {
        *end_out = end;
    }
    return true;
}

namespace {
struct ShapeDimTerm {
    bool                                       is_const{ false };
    int64_t                                    value{ 0 };
    const ::spacemit::framework::SpineTensor * source{ nullptr };
    int64_t                                    axis{ -1 };
    int                                        source_depth{ 0 };
};

bool ReadIntegerScalarInitializer(const ::spacemit::framework::SpineTensor & tensor,
                                  const ::spacemit::framework::SpineGraph &  graph,
                                  int64_t *                                  value) {
    const auto * data = graph.GetConstantInitializer(tensor.Name());
    if (!data || data->dims_size() != 0 || tensor.Rank() != 0) {
        return false;
    }
    if (data->data_type() == ONNX_NAMESPACE::TensorProto_DataType_INT64 &&
        tensor.Type() == ::spacemit::core::dtype::kInt64) {
        if (data->has_raw_data()) {
            if (data->raw_data().size() != sizeof(int64_t)) {
                return false;
            }
            std::memcpy(value, data->raw_data().data(), sizeof(int64_t));
            return true;
        }
        if (data->int64_data_size() != 1) {
            return false;
        }
        *value = data->int64_data(0);
        return true;
    }
    if (data->data_type() == ONNX_NAMESPACE::TensorProto_DataType_INT32 &&
        tensor.Type() == ::spacemit::core::dtype::kInt32) {
        int32_t v = 0;
        if (data->has_raw_data()) {
            if (data->raw_data().size() != sizeof(int32_t)) {
                return false;
            }
            std::memcpy(&v, data->raw_data().data(), sizeof(int32_t));
            *value = v;
            return true;
        }
        if (data->int32_data_size() != 1) {
            return false;
        }
        *value = data->int32_data(0);
        return true;
    }
    return false;
}

bool IsShapePreservingOnnxOp(const std::string & op) {
    static const std::unordered_set<std::string> ops = {
        "Identity",
        "Cast",
        "Dropout",
        "Softmax",
        "LogSoftmax",
        "LayerNormalization",
        "RMSNormalization",
        "SimplifiedLayerNormalization",
        "SkipSimplifiedLayerNormalization",
        "InstanceNormalization",
        "BatchNormalization",
        "GroupNormalization",
        "Relu",
        "LeakyRelu",
        "Gelu",
        "Sigmoid",
        "Tanh",
        "Neg",
        "Abs",
        "Sqrt",
        "Exp",
        "Expm1",
        "Log",
        "Log1p",
        "Sin",
        "Cos",
        "Clip",
        "Erf",
        "Softplus",
        "Swish",
        "HardSwish",
        "HardSigmoid",
        "Elu",
        "Celu",
        "Selu",
        "Floor",
        "Ceil",
        "Round",
        "Sign",
        "Mish",
        "Shrink",
        "ThresholdedRelu",
        "Reciprocal",
        "Softsign",
        "Tan",
        "Sinh",
        "Cosh",
        "Not",
        "BitwiseNot",
    };
    return ops.count(op) > 0;
}

struct DimKey {
    const ::spacemit::framework::SpineTensor * tensor;
    int64_t                                    axis;

    bool operator==(const DimKey & other) const { return tensor == other.tensor && axis == other.axis; }
};

struct DimKeyHash {
    size_t operator()(const DimKey & key) const {
        return std::hash<const void *>{}(key.tensor) ^ (std::hash<int64_t>{}(key.axis) * 0x9e3779b97f4a7c15ULL);
    }
};

struct DimMemoEntry {
    ShapeDimTerm term;
    int          depth;
};

struct ShapeVecMemoEntry {
    bool                      ok;
    std::vector<ShapeDimTerm> terms;
    int                       depth;
};

struct ShapeEvalMemo {
    std::unordered_map<DimKey, DimMemoEntry, DimKeyHash>                              dim;
    std::unordered_map<const ::spacemit::framework::SpineTensor *, ShapeVecMemoEntry> vec;

    // An earlier, unselected axis could have populated a shared ancestor
    // before a deeper path ran out of budget. In that case restart this
    // query once in source order, keeping both original recursion limits.
    enum class Mode { kSelected, kRetry, kAll };
    Mode mode{ Mode::kSelected };

    void HitLimit() {
        if (mode == Mode::kSelected) {
            mode = Mode::kRetry;
        }
    }

    template <typename Read> bool Evaluate(Read read) {
        const bool ok    = read();
        const bool retry = mode == Mode::kRetry;
        mode             = Mode::kAll;
        if (!retry) {
            return ok;
        }
        dim.clear();
        vec.clear();
        return read();
    }
};

std::optional<int64_t> ShapeInteger(const ShapeDimTerm &                      term,
                                    const ::spacemit::framework::SpineGraph & graph,
                                    ShapeEvalMemo *                           memo);

bool EvalShapeVector(const ::spacemit::framework::SpineTensor & tensor,
                     const ::spacemit::framework::SpineGraph &  graph,
                     std::vector<ShapeDimTerm> &                out,
                     int                                        depth = 0,
                     ShapeEvalMemo *                            memo  = nullptr);

bool SameDimTerm(const ShapeDimTerm & lhs, const ShapeDimTerm & rhs) {
    if (lhs.is_const != rhs.is_const) {
        return false;
    }
    if (lhs.is_const) {
        return lhs.value == rhs.value;
    }
    if (!lhs.source || !rhs.source) {
        return false;
    }
    if (lhs.source == rhs.source && lhs.axis == rhs.axis) {
        return true;
    }
    const auto symbol = [](const ShapeDimTerm & term) -> std::string {
        const auto * shape = term.source->GetShape();
        if (!shape || term.axis < 0 || term.axis >= shape->dim_size() ||
            static_cast<size_t>(shape->dim_size()) != term.source->Rank()) {
            return {};
        }
        return shape->dim(static_cast<int>(term.axis)).dim_param();
    };
    const auto name = symbol(lhs);
    return !name.empty() && name != "?" && name != "*" && name != "None" && name == symbol(rhs);
}

ShapeDimTerm ResolveDimTerm(const ::spacemit::framework::SpineTensor * tensor,
                            int64_t                                    axis,
                            const ::spacemit::framework::SpineGraph &  graph,
                            int                                        depth = 0,
                            std::vector<ShapeDimTerm> *                trace = nullptr,
                            ShapeEvalMemo *                            memo  = nullptr) {
    if ((memo && memo->mode == ShapeEvalMemo::Mode::kRetry) || !tensor || axis < 0 || !tensor->HasKnownRank()) {
        return { false, 0, tensor, axis };
    }
    if (!trace && memo) {
        if (const auto it = memo->dim.find({ tensor, axis });
            it != memo->dim.end() && (it->second.term.is_const || it->second.depth <= depth)) {
            return it->second.term;
        }
    }
    const auto store = [&](const ShapeDimTerm & result) -> ShapeDimTerm {
        if (!trace && memo) {
            const DimKey key{ tensor, axis };
            const auto   it = memo->dim.find(key);
            if (it == memo->dim.end() || (!it->second.term.is_const && depth < it->second.depth)) {
                memo->dim[key] = { result, depth };
            }
        }
        return result;
    };
    const auto rank = static_cast<int64_t>(tensor->Rank());
    if (axis >= rank) {
        return { false, 0, tensor, axis };
    }
    const auto extent = tensor->DimAt(static_cast<size_t>(axis));
    if (extent >= 0) {
        const ShapeDimTerm c{ true, extent };
        if (trace) {
            trace->push_back(c);
        }
        return store(c);
    }
    const ShapeDimTerm cur{ false, 0, tensor, axis };
    if (trace) {
        trace->push_back(cur);
    }
    if (depth > 24) {
        if (memo) {
            memo->HitLimit();
        }
        return store(cur);
    }
    const auto * prod = tensor->GetProducer().GetNode();
    if (!prod || prod->InputCount() == 0 || !prod->InputPtr(0)) {
        return store(cur);
    }
    const auto & op = prod->OpType();
    if (op == "Transpose") {
        int64_t input_axis = rank - 1 - axis;
        if (const auto it = prod->Attributes().find("perm"); it != prod->Attributes().end()) {
            if (it->second.ints_size() != rank) {
                return store(cur);
            }
            input_axis = it->second.ints(static_cast<int>(axis));
        }
        if (input_axis >= 0 && input_axis < rank) {
            return store(ResolveDimTerm(prod->InputPtr(0), input_axis, graph, depth + 1, trace, memo));
        }
        return store(cur);
    }
    if (IsShapePreservingOnnxOp(op)) {
        return store(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo));
    }
    if (op == "MatMul" || op == "Gemm") {
        if (prod->InputCount() >= 2 && prod->InputPtr(1) && prod->Input(0).HasKnownRank() &&
            prod->Input(1).HasKnownRank()) {
            const auto & a       = prod->Input(0);
            const auto & b       = prod->Input(1);
            const auto   a_rank  = static_cast<int64_t>(a.Rank());
            const auto   b_rank  = static_cast<int64_t>(b.Rank());
            bool       trans_a = false, trans_b = false;
            if (op == "Gemm") {
                if (const auto it = prod->Attributes().find("transA"); it != prod->Attributes().end()) {
                    trans_a = it->second.i() != 0;
                }
                if (const auto it = prod->Attributes().find("transB"); it != prod->Attributes().end()) {
                    trans_b = it->second.i() != 0;
                }
            }
            if (b_rank == 2 && a_rank >= 2 && a_rank == rank) {
                if (axis + 1 < rank) {
                    const int64_t a_axis = (trans_a && rank == 2) ? 1 : axis;
                    return store(ResolveDimTerm(prod->InputPtr(0), a_axis, graph, depth + 1, trace, memo));
                }
                return store(ResolveDimTerm(prod->InputPtr(1), trans_b ? 0 : 1, graph, depth + 1, trace, memo));
            }
            if (a_rank >= 3 && a_rank == b_rank && a_rank == rank) {
                if (axis == rank - 2) {
                    return store(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo));
                }
                if (axis == rank - 1) {
                    return store(ResolveDimTerm(prod->InputPtr(1), axis, graph, depth + 1, trace, memo));
                }
                if (b.DimAt(static_cast<size_t>(axis)) == 1) {
                    return store(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo));
                }
                if (a.DimAt(static_cast<size_t>(axis)) == 1) {
                    return store(ResolveDimTerm(prod->InputPtr(1), axis, graph, depth + 1, trace, memo));
                }
                const auto ta = ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, nullptr, memo);
                const auto tb = ResolveDimTerm(prod->InputPtr(1), axis, graph, depth + 1, nullptr, memo);
                if (SameDimTerm(ta, tb)) {
                    return store(trace ? ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo) : ta);
                }
            }
        }
        return store(cur);
    }
    if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div" || op == "Pow" || op == "PRelu") {
        if (prod->InputCount() == 2 && prod->InputPtr(1) && prod->Input(0).HasKnownRank() &&
            prod->Input(1).HasKnownRank()) {
            if (op == "PRelu") {
                return store(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo));
            }
            const auto &  a     = prod->Input(0);
            const auto &  b     = prod->Input(1);
            const int64_t a_idx = axis - (rank - static_cast<int64_t>(a.Rank()));
            const int64_t b_idx = axis - (rank - static_cast<int64_t>(b.Rank()));
            const bool    a_one = a_idx < 0 || a.DimAt(static_cast<size_t>(a_idx)) == 1;
            const bool    b_one = b_idx < 0 || b.DimAt(static_cast<size_t>(b_idx)) == 1;
            if (b_one && a_idx >= 0) {
                return store(ResolveDimTerm(prod->InputPtr(0), a_idx, graph, depth + 1, trace, memo));
            }
            if (a_one && b_idx >= 0) {
                return store(ResolveDimTerm(prod->InputPtr(1), b_idx, graph, depth + 1, trace, memo));
            }
            if (a_idx >= 0 && b_idx >= 0) {
                const auto ta = ResolveDimTerm(prod->InputPtr(0), a_idx, graph, depth + 1, nullptr, memo);
                const auto tb = ResolveDimTerm(prod->InputPtr(1), b_idx, graph, depth + 1, nullptr, memo);
                if (SameDimTerm(ta, tb)) {
                    return store(trace ? ResolveDimTerm(prod->InputPtr(0), a_idx, graph, depth + 1, trace, memo) : ta);
                }
            }
        }
        return store(cur);
    }
    if (op == "Split") {
        int64_t split_axis = 0;
        if (const auto it = prod->Attributes().find("axis"); it != prod->Attributes().end()) {
            split_axis = it->second.i();
        }
        if (split_axis < 0) {
            split_axis += rank;
        }
        if (split_axis >= 0 && split_axis < rank) {
            if (axis != split_axis) {
                return store(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo));
            }
            size_t out_slot = 0;
            bool   found    = false;
            for (size_t i = 0; i < prod->OutputCount(); ++i) {
                if (prod->OutputPtr(i) == tensor) {
                    out_slot = i;
                    found    = true;
                    break;
                }
            }
            if (found) {
                std::vector<int64_t> sections;
                if (prod->InputCount() == 2 && prod->InputPtr(1) &&
                    ReadInt64VectorInitializer(prod->Input(1), graph, &sections) && out_slot < sections.size()) {
                    const ShapeDimTerm c{ true, sections[out_slot], nullptr, -1 };
                    if (trace) {
                        trace->push_back(c);
                    }
                    return store(c);
                }
                if (const auto it = prod->Attributes().find("split");
                    it != prod->Attributes().end() && static_cast<size_t>(it->second.ints_size()) > out_slot) {
                    const ShapeDimTerm c{ true, it->second.ints(static_cast<int>(out_slot)), nullptr, -1 };
                    if (trace) {
                        trace->push_back(c);
                    }
                    return store(c);
                }
                const auto src_dim = ResolveDimTerm(prod->InputPtr(0), split_axis, graph, depth + 1, nullptr, memo);
                if (src_dim.is_const && src_dim.value >= 0 && prod->OutputCount() > 0) {
                    const int64_t num_outputs = static_cast<int64_t>(prod->OutputCount());
                    const bool    has_num     = prod->Attributes().count("num_outputs") > 0;
                    if (has_num) {
                        const int64_t chunk = src_dim.value / num_outputs + (src_dim.value % num_outputs != 0);
                        if (chunk && num_outputs - 1 > src_dim.value / chunk) {
                            return store(cur);
                        }
                        const int64_t      start = static_cast<int64_t>(out_slot) * chunk;
                        const int64_t      len   = std::max<int64_t>(0, std::min(chunk, src_dim.value - start));
                        const ShapeDimTerm c{ true, len, nullptr, -1 };
                        if (trace) {
                            trace->push_back(c);
                        }
                        return store(c);
                    }
                    if (src_dim.value % num_outputs == 0) {
                        const ShapeDimTerm c{ true, src_dim.value / num_outputs, nullptr, -1 };
                        if (trace) {
                            trace->push_back(c);
                        }
                        return store(c);
                    }
                }
            }
        }
        return store(cur);
    }
    if (op == "Squeeze" && prod->Input(0).HasKnownRank()) {
        const auto           in_rank = static_cast<int64_t>(prod->Input(0).Rank());
        std::vector<int64_t> axes;
        bool                 ok = false;
        if (prod->InputCount() == 2 && prod->InputPtr(1) && prod->Input(1).Exists()) {
            ok = ReadInt64VectorInitializer(prod->Input(1), graph, &axes);
        } else if (const auto it = prod->Attributes().find("axes"); it != prod->Attributes().end()) {
            axes.assign(it->second.ints().begin(), it->second.ints().end());
            ok = true;
        }
        if (ok && !axes.empty()) {
            std::vector<bool> squeezed(static_cast<size_t>(in_rank), false);
            for (int64_t a : axes) {
                if (a < 0) {
                    a += in_rank;
                }
                if (a < 0 || a >= in_rank) {
                    ok = false;
                    break;
                }
                squeezed[static_cast<size_t>(a)] = true;
            }
            if (ok) {
                int64_t cur_axis = 0;
                for (int64_t in_axis = 0; in_axis < in_rank; ++in_axis) {
                    if (squeezed[static_cast<size_t>(in_axis)]) {
                        continue;
                    }
                    if (cur_axis == axis) {
                        return store(ResolveDimTerm(prod->InputPtr(0), in_axis, graph, depth + 1, trace, memo));
                    }
                    ++cur_axis;
                }
            }
        }
        return store(cur);
    }
    if (op == "Unsqueeze" && prod->Input(0).HasKnownRank()) {
        std::vector<int64_t> axes;
        bool                 ok = false;
        if (prod->InputCount() == 2 && prod->InputPtr(1) && prod->Input(1).Exists()) {
            ok = ReadInt64VectorInitializer(prod->Input(1), graph, &axes);
        } else if (const auto it = prod->Attributes().find("axes"); it != prod->Attributes().end()) {
            axes.assign(it->second.ints().begin(), it->second.ints().end());
            ok = true;
        }
        if (ok && !axes.empty()) {
            int64_t before = 0;
            for (int64_t a : axes) {
                if (a < 0) {
                    a += rank;
                }
                if (a < 0 || a >= rank) {
                    ok = false;
                    break;
                }
                if (a == axis) {
                    const ShapeDimTerm c{ true, 1, nullptr, -1 };
                    if (trace) {
                        trace->push_back(c);
                    }
                    return store(c);
                }
                if (a < axis) {
                    ++before;
                }
            }
            if (ok) {
                return store(ResolveDimTerm(prod->InputPtr(0), axis - before, graph, depth + 1, trace, memo));
            }
        }
        return store(cur);
    }
    if (op == "Concat") {
        if (const auto it = prod->Attributes().find("axis"); it != prod->Attributes().end()) {
            int64_t concat_axis = it->second.i();
            if (concat_axis < 0) {
                concat_axis += rank;
            }
            if (concat_axis >= 0 && concat_axis < rank && axis != concat_axis) {
                return store(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo));
            }
        }
        return store(cur);
    }
    if (op == "Slice") {
        if (prod->InputCount() > 3 && prod->InputPtr(3) && prod->Input(3).Exists()) {
            std::vector<int64_t> slice_axes;
            if (!ReadIntegerVectorInitializer(prod->Input(3), graph, &slice_axes)) {
                return store(cur);
            }
            for (auto a : slice_axes) {
                if ((a < 0 ? a + rank : a) == axis) {
                    return store(cur);
                }
            }
        } else if (prod->InputCount() >= 2 && prod->InputPtr(1)) {
            // The default axes form the prefix [0, len(starts)).
            const auto & starts = prod->Input(1);
            const auto   count  = starts.Rank() == 1 ? starts.DimAt(0) : -1;
            if (count < 0 || axis < count) {
                return store(cur);
            }
        } else {
            return store(cur);
        }
        return store(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo));
    }
    if (op == "Reshape") {
        bool allowzero = false;
        if (const auto it = prod->Attributes().find("allowzero"); it != prod->Attributes().end()) {
            allowzero = it->second.i() != 0;
        }
        if (prod->InputCount() == 1) {
            if (const auto it = prod->Attributes().find("shape");
                it != prod->Attributes().end() && axis < it->second.ints_size()) {
                const int64_t v = it->second.ints(static_cast<int>(axis));
                if (v > 0) {
                    const ShapeDimTerm c{ true, v, nullptr, -1 };
                    if (trace) {
                        trace->push_back(c);
                    }
                    return store(c);
                }
                if (v == 0 && !allowzero) {
                    return store(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo));
                }
            }
            return store(cur);
        }
        if (prod->InputCount() == 2 && prod->InputPtr(1)) {
            std::vector<ShapeDimTerm> terms;
            if (EvalShapeVector(prod->Input(1), graph, terms, depth + 1, memo) &&
                static_cast<size_t>(axis) < terms.size()) {
                const auto & t = terms[static_cast<size_t>(axis)];
                if (const auto value = ShapeInteger(t, graph, memo)) {
                    if (*value > 0) {
                        const ShapeDimTerm result{ true, *value };
                        if (trace) {
                            trace->push_back(result);
                        }
                        return store(result);
                    }
                    if (*value == 0 && !allowzero) {
                        return store(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, trace, memo));
                    }
                } else if (t.source) {
                    // If this value becomes zero, the inner Reshape may
                    // instead expose its own input axis. Prove both paths.
                    const auto rhs_term = ResolveDimTerm(t.source, t.axis, graph, depth + 1, nullptr, memo);
                    if (!allowzero &&
                        !SameDimTerm(ResolveDimTerm(prod->InputPtr(0), axis, graph, depth + 1, nullptr, memo),
                                     rhs_term)) {
                        return store(cur);
                    }
                    return store(trace ? ResolveDimTerm(t.source, t.axis, graph, depth + 1, trace, memo) : rhs_term);
                }
            }
        }
        return store(cur);
    }
    return store(cur);
}

// Gather, Slice and Concat forward Shape axes without visiting their producers.
// Keep the original recursion budget when a consumer needs the actual integer.
std::optional<int64_t> ShapeInteger(const ShapeDimTerm &                      term,
                                    const ::spacemit::framework::SpineGraph & graph,
                                    ShapeEvalMemo *                           memo) {
    if (term.is_const) {
        return term.value;
    }
    if (!term.source || term.source_depth == 0) {
        return std::nullopt;
    }
    const auto dim = ResolveDimTerm(term.source, term.axis, graph, term.source_depth, nullptr, memo);
    return dim.is_const ? std::optional<int64_t>(dim.value) : std::nullopt;
}

bool SameResolvedDim(const ::spacemit::framework::SpineTensor * lhs_src,
                     int64_t                                    lhs_axis,
                     const ::spacemit::framework::SpineTensor * rhs_src,
                     int64_t                                    rhs_axis,
                     const ::spacemit::framework::SpineGraph &  graph,
                     ShapeEvalMemo *                            memo = nullptr) {
    ShapeEvalMemo local_memo;
    if (!memo) {
        memo = &local_memo;
    }
    std::vector<ShapeDimTerm> lhs_trace, rhs_trace;
    const auto                lhs = ResolveDimTerm(lhs_src, lhs_axis, graph, 0, &lhs_trace, memo);
    const auto                rhs = ResolveDimTerm(rhs_src, rhs_axis, graph, 0, &rhs_trace, memo);
    if (SameDimTerm(lhs, rhs)) {
        return true;
    }
    for (const auto & a : lhs_trace) {
        for (const auto & b : rhs_trace) {
            if (SameDimTerm(a, b)) {
                return true;
            }
        }
    }
    return false;
}

// This reader runs before PIR import. It follows only the shape-expression
// operators supported by the source graph and never consults a backend.
bool EvalShapeData(const ::spacemit::framework::SpineTensor & tensor,
                   const ::spacemit::framework::SpineGraph &  graph,
                   std::vector<ShapeDimTerm> &                out,
                   int                                        depth = 0,
                   ShapeEvalMemo *                            memo  = nullptr) {
    namespace expr   = ::common::shape_expr;
    const bool int32 = tensor.Type() == ::spacemit::core::dtype::kInt32;
    if (depth > 16) {
        if (memo) {
            memo->HitLimit();
        }
        return false;
    }
    if ((memo && memo->mode == ShapeEvalMemo::Mode::kRetry) ||
        (!int32 && tensor.Type() != ::spacemit::core::dtype::kInt64) || !tensor.HasKnownRank()) {
        return false;
    }
    if (memo) {
        if (const auto it = memo->vec.find(&tensor); it != memo->vec.end() && it->second.depth <= depth) {
            if (it->second.ok) {
                out.insert(out.end(), it->second.terms.begin(), it->second.terms.end());
            }
            return it->second.ok;
        }
    }
    const auto rank   = tensor.Rank();
    const bool scalar = rank == 0;
    if (rank > 1 || (!scalar && tensor.DimAt(0) > static_cast<int64_t>(expr::kMaxElements))) {
        return false;
    }
    std::vector<ShapeDimTerm> local;
    const auto                finish = [&](bool ok) {
        if (memo) {
            const auto it = memo->vec.find(&tensor);
            if (it == memo->vec.end() || depth < it->second.depth) {
                memo->vec[&tensor] = { ok, ok ? local : std::vector<ShapeDimTerm>{}, depth };
            }
        }
        if (ok) {
            out.insert(out.end(), local.begin(), local.end());
        }
        return ok;
    };
    if (graph.IsConstantInitializer(tensor.Name())) {
        if (scalar) {
            int64_t value;
            if (!ReadIntegerScalarInitializer(tensor, graph, &value)) {
                return finish(false);
            }
            local.push_back({ true, value });
        } else {
            std::vector<int64_t> values;
            if (!ReadIntegerVectorInitializer(tensor, graph, &values)) {
                return finish(false);
            }
            for (auto value : values) {
                local.push_back({ true, value });
            }
        }
        return finish(true);
    }
    const auto * producer = tensor.GetProducer().GetNode();
    if (!producer || (!producer->OpDomain().empty() && producer->OpDomain() != "ai.onnx") || !producer->InputCount() ||
        !producer->InputPtr(0)) {
        return finish(false);
    }
    const auto & op    = producer->OpType();
    const auto & input = producer->Input(0);
    const size_t count = producer->InputCount();
    if (op == "Cast" || op == "Identity") {
        if (count != 1 || (input.Rank() == 0) != scalar || !EvalShapeData(input, graph, local, depth + 1, memo)) {
            return finish(false);
        }
        if (op == "Cast" && int32 && input.Type() == ::spacemit::core::dtype::kInt64) {
            for (auto & term : local) {
                if (const auto value = ShapeInteger(term, graph, memo)) {
                    if (!expr::FitsInt32(*value)) {
                        return finish(false);
                    }
                    term = { true, *value };
                } else {
                    term = {};  // narrowing may change the value
                }
            }
        }
        return finish(true);
    }
    if (op == "Shape" && !scalar) {
        int64_t start, end;
        if (!ResolveShape(*producer, &start, &end)) {
            return finish(false);
        }
        for (int64_t axis = start; axis < end; ++axis) {
            if (memo && memo->mode == ShapeEvalMemo::Mode::kAll) {
                const auto term = ResolveDimTerm(&input, axis, graph, depth + 1, nullptr, memo);
                local.push_back(term.is_const ? term : ShapeDimTerm{ false, 0, &input, axis });
            } else {
                local.push_back({ false, 0, &input, axis, depth + 1 });
            }
        }
        return finish(true);
    }
    if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div") {
        if (count != 2 || !producer->InputPtr(1)) {
            return finish(false);
        }
        if (scalar && (input.Rank() != 0 || producer->Input(1).Rank() != 0)) {
            return finish(false);
        }
        std::vector<ShapeDimTerm> lhs, rhs;
        if (!EvalShapeData(input, graph, lhs, depth + 1, memo) ||
            !EvalShapeData(producer->Input(1), graph, rhs, depth + 1, memo)) {
            return finish(false);
        }
        auto result = expr::BroadcastBinary(op, lhs, rhs, int32,
                                            [&](const ShapeDimTerm & term) { return ShapeInteger(term, graph, memo); });
        if (!result) {
            return finish(false);
        }
        for (int64_t value : *result) {
            local.push_back({ true, value });
        }
        return finish(true);
    }
    if (op == "Concat" && !scalar) {
        const auto axis = producer->Attributes().find("axis");
        if (axis == producer->Attributes().end() || axis->second.type() != ONNX_NAMESPACE::AttributeProto::INT ||
            (axis->second.i() != 0 && axis->second.i() != -1)) {
            return finish(false);
        }
        for (size_t i = 0; i < count; ++i) {
            std::vector<ShapeDimTerm> part;
            if (!producer->InputPtr(i) || !EvalShapeVector(producer->Input(i), graph, part, depth + 1, memo) ||
                local.size() + part.size() > expr::kMaxElements) {
                return finish(false);
            }
            local.insert(local.end(), part.begin(), part.end());
        }
        return finish(true);
    }
    if (op == "Slice" && !scalar) {
        if (count < 3 || count > 5 || !producer->InputPtr(1) || !producer->InputPtr(2)) {
            return finish(false);
        }
        std::vector<ShapeDimTerm> base;
        std::vector<int64_t>      starts, ends, axes{ 0 }, steps{ 1 };
        if (!EvalShapeVector(input, graph, base, depth + 1, memo) ||
            !ReadIntegerVectorInitializer(producer->Input(1), graph, &starts) ||
            !ReadIntegerVectorInitializer(producer->Input(2), graph, &ends)) {
            return finish(false);
        }
        if (count > 3 && producer->InputPtr(3) && producer->Input(3).Exists() &&
            !ReadIntegerVectorInitializer(producer->Input(3), graph, &axes)) {
            return finish(false);
        }
        if (count > 4 && producer->InputPtr(4) && producer->Input(4).Exists() &&
            !ReadIntegerVectorInitializer(producer->Input(4), graph, &steps)) {
            return finish(false);
        }
        return finish(starts.size() == 1 && ends.size() == 1 && axes.size() == 1 && steps.size() == 1 &&
                      (axes[0] == 0 || axes[0] == -1) && expr::AppendSlice(base, starts[0], ends[0], steps[0], local));
    }
    if (op == "Gather") {
        if (count != 2 || !producer->InputPtr(1)) {
            return finish(false);
        }
        if (const auto it = producer->Attributes().find("axis"); it != producer->Attributes().end()) {
            if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT ||
                (it->second.i() != 0 && it->second.i() != -1)) {
                return finish(false);
            }
        }
        std::vector<ShapeDimTerm> base;
        if (!EvalShapeVector(input, graph, base, depth + 1, memo)) {
            return finish(false);
        }
        std::vector<int64_t> indices;
        if (scalar) {
            indices.resize(1);
            if (!ReadIntegerScalarInitializer(producer->Input(1), graph, &indices[0])) {
                return finish(false);
            }
        } else if (!ReadIntegerVectorInitializer(producer->Input(1), graph, &indices)) {
            return finish(false);
        }
        for (auto index : indices) {
            const auto at = expr::Index(index, base.size());
            if (!at) {
                return finish(false);
            }
            local.push_back(base[*at]);
        }
        return finish(true);
    }
    if ((op == "Squeeze" && scalar) || (op == "Unsqueeze" && !scalar)) {
        if (count > 2 || (input.Rank() == 0) == scalar) {
            return finish(false);
        }
        std::vector<int64_t> axes;
        if (count == 2 && producer->InputPtr(1) && producer->Input(1).Exists()) {
            if (!ReadInt64VectorInitializer(producer->Input(1), graph, &axes)) {
                return finish(false);
            }
        } else if (const auto it = producer->Attributes().find("axes"); it != producer->Attributes().end()) {
            if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INTS) {
                return finish(false);
            }
            axes.assign(it->second.ints().begin(), it->second.ints().end());
        }
        if ((!scalar || !axes.empty()) && (axes.size() != 1 || (axes[0] != 0 && axes[0] != -1))) {
            return finish(false);
        }
        return finish(EvalShapeData(input, graph, local, depth + 1, memo) && local.size() == 1);
    }
    return finish(false);
}

bool EvalShapeVector(const ::spacemit::framework::SpineTensor & tensor,
                     const ::spacemit::framework::SpineGraph &  graph,
                     std::vector<ShapeDimTerm> &                out,
                     int                                        depth,
                     ShapeEvalMemo *                            memo) {
    return tensor.Rank() == 1 && EvalShapeData(tensor, graph, out, depth, memo);
}
}  // namespace

// Resolve an ONNX Reshape whose second operand is derived from Shape/Slice/Concat
// into an equivalent static Reshape shape vector (using 0 to copy matching input dims).
// When allow_runtime_shape is true, also accepts valid shape-expression vectors whose
// dynamic elements cannot be statically mapped to input axes (leaving resolved_shape
// untouched for runtime shape inference).
bool ResolveShapeDerivedReshape(const ::spacemit::framework::SpineNode &  node,
                                const ::spacemit::framework::SpineGraph & graph,
                                std::vector<int64_t> *                    resolved_shape,
                                bool                                      allow_runtime_shape) {
    const auto & domain = node.OpDomain();
    if (node.OpType() != "Reshape" || (!domain.empty() && domain != "ai.onnx") || node.InputCount() != 2 ||
        !node.InputPtr(0) || !node.InputPtr(1) || node.OutputCount() != 1 || !node.OutputPtr(0) ||
        node.Input(1).Type() != ::spacemit::core::dtype::kInt64 || !node.Input(0).HasKnownRank()) {
        return false;
    }
    bool allowzero = false;
    if (const auto it = node.Attributes().find("allowzero"); it != node.Attributes().end()) {
        if (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT) {
            return false;
        }
        allowzero = it->second.i() != 0;
    }
    ShapeEvalMemo             memo;
    std::vector<ShapeDimTerm> terms;
    // Resolve the selected integers before any axis proof. SameResolvedDim
    // starts at depth zero and can otherwise change a later term via memo.dim.
    const auto                read_target = [&] {
        terms.clear();
        if (!EvalShapeVector(node.Input(1), graph, terms, 0, &memo) || terms.size() > ::common::DDim::kMaxRank) {
            return false;
        }
        for (auto & term : terms) {
            if (!term.source) {
                continue;
            }
            if (const auto value = ShapeInteger(term, graph, &memo)) {
                term = { true, *value };
            }
        }
        return true;
    };
    if (!memo.Evaluate(read_target)) {
        return false;
    }
    namespace expr = ::common::shape_expr;
    std::vector<int64_t> shape;
    const auto           integer = [](const ShapeDimTerm & term) {
        return term.is_const ? std::optional<int64_t>(term.value) : std::nullopt;
    };
    // Admission accepts either legal classification. Only producing a zero
    // marker or requiring a static target needs the axis equivalence proof.
    const bool prove_axes = resolved_shape || !allow_runtime_shape;
    const auto same_axis  = [&](const ShapeDimTerm & term, size_t axis) {
        return prove_axes && term.source && SameResolvedDim(term.source, term.axis, &node.Input(0), axis, graph, &memo);
    };
    const auto resolved = expr::ReshapeTarget(terms, node.Input(0).Rank(), allowzero, integer, same_axis, shape);
    if (resolved == expr::Resolution::kStatic && resolved_shape) {
        *resolved_shape = std::move(shape);
    }
    return resolved == expr::Resolution::kStatic || (allow_runtime_shape && resolved == expr::Resolution::kRuntime);
}

// Resolve an ONNX Slice (opset >= 10) whose starts/ends/axes/steps inputs are
// constant initializers or statically constant Shape-derived integer expressions.
bool ResolveShapeDerivedSlice(const ::spacemit::framework::SpineNode &  node,
                              const ::spacemit::framework::SpineGraph & graph,
                              std::vector<int64_t> *                    starts_out,
                              std::vector<int64_t> *                    ends_out,
                              std::vector<int64_t> *                    axes_out,
                              std::vector<int64_t> *                    steps_out) {
    const auto & domain = node.OpDomain();
    if (node.OpType() != "Slice" || (!domain.empty() && domain != "ai.onnx") || node.InputCount() < 3 ||
        node.InputCount() > 5 || !node.InputPtr(0) || !node.InputPtr(1) || !node.InputPtr(2) ||
        node.OutputCount() != 1 || !node.OutputPtr(0) || !node.Input(0).HasKnownRank() ||
        !node.Output(0).HasKnownRank()) {
        return false;
    }
    ShapeEvalMemo memo;
    const auto eval_const_vec = [&](const ::spacemit::framework::SpineTensor & tensor, std::vector<int64_t> * values) {
        std::vector<ShapeDimTerm> terms;
        if (!EvalShapeVector(tensor, graph, terms, 0, &memo)) {
            return false;
        }
        values->clear();
        values->reserve(terms.size());
        for (const auto & t : terms) {
            const auto value = ShapeInteger(t, graph, &memo);
            if (!value) {
                return false;
            }
            values->push_back(*value);
        }
        return true;
    };
    std::vector<int64_t> starts, ends, axes, steps;
    const bool           has_axes  = node.InputCount() > 3 && node.InputPtr(3) && node.Input(3).Exists();
    const bool           has_steps = node.InputCount() > 4 && node.InputPtr(4) && node.Input(4).Exists();
    if (!memo.Evaluate([&] {
            return eval_const_vec(node.Input(1), &starts) && eval_const_vec(node.Input(2), &ends) &&
                   (!has_axes || eval_const_vec(node.Input(3), &axes)) &&
                   (!has_steps || eval_const_vec(node.Input(4), &steps));
        })) {
        return false;
    }
    if (!has_axes) {
        axes.resize(starts.size());
        std::iota(axes.begin(), axes.end(), int64_t{ 0 });
    }
    if (!has_steps) {
        steps.assign(starts.size(), 1);
    }
    if (starts.size() != ends.size() || axes.size() != starts.size() || steps.size() != starts.size()) {
        return false;
    }
    const auto data_shape = node.Input(0).Dim();
    const auto declared   = node.Output(0).Dim();
    if (data_shape.size() != declared.size()) {
        return false;
    }
    auto                        output = data_shape;
    std::unordered_set<int64_t> seen;
    const auto                  rank = static_cast<int64_t>(data_shape.size());
    for (size_t i = 0; i < axes.size(); ++i) {
        int64_t axis = axes[i];
        if (axis < 0) {
            axis += rank;
        }
        if (axis < 0 || axis >= rank || !seen.insert(axis).second || steps[i] == 0) {
            return false;
        }
        if (data_shape[static_cast<size_t>(axis)] >= 0) {
            const auto range =
                ::common::NormalizeSliceRange(data_shape[static_cast<size_t>(axis)], starts[i], ends[i], steps[i]);
            output[static_cast<size_t>(axis)] = range.size;
        } else {
            output[static_cast<size_t>(axis)] = -1;
        }
    }
    for (size_t d = 0; d < output.size(); ++d) {
        if (output[d] >= 0 && declared[d] >= 0 && output[d] != declared[d]) {
            return false;
        }
    }
    if (starts_out) {
        *starts_out = std::move(starts);
    }
    if (ends_out) {
        *ends_out = std::move(ends);
    }
    if (axes_out) {
        *axes_out = std::move(axes);
    }
    if (steps_out) {
        *steps_out = std::move(steps);
    }
    return true;
}

}  // namespace onnxruntime::spacemit
