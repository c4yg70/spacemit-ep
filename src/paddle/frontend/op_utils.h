// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "framework/spine_graph.h"
#include "paddle/common/conv_transpose_geometry.h"
#include "paddle/common/deform_conv_geometry.h"
#include "paddle/phi_meta/common/scalar.h"

#include <cstdint>
#include <string>
#include <vector>

// Shared ONNX contracts for capability checks and PIR import. Backend policy
// stays at the call site. A resolver may also return normalized attributes.
namespace onnxruntime::spacemit {

// Tensor metadata
DLDataType DTypeForCapability(const ::spacemit::framework::SpineTensor & tensor);
bool MatchesLogicalShape(const ::spacemit::framework::SpineTensor & tensor, const std::vector<int64_t> & expected);

// Normalization
bool    IsExtendedNormalization(const std::string & op);
int64_t NormalizationChannelAxis(const ::spacemit::framework::SpineNode & node);
int64_t BatchNormChannelAxis(const ::spacemit::framework::SpineNode & node);
bool    SupportsBatchNormalization(const ::spacemit::framework::SpineNode & node);
bool    SupportsExtendedNormalization(const ::spacemit::framework::SpineNode & node);

// Quantization and transposed convolution

struct QdqFormat {
    enum class Storage { kSigned8OrConstantI32, kByteOrWideToF32 };
    Storage storage;
    bool    fp16_scale;
    bool    explicit_division;
    bool    runtime_dequantize;
};

inline constexpr QdqFormat kTileQdqFormat{ QdqFormat::Storage::kSigned8OrConstantI32, false, false, false };
inline constexpr QdqFormat kDefaultQdqFormat{ QdqFormat::Storage::kByteOrWideToF32, true, true, true };

int  QuantizeDivisionDtype(const ::spacemit::framework::SpineNode & op);
bool SupportsQdqAttributes(const ::spacemit::framework::SpineNode & op);
bool SupportsQdq(const ::spacemit::framework::SpineNode & op, QdqFormat format);
bool ResolveConvTranspose(const ::spacemit::framework::SpineNode &  op,
                          ::common::ConvTransposeGeometry *         resolved                = nullptr,
                          const ::spacemit::framework::SpineGraph * graph                   = nullptr,
                          bool                                      allow_half_weight_scale = false,
                          bool                                      allow_dynamic           = false);

// Views, gathering and rotary embedding
bool ResolveFlatten(const ::spacemit::framework::SpineNode & node,
                    int64_t *                                normalized_axis = nullptr,
                    int64_t *                                input_rank      = nullptr);
bool ResolveShapeView(const ::spacemit::framework::SpineNode & op);
bool ResolveGather(const ::spacemit::framework::SpineNode & node,
                   int64_t *                                normalized_axis = nullptr,
                   bool                                     allow_dynamic   = false);
bool ResolveGatherElements(const ::spacemit::framework::SpineNode & node,
                           int64_t *                                normalized_axis = nullptr,
                           bool                                     allow_dynamic   = false);
bool ResolveRotaryEmbedding(const ::spacemit::framework::SpineNode & node);

// Reductions and softmax

struct ReductionConfig {
    std::vector<int64_t> axes, output_shape;
    bool                 keepdims{ true }, noop{ false };
};

struct ArgReductionConfig {
    int64_t axis{ 0 };
    bool    keepdims{ true }, select_last_index{ false };
};

bool ResolveReduction(const ::spacemit::framework::SpineNode &  node,
                      ReductionConfig *                         config       = nullptr,
                      const ::spacemit::framework::SpineGraph * graph        = nullptr,
                      const std::vector<int64_t> *              axes_payload = nullptr);
bool ResolveArgReduction(const ::spacemit::framework::SpineNode & node, ArgReductionConfig * config = nullptr);
bool ResolveSoftmaxAxis(const ::spacemit::framework::SpineNode & node, int64_t * axis = nullptr);

// Dynamic quantization
bool ResolveDynamicQuantizeLinear(const ::spacemit::framework::SpineNode & node);
bool ResolveDynamicQuantizeMatMul(const ::spacemit::framework::SpineNode & node);
bool SupportsDefaultDynamicQuantizeMatMul(const ::spacemit::framework::SpineNode & node);

// Static ReduceMean and DepthToSpace

struct ReduceMeanConfig {
    std::vector<int64_t> axes;
    bool                 keepdims{ true };
    bool                 noop{ false };
};

struct DepthToSpaceConfig {
    int64_t     blocksize{ 0 };
    std::string mode{ "DCR" };
    std::string data_format;
};

bool ResolveReduceMean(const ::spacemit::framework::SpineNode & node, ReduceMeanConfig * config = nullptr);
bool ResolveDepthToSpace(const ::spacemit::framework::NodeAttributes & attrs,
                         const std::string &                           domain,
                         const std::vector<int64_t> &                  input,
                         const std::vector<int64_t> &                  output,
                         int64_t                                       element_bytes,
                         DepthToSpaceConfig *                          config);
bool ResolveDepthToSpace(const ::spacemit::framework::SpineNode & node, DepthToSpaceConfig * config = nullptr);

// Elementwise operators
bool ResolveGlu(const ::spacemit::framework::SpineNode & node);
bool ResolveRound(const ::spacemit::framework::SpineNode & node);
bool ResolveSign(const ::spacemit::framework::SpineNode & node);
bool ResolveMish(const ::spacemit::framework::SpineNode & node);
bool ResolveShrink(const ::spacemit::framework::SpineNode & node,
                   float *                                  bias  = nullptr,
                   float *                                  lambd = nullptr);
bool ResolveThresholdedRelu(const ::spacemit::framework::SpineNode & node, float * alpha = nullptr);
bool ResolveExpm1(const ::spacemit::framework::SpineNode & node);
bool ResolveLog1p(const ::spacemit::framework::SpineNode & node);
bool IsNaryElementwiseOp(const std::string & op_type);
bool ResolveNaryElementwise(const ::spacemit::framework::SpineNode & node);
bool ResolveMod(const ::spacemit::framework::SpineNode & node, int64_t * fmod = nullptr);
bool ResolveBitShift(const ::spacemit::framework::SpineNode & node, std::string * direction = nullptr);
bool IsBitwiseOp(const std::string & op_type);
bool ResolveBitwise(const ::spacemit::framework::SpineNode & node);
bool IsCompareOp(const std::string & op_type);
bool ResolveCompare(const ::spacemit::framework::SpineNode & node);
bool IsLogicalOp(const std::string & op_type);
bool ResolveLogical(const ::spacemit::framework::SpineNode & node);
bool ResolveWhere(const ::spacemit::framework::SpineNode & node);

bool ResolveDeformConv(const ::spacemit::framework::SpineNode & node,
                       const ::spacemit::framework::SpineGraph & graph,
                       ::common::DeformConvGeometry * geometry = nullptr);

// GridSample

struct GridSampleConfig {
    std::string mode{ "bilinear" };
    bool        align_corners{ false };
    bool        channels_last{ false };
};

bool ResolveGridSample(const ::spacemit::framework::SpineNode & node,
                       GridSampleConfig *                       config         = nullptr,
                       bool                                     require_static = false);

// ConstantOfShape

struct ConstantOfShapeConfig {
    std::vector<int64_t> shape;
    DLDataType           dtype{ ::spacemit::core::dtype::kFloat32 };
    ::phi::Scalar        value{ 0.0f };
};

bool DecodeConstantOfShapeValue(const ONNX_NAMESPACE::TensorProto & tensor,
                                DLDataType *                        out_dtype,
                                ::phi::Scalar *                     out_value);
bool ResolveConstantOfShape(const ::spacemit::framework::SpineNode &  node,
                            const ::spacemit::framework::SpineGraph & graph,
                            ConstantOfShapeConfig *                   config                  = nullptr,
                            bool                                      require_static_positive = false);

// LSTM
bool IsLstmSource(const ::spacemit::framework::SpineNode & node);
bool ResolveDefaultLstm(const ::spacemit::framework::SpineNode & node, const ::spacemit::framework::SpineGraph & graph);
bool CanDecodeLstmRecurrentWeightAsFp16(const ::spacemit::framework::SpineNode &  node,
                                        const ::spacemit::framework::SpineGraph & graph);

// YoloDecode
bool IsYoloDecodeSource(const ::spacemit::framework::SpineNode & node);
bool ResolveYoloDecode(const ::spacemit::framework::SpineNode & node);

// Tensor movement and shape operations

struct PadConfig {
    std::vector<int64_t>                paddings;
    std::string                         mode  = "constant";
    const ONNX_NAMESPACE::TensorProto * value = nullptr;
};

bool ResolvePad(const ::spacemit::framework::SpineNode &  node,
                const ::spacemit::framework::SpineGraph & graph,
                PadConfig *                               config = nullptr);
bool ResolveTile(const ::spacemit::framework::SpineNode &  node,
                 const ::spacemit::framework::SpineGraph & graph,
                 std::vector<int64_t> *                    config = nullptr);
bool ResolveShape(const ::spacemit::framework::SpineNode & node,
                  int64_t *                                start_out = nullptr,
                  int64_t *                                end_out   = nullptr);
bool ResolveShapeDerivedReshape(const ::spacemit::framework::SpineNode &  node,
                                const ::spacemit::framework::SpineGraph & graph,
                                std::vector<int64_t> *                    resolved_shape      = nullptr,
                                bool                                      allow_runtime_shape = false);
bool ResolveShapeDerivedSlice(const ::spacemit::framework::SpineNode &  node,
                              const ::spacemit::framework::SpineGraph & graph,
                              std::vector<int64_t> *                    starts_out = nullptr,
                              std::vector<int64_t> *                    ends_out   = nullptr,
                              std::vector<int64_t> *                    axes_out   = nullptr,
                              std::vector<int64_t> *                    steps_out  = nullptr);

}  // namespace onnxruntime::spacemit
