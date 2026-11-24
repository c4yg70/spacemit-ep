// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Preset model builders for compiler tests. Each function returns an in-memory
// SpineGraph of a canonical model block (ResNet bottleneck, MobileNetV2
// inverted residual, EfficientNet-B0 MBConv) in one of three precisions:
// f32, f16, or QDQ-int8. Activations use NHWC layout ({N,H,W,C}); conv weights
// keep ONNX's {C_out, C_in/group, kh, kw} and conv/pool nodes carry
// `data_format=NHWC`. Layout-adapter fixtures explicitly declare NCHW inputs.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "framework/spine_graph.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

/// Precision of a preset model. kQdqInt8 uses QuantizeLinear/DequantizeLinear
/// around conv weights and activations (per-channel weight scales), the same
/// pattern PPQ emits in the quantized modelzoo models.
enum class ModelPrecision {
    kF32,
    kF16,
    kQdqInt8,
};

/// Deterministic typed payloads for the QDQ topology fixtures: positive f32
/// scales, symmetric i8 weights, nonzero i8 activation zero points, and
/// real-domain f32 biases. The graph keeps metadata only; callers pass this
/// map to SpineGraphImporter::Import. These are synthetic compiler fixtures,
/// not calibrated model weights or a numerical reference for the float model.
std::unordered_map<std::string, std::vector<uint8_t>> BuildQdqModelInitializerData(
    const ::spacemit::framework::SpineGraph & graph);

/// Physical batch-swap materialization used by cross-image feature matching.
/// The input boundary is the completed producer buffer; the output is its
/// indexed copy. Caller supplies int64 initializer "indices" with values [1,0].
std::unique_ptr<::spacemit::framework::SpineGraph> BuildBatchSwapGather(const SpineDims & shape);

/// ResNet pooled projection bottleneck, shared by all precisions:
///   [1,112,112,64] -> MaxPool3x3/s2/p1 -> [1,56,56,64]
///   main: Conv1x1 -> Relu -> Conv3x3 -> Relu -> Conv1x1 (64/64/256 channels)
///   skip: Conv1x1 (64 -> 256) from the pooled feature
///   Add(main,skip) -> Relu -> one [1,56,56,256] output.
/// QDQ wraps Pool/Conv/Add outputs without explicit Relu; synthetic signed
/// encodings do not imply numerical equivalence to the float activations.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetBlock(ModelPrecision precision);

/// NHWC Conv with symbolic input height; output height is H - 2.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildSymbolicConvHeight();

/// Add with a symbolic batch and a rank-one channel broadcast.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildSymbolicBroadcastBatch();

/// DQ with rank-zero scale/zero-point parameters. Constant data is hoisted to
/// module_init; runtime data stays in Forward. Empty data shape deliberately
/// exercises the existing unsupported scalar graph DATA/output boundary.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildScalarEncodedDequantize(const SpineDims & shape,
                                                                                bool              constant_data);

/// Rank-zero constant DQ becomes an init-owned Clip minimum. The runtime DATA
/// and graph output keep the supported rank-two [9,13] domain.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildPreparedScalarClip();

/// Real-valued Conv with per-channel dequantized weights. The runtime-weight
/// variant and i32 storage exercise the init preparation boundary.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildDequantizedWeightConv(DLDataType storage,
                                                                              DLDataType real,
                                                                              bool       runtime_weight        = false,
                                                                              bool       mismatched_zero_point = false);

/// ResNet50 head: the NCHW -> NHWC transpose (perm [0,2,3,1]), the stem
///   (Conv7x7(stride 2) -> Relu -> MaxPool3x3(stride 2)), and the first
///   bottleneck block with its 1x1 downsample shortcut
///   (Conv1x1 -> Relu -> Conv3x3 -> Relu -> Conv1x1, shortcut Conv1x1,
///    Add -> Relu).
std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetHead(ModelPrecision precision);

/// Complete Conv7x7/s2/p3 -> MaxPool3x3/s2/p1 stem with one f32 NCHW input.
/// F16 uses input Cast -> Transpose -> Conv -> Relu -> Pool; F32 omits Cast.
/// QDQ uses input QDQ -> Transpose -> QDQ -> Conv -> QDQ -> Pool -> Q and
/// returns native i8 NHWC. Bias is prepared real-domain f32 in QDQ mode.
/// All shapes are derived from positive nchw_shape dimensions/output_channels.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildConvPoolStem(ModelPrecision    precision,
                                                                     const SpineDims & nchw_shape,
                                                                     int64_t           output_channels);

/// Preserve an explicit real Clip between a quantized convolution and Q.
/// Exported mobile models can contain these bounds despite signed encodings.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildClippedConv(ModelPrecision    precision,
                                                                    const SpineDims & input_shape,
                                                                    int64_t           output_channels,
                                                                    bool              depthwise);

/// Two-batch NHWC 1x1 convolution with independent trailing padding axes.
/// Keeps explicit bias so image-invalid taps still require valid output writes.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildTrailingPaddedPointwiseConv(ModelPrecision precision,
                                                                                    bool           pad_bottom,
                                                                                    bool           pad_right);

/// One grouped Conv and nothing else: NHWC [N,H,W,IC] -> Conv -> [N,OH,OW,OC],
/// with group g owning output channels [g*OCg, (g+1)*OCg) and reading input
/// channels [g*ICg, (g+1)*ICg). The per-group channel counts are deliberately
/// small, so the packed weight's per-group tail is padded and the group-local
/// block index differs from the global `c/nb`.
struct GroupedConvSpec {
    int64_t groups{ 2 };
    int64_t group_input_channels{ 3 };
    int64_t group_output_channels{ 4 };
    int64_t kernel{ 3 };
    int64_t stride{ 1 };
    int64_t pad{ 1 };
    int64_t height{ 5 };
    int64_t width{ 5 };
    int64_t batch{ 2 };
    bool    runtime_bias{ false };
};

/// The ONNX filter keeps its [OC, IC/group, kh, kw] shape; the fixture names the
/// weight "w" and the bias "bias" so a caller can pin both.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildGroupedConv(ModelPrecision          precision,
                                                                    const GroupedConvSpec & spec);

// NHWC activations and native ONNX IOHW weights. Non-square geometry and
// per-group tails are explicit so transpose-convolution tests exercise the
// inverse spatial mapping independently of ordinary convolution fixtures.
struct ConvTransposeSpec {
    int64_t              batch{ 2 }, height{ 3 }, width{ 5 };
    int64_t              groups{ 2 }, input_channels_per_group{ 3 }, output_channels_per_group{ 5 };
    std::vector<int64_t> kernel{ 3, 3 }, strides{ 3, 3 }, dilations{ 1, 1 };
    std::vector<int64_t> pads{ 0, 0, 0, 0 }, output_padding{ 0, 0 };
    SpineDims            output_shape;
    std::string          auto_pad{ "NOTSET" };
    std::string          activation;
    std::vector<float>   activation_params;
    bool                 bias{ true }, runtime_bias{ false }, runtime_weight{ false };
};

// Independent input/tap scatter reference; rounds each full-IC dot to the
// requested dtype before FP32 overlap and final bias/activation.
std::vector<float> ConvTransposeScatterReference(const ConvTransposeSpec &  spec,
                                                 const SpineDims &          shape,
                                                 ModelPrecision             precision,
                                                 const std::vector<float> & input,
                                                 const std::vector<float> & weight,
                                                 const std::vector<float> & bias);

// kQdqInt8 keeps floating IO with explicit activation/output QDQ and IOHW
// weight DQ along axis -3 (output channel within each group).
std::unique_ptr<::spacemit::framework::SpineGraph> BuildConvTranspose(ModelPrecision            precision,
                                                                      const ConvTransposeSpec & spec);

/// The plain-arithmetic oracle for BuildGroupedConv, written from the grouped
/// contract (never from the lowering): each output channel reads ONLY its own
/// group's input channels and its own group's filter slice.
std::vector<float> GroupedConvOracle(const GroupedConvSpec &    spec,
                                     const std::vector<float> & input,
                                     const std::vector<float> & weights,
                                     const std::vector<float> & bias);

/// DepthToSpace keeps the source ONNX domain explicit; an empty mode tests DCR's default.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildDepthToSpace(DLDataType          dtype,
                                                                     int64_t             blocksize,
                                                                     const std::string & mode,
                                                                     bool                nhwc);

/// Resize cases. The geometry and ONNX attributes live in DescribeResizeCase
/// so the builder and any numerical oracle read one table.
/// The three unsupported variants are capability negatives: TileCompiler must
/// decline them instead of claiming the operator.
enum class ResizeCase {
    kLinearHalfPixel,
    kNearestAsymmetric,
    kUnsupportedInterpolation,
    kUnsupportedCoordinate,
    kUnsupportedNearest,
};

struct ResizeSpec {
    int64_t      h_scale;
    int64_t      w_scale;
    const char * mode;
    const char * coordinate_mode;
    const char * nearest_mode;
    SpineDims    input_shape;
};

const ResizeSpec & DescribeResizeCase(ResizeCase scenario);

/// NHWC single Resize with constant ONNX scales [1, h_scale, w_scale, 1].
/// QDQ wraps the input in Q/DQ and quantizes the resized image to native s8,
/// matching the static integer upsampling the Tile backend advertises.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildResizeSingleOp(ModelPrecision precision, ResizeCase scenario);

/// A singleton-channel NCHW view becomes NHWC before Resize and joins an NHWC skip.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildResizeLayoutAdapterBlock();

/// Default stem geometry: NCHW [1,3,224,224] -> NHWC [1,56,56,64].
std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetStem(ModelPrecision precision);

/// QDQ-only deterministic payload provider, explicitly selected by the caller.
/// Reuses BuildQdqModelInitializerData, with conv_zp/pool_zp set to -128.
/// Input encoding clones x_scale/x_zp and transposed_scale/transposed_zp match;
/// Conv/Pool encodings also match. Real runs override all twelve initializers.
/// Rejects float stems; they retain the runner's ordinary typed payloads.
std::unordered_map<std::string, std::vector<uint8_t>> BuildConvPoolStemInitializerData(
    const ::spacemit::framework::SpineGraph & graph);

/// Quantized input-layout/head variants exercise the backend-owned expansion
/// contract. All share NCHW -> NHWC -> Conv s2 p1 with signed i8 QDQ;
/// the implicit non-square kernel variant uses 3x5 instead of 3x3.
enum class QdqInputTransposeCase {
    kQuantizedInput,
    kFloatInput,
    kSideConsumer,
    kIntermediateOutput,
    kQuantizedBias,
    kImplicitBiasZeroPoint,
    kImplicitPerTensorBiasZeroPoint,
    kRuntimeBias,
    kImplicitSquareKernel,
    kImplicitNonSquareKernel,
    kActivationClip,
    kActivationEmpty,
    kActivationNone,
    kActivationMalformed,
    kPreMinmaxParams,
};
std::unique_ptr<::spacemit::framework::SpineGraph> BuildQdqInputTransposeHead(QdqInputTransposeCase variant);

/// int8 Transpose[0,2,3,1] + Conv head with an explicit square kernel and
/// paddings: the shape the expanded-convolution specialization targets.
/// `channels` is the pre-move channel count (the conv's input channels).
std::unique_ptr<::spacemit::framework::SpineGraph> BuildExpandHead(int64_t                  kernel,
                                                                   int64_t                  channels,
                                                                   const std::vector<int> & pads);

/// QDQ binary arithmetic with equal vectors or a different scalar on each row.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildQdqBinaryBlock(const std::string & operation,
                                                                       bool                broadcast_last_axis = false,
                                                                       bool                scalar_left         = false);

/// Residual Add reads a split section shared with concat. Parameterized geometry
/// exercises physical section pitches independently of convolution arithmetic.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildQdqResidualSections(int64_t rows,
                                                                            int64_t channels,
                                                                            bool    live_producer = false);

/// ResNet50 stage-2 boundary bottleneck (layer2.0), entered through an
///   add+relu of two 256x56x56 inputs:
///   Add -> Relu
///     -> [Conv1x1 -> Relu -> Conv3x3(stride 2) -> Relu -> Conv1x1]  (lhs)
///     -> [Conv1x1(stride 2)]                                        (rhs)
///     -> Add -> Relu   (256 -> 512, 56x56 -> 28x28)
std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetMidS2(ModelPrecision precision);
std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetLayer2Identity(ModelPrecision precision);

/// Pool cases. Window geometry and the global/divisor flags live in
/// DescribePoolCase, so the builder and every numerical oracle read one table.
/// kDdrMax/kDdrAvg/kDdrLineBuffer put the window operation directly on a graph
/// input (a DDR boundary tensor), which is what selects the circular row-buffer
/// staging and the ring-slot column addressing.
enum class PoolCase {
    kMaxWindow,      // [2,5,7,65]      MaxPool k3s2p1
    kAvgExcludePad,  // [2,5,7,65]      AveragePool k3s2p1, count_include_pad=0
    kAvgIncludePad,  // [2,5,7,65]      AveragePool k3s2p1, count_include_pad=1
    kGlobalMax,      // [2,5,7,65]      full spatial reduction
    kDdrMax,         // [1,112,112,64]  MaxPool k3s2p1 on a graph input
    kDdrAvg,         // [1,112,112,64]  AveragePool k3s2p1 on a graph input
    kDdrLineBuffer,  // [1,17,20,32]    MaxPool k3s1p1, window start lands on padding
};

struct PoolSpec {
    bool      global;
    bool      average;
    bool      count_include_pad;
    int64_t   kernel;
    int64_t   stride;
    int64_t   pad;
    SpineDims input_shape;
};

const PoolSpec & DescribePoolCase(PoolCase scenario);

/// One NHWC pool. QDQ wraps the input in Q/DQ and quantizes the pool result to
/// native s8, saturating at the encoding's bounds.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildPoolBlock(ModelPrecision precision, PoolCase scenario);

/// Channel-wise pool followed by DW3x3s1p1, with 385 channels to expose a
/// final one-channel tile. The pool remains an intermediate after QDQ fusion.
std::unique_ptr<::spacemit::framework::SpineGraph>    BuildPoolChannelTail(ModelPrecision precision,
                                                                           bool           global,
                                                                           bool           average);
/// Identity depthwise weights and dyadic encodings keep pool errors observable.
std::unordered_map<std::string, std::vector<uint8_t>> BuildPoolChannelTailInitializerData(
    const ::spacemit::framework::SpineGraph & graph);

/// ResNet classifier tail:
///   GlobalAveragePool -> Flatten -> Gemm(transB=1, bias)
std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetTail(ModelPrecision precision);

/// Global average pool followed by a 1x1 Conv classifier. Configurable logical
/// output channels exercise channel padding independently of the tile width.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildConvClassifier(ModelPrecision precision,
                                                                       int64_t        output_channels);

/// Constant preparation results must be copied to every caller output on each
/// invocation, including aliases exposed by identity-view elimination.
enum class PreparedOutputCase { kCastOnly, kMixed, kDirectInitializer, kDuplicateAlias };
std::unique_ptr<::spacemit::framework::SpineGraph> BuildPreparedOutputCase(PreparedOutputCase variant,
                                                                           DLDataType         output_type,
                                                                           const SpineDims &  shape);

/// A constant per-axis i8 DQ exported as a real output. Its rank-three tensor
/// supports positive/negative axes and requires complete init coordinates.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildPreparedDequantize(DLDataType real_type, int64_t axis);

/// Residual Add -> channel expansion -> Swish -> depthwise Conv -> Swish.
/// Output-channel tiling must not shift the complete input-channel Add window.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildResidualExpandDepthwise(DLDataType        dtype,
                                                                                const SpineDims & input_shape,
                                                                                int               expanded_channels,
                                                                                int               kernel,
                                                                                int               stride);

/// Split/branch/concat graph:
///   Conv -> Relu -> Split(3) -> Conv branches -> Sigmoid/Conv/Conv
///     -> Concat -> Conv
/// QDQ uses the same geometry and branches, without the float model's Relu.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildConcatSplitBlock(ModelPrecision precision);

/// NHWC Fire expansion with an upstream squeeze and a downstream squeeze.
/// Defaults reproduce SqueezeNet1.0 Fire2 -> Fire3 squeeze geometry.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildFireConcatConsumer(ModelPrecision precision,
                                                                           int64_t        spatial        = 55,
                                                                           int64_t        left_channels  = 64,
                                                                           int64_t        right_channels = 64);

/// Three native i8 NCW inputs x0/x1/x2 -> independent per-tensor DQ ->
/// axis-2 Concat, with f32 output [batch,channels,sum(widths)]. Initializers
/// are scale0/1/2 (f32[1]) and zp0/1/2 (i8[1]); payloads remain caller-owned.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildNativeDequantizeConcat(int64_t                      batch,
                                                                               int64_t                      channels,
                                                                               const std::vector<int64_t> & widths);

/// Native i8 transpose with no QDQ, reshape, or initializer: x -> out.
/// The caller supplies the logical shape and permutation; output dimensions
/// follow that permutation, including batch and channel tails.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildNativeSingleAxisTranspose(const SpineDims &            shape,
                                                                                  const std::vector<int64_t> & perm);

/// Native i8 NHWC -> Swish -> Conv3x3/s2/p1 -> Swish -> Conv1x1/s1/p0
/// -> Swish -> native i8. Each complete activation/conv has its own encoding;
/// Sigmoid/Mul has no internal QDQ. Both convolutions have real f32 biases
/// and per-output-channel quantized weights. No intermediate escapes, so the
/// pointwise convolution retains its real in-group feature producer.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildQuantizedSpatialPointwiseChain(const SpineDims & nhwc_shape,
                                                                                       int64_t output_channels);

/// Two native-i8 NHWC Conv3x3/s1/p1 layers with per-channel quantized
/// weights and f32 biases. Optionally export the first i8 output to exercise
/// halo ownership at a caller-visible boundary.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildQuantizedSpatialConvChain(const SpineDims & nhwc_shape,
                                                                                  bool export_intermediate = false);

/// YOLOv8 stem and first C2f block, followed by the next downsample/projection.
/// Input is f32 NCHW [1,3,640,640]; fp16 casts before the NHWC transpose.
/// Split(16,16) -> two Conv/Swish -> Add(second split) ->
/// Concat(first split, second split, residual) preserves all three consumers.
/// Output is NHWC [1,80,80,64]. QDQ uses signed i8 activations/weights.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildYoloV8Block(ModelPrecision precision);

/// YOLOv8 box decoding with rank-2 stride constants broadcasting over rank-3 data.
// Spatial residual used to price halo recomputation against feature traffic.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildSoftmaxSingleOp(ModelPrecision    precision,
                                                                        const SpineDims & shape,
                                                                        int               axis);

std::unique_ptr<::spacemit::framework::SpineGraph> BuildConvSwishResidual(ModelPrecision precision,
                                                                          int            spatial             = 80,
                                                                          int            channels            = 32,
                                                                          bool           export_intermediate = false);
/// Complete DFL decode between ordinary Mul/Add, with N=2 and F=7 worker tails.
/// Structural and real initializer payloads are supplied by the caller.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildYoloDecodeBlock(ModelPrecision precision,
                                                                        bool           concat_input = false);

/// The integer operands both decode fixtures carry as initializers: split
/// sections, reshape shapes and slice bounds. The importer cannot build those
/// ops without their values, so every caller passes this map (merging its own
/// payloads over it) rather than re-deriving the fixture's constants.
std::unordered_map<std::string, std::vector<uint8_t>> BuildYoloDecodeShapeData();

/// The same DFL decode behind the layout the EP's NHWC transform leaves: each
/// branch is a rank-four NHWC tensor that restores NCHW with a transpose before
/// the reshape flattening its spatial axes, and the branches join on the
/// decoder's position axis. `branches == 1` omits the concat entirely.
/// kQdqInt8 puts a native i8 dequantization between each branch and the join,
/// which is the quantized model's shape; the decode itself stays float.
/// `per_axis_scale` quantizes the joined branch per channel instead of per
/// tensor, which is what the layout rewrite must refuse.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildYoloDecodeTransposeBlock(ModelPrecision precision,
                                                                                 int64_t        branches,
                                                                                 bool           per_axis_scale = false);

std::unique_ptr<::spacemit::framework::SpineGraph> BuildYoloV8Decode();

/// SPPF window kernel: one NHWC k5s1p2 MaxPool on [1,20,20,128].
std::unique_ptr<::spacemit::framework::SpineGraph> BuildYoloV8SppfPool(DLDataType dtype);

/// YOLOv8 detection-head Split [144] -> [64,80], reshape and bias-free projection.
/// Sections use either an ONNX attribute or an initializer operand.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildYoloV8DetectionSplit(bool sections_operand);

/// MobileNetV2 inverted-residual block (identity shortcut, expansion t=6):
///   Conv1x1 -> Clip(relu6) -> DepthwiseConv3x3 -> Clip(relu6) -> Conv1x1 -> Add(skip)
std::unique_ptr<::spacemit::framework::SpineGraph> BuildMobileNetBlock(ModelPrecision precision);
// The same block at an explicit square plane size (the default 14x14 is the
// historical synthetic shape the numeric tests pin; larger planes exercise
// multi-tile schedules).
std::unique_ptr<::spacemit::framework::SpineGraph> BuildMobileNetBlockSized(ModelPrecision precision, int64_t spatial);

/// Production-shape MobileNetV2 depthwise convs in ISOLATION: the stage
/// block's conv_dw taken out of its expand/clip/project context, so the e2e
/// bench can attribute a stage regression to the dwconv op itself. 3x3 SAME
/// padding, groups == C, NHWC. Seven distinct shapes (stage7's dwconv equals
/// stage6's, so it is not repeated); kQdqInt8 is unsupported, same as the
/// stage family.
/// Parameterized isolated DW fixture for channel blocking and tail coverage.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildMobileNetV2DwConvSized(ModelPrecision precision,
                                                                               int64_t        spatial,
                                                                               int64_t        channels);

/// EfficientNet-B0 MBConv block with squeeze-and-excitation (identity shortcut):
///   Conv1x1 -> Swish -> DepthwiseConv3x3 -> Swish
///     -> [GlobalAveragePool -> Conv -> Swish -> Conv -> Sigmoid -> Mul]
///     -> Conv1x1 -> Add(skip)
/// QDQ-only variants of the block, as exported by full models:
/// kIndependentQdqParameters gives every activation its own equal Q/DQ
/// initializer, kDuplicatedFeatureDq additionally duplicates a feature DQ
/// branch the way EnsureUniqueDQForNodeUnit does, and kRuntimeBias promotes all
/// five f32 biases to real runtime inputs (dense, depthwise and both SE
/// dependencies). Float precisions support kBaseline only.
enum class EfficientNetBlockCase {
    kBaseline,
    kIndependentQdqParameters,
    kDuplicatedFeatureDq,
    kRuntimeBias,
};
/// Baseline block. Kept as a one-argument entry point so the ModelBuilder
/// function-pointer tables and their `build == BuildX` checks keep working.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildEfficientNetBlock(ModelPrecision precision);
/// The QDQ-only encoding/bias variants; kBaseline is invalid here.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildEfficientNetBlockQdqVariant(EfficientNetBlockCase scenario);
/// Standalone retained mean, including the Q/DQ boundaries used by quantized SE.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildMeanBlock(ModelPrecision               precision,
                                                                  const SpineDims &            shape,
                                                                  const std::vector<int64_t> & axes);

/// Floating SE with independently chosen activations and spatial ReduceMean.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildSeActivationBlock(ModelPrecision      precision,
                                                                          const std::string & activation0,
                                                                          const std::string & activation1,
                                                                          bool                spatial_mean = true);
/// Batched NHWC SE gating feeds a spatial depthwise consumer. Supports all
/// precisions; tests can control attention and halo behavior through payloads.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildSeDepthwiseTransition(ModelPrecision    precision,
                                                                              const SpineDims & input_shape,
                                                                              int               kernel,
                                                                              int               stride);

/// Elementwise smoke block used to exercise CINN EmitC without depending on
/// optional convolution registrations:
///   Add -> Tanh -> Mul -> Sigmoid -> Sub
std::unique_ptr<::spacemit::framework::SpineGraph> BuildElementwiseBlock(ModelPrecision precision);

/// Independent rank-one f32 Divide branches feed 1x1 Conv biases, so axis-role
/// propagation marks their unequal lengths as channels, not spatial planes.
/// Retain each Conv output and concatenate them to connect one backend region.
/// With a zero feature, the outputs are the biases and their concatenation.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildIndependentPreparedBiasOutputs(
    const std::vector<int64_t> & lengths);

/// Connected Divide chain with two escaping bias outputs; optionally broadcast
/// the first scalar result into the second channel vector.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildConnectedPreparedBiasOutputs(bool broadcast);

/// Zero-copy view and metadata cases. Every case is a view chain plus one real
/// consumer that writes a graph output, so the view stays an intermediate
/// tensor exactly as it is inside a real model. Float-only: the QDQ view
/// regression is covered by BuildConcatSplitBlock's quantized Split/Concat.
enum class ViewCase {
    kSingleAxisTranspose,       // NHWC->NCHW [1,56,56,64], one axis move
    kAdjacentAxisTranspose,     // [2,3,5,7] perm [0,1,3,2], two outer axes kept
    kCopyOnlyPermute,           // byte-identical permute -> Reshape -> Gemm
    kStaticSliceAlias,          // rank-4 axis 1: the section stays an alias
    kStaticSliceMaterialized,   // rank-4 axis 2: incompatible pitch -> fixed output copy
    kSliceConcat,               // incompatible width pitch copied directly into concat
    kSliceConcatShared,         // a second reader keeps the materialization
    kStaticSliceExported,       // rank-4 axis 1, the section is a graph output: must be copied
    kReshapeMetadata,           // size-one permute + Reshape(i64 operand) -> Gemm
    kReshapeMetadataAttribute,  // the same Reshape written as an attribute
    kSplitConcat,               // internal Split -> Concat
    kSplitReshape,              // internal Split -> Reshape export
    kBatchGap,                  // Split on the batch axis
    kOutputConcat,              // two producers -> caller-owned Concat output
    kMixedOutputConcat,         // ... plus one producer exported on its own
};

// Internal producer section fixtures. The same description supplies Slice
// initializers and both structural and numerical tests.
enum class SectionViewCase {
    kSplit,
    kSlices,
    kMixed,
    kSideSlice,
    kRows,
    kPartial,
    kDuplicate,
    kSeparatedDuplicate,
    kReordered,
    kSpatialSide,
    kExportedRoot,
    kReshapeSide,
    kTanhReader,
    kSoftmaxReader,
    kSoftmaxInnerReader,
    kSoftmaxSingletonReader,
    kSoftmaxPrefixReader,
    kCompeting
};
std::unique_ptr<::spacemit::framework::SpineGraph> BuildViewBlock(ModelPrecision precision, SectionViewCase scenario);
std::unordered_map<std::string, std::vector<uint8_t>> BuildViewBlockInitializerData(ModelPrecision  precision,
                                                                                    SectionViewCase scenario);

/// Slice geometry, so the builder and a numerical oracle read one table.
struct ViewSpec {
    SpineDims shape;
    int       axis;
    int64_t   begin;
    int64_t   length;
};

const ViewSpec & DescribeViewCase(ViewCase scenario);

// Two independent spatial rotations. A live compute/export side reader must
// keep the first materialization; several copy readers may share its pieces.
enum class CopyCompositionCase {
    kRoll,
    kComputeSide,
    kExportSide,
    kCopyFanout,
    kExternalSource,
    kStepped,
    kMaterializedOutput
};
std::unordered_map<std::string, std::vector<uint8_t>> BuildCopyCompositionInitializerData(int64_t             width,
                                                                                          CopyCompositionCase scenario);
std::unique_ptr<::spacemit::framework::SpineGraph>    BuildCopyCompositionBlock(int64_t             height,
                                                                                int64_t             width,
                                                                                CopyCompositionCase scenario);

// Channel-shuffle pattern: Split -> [identity, Add] -> Concat -> Reshape(split) -> Transpose -> Reshape.
// Exercises mixed kernel+copy disjoint writers and split-axis segmented permute reads.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildMixedSplitPermuteBlock();

// 2D window-roll pattern: Add -> Roll(H) -> Roll(W) -> Reshape(6D) -> Transpose(0,1,3,2,4,5) -> Reshape(5D).
// Exercises chained multi-buffer split-axis interval decomposition and dead-buffer pruning.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildWindowRollPermuteBlock();

// 2D reverse window-roll pattern: Add -> Reshape(6D) -> Transpose(0,1,3,2,4,5) -> Reshape(4D)
// -> Roll(H) -> Roll(W) -> Reshape(3D) -> Add(residual).
// Exercises write-side segmented destination composition and dead-buffer pruning.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildReverseWindowRollPermuteBlock();

std::unique_ptr<::spacemit::framework::SpineGraph> BuildViewBlock(ModelPrecision precision, ViewCase scenario);

/// Deterministic i64 payloads for the cases that need them: the Slice
/// starts/ends/axes and the Reshape target shape. Pass to
/// SpineGraphImporter::Import.
std::unordered_map<std::string, std::vector<uint8_t>> BuildViewBlockInitializerData(
    const ::spacemit::framework::SpineGraph & graph);

// A concat with a graph-INPUT branch and a split whose first section is a graph
// OUTPUT: both edges bind a caller port, which bufferization can never fold onto
// an internal buffer. They are the two shapes the frontend external-port copy
// pass exists for.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildExternalPortConcatBlock(ModelPrecision precision);

// Exported scaled attention, with distinct batches and non-block-aligned dimensions.
// packed: [B,S,H*D], otherwise [B,H,S,D]. sequence_major models the
// singleton-batch exporter [S,1,H*D] with rank-three head intermediates and
// a rank-two [S,H*D] output consumed by the projection. This exporter form
// carries split/merge shapes as int64 initializer operands, with inferred -1.
// four_scales adds K * -0.75, V * 1.25 and scores * -0.5 to Q / 8;
// K scaling precedes its transpose for rank-four inputs and follows it when packed.
// exporter_views uses packed [B*S,H*D] ports, a static scalar-view chain, and
// K scaling between split-head reshape and transpose (requires four_scales).
std::unique_ptr<::spacemit::framework::SpineGraph>    BuildAttentionBlock(ModelPrecision precision,
                                                                          int64_t        batch,
                                                                          bool           packed,
                                                                          bool           sequence_major = false,
                                                                          bool           four_scales    = false,
                                                                          bool           exporter_views = false);
std::unordered_map<std::string, std::vector<uint8_t>> BuildAttentionInitializerData(ModelPrecision precision);

// 3D packed QKV projection ([B, S, C] -> MatMul -> [B, S, 3*C] -> Split(axis=2) -> Attention).
std::unique_ptr<::spacemit::framework::SpineGraph>    BuildPackedQkvAttentionBlock(ModelPrecision precision,
                                                                                   int64_t        batch = 1);
std::unordered_map<std::string, std::vector<uint8_t>> BuildPackedQkvAttentionInitializerData(ModelPrecision precision);

// Transposed attention with independently sized values; packed or headed sources.
// QDQ adds retained boundaries across the layout closure and independent decodings
// of a shared integer V, with an early positional restoration.
std::unique_ptr<::spacemit::framework::SpineGraph>    BuildAttentionValueWidthBlock(ModelPrecision precision,
                                                                                    int64_t        query_depth,
                                                                                    int64_t        value_depth,
                                                                                    bool           packed,
                                                                                    int64_t        spatial_rows    = 1,
                                                                                    int64_t        spatial_columns = 7);
std::unordered_map<std::string, std::vector<uint8_t>> BuildAttentionValueWidthInitializerData(ModelPrecision precision,
                                                                                              int64_t query_depth,
                                                                                              int64_t value_depth);

// Split BSHD inputs, transposed PV output, and a shared V residual branch.
std::unique_ptr<::spacemit::framework::SpineGraph>    BuildTransposedAttentionBlock(ModelPrecision precision);
std::unordered_map<std::string, std::vector<uint8_t>> BuildTransposedAttentionInitializerData(ModelPrecision precision);

/// Shared constant RHS across all leading activation rows; optional Relu tests
/// that row canonicalization preserves an already fused matrix epilogue.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildConstantMatmulRows(ModelPrecision    precision,
                                                                           const SpineDims & lhs_shape,
                                                                           int64_t           columns,
                                                                           bool              relu      = false,
                                                                           bool              with_bias = false);

/// Last-axis LayerNorm(epsilon=1e-5) -> erf GELU -> shared constant matrix with
/// column-bias epilogue -> independent residual Add -> f32 output (Cast only
/// for FP16). Inputs "x" and
/// "residual" have [B,S,K] and [B,S,N] shapes and the selected floating dtype.
/// Standard rank-two Gemm exporter views fold to the natural rank-three
/// matrix before scheduling, retaining a single matrix/bias rounding boundary.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildNormalizedGeluProjection(ModelPrecision    precision,
                                                                                 const SpineDims & input_shape,
                                                                                 int64_t           output_channels);

/// Deterministic, nonuniform gamma/beta/weight/bias for the projection fixture.
std::unordered_map<std::string, std::vector<uint8_t>>
BuildNormalizedGeluProjectionInitializerData(ModelPrecision precision, int64_t input_channels, int64_t output_channels);

/// A batch-pitched section feeds constant and runtime matrices. Export the
/// constant result separately and add both branches to retain batch semantics.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildConstantMatmulRowViews(ModelPrecision precision);

/// Layout round trip, exporter linear views and unequal split-column biases.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildFrontendCanonicalLinear(ModelPrecision precision,
                                                                                bool           split_views = false);

// Full reshape destinations, side readers and fixed/partial source fallbacks.
enum class DestinationConstraintCase {
    kExport,
    kConcat,
    kSideSplit,
    kAnchoredSource,
    kExternalSource,
    kPartialSource,
    kSideSlice,
    kIncompatiblePitch
};
std::unique_ptr<::spacemit::framework::SpineGraph> BuildDestinationConstraintBlock(DestinationConstraintCase scenario,
                                                                                   int height = 5);
std::unordered_map<std::string, std::vector<uint8_t>> BuildDestinationConstraintInitializerData(
    DestinationConstraintCase scenario,
    int                       height = 5);
// PermuteMoveAdmissible 4x640 transpose feeding a channel-concatenated output.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildPermuteMoveConcatBlock(DLDataType dtype);

}  // namespace spacemit
}  // namespace onnxruntime
