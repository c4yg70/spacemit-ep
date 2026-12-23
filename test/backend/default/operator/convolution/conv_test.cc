// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "core/core.h"
#include "operator_test_utils.h"
#include "spert_arch_info.h"

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
constexpr double kInputScale = 1.0 / 8, kOutputScale = 1.0 / 8;
constexpr int    kInputZeroPoint = 3, kOutputZeroPoint = -9;

TEST(OperatorDynamicConv, PreservesRealOutputWhenAViewFeedsAnExplicitQuantizer) {
    using namespace core::dtype;
    GraphBuilder builder("rounding_boundary");
    TensorMap    initializers;
    const Dims   shape{ 1, 1, 4, 1 }, view_shape{ 1, 4, 1, 1 }, joined_shape{ 1, 5, 1, 1 };
    builder.AddInput("x", shape, kFloat32);
    AddInitializer(builder, initializers, "prefix", kFloat32, { 1, 1, 1, 1 }, { 1 });
    AddInitializer(builder, initializers, "codes", kInt8, { 1, 1, 1, 1 }, { 2 });
    AddInitializer(builder, initializers, "ws", kFloat32, {}, { .5 });
    AddInitializer(builder, initializers, "ys", kFloat32, {}, { .25 });
    AddInitializer(builder, initializers, "zero", kInt8, {}, { 0 });
    builder.AddTensor("weight", { 1, 1, 1, 1 }, kFloat32);
    builder.AddNode("decode", "DequantizeLinear", { "codes", "ws", "zero" }, { "weight" });
    builder.AddOutput("real", shape, kFloat32);
    builder.AddNode("conv", "Conv", { "x", "weight" }, { "real" }).OpDomain() = framework::kMSInternalNHWCDomain;
    builder.AddTensor("view", view_shape, kFloat32);
    builder.AddNode("permute", "Transpose", { "real" }, { "view" }).AddAttribute("perm", Dims{ 0, 2, 1, 3 });
    builder.AddTensor("joined", joined_shape, kFloat32);
    builder.AddNode("join", "Concat", { "prefix", "view" }, { "joined" }).AddAttribute("axis", 1);
    builder.AddOutput("q", joined_shape, kInt8);
    builder.AddNode("round", "QuantizeLinear", { "joined", "ys", "zero" }, { "q" });
    const TensorMap frame{
        { "x", MakeTensor(kFloat32, shape, { 0, .25, 1.75, 255 }) }
    };
    const auto result = RunGraph(builder.Build(), frame, initializers, 2, "conv_nd_mmt4d");
    ExpectTensorNear(result.at("real"), kFloat32, shape, { 0, .25, 1.75, 255 }, 0);
    ExpectTensorNear(result.at("q"), kInt8, joined_shape, { 4, 0, 1, 7, 127 }, 0);
}

TEST(OperatorDynamicConv, ReusesOnlyTheMatchingSignedActivationEncoding) {
    using namespace core::dtype;
    for (const bool shared_encoding : { false, true }) {
        SCOPED_TRACE(shared_encoding);
        GraphBuilder builder("live_conv_encoding");
        TensorMap    initializers;
        const Dims   shape{ 1, 1, 4, 1 };
        builder.AddInput("x", shape, kFloat32);
        builder.AddOutput("codes", shape, kInt8);
        builder.AddTensor("xs", {}, kFloat32);
        builder.AddTensor("xz", {}, kInt8);
        builder.AddNode("encode", "DynamicQuantizeLinear", { "x" }, { "codes", "xs", "xz" })
            .AddAttribute("dtype", int(ONNX_NAMESPACE::TensorProto_DataType_INT8));
        if (!shared_encoding) {
            builder.AddInput("alternate_scale", {}, kFloat32);
        }
        builder.AddTensor("real", shape, kFloat32);
        builder.AddNode("decode_x", "DequantizeLinear", { "codes", shared_encoding ? "xs" : "alternate_scale", "xz" },
                        { "real" });
        AddInitializer(builder, initializers, "w", kInt8, { 1, 1, 1, 1 }, { 2 });
        AddInitializer(builder, initializers, "ws", kFloat32, {}, { .5 });
        AddInitializer(builder, initializers, "wz", kInt8, {}, { 0 });
        builder.AddTensor("weight", { 1, 1, 1, 1 }, kFloat32);
        builder.AddNode("decode_w", "DequantizeLinear", { "w", "ws", "wz" }, { "weight" });
        builder.AddOutput("y", shape, kFloat32);
        builder.AddNode("conv", "Conv", { "real", "weight" }, { "y" }).OpDomain() = framework::kMSInternalNHWCDomain;
        TensorMap frame{
            { "x", MakeTensor(kFloat32, shape, { 0, .25, 1.75, 255 }) }
        };
        if (!shared_encoding) {
            frame.emplace("alternate_scale", MakeTensor(kFloat32, {}, { .5 }));
        }
        const auto result =
            RunGraph(builder.Build(), frame, initializers, 2, shared_encoding ? "conv_nd_mmt4d_int8" : "conv_nd_mmt4d");
        ExpectTensorNear(result.at("codes"), kInt8, shape, { -128, -128, -126, 127 }, 0);
        const auto expected =
            shared_encoding ? std::vector<double>{ 0, 0, 2, 255 } : std::vector<double>{ 0, 0, 1, 127.5 };
        ExpectTensorNear(result.at("y"), kFloat32, shape, expected, 0);
    }
}

TEST(OperatorDynamicConv, UsesEachFramesActivationEncodingForWeightsBiasAndPadding) {
    using namespace core::dtype;
    GraphBuilder builder("dynamic_conv");
    TensorMap    initializers;
    const Dims   x_shape{ 1, 2, 2, 1 }, y_shape{ 1, 2, 2, 2 }, w_shape{ 2, 1, 3, 3 };
    builder.AddInput("x", x_shape, kFloat32);
    builder.AddOutput("y", y_shape, kFloat32);
    std::vector<double> weights(18, 1);
    std::fill(weights.begin() + 9, weights.end(), -1);
    weights[13] = 3;
    AddInitializer(builder, initializers, "w", kInt8, w_shape, weights);
    AddInitializer(builder, initializers, "scales", kFloat32, { 2 }, { .25, .5 });
    AddInitializer(builder, initializers, "zeros", kInt8, { 2 }, { 0, 0 });
    AddInitializer(builder, initializers, "bias", kFloat32, { 2 }, { .5, -1 });
    builder.AddTensor("weight", w_shape, kFloat32);
    builder.AddNode("decode", "DequantizeLinear", { "w", "scales", "zeros" }, { "weight" }).AddAttribute("axis", 0);
    auto & conv     = builder.AddNode("conv", "Conv", { "x", "weight", "bias" }, { "y" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("kernel_shape", Dims{ 3, 3 });
    conv.AddAttribute("pads", Dims{ 1, 1, 1, 1 });
    auto            graph = builder.Build();
    const TensorMap first{
        { "x", MakeTensor(kFloat32, x_shape, { 0, .25, 1.75, 255 }) }
    };
    const TensorMap second{
        { "x", MakeTensor(kFloat32, x_shape, { -64, -.125, 1.125, 63.5 }) }
    };

    const auto dynamic = RunGraphSequence(std::move(graph), { first, second }, initializers, 3, "conv_nd_mmt4d_int8");
    // Reconstructed activations are [0,0,2,255] and [-64,0,1,63.5].
    // Their signed zero points (-128 and 0) must also fill every spatial padding tap.
    ExpectTensorNear(dynamic[0].at("y"), kFloat32, y_shape,
                     { 64.75, -129.5, 64.75, -129.5, 64.75, -125.5, 64.75, 380.5 }, 0);
    ExpectTensorNear(dynamic[1].at("y"), kFloat32, y_shape, { .625, -129.25, .625, -1.25, .625, .75, .625, 125.75 }, 0);
}

TEST(OperatorDynamicConv, DequantizesDilatedWindowsInTheDeclaredRealType) {
    using namespace core::dtype;
    const auto backend = spert::backend_info(spert::default_backend());
    const bool k3      = SpineCoreArchID(backend.core_arch_id) == SpineCoreArchID::CoreArchA100 && backend.vlen == 128;
    for (size_t rank : { 1u, 2u, 3u }) {
        for (const auto dtype : { kFloat16, kFloat32 }) {
            SCOPED_TRACE(::testing::Message() << "rank=" << rank << " dtype=" << core::DTypeName(dtype));
            GraphBuilder builder("dynamic_conv_dilated");
            TensorMap    initializers;
            Dims         x(rank + 2, 1), w(rank + 2, 1), y(rank + 2, 1);
            x[rank] = y[rank] = 4;
            x.back() = w[1] = w.back() = 3;
            builder.AddInput("x", x, dtype);
            AddInitializer(builder, initializers, "w", kInt8, w, { 0, 0, 0, 0, 0, 0, 2, 1, -1 });
            AddInitializer(builder, initializers, "scale", dtype, {}, { .5 });
            AddInitializer(builder, initializers, "bias", dtype, { 1 }, { .25 });
            builder.AddTensor("weight", w, dtype);
            builder.AddNode("decode", "DequantizeLinear", { "w", "scale" }, { "weight" }).SetSinceVersion(19);
            builder.AddOutput("y", y, dtype);
            auto & conv     = builder.AddNode("conv", "Conv", { "x", "weight", "bias" }, { "y" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            Dims dilations(rank, 1), pads(2 * rank, 0);
            dilations.back() = pads[rank - 1] = pads.back() = 3;
            conv.AddAttribute("dilations", dilations);
            conv.AddAttribute("pads", pads);
            const TensorMap first{
                { "x", MakeTensor(dtype, x, { 0, 0, 0, .25, .25, .25, 1.75, 1.75, 1.75, 255, 255, 255 }) }
            };
            const TensorMap second{
                { "x",
                 MakeTensor(dtype, x, { -64, -64, -64, -.125, -.125, -.125, 1.125, 1.125, 1.125, 63.5, 63.5, 63.5 }) }
            };
            const bool direct = k3 && rank == 1 && dtype == kFloat32 && !std::getenv("SPINE_DISABLE_DIRECT_CONV");
            const auto frames = RunGraphSequence(builder.Build(), { first, second }, initializers, 3,
                                                 direct ? "conv1d_direct_int8" : "conv_nd_mmt4d_int8");
            // Only the third input channel contributes. Its centered values reconstruct
            // as [0, 0, 2, 255] and [-64, 0, 1, 63.5], with real zero at both boundaries.
            ExpectTensorNear(frames[0].at("y"), dtype, y, { -127.25, .25, 1.25, 127.75 }, 0);
            ExpectTensorNear(frames[1].at("y"), dtype, y, { -63.5, .25, .75, -32 }, 0);
        }
    }
}

TEST(OperatorDynamicConv, RoundsToHalfAfterApplyingTheDeferredScaleAndBias) {
    using namespace core::dtype;
    GraphBuilder builder("split_dequant_to_half");
    TensorMap    initializers;
    const Dims   shape{ 1, 1, 3, 1 }, weight{ 1, 1, 1, 1 };
    builder.AddInput("x", shape, kFloat32);
    AddInitializer(builder, initializers, "w", kInt8, weight, { 1 });
    AddInitializer(builder, initializers, "scale", kFloat32, {}, { std::ldexp(1.f, -30) });
    AddInitializer(builder, initializers, "bias", kFloat32, { 1 }, { .25 });
    builder.AddTensor("weight", weight, kFloat32);
    builder.AddNode("decode", "DequantizeLinear", { "w", "scale" }, { "weight" });
    builder.AddTensor("real", shape, kFloat32);
    builder.AddNode("conv", "Conv", { "x", "weight", "bias" }, { "real" }).OpDomain() =
        framework::kMSInternalNHWCDomain;
    builder.AddOutput("y", shape, kFloat16);
    builder.AddNode("round", "Cast", { "real" }, { "y" })
        .AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16));
    const double step   = std::ldexp(1., 22);
    const auto   result = RunGraph(builder.Build(),
                                   {
                                     { "x", MakeTensor(kFloat32, shape, { 0, step, 255 * step }) }
    },
                                   initializers, 2, "conv_nd_mmt4d_int8");
    // Casting the inner dot times 2^-30 to half would zero the second element before scaling by 2^22.
    ExpectTensorNear(result.at("y"), kFloat16, shape, { .25, .25 + 1. / 256, .25 + 255. / 256 }, 0);
}

TEST(OperatorConvolutionQdq, PreservesSubnormalResultsWithFixedInputScales) {
    using namespace core::dtype;
    const Dims  shape{ 1, 1, 1, 1 };
    const float xs = std::ldexp(1.f, -125), ws = std::ldexp(1.f, -30);
    for (const bool transpose : { false, true }) {
        SCOPED_TRACE(transpose);
        GraphBuilder builder("fixed_subnormal_scale");
        TensorMap    initializers;
        builder.AddInput("x", shape, kInt8);
        AddInitializer(builder, initializers, "w", kInt8, shape, { 127 });
        AddInitializer(builder, initializers, "xs", kFloat32, {}, { xs });
        AddInitializer(builder, initializers, "ws", kFloat32, {}, { ws });
        AddInitializer(builder, initializers, "zero", kInt8, {}, { 0 });
        builder.AddTensor("xr", shape, kFloat32);
        builder.AddTensor("wr", shape, kFloat32);
        builder.AddNode("decode_x", "DequantizeLinear", { "x", "xs", "zero" }, { "xr" });
        builder.AddNode("decode_w", "DequantizeLinear", { "w", "ws", "zero" }, { "wr" });
        builder.AddOutput("y", shape, kFloat32);
        auto & conv     = builder.AddNode("conv", transpose ? "ConvTranspose" : "Conv", { "xr", "wr" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        const auto result =
            RunGraph(builder.Build(),
                     {
                         { "x", MakeTensor(kInt8, shape, { 127 }) }
        },
                     initializers, 2, transpose ? "conv_transpose_nd_mmt4d_int8" : "conv_nd_mmt4d_int8");
        // Combining the scales first returns zero. The centered dot times both scales rounds to 252 FP32 denorm_min.
        ExpectTensorNear(result.at("y"), kFloat32, shape, { 252 * std::numeric_limits<float>::denorm_min() }, 0, 0);
    }
}

TEST(OperatorDynamicConv, AppliesSmallWeightScaleBeforeTheRuntimeScaleAndBias) {
    using namespace core::dtype;
    GraphBuilder builder("small_weight_scale");
    TensorMap    initializers;
    builder.AddInput("x", { 1, 1, 3, 1 }, kFloat32);
    builder.AddOutput("y", { 1, 1, 3, 2 }, kFloat32);
    AddInitializer(builder, initializers, "w", kInt8, { 2, 1, 1, 1 }, { 2, 127 });
    const float small_weight_scale = std::ldexp(1.f, -30);
    AddInitializer(builder, initializers, "scales", kFloat32, { 2 }, { .5, small_weight_scale });
    AddInitializer(builder, initializers, "zeros", kInt8, { 2 }, { 0, 0 });
    AddInitializer(builder, initializers, "bias", kFloat32, { 2 }, { .25, 0 });
    builder.AddTensor("weight", { 2, 1, 1, 1 }, kFloat32);
    builder.AddNode("decode", "DequantizeLinear", { "w", "scales", "zeros" }, { "weight" }).AddAttribute("axis", 0);
    builder.AddNode("conv", "Conv", { "x", "weight", "bias" }, { "y" }).OpDomain() = framework::kMSInternalNHWCDomain;
    auto            graph                                                          = builder.Build();
    const float     tiny                                                           = std::ldexp(1.f, -125);
    const TensorMap first{
        { "x", MakeTensor(kFloat32, { 1, 1, 3, 1 }, { 0, tiny, 255 * tiny }) }
    };
    const TensorMap second{
        { "x", MakeTensor(kFloat32, { 1, 1, 3, 1 }, { -64, -.125, 63.5 }) }
    };
    const auto  outputs = RunGraphSequence(std::move(graph), { first, second }, initializers, 2, "conv_nd_mmt4d_int8");
    // tiny * small_weight_scale rounds to zero. The centered dot products
    // 127 and 255*127 still produce nonzero representable FP32 results.
    const float projected = 127 * small_weight_scale;
    ExpectTensorNear(outputs[0].at("y"), kFloat32, { 1, 1, 3, 2 },
                     { .25, 0, .25, projected * tiny, .25, (255 * projected) * tiny }, 0);
    ExpectTensorNear(outputs[1].at("y"), kFloat32, { 1, 1, 3, 2 },
                     { -63.75, -64 * projected, .25, 0, 63.75, 63.5 * projected }, 0);
}

TEST(OperatorDynamicConv, HandlesExtremeFiniteActivationRangesOnTwoWorkers) {
    using namespace core::dtype;
    GraphBuilder builder("finite_activation_ranges");
    TensorMap    initializers;
    const Dims   shape{ 1, 1, 3, 2 };
    builder.AddInput("x", shape, kFloat32);
    builder.AddOutput("y", shape, kFloat32);
    AddInitializer(builder, initializers, "w", kInt8, { 2, 2, 1, 1 }, { 1, 0, 1, -1 });
    AddInitializer(builder, initializers, "scales", kFloat32, { 2 }, { .25, 200 });
    AddInitializer(builder, initializers, "zeros", kInt8, { 2 }, { 0, 0 });
    builder.AddTensor("weight", { 2, 2, 1, 1 }, kFloat32);
    builder.AddNode("decode", "DequantizeLinear", { "w", "scales", "zeros" }, { "weight" }).AddAttribute("axis", 0);
    builder.AddNode("conv", "Conv", { "x", "weight" }, { "y" }).OpDomain() = framework::kMSInternalNHWCDomain;
    auto            graph                                                  = builder.Build();
    const float     max                                                    = std::numeric_limits<float>::max();
    const float     step = std::nextafter(1.f / max, std::numeric_limits<float>::infinity());
    const TensorMap tiny{
        { "x", MakeTensor(kFloat32, shape, { 0, 0, step, step, 3 * step, 3 * step }) }
    };
    const TensorMap wide{
        { "x", MakeTensor(kFloat32, shape, { -max, -max, 0, 0, max, max }) }
    };

    const auto outputs = RunGraphSequence(std::move(graph), { tiny, wide }, initializers, 2, "conv_nd_mmt4d_int8");
    // The tiny frame still distinguishes adjacent codes despite the FP32 reciprocal bound.
    ExpectTensorNear(outputs[0].at("y"), kFloat32, shape, { 0, 0, .25f * step, 0, .75f * step, 0 }, 0);
    // In the wide frame the range overflows FP32, but both the first channel
    // and the second channel's exact cancellation are representable.
    ExpectTensorNear(outputs[1].at("y"), kFloat32, shape, { -.25f * max, 0, 0, 0, .25f * max, 0 }, 0, .005);
}

struct ConvProfile {
    int64_t                batch, input_channels, output_channels, groups;
    std::array<int64_t, 3> spatial;
};

constexpr ConvProfile kGroupedRealOutput{
    1,
    64,
    128,
    16,
    { 7, 7, 13 }
};
constexpr ConvProfile kDepthwiseRealOutput{
    2,
    64,
    64,
    64,
    { 7, 13, 32 }
};

// Every legal (IC, OC, G) tuple occurs once. Each active axis spans all four
// requested sizes, without combining the largest volume and grouped reduction.
constexpr std::array<ConvProfile, 12> kProfiles{
    {
     { 4, 16, 16, 16, { 64, 7, 13 } },
     { 1, 16, 64, 16, { 7, 64, 13 } },
     { 1, 16, 128, 16, { 7, 13, 64 } },
     { 2, 64, 16, 16, { 32, 7, 13 } },
     { 1, 64, 64, 16, { 7, 32, 13 } },
     kDepthwiseRealOutput, kGroupedRealOutput,
     { 4, 64, 128, 64, { 7, 7, 7 } },
     { 2, 128, 16, 16, { 13, 7, 7 } },
     { 1, 128, 64, 16, { 7, 13, 7 } },
     { 1, 128, 128, 16, { 7, 7, 7 } },
     { 2, 128, 128, 128, { 13, 7, 7 } },
     }
};
constexpr std::array<std::array<int, 3>, 5> kWindows{
    {
     { 3, 1, 1 },
     { 3, 2, 1 },
     { 1, 1, 0 },
     { 5, 1, 2 },
     { 5, 2, 2 },
     }
};

constexpr const char * kSpatialAxes[]{ "D", "H", "W" };

struct ConvCase {
    int         spatial_rank;
    Precision   precision;
    int         kernel;
    int         stride;
    int         pad;
    ConvProfile profile;
    int         dilation          = 1;
    DType       dynamic_output    = core::dtype::kFloat32;
    int64_t     workers           = 3;
    bool        expect_direct     = false;
    bool        successive_inputs = false;
};

int64_t ElementCount(const Dims & shape) {
    int64_t count = 1;
    for (const auto extent : shape) {
        count *= extent;
    }
    return count;
}

Dims Coordinates(int64_t flat, const Dims & shape) {
    Dims coordinates(shape.size());
    for (size_t axis = shape.size(); axis > 0; --axis) {
        coordinates[axis - 1] = flat % shape[axis - 1];
        flat /= shape[axis - 1];
    }
    return coordinates;
}

// This reference indexes channel-last activations and ONNX OI[spatial] weights
// directly. It intentionally shares no packing, kernel or Conv geometry code.
std::vector<double> ConvReference(const ConvCase &            test,
                                  const Dims &                input_shape,
                                  const Dims &                output_shape,
                                  const std::vector<double> & input,
                                  const std::vector<double> & weight,
                                  const std::vector<double> & bias,
                                  const std::vector<double> & weight_scales) {
    const Dims        input_spatial(input_shape.begin() + 1, input_shape.end() - 1);
    const Dims        output_spatial(output_shape.begin() + 1, output_shape.end() - 1);
    const Dims        kernel_shape(test.spatial_rank, test.kernel);
    const auto        input_volume  = ElementCount(input_spatial);
    const auto        output_volume = ElementCount(output_spatial);
    const auto        kernel_volume = ElementCount(kernel_shape);
    const auto        ic            = input_shape.back();
    const auto        oc            = output_shape.back();
    const auto        group_ic      = ic / test.profile.groups;
    const auto        group_oc      = oc / test.profile.groups;
    const bool        quantized     = StorageType(test.precision) == core::dtype::kInt8;
    std::vector<Dims> kernel_coordinates;
    kernel_coordinates.reserve(kernel_volume);
    for (int64_t tap = 0; tap < kernel_volume; ++tap) {
        kernel_coordinates.push_back(Coordinates(tap, kernel_shape));
    }
    std::vector<double> output(ElementCount(output_shape));
    for (int64_t batch = 0; batch < input_shape[0]; ++batch) {
        for (int64_t position = 0; position < output_volume; ++position) {
            const auto out_coordinate = Coordinates(position, output_spatial);
            for (int64_t channel = 0; channel < oc; ++channel) {
                const auto group = channel / group_oc;
                double     sum   = 0;
                for (int64_t input_channel = 0; input_channel < group_ic; ++input_channel) {
                    for (int64_t tap = 0; tap < kernel_volume; ++tap) {
                        const auto & kernel_coordinate = kernel_coordinates[tap];
                        int64_t      input_position    = 0;
                        bool         inside            = true;
                        for (int axis = 0; axis < test.spatial_rank; ++axis) {
                            const auto coordinate =
                                out_coordinate[axis] * test.stride + kernel_coordinate[axis] * test.dilation - test.pad;
                            if (coordinate < 0 || coordinate >= input_spatial[axis]) {
                                inside = false;
                                break;
                            }
                            input_position = input_position * input_spatial[axis] + coordinate;
                        }
                        // Padding is real zero, which is integer x_zero_point
                        // in the quantized path. Skipping its centered product
                        // also checks that execution does not pad with int8(0).
                        if (!inside) {
                            continue;
                        }
                        const auto x =
                            input[(batch * input_volume + input_position) * ic + group * group_ic + input_channel];
                        const auto w = weight[(channel * group_ic + input_channel) * kernel_volume + tap];
                        sum += (quantized ? x - kInputZeroPoint : x) * w;
                    }
                }
                sum += bias[channel];
                if (quantized) {
                    // Bias is INT32 with scale xs * ws.
                    sum *= kInputScale * weight_scales[channel];
                    if (test.precision == Precision::StaticInt8) {
                        // ONNX QuantizeLinear rounds to nearest even before
                        // adding the output zero point and clamping.
                        sum = std::nearbyint(sum / kOutputScale) + kOutputZeroPoint;
                        sum = std::max(-128.0, std::min(127.0, sum));
                    }
                }
                output[(batch * output_volume + position) * oc + channel] = sum;
            }
        }
    }
    return output;
}

class OperatorConv : public ::testing::TestWithParam<ConvCase> {};

TEST_P(OperatorConv, ExecutesChannelLastGraphWithImmutableWeightsAndBias) {
    const auto test         = GetParam();
    const auto input_dtype  = StorageType(test.precision);
    const auto output_dtype = OutputType(test.precision, test.dynamic_output);
    const bool quantized    = StorageType(test.precision) == core::dtype::kInt8;
    const bool requantized  = test.precision == Precision::StaticInt8;
    const Dims spatial(test.profile.spatial.end() - test.spatial_rank, test.profile.spatial.end());
    const auto ic = test.profile.input_channels, oc = test.profile.output_channels, groups = test.profile.groups;
    ASSERT_GT(groups, 0);
    ASSERT_EQ(ic % groups, 0);
    ASSERT_EQ(oc % groups, 0);
    Dims input_shape{ test.profile.batch };
    input_shape.insert(input_shape.end(), spatial.begin(), spatial.end());
    input_shape.push_back(ic);
    Dims       output_shape{ input_shape[0] };
    const auto effective_kernel = (test.kernel - 1) * test.dilation + 1;
    for (const auto extent : spatial) {
        const auto padded = extent + 2 * test.pad;
        output_shape.push_back(padded < effective_kernel ? 0 : (padded - effective_kernel) / test.stride + 1);
    }
    output_shape.push_back(oc);
    Dims weight_shape{ oc, ic / groups };
    weight_shape.insert(weight_shape.end(), test.spatial_rank, test.kernel);

    std::vector<double> input_values(ElementCount(input_shape));
    std::vector<double> weight_values(ElementCount(weight_shape));
    std::vector<double> bias_values(oc), weight_scales(oc), bias_scales(oc);
    for (size_t i = 0; i < input_values.size(); ++i) {
        const auto index = static_cast<int64_t>(i);
        input_values[i]  = quantized ? kInputZeroPoint + ((index * 7 + index / 11) % 9 - 4) :
                                       ((index * 37 + index / 11 + 11) % 29 - 14) / 16.0;
    }
    for (size_t i = 0; i < weight_values.size(); ++i) {
        const auto index = static_cast<int64_t>(i);
        weight_values[i] = quantized ? (index * 5 + index / 7) % 7 - 3 : ((index * 13 + index / 7 + 7) % 17 - 8) / 32.0;
    }
    for (int64_t channel = 0; channel < oc; ++channel) {
        bias_values[channel]   = quantized ? (channel * 7) % 19 - 9 : ((channel * 5) % 9 - 4) / 64.0;
        weight_scales[channel] = channel % 2 ? 1.0 / 8 : 1.0 / 16;
        bias_scales[channel]   = weight_scales[channel] * kInputScale;
    }

    GraphBuilder builder("operator_conv");
    TensorMap    initializers;
    const auto   input = MakeTensor(input_dtype, input_shape, input_values);
    builder.AddInput("x", input_shape, input_dtype);
    builder.AddOutput("y", output_shape, output_dtype);
    std::string data_name = "x", weight_name = "w", bias_name = "b", output_name = "y";
    AddInitializer(builder, initializers, "w", input_dtype, weight_shape, weight_values);
    if (quantized) {
        AddInitializer(builder, initializers, "x_scale", core::dtype::kFloat32, { 1 }, { kInputScale });
        AddInitializer(builder, initializers, "x_zero", core::dtype::kInt8, { 1 }, { kInputZeroPoint });
        AddInitializer(builder, initializers, "w_scale", core::dtype::kFloat32, { oc }, weight_scales);
        AddInitializer(builder, initializers, "w_zero", core::dtype::kInt8, { oc }, std::vector<double>(oc, 0));
        AddInitializer(builder, initializers, "b", core::dtype::kInt32, { oc }, bias_values);
        AddInitializer(builder, initializers, "b_scale", core::dtype::kFloat32, { oc }, bias_scales);
        AddInitializer(builder, initializers, "b_zero", core::dtype::kInt32, { oc }, std::vector<double>(oc, 0));
        const auto real_dtype = requantized ? core::dtype::kFloat32 : output_dtype;
        builder.AddTensor("x_real", input_shape, real_dtype);
        builder.AddTensor("w_real", weight_shape, real_dtype);
        builder.AddTensor("b_real", { oc }, real_dtype);
        if (requantized) {
            AddInitializer(builder, initializers, "y_scale", core::dtype::kFloat32, { 1 }, { kOutputScale });
            AddInitializer(builder, initializers, "y_zero", core::dtype::kInt8, { 1 }, { kOutputZeroPoint });
            builder.AddTensor("conv_real", output_shape, real_dtype);
        }
        builder.AddNode("input_dq", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "x_real" });
        builder.AddNode("weight_dq", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "w_real" })
            .AddAttribute("axis", 0);
        builder.AddNode("bias_dq", "DequantizeLinear", { "b", "b_scale", "b_zero" }, { "b_real" })
            .AddAttribute("axis", 0);
        data_name   = "x_real";
        weight_name = "w_real";
        bias_name   = "b_real";
        if (requantized) {
            output_name = "conv_real";
        }
    } else {
        AddInitializer(builder, initializers, "b", input_dtype, { oc }, bias_values);
    }
    auto & conv     = builder.AddNode("conv", "Conv", { data_name, weight_name, bias_name }, { output_name });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("kernel_shape", std::vector<int>(test.spatial_rank, test.kernel));
    conv.AddAttribute("strides", std::vector<int>(test.spatial_rank, test.stride));
    conv.AddAttribute("pads", std::vector<int>(test.spatial_rank * 2, test.pad));
    conv.AddAttribute("dilations", std::vector<int>(test.spatial_rank, test.dilation));
    conv.AddAttribute("group", static_cast<int>(groups));
    // Real-output variants have no output encoding or synthetic native attrs.
    // F32 is the normal real Conv default; F16 is explicit in tensor types.
    if (requantized) {
        builder.AddNode("output_q", "QuantizeLinear", { "conv_real", "y_scale", "y_zero" }, { "y" });
    }

    // Decode the actual stored FP16 values before reference accumulation, then
    // round only the final reference output to its declared storage dtype.
    const auto  reference = ConvReference(test, input_shape, output_shape, Values(input), Values(initializers.at("w")),
                                          Values(initializers.at("b")), weight_scales);
    const auto  expected  = Values(MakeTensor(output_dtype, output_shape, reference));
    std::string expected_dispatch;
    if (test.expect_direct) {
        expected_dispatch = "conv2d_direct_int8";
    } else if (test.workers == 8) {
        expected_dispatch = "conv_nd_mmt4d";
    }
    std::vector<TensorMap>           frames{ { { "x", input } } };
    std::vector<std::vector<double>> references{ expected };
    if (test.successive_inputs) {
        // Reusing the compiled graph must never reuse a previous frame's
        // packed activation, even though weights and the schedule are fixed.
        for (const auto multiplier : { 0.0, -1.0 }) {
            auto values = Values(input);
            for (auto & value : values) {
                value *= multiplier;
            }
            frames.push_back({
                { "x", MakeTensor(input_dtype, input_shape, values) }
            });
            auto result = reference;
            for (size_t i = 0; i < result.size(); ++i) {
                result[i] = (reference[i] - bias_values[i % oc]) * multiplier + bias_values[i % oc];
            }
            references.push_back(Values(MakeTensor(output_dtype, output_shape, result)));
        }
    }
    const auto outputs = RunGraphSequence(builder.Build(), frames, initializers, test.workers, expected_dispatch);
    ASSERT_EQ(outputs.size(), frames.size());
    // The documented HP epilogue folds the output zero point before rounding;
    // ordinary REQUANT adds it afterwards. Keep the ONNX oracle, allowing one
    // code for that existing arithmetic contract (qdq_representation.md).
    const double atol = output_dtype == core::dtype::kFloat16 ? 2e-3 : requantized ? 1.0 : 1e-5;
    const double rtol = output_dtype == core::dtype::kFloat16 ? 2e-3 : requantized ? 0.0 : 1e-4;
    for (size_t frame = 0; frame < frames.size(); ++frame) {
        SCOPED_TRACE(frame);
        ASSERT_EQ(outputs[frame].size(), 1u);
        ASSERT_TRUE(outputs[frame].count("y"));
        ExpectTensorNear(outputs[frame].at("y"), output_dtype, output_shape, references[frame], atol, rtol);
    }
}

std::vector<ConvCase> ConvCases() {
    std::vector<ConvCase> cases;
    for (int spatial_rank : { 1, 2, 3 }) {
        for (const auto & profile : kProfiles) {
            for (auto precision : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
                for (const auto & window : kWindows) {
                    cases.push_back({ spatial_rank, precision, window[0], window[1], window[2], profile });
                }
            }
        }
        for (const auto & profile : { kGroupedRealOutput, kDepthwiseRealOutput }) {
            for (auto output : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
                for (const auto & window : kWindows) {
                    cases.push_back(
                        { spatial_rank, Precision::DynamicInt8, window[0], window[1], window[2], profile, 1, output });
                }
            }
        }
    }
    // Direct kernels read complete packed panels even for a short output tail.
    // Cover both the K1 1xKW path and K3 dilation residue packing, including a
    // channel reduction whose physical guard exceeds the old fixed 16 KiB.
    for (int width : { 1, 15, 16, 17 }) {
        for (int kernel : { 3, 7, 11 }) {
            for (int dilation : { 1, 3, 5 }) {
                ConvProfile profile{
                    2, width == 1 ? 2048 : 38, 66, 2, { 1, 1, width }
                };
                cases.push_back({ 1, Precision::DynamicInt8, kernel, 1, (kernel - 1) * dilation / 2, profile, dilation,
                                  core::dtype::kFloat32 });
            }
            cases.push_back({
                1, Precision::StaticInt8, kernel, 1, (kernel - 1) / 2, { 2, 38, 66, 2, { 1, 1, width } }
            });
        }
    }
    cases.push_back({
        1, Precision::StaticInt8, 5, 1, 2, { 2, 38, 66, 2, { 1, 1, 17 } }
    });
    // Cover the 2D K5S1 MMT4D fallback and the neighboring K7S2 Direct case.
    cases.push_back({
        2, Precision::StaticInt8, 5, 1, 2, { 2, 17, 65, 1, { 1, 7, 17 } }
    });
    cases.push_back({
        2, Precision::StaticInt8, 7, 2, 3, { 2, 38, 66, 2, { 1, 13, 17 } }
    });
    // The stride-two channel-heavy path must remain Direct while its compact
    // row/terminal guard layout changes. The grouped case exceeds a 4 KiB
    // KC-panel guard and exercises an output-channel tail on each group.
    cases.push_back({
        2, Precision::StaticInt8, 3, 2, 1, { 1, 512, 512, 1, { 1, 14, 14 } },
             1, core::dtype::kFloat32, 4, true
    });
    cases.push_back({
        2, Precision::F16, 3, 1, 1, { 1, 512, 512, 1, { 1, 7, 7 } },
             1, core::dtype::kFloat32, 1, false, true
    });
    // Compact Direct rows may read the following row/panel for unstored M
    // lanes. Check the numerical boundary with large KC, plus grouped K/N tails.
    cases.push_back({
        2, Precision::F16, 3, 2, 1, { 1, 512, 512, 1, { 1, 14, 14 } },
             1, core::dtype::kFloat32, 4
    });
    for (int stride : { 1, 2 }) {
        cases.push_back({
            2, Precision::F16, 3, stride, 1, { 2, 514, 130, 2, { 1, 7, 7 } },
                 1, core::dtype::kFloat32, 4
        });
    }
    cases.push_back({
        2, Precision::F32, 3, 1, 2, { 2, 17, 19, 1, { 1, 7, 13 } },
             2, core::dtype::kFloat32, 3
    });
    cases.push_back({
        2, Precision::StaticInt8, 3, 2, 1, { 2, 2050, 34, 2, { 1, 3, 13 } },
             1, core::dtype::kFloat32, 4, true
    });
    // More workers than group teams: idle GEMM workers must still produce
    // shared im2col rows and participate in the real SPERT barrier.
    cases.push_back({
        1, Precision::F32, 3, 2, 1, { 2, 6, 1536, 3, { 1, 1, 1 } },
             1, core::dtype::kFloat32, 8
    });
    // 2D 7x7 s=1 p=3 depthwise FastVLM-like shapes covering multi-block
    // channels (96, 128, 192), small/medium widths (8, 16, 32), and F16/F32/INT8.
    for (auto precision : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
        cases.push_back({
            2, precision, 7, 1, 3, { 1, 96, 96, 96, { 1, 16, 16 } },
                 1, core::dtype::kFloat32, 4
        });
        cases.push_back({
            2, precision, 7, 1, 3, { 1, 192, 192, 192, { 1, 8, 8 } },
                 1, core::dtype::kFloat32, 4
        });
        cases.push_back({
            2, precision, 7, 1, 3, { 1, 128, 128, 128, { 1, 32, 32 } },
                 1, core::dtype::kFloat32, 4
        });
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(All,
                         OperatorConv,
                         ::testing::ValuesIn(ConvCases()),
                         [](const ::testing::TestParamInfo<ConvCase> & info) {
                             const auto & test      = info.param;
                             std::string  precision = PrecisionName(test.precision);
                             if (test.precision == Precision::DynamicInt8) {
                                 precision += test.dynamic_output == core::dtype::kFloat16 ? "_f16" : "_f32";
                             }
                             auto name = "Conv" + std::to_string(test.spatial_rank) + "D_" + precision + "_B" +
                                         std::to_string(test.profile.batch);
                             for (size_t axis = 3 - test.spatial_rank; axis < 3; ++axis) {
                                 name +=
                                     "_" + std::string(kSpatialAxes[axis]) + std::to_string(test.profile.spatial[axis]);
                             }
                             return name + "_IC" + std::to_string(test.profile.input_channels) + "_OC" +
                                    std::to_string(test.profile.output_channels) + "_G" +
                                    std::to_string(test.profile.groups) + "_K" + std::to_string(test.kernel) + "S" +
                                    std::to_string(test.stride) + "P" + std::to_string(test.pad) + "_Dil" +
                                    std::to_string(test.dilation);
                         });
}  // namespace

TEST(OperatorConvSingleOutput, PointwiseRanksReusePreparedWeightsAcrossShapesAndClipAfterBias) {
    for (int rank : { 1, 2, 3 }) {
        SCOPED_TRACE(rank);
        const int64_t channels = rank == 1 ? 3 : rank == 2 ? 5 : 17;
        Dims          declared(rank + 2, core::kSpineDynamicDim), weight_shape(rank + 2, 1);
        declared.back() = channels;
        weight_shape[1] = channels;
        GraphBuilder builder("single_output_pointwise_shapes");
        TensorMap    initializers;
        builder.AddInput("x", declared, core::dtype::kFloat32);
        std::vector<double> weight(channels);
        for (int64_t c = 0; c < channels; ++c) {
            weight[c] = (c % 5 - 2) * .125;
        }
        AddInitializer(builder, initializers, "w", core::dtype::kFloat32, weight_shape, weight);
        AddInitializer(builder, initializers, "b", core::dtype::kFloat32, { 1 }, { .375 });
        AddInitializer(builder, initializers, "minimum", core::dtype::kFloat32, {}, { -.5 });
        AddInitializer(builder, initializers, "maximum", core::dtype::kFloat32, {}, { .75 });
        declared.back() = 1;
        builder.AddTensor("conv", declared, core::dtype::kFloat32);
        builder.AddOutput("y", declared, core::dtype::kFloat32);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { "conv" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        builder.AddNode("clip", "Clip", { "conv", "minimum", "maximum" }, { "y" });
        std::vector<TensorMap>           batches;
        std::vector<std::vector<double>> references;
        for (int64_t extent : { 2, 5, 3 }) {
            Dims shape(rank + 2, extent);
            shape[0]     = extent == 5 ? 1 : 2;
            shape.back() = channels;
            std::vector<double> input(ElementCount(shape));
            for (size_t i = 0; i < input.size(); ++i) {
                input[i] = (int64_t(i % 19) - 9) * .125;
            }
            std::vector<double> expected(input.size() / channels);
            for (size_t m = 0; m < expected.size(); ++m) {
                float value = 0;
                for (int64_t c = 0; c < channels; ++c) {
                    value += float(input[m * channels + c]) * float(weight[c]);
                }
                expected[m] = std::clamp(value + .375f, -.5f, .75f);
            }
            batches.push_back({
                { "x", MakeTensor(core::dtype::kFloat32, shape, input) }
            });
            references.push_back(std::move(expected));
        }
        const auto frames = RunGraphSequence(builder.Build(), batches, initializers, 3);
        ASSERT_EQ(frames.size(), batches.size());
        for (size_t i = 0; i < frames.size(); ++i) {
            auto shape   = batches[i].at("x").shape;
            shape.back() = 1;
            ExpectTensorNear(frames[i].at("y"), core::dtype::kFloat32, shape, references[i], 1e-6);
        }
    }
}

TEST(OperatorConvSingleOutput, BiasIsAddedAfterTheCompleteFp32ChannelReduction) {
    GraphBuilder builder("single_output_bias_order");
    TensorMap    initializers;
    builder.AddInput("x", { 1, 3, 3 }, core::dtype::kFloat32);
    AddInitializer(builder, initializers, "w", core::dtype::kFloat32, { 1, 3, 1 }, { 1, 1, 1 });
    AddInitializer(builder, initializers, "b", core::dtype::kFloat32, { 1 }, { 1 });
    builder.AddOutput("y", { 1, 3, 1 }, core::dtype::kFloat32);
    auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { "y" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    const auto input =
        MakeTensor(core::dtype::kFloat32, { 1, 3, 3 }, { 16777216, -16777216, 1, -16777216, 16777216, -1, 2, -3, 4 });
    const auto frames = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 initializers, 3);
    ExpectTensorNear(frames.at("y"), core::dtype::kFloat32, { 1, 3, 1 }, { 2, 0, 4 }, 0);
}

TEST(OperatorConvDepthwise1d, SenseVoiceFsmnShapeRunsViaConv2dDwAcrossDynamicLengths) {
    using namespace core::dtype;
    constexpr int64_t channels = 512, kernel = 11, pad = 5;
    for (const auto dtype : { kFloat32, kFloat16 }) {
        for (const bool with_clip : { false, true }) {
            SCOPED_TRACE(::testing::Message() << core::DTypeName(dtype) << " clip=" << with_clip);
            GraphBuilder builder("conv1d_dw_fsmn");
            TensorMap    initializers;
            const Dims   declared{ core::kSpineDynamicDim, core::kSpineDynamicDim, channels };
            const Dims   w_shape{ channels, 1, kernel };
            builder.AddInput("x", declared, dtype);
            std::vector<double> w_vals(channels * kernel), b_vals(channels);
            for (size_t i = 0; i < w_vals.size(); ++i) {
                w_vals[i] = (static_cast<int64_t>(i * 13 + i / 7) % 17 - 8) / 32.0;
            }
            for (int64_t c = 0; c < channels; ++c) {
                b_vals[c] = (c * 5 % 9 - 4) / 64.0;
            }
            AddInitializer(builder, initializers, "w", dtype, w_shape, w_vals);
            AddInitializer(builder, initializers, "b", dtype, { channels }, b_vals);
            const std::string conv_out = with_clip ? "conv_y" : "y";
            if (with_clip) {
                builder.AddTensor(conv_out, declared, dtype);
                AddInitializer(builder, initializers, "lo", dtype, {}, { -0.5 });
                AddInitializer(builder, initializers, "hi", dtype, {}, { 0.75 });
            }
            builder.AddOutput("y", declared, dtype);
            auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { conv_out });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("group", static_cast<int>(channels));
            conv.AddAttribute("kernel_shape", std::vector<int>{ static_cast<int>(kernel) });
            conv.AddAttribute("strides", std::vector<int>{ 1 });
            conv.AddAttribute("dilations", std::vector<int>{ 1 });
            conv.AddAttribute("pads", std::vector<int>{ static_cast<int>(pad), static_cast<int>(pad) });
            if (with_clip) {
                builder.AddNode("clip", "Clip", { conv_out, "lo", "hi" }, { "y" });
            }

            const auto                       w_stored = Values(initializers.at("w"));
            const auto                       b_stored = Values(initializers.at("b"));
            std::vector<TensorMap>           batches;
            std::vector<std::vector<double>> references;
            for (const int64_t length : { 50, 85 }) {
                const Dims          shape{ 1, length, channels };
                std::vector<double> x_vals(length * channels);
                for (size_t i = 0; i < x_vals.size(); ++i) {
                    x_vals[i] = (static_cast<int64_t>(i * 37 + i / 11) % 29 - 14) / 16.0;
                }
                const auto          x_tensor = MakeTensor(dtype, shape, x_vals);
                const auto          x_stored = Values(x_tensor);
                std::vector<double> ref(length * channels);
                for (int64_t t = 0; t < length; ++t) {
                    for (int64_t c = 0; c < channels; ++c) {
                        double acc = b_stored[c];
                        for (int64_t k = 0; k < kernel; ++k) {
                            const int64_t in_t = t + k - pad;
                            if (in_t >= 0 && in_t < length) {
                                acc += x_stored[in_t * channels + c] * w_stored[c * kernel + k];
                            }
                        }
                        if (with_clip) {
                            acc = std::clamp(acc, -0.5, 0.75);
                        }
                        ref[t * channels + c] = acc;
                    }
                }
                batches.push_back({
                    { "x", x_tensor }
                });
                references.push_back(Values(MakeTensor(dtype, shape, ref)));
            }
            const auto outputs = RunGraphSequence(builder.Build(), batches, initializers, 4, "conv_dw");
            ASSERT_EQ(outputs.size(), batches.size());
            const double atol = dtype == kFloat16 ? 2e-3 : 1e-5;
            const double rtol = dtype == kFloat16 ? 2e-3 : 1e-4;
            for (size_t i = 0; i < batches.size(); ++i) {
                ExpectTensorNear(outputs[i].at("y"), dtype, batches[i].at("x").shape, references[i], atol, rtol);
            }
        }
    }
}

TEST(OperatorConvDepthwise1d, StaticInt8AsymmetricPadStrideDilationAndSameUpperRunViaConv2dDw) {
    using namespace core::dtype;
    // Static INT8 with channel tail (C=65), K=11, asymmetric pads [3, 5], stride=2, dilation=2.
    {
        constexpr int64_t batch = 2, width = 33, channels = 65, kernel = 11, stride = 2, dilation = 2;
        constexpr int64_t pad_l = 3, pad_r = 5;
        constexpr int64_t effective = (kernel - 1) * dilation + 1;
        constexpr int64_t out_w     = (width + pad_l + pad_r - effective) / stride + 1;
        const Dims x_shape{ batch, width, channels }, w_shape{ channels, 1, kernel }, y_shape{ batch, out_w, channels };
        std::vector<double> x_vals(batch * width * channels), w_vals(channels * kernel), b_vals(channels),
            w_scales(channels), b_scales(channels);
        for (size_t i = 0; i < x_vals.size(); ++i) {
            x_vals[i] = kInputZeroPoint + (static_cast<int64_t>(i * 7 + i / 11) % 9 - 4);
        }
        for (size_t i = 0; i < w_vals.size(); ++i) {
            w_vals[i] = static_cast<int64_t>(i * 5 + i / 7) % 7 - 3;
        }
        for (int64_t c = 0; c < channels; ++c) {
            b_vals[c]   = (c * 7) % 19 - 9;
            w_scales[c] = c % 2 ? 1.0 / 8 : 1.0 / 16;
            b_scales[c] = w_scales[c] * kInputScale;
        }
        GraphBuilder builder("conv1d_dw_int8_asym");
        TensorMap    initializers;
        const auto   x_tensor = MakeTensor(kInt8, x_shape, x_vals);
        builder.AddInput("x", x_shape, kInt8);
        builder.AddOutput("y", y_shape, kInt8);
        AddInitializer(builder, initializers, "w", kInt8, w_shape, w_vals);
        AddInitializer(builder, initializers, "xs", kFloat32, { 1 }, { kInputScale });
        AddInitializer(builder, initializers, "xz", kInt8, { 1 }, { kInputZeroPoint });
        AddInitializer(builder, initializers, "ws", kFloat32, { channels }, w_scales);
        AddInitializer(builder, initializers, "wz", kInt8, { channels }, std::vector<double>(channels, 0));
        AddInitializer(builder, initializers, "b", kInt32, { channels }, b_vals);
        AddInitializer(builder, initializers, "bs", kFloat32, { channels }, b_scales);
        AddInitializer(builder, initializers, "bz", kInt32, { channels }, std::vector<double>(channels, 0));
        AddInitializer(builder, initializers, "ys", kFloat32, { 1 }, { kOutputScale });
        AddInitializer(builder, initializers, "yz", kInt8, { 1 }, { kOutputZeroPoint });
        builder.AddTensor("xr", x_shape, kFloat32);
        builder.AddTensor("wr", w_shape, kFloat32);
        builder.AddTensor("br", { channels }, kFloat32);
        builder.AddTensor("yr", y_shape, kFloat32);
        builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xr" });
        builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" }).AddAttribute("axis", 0);
        builder.AddNode("bdq", "DequantizeLinear", { "b", "bs", "bz" }, { "br" }).AddAttribute("axis", 0);
        auto & conv     = builder.AddNode("conv", "Conv", { "xr", "wr", "br" }, { "yr" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", static_cast<int>(channels));
        conv.AddAttribute("kernel_shape", std::vector<int>{ static_cast<int>(kernel) });
        conv.AddAttribute("strides", std::vector<int>{ static_cast<int>(stride) });
        conv.AddAttribute("dilations", std::vector<int>{ static_cast<int>(dilation) });
        conv.AddAttribute("pads", std::vector<int>{ static_cast<int>(pad_l), static_cast<int>(pad_r) });
        builder.AddNode("yq", "QuantizeLinear", { "yr", "ys", "yz" }, { "y" });

        std::vector<double> ref(batch * out_w * channels);
        for (int64_t b = 0; b < batch; ++b) {
            for (int64_t ow = 0; ow < out_w; ++ow) {
                for (int64_t c = 0; c < channels; ++c) {
                    double acc = b_vals[c];
                    for (int64_t k = 0; k < kernel; ++k) {
                        const int64_t iw = ow * stride + k * dilation - pad_l;
                        if (iw >= 0 && iw < width) {
                            acc += (x_vals[(b * width + iw) * channels + c] - kInputZeroPoint) * w_vals[c * kernel + k];
                        }
                    }
                    acc *= kInputScale * w_scales[c];
                    acc = std::clamp(std::nearbyint(acc / kOutputScale) + kOutputZeroPoint, -128.0, 127.0);
                    ref[(b * out_w + ow) * channels + c] = acc;
                }
            }
        }
        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "x", x_tensor }
        },
                                  initializers, 3, "conv_dw_int8");
        ExpectTensorNear(out.at("y"), kInt8, y_shape, ref, 1.0, 0.0);
    }

    // Dynamic SAME_UPPER 1D depthwise Conv.
    {
        constexpr int64_t channels = 35, kernel = 7, stride = 2;
        GraphBuilder      builder("conv1d_dw_same_upper");
        TensorMap         initializers;
        const Dims        declared{ 1, core::kSpineDynamicDim, channels };
        builder.AddInput("x", declared, kFloat32);
        builder.AddOutput("y", declared, kFloat32);
        std::vector<double> w_vals(channels * kernel);
        for (size_t i = 0; i < w_vals.size(); ++i) {
            w_vals[i] = (static_cast<int64_t>(i * 11 + 3) % 13 - 6) / 16.0;
        }
        AddInitializer(builder, initializers, "w", kFloat32, { channels, 1, kernel }, w_vals);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", static_cast<int>(channels));
        conv.AddAttribute("kernel_shape", std::vector<int>{ static_cast<int>(kernel) });
        conv.AddAttribute("strides", std::vector<int>{ static_cast<int>(stride) });
        conv.AddAttribute("auto_pad", std::string("SAME_UPPER"));

        std::vector<TensorMap>           batches;
        std::vector<std::vector<double>> refs;
        std::vector<Dims>                out_shapes;
        for (const int64_t width : { 17, 32 }) {
            const int64_t       out_w = (width + stride - 1) / stride;
            const int64_t       total = std::max<int64_t>(0, (out_w - 1) * stride + kernel - width);
            const int64_t       pad_l = total / 2;
            std::vector<double> x_vals(width * channels), ref(out_w * channels);
            for (size_t i = 0; i < x_vals.size(); ++i) {
                x_vals[i] = (static_cast<int64_t>(i * 19 + 5) % 23 - 11) / 8.0;
            }
            for (int64_t ow = 0; ow < out_w; ++ow) {
                for (int64_t c = 0; c < channels; ++c) {
                    double acc = 0.0;
                    for (int64_t k = 0; k < kernel; ++k) {
                        const int64_t iw = ow * stride + k - pad_l;
                        if (iw >= 0 && iw < width) {
                            acc += x_vals[iw * channels + c] * w_vals[c * kernel + k];
                        }
                    }
                    ref[ow * channels + c] = acc;
                }
            }
            batches.push_back({
                { "x", MakeTensor(kFloat32, { 1, width, channels }, x_vals) }
            });
            refs.push_back(std::move(ref));
            out_shapes.push_back({ 1, out_w, channels });
        }
        const auto outputs = RunGraphSequence(builder.Build(), batches, initializers, 3, "conv_dw");
        ASSERT_EQ(outputs.size(), batches.size());
        for (size_t i = 0; i < batches.size(); ++i) {
            ExpectTensorNear(outputs[i].at("y"), kFloat32, out_shapes[i], refs[i], 1e-5, 1e-4);
        }
    }
}

TEST(OperatorConvGroupedDepthwise2d, ExecutesFloat32Float16AndInt8AcrossMultipliersAndTails) {
    using namespace core::dtype;

    struct Case {
        int64_t batch, ih, iw, cin, mult, kh, kw, sh, sw, dh, dw, pt, pl, pb, pr;
        bool    with_clip;
    };

    const std::vector<Case> cases = {
        { 1, 16, 16, 48, 2, 7, 7, 2, 2, 1, 1, 3, 3, 3, 3, false }, // FastVLM 7x7 s2 M=2
        { 1, 11, 13, 35, 2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, true  }, // Tail C_in=35 M=2 + Clip
        { 2, 9,  10, 17, 4, 3, 5, 2, 1, 1, 2, 1, 2, 2, 3, true  }, // Tail C_in=17 M=4 asym pad + dilation
        { 1, 8,  9,  65, 2, 3, 3, 1, 2, 1, 1, 1, 1, 1, 1, false }, // >64 channels tail
    };

    for (const auto dtype : { kFloat32, kFloat16 }) {
        for (const auto & tc : cases) {
            SCOPED_TRACE(::testing::Message() << core::DTypeName(dtype) << " cin=" << tc.cin << " M=" << tc.mult
                                              << " k=" << tc.kh << "x" << tc.kw);
            const int64_t cout = tc.cin * tc.mult;
            const int64_t oh   = (tc.ih + tc.pt + tc.pb - ((tc.kh - 1) * tc.dh + 1)) / tc.sh + 1;
            const int64_t ow   = (tc.iw + tc.pl + tc.pr - ((tc.kw - 1) * tc.dw + 1)) / tc.sw + 1;
            const Dims    x_shape{ tc.batch, tc.ih, tc.iw, tc.cin };
            const Dims    w_shape{ cout, 1, tc.kh, tc.kw };
            const Dims    y_shape{ tc.batch, oh, ow, cout };

            std::vector<double> x_vals(tc.batch * tc.ih * tc.iw * tc.cin);
            std::vector<double> w_vals(cout * tc.kh * tc.kw);
            std::vector<double> b_vals(cout);
            for (size_t i = 0; i < x_vals.size(); ++i) {
                x_vals[i] = (static_cast<int64_t>(i * 19 + 5) % 23 - 11) / 16.0;
            }
            for (size_t i = 0; i < w_vals.size(); ++i) {
                w_vals[i] = (static_cast<int64_t>(i * 13 + 7) % 17 - 8) / 32.0;
            }
            for (int64_t c = 0; c < cout; ++c) {
                b_vals[c] = (c * 7 % 11 - 5) / 64.0;
            }

            GraphBuilder builder("conv2d_gdw_float");
            TensorMap    initializers;
            const auto   x_tensor = MakeTensor(dtype, x_shape, x_vals);
            builder.AddInput("x", x_shape, dtype);
            AddInitializer(builder, initializers, "w", dtype, w_shape, w_vals);
            AddInitializer(builder, initializers, "b", dtype, { cout }, b_vals);
            const std::string conv_out = tc.with_clip ? "conv_y" : "y";
            if (tc.with_clip) {
                builder.AddTensor(conv_out, y_shape, dtype);
                AddInitializer(builder, initializers, "lo", dtype, {}, { -0.25 });
                AddInitializer(builder, initializers, "hi", dtype, {}, { 0.75 });
            }
            builder.AddOutput("y", y_shape, dtype);
            auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { conv_out });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("group", static_cast<int>(tc.cin));
            conv.AddAttribute("kernel_shape", std::vector<int>{ static_cast<int>(tc.kh), static_cast<int>(tc.kw) });
            conv.AddAttribute("strides", std::vector<int>{ static_cast<int>(tc.sh), static_cast<int>(tc.sw) });
            conv.AddAttribute("dilations", std::vector<int>{ static_cast<int>(tc.dh), static_cast<int>(tc.dw) });
            conv.AddAttribute("pads", std::vector<int>{ static_cast<int>(tc.pt), static_cast<int>(tc.pl),
                                                        static_cast<int>(tc.pb), static_cast<int>(tc.pr) });
            if (tc.with_clip) {
                builder.AddNode("clip", "Clip", { conv_out, "lo", "hi" }, { "y" });
            }

            const auto          x_ref = Values(x_tensor);
            const auto          w_ref = Values(initializers.at("w"));
            const auto          b_ref = Values(initializers.at("b"));
            std::vector<double> ref(tc.batch * oh * ow * cout);
            for (int64_t n = 0; n < tc.batch; ++n) {
                for (int64_t ohi = 0; ohi < oh; ++ohi) {
                    for (int64_t owi = 0; owi < ow; ++owi) {
                        for (int64_t ic = 0; ic < tc.cin; ++ic) {
                            for (int64_t m = 0; m < tc.mult; ++m) {
                                const int64_t oc  = ic * tc.mult + m;
                                double        acc = b_ref[oc];
                                for (int64_t khi = 0; khi < tc.kh; ++khi) {
                                    const int64_t iy = ohi * tc.sh + khi * tc.dh - tc.pt;
                                    if (iy < 0 || iy >= tc.ih) {
                                        continue;
                                    }
                                    for (int64_t kwi = 0; kwi < tc.kw; ++kwi) {
                                        const int64_t ix = owi * tc.sw + kwi * tc.dw - tc.pl;
                                        if (ix < 0 || ix >= tc.iw) {
                                            continue;
                                        }
                                        acc += x_ref[((n * tc.ih + iy) * tc.iw + ix) * tc.cin + ic] *
                                               w_ref[(oc * tc.kh + khi) * tc.kw + kwi];
                                    }
                                }
                                if (tc.with_clip) {
                                    acc = std::clamp(acc, -0.25, 0.75);
                                }
                                ref[((n * oh + ohi) * ow + owi) * cout + oc] = acc;
                            }
                        }
                    }
                }
            }
            const auto   out  = RunGraph(builder.Build(),
                                         {
                                          { "x", x_tensor }
            },
                                         initializers, 4, "conv_gdw");
            const double atol = dtype == kFloat16 ? 3e-3 : 1e-5;
            const double rtol = dtype == kFloat16 ? 3e-3 : 1e-4;
            ExpectTensorNear(out.at("y"), dtype, y_shape, Values(MakeTensor(dtype, y_shape, ref)), atol, rtol);
        }
    }

    // Static INT8 2D GDW with tail C_in, M in {2, 4}, nonzero in_zp & out_zp, per-channel weight scales.
    for (const int64_t mult : { int64_t(2), int64_t(4) }) {
        SCOPED_TRACE(mult);
        constexpr int64_t   batch = 2, ih = 11, iw = 13, cin = 35, kh = 5, kw = 3, sh = 2, sw = 1, dh = 1, dw = 2;
        constexpr int64_t   pt = 2, pl = 1, pb = 1, pr = 3;
        const int64_t       cout = cin * mult;
        const int64_t       oh   = (ih + pt + pb - ((kh - 1) * dh + 1)) / sh + 1;
        const int64_t       ow   = (iw + pl + pr - ((kw - 1) * dw + 1)) / sw + 1;
        const Dims          x_shape{ batch, ih, iw, cin }, w_shape{ cout, 1, kh, kw }, y_shape{ batch, oh, ow, cout };
        std::vector<double> x_vals(batch * ih * iw * cin), w_vals(cout * kh * kw), b_vals(cout), w_scales(cout),
            b_scales(cout);
        for (size_t i = 0; i < x_vals.size(); ++i) {
            x_vals[i] = kInputZeroPoint + (static_cast<int64_t>(i * 7 + i / 11) % 9 - 4);
        }
        for (size_t i = 0; i < w_vals.size(); ++i) {
            w_vals[i] = static_cast<int64_t>(i * 5 + i / 7) % 7 - 3;
        }
        for (int64_t c = 0; c < cout; ++c) {
            b_vals[c]   = (c * 7) % 19 - 9;
            w_scales[c] = c % 2 ? 1.0 / 8 : 1.0 / 16;
            b_scales[c] = w_scales[c] * kInputScale;
        }
        GraphBuilder builder("conv2d_gdw_int8");
        TensorMap    initializers;
        const auto   x_tensor = MakeTensor(kInt8, x_shape, x_vals);
        builder.AddInput("x", x_shape, kInt8);
        builder.AddOutput("y", y_shape, kInt8);
        AddInitializer(builder, initializers, "w", kInt8, w_shape, w_vals);
        AddInitializer(builder, initializers, "xs", kFloat32, { 1 }, { kInputScale });
        AddInitializer(builder, initializers, "xz", kInt8, { 1 }, { kInputZeroPoint });
        AddInitializer(builder, initializers, "ws", kFloat32, { cout }, w_scales);
        AddInitializer(builder, initializers, "wz", kInt8, { cout }, std::vector<double>(cout, 0));
        AddInitializer(builder, initializers, "b", kInt32, { cout }, b_vals);
        AddInitializer(builder, initializers, "bs", kFloat32, { cout }, b_scales);
        AddInitializer(builder, initializers, "bz", kInt32, { cout }, std::vector<double>(cout, 0));
        AddInitializer(builder, initializers, "ys", kFloat32, { 1 }, { kOutputScale });
        AddInitializer(builder, initializers, "yz", kInt8, { 1 }, { kOutputZeroPoint });
        builder.AddTensor("xr", x_shape, kFloat32);
        builder.AddTensor("wr", w_shape, kFloat32);
        builder.AddTensor("br", { cout }, kFloat32);
        builder.AddTensor("yr", y_shape, kFloat32);
        builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xr" });
        builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" }).AddAttribute("axis", 0);
        builder.AddNode("bdq", "DequantizeLinear", { "b", "bs", "bz" }, { "br" }).AddAttribute("axis", 0);
        auto & conv     = builder.AddNode("conv", "Conv", { "xr", "wr", "br" }, { "yr" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", static_cast<int>(cin));
        conv.AddAttribute("kernel_shape", std::vector<int>{ kh, kw });
        conv.AddAttribute("strides", std::vector<int>{ sh, sw });
        conv.AddAttribute("dilations", std::vector<int>{ dh, dw });
        conv.AddAttribute("pads", std::vector<int>{ pt, pl, pb, pr });
        builder.AddNode("yq", "QuantizeLinear", { "yr", "ys", "yz" }, { "y" });

        std::vector<double> ref(batch * oh * ow * cout);
        for (int64_t n = 0; n < batch; ++n) {
            for (int64_t ohi = 0; ohi < oh; ++ohi) {
                for (int64_t owi = 0; owi < ow; ++owi) {
                    for (int64_t ic = 0; ic < cin; ++ic) {
                        for (int64_t m = 0; m < mult; ++m) {
                            const int64_t oc  = ic * mult + m;
                            double        acc = b_vals[oc];
                            for (int64_t khi = 0; khi < kh; ++khi) {
                                const int64_t iy = ohi * sh + khi * dh - pt;
                                if (iy < 0 || iy >= ih) {
                                    continue;
                                }
                                for (int64_t kwi = 0; kwi < kw; ++kwi) {
                                    const int64_t ix = owi * sw + kwi * dw - pl;
                                    if (ix < 0 || ix >= iw) {
                                        continue;
                                    }
                                    acc += (x_vals[((n * ih + iy) * iw + ix) * cin + ic] - kInputZeroPoint) *
                                           w_vals[(oc * kh + khi) * kw + kwi];
                                }
                            }
                            acc *= kInputScale * w_scales[oc];
                            acc = std::clamp(std::nearbyint(acc / kOutputScale) + kOutputZeroPoint, -128.0, 127.0);
                            ref[((n * oh + ohi) * ow + owi) * cout + oc] = acc;
                        }
                    }
                }
            }
        }
        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "x", x_tensor }
        },
                                  initializers, 3, "conv_gdw_int8");
        ExpectTensorNear(out.at("y"), kInt8, y_shape, ref, 1.0, 0.0);
    }

    // Dynamic 2D SAME_UPPER ReDispatch across varying HxW shapes.
    {
        constexpr int64_t cin = 19, mult = 2, cout = cin * mult, k = 5, s = 2;
        GraphBuilder      builder("conv2d_gdw_same_upper_2d");
        TensorMap         initializers;
        const Dims        x_decl{ 1, core::kSpineDynamicDim, core::kSpineDynamicDim, cin };
        const Dims        y_decl{ 1, core::kSpineDynamicDim, core::kSpineDynamicDim, cout };
        builder.AddInput("x", x_decl, kFloat32);
        builder.AddOutput("y", y_decl, kFloat32);
        std::vector<double> w_vals(cout * k * k);
        for (size_t i = 0; i < w_vals.size(); ++i) {
            w_vals[i] = (static_cast<int64_t>(i * 11 + 3) % 13 - 6) / 16.0;
        }
        AddInitializer(builder, initializers, "w", kFloat32, { cout, 1, k, k }, w_vals);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", static_cast<int>(cin));
        conv.AddAttribute("kernel_shape", std::vector<int>{ k, k });
        conv.AddAttribute("strides", std::vector<int>{ s, s });
        conv.AddAttribute("auto_pad", std::string("SAME_UPPER"));

        std::vector<TensorMap>           batches;
        std::vector<std::vector<double>> refs;
        std::vector<Dims>                out_shapes;
        for (const std::pair<int64_t, int64_t> hw : {
                 std::pair<int64_t, int64_t>{ 9,  11 },
                  { 14, 12 }
        }) {
            const int64_t       ih = hw.first, iw = hw.second;
            const int64_t       oh = (ih + s - 1) / s, ow = (iw + s - 1) / s;
            const int64_t       pt = std::max<int64_t>(0, (oh - 1) * s + k - ih) / 2;
            const int64_t       pl = std::max<int64_t>(0, (ow - 1) * s + k - iw) / 2;
            std::vector<double> x_vals(ih * iw * cin), ref(oh * ow * cout);
            for (size_t i = 0; i < x_vals.size(); ++i) {
                x_vals[i] = (static_cast<int64_t>(i * 17 + 5) % 19 - 9) / 8.0;
            }
            for (int64_t ohi = 0; ohi < oh; ++ohi) {
                for (int64_t owi = 0; owi < ow; ++owi) {
                    for (int64_t ic = 0; ic < cin; ++ic) {
                        for (int64_t m = 0; m < mult; ++m) {
                            const int64_t oc  = ic * mult + m;
                            double        acc = 0.0;
                            for (int64_t khi = 0; khi < k; ++khi) {
                                const int64_t iy = ohi * s + khi - pt;
                                if (iy < 0 || iy >= ih) {
                                    continue;
                                }
                                for (int64_t kwi = 0; kwi < k; ++kwi) {
                                    const int64_t ix = owi * s + kwi - pl;
                                    if (ix < 0 || ix >= iw) {
                                        continue;
                                    }
                                    acc += x_vals[(iy * iw + ix) * cin + ic] * w_vals[(oc * k + khi) * k + kwi];
                                }
                            }
                            ref[(ohi * ow + owi) * cout + oc] = acc;
                        }
                    }
                }
            }
            batches.push_back({
                { "x", MakeTensor(kFloat32, { 1, ih, iw, cin }, x_vals) }
            });
            refs.push_back(std::move(ref));
            out_shapes.push_back({ 1, oh, ow, cout });
        }
        const auto outputs = RunGraphSequence(builder.Build(), batches, initializers, 3, "conv_gdw");
        ASSERT_EQ(outputs.size(), batches.size());
        for (size_t i = 0; i < batches.size(); ++i) {
            ExpectTensorNear(outputs[i].at("y"), kFloat32, out_shapes[i], refs[i], 1e-5, 1e-4);
        }
    }
}

TEST(OperatorConvGroupedDepthwise1d, Executes1dAndDynamicSameUpperAcrossDtypes) {
    using namespace core::dtype;
    // Dynamic SAME_UPPER 1D GDW across FP32 and FP16, M=2 and M=4.
    for (const auto dtype : { kFloat32, kFloat16 }) {
        for (const int64_t mult : { int64_t(2), int64_t(4) }) {
            SCOPED_TRACE(::testing::Message() << core::DTypeName(dtype) << " M=" << mult);
            constexpr int64_t cin = 35, kernel = 7, stride = 2;
            const int64_t     cout = cin * mult;
            GraphBuilder      builder("conv1d_gdw_same_upper");
            TensorMap         initializers;
            const Dims        x_decl{ 1, core::kSpineDynamicDim, cin };
            const Dims        y_decl{ 1, core::kSpineDynamicDim, cout };
            builder.AddInput("x", x_decl, dtype);
            builder.AddOutput("y", y_decl, dtype);
            std::vector<double> w_vals(cout * kernel), b_vals(cout);
            for (size_t i = 0; i < w_vals.size(); ++i) {
                w_vals[i] = (static_cast<int64_t>(i * 11 + 3) % 13 - 6) / 16.0;
            }
            for (int64_t c = 0; c < cout; ++c) {
                b_vals[c] = (c * 3 % 7 - 3) / 32.0;
            }
            AddInitializer(builder, initializers, "w", dtype, { cout, 1, kernel }, w_vals);
            AddInitializer(builder, initializers, "b", dtype, { cout }, b_vals);
            auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { "y" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("group", static_cast<int>(cin));
            conv.AddAttribute("kernel_shape", std::vector<int>{ static_cast<int>(kernel) });
            conv.AddAttribute("strides", std::vector<int>{ static_cast<int>(stride) });
            conv.AddAttribute("auto_pad", std::string("SAME_UPPER"));

            const auto                       w_ref = Values(initializers.at("w"));
            const auto                       b_ref = Values(initializers.at("b"));
            std::vector<TensorMap>           batches;
            std::vector<std::vector<double>> refs;
            std::vector<Dims>                out_shapes;
            for (const int64_t width : { int64_t(17), int64_t(32) }) {
                const int64_t       out_w = (width + stride - 1) / stride;
                const int64_t       total = std::max<int64_t>(0, (out_w - 1) * stride + kernel - width);
                const int64_t       pad_l = total / 2;
                std::vector<double> x_vals(width * cin), ref(out_w * cout);
                for (size_t i = 0; i < x_vals.size(); ++i) {
                    x_vals[i] = (static_cast<int64_t>(i * 19 + 5) % 23 - 11) / 8.0;
                }
                const auto x_tensor = MakeTensor(dtype, { 1, width, cin }, x_vals);
                const auto x_ref    = Values(x_tensor);
                for (int64_t owi = 0; owi < out_w; ++owi) {
                    for (int64_t ic = 0; ic < cin; ++ic) {
                        for (int64_t m = 0; m < mult; ++m) {
                            const int64_t oc  = ic * mult + m;
                            double        acc = b_ref[oc];
                            for (int64_t k = 0; k < kernel; ++k) {
                                const int64_t iw = owi * stride + k - pad_l;
                                if (iw >= 0 && iw < width) {
                                    acc += x_ref[iw * cin + ic] * w_ref[oc * kernel + k];
                                }
                            }
                            ref[owi * cout + oc] = acc;
                        }
                    }
                }
                batches.push_back({
                    { "x", x_tensor }
                });
                refs.push_back(Values(MakeTensor(dtype, { 1, out_w, cout }, ref)));
                out_shapes.push_back({ 1, out_w, cout });
            }
            const auto   outputs = RunGraphSequence(builder.Build(), batches, initializers, 3, "conv_gdw");
            const double atol    = dtype == kFloat16 ? 3e-3 : 1e-5;
            const double rtol    = dtype == kFloat16 ? 3e-3 : 1e-4;
            ASSERT_EQ(outputs.size(), batches.size());
            for (size_t i = 0; i < batches.size(); ++i) {
                ExpectTensorNear(outputs[i].at("y"), dtype, out_shapes[i], refs[i], atol, rtol);
            }
        }
    }

    // Static INT8 1D GDW with tail C_in = 19, M = 2, asymmetric pads.
    {
        constexpr int64_t   batch = 2, width = 23, cin = 19, mult = 2, kernel = 5, stride = 2, pad_l = 1, pad_r = 2;
        constexpr int64_t   cout  = cin * mult;
        constexpr int64_t   out_w = (width + pad_l + pad_r - kernel) / stride + 1;
        const Dims          x_shape{ batch, width, cin }, w_shape{ cout, 1, kernel }, y_shape{ batch, out_w, cout };
        std::vector<double> x_vals(batch * width * cin), w_vals(cout * kernel), b_vals(cout), w_scales(cout),
            b_scales(cout);
        for (size_t i = 0; i < x_vals.size(); ++i) {
            x_vals[i] = kInputZeroPoint + (static_cast<int64_t>(i * 7 + 3) % 9 - 4);
        }
        for (size_t i = 0; i < w_vals.size(); ++i) {
            w_vals[i] = static_cast<int64_t>(i * 5 + 1) % 7 - 3;
        }
        for (int64_t c = 0; c < cout; ++c) {
            b_vals[c]   = (c * 5) % 13 - 6;
            w_scales[c] = c % 2 ? 1.0 / 8 : 1.0 / 16;
            b_scales[c] = w_scales[c] * kInputScale;
        }
        GraphBuilder builder("conv1d_gdw_int8");
        TensorMap    initializers;
        const auto   x_tensor = MakeTensor(kInt8, x_shape, x_vals);
        builder.AddInput("x", x_shape, kInt8);
        builder.AddOutput("y", y_shape, kInt8);
        AddInitializer(builder, initializers, "w", kInt8, w_shape, w_vals);
        AddInitializer(builder, initializers, "xs", kFloat32, { 1 }, { kInputScale });
        AddInitializer(builder, initializers, "xz", kInt8, { 1 }, { kInputZeroPoint });
        AddInitializer(builder, initializers, "ws", kFloat32, { cout }, w_scales);
        AddInitializer(builder, initializers, "wz", kInt8, { cout }, std::vector<double>(cout, 0));
        AddInitializer(builder, initializers, "b", kInt32, { cout }, b_vals);
        AddInitializer(builder, initializers, "bs", kFloat32, { cout }, b_scales);
        AddInitializer(builder, initializers, "bz", kInt32, { cout }, std::vector<double>(cout, 0));
        AddInitializer(builder, initializers, "ys", kFloat32, { 1 }, { kOutputScale });
        AddInitializer(builder, initializers, "yz", kInt8, { 1 }, { kOutputZeroPoint });
        builder.AddTensor("xr", x_shape, kFloat32);
        builder.AddTensor("wr", w_shape, kFloat32);
        builder.AddTensor("br", { cout }, kFloat32);
        builder.AddTensor("yr", y_shape, kFloat32);
        builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xr" });
        builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" }).AddAttribute("axis", 0);
        builder.AddNode("bdq", "DequantizeLinear", { "b", "bs", "bz" }, { "br" }).AddAttribute("axis", 0);
        auto & conv     = builder.AddNode("conv", "Conv", { "xr", "wr", "br" }, { "yr" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", static_cast<int>(cin));
        conv.AddAttribute("kernel_shape", std::vector<int>{ kernel });
        conv.AddAttribute("strides", std::vector<int>{ stride });
        conv.AddAttribute("pads", std::vector<int>{ pad_l, pad_r });
        builder.AddNode("yq", "QuantizeLinear", { "yr", "ys", "yz" }, { "y" });

        std::vector<double> ref(batch * out_w * cout);
        for (int64_t b = 0; b < batch; ++b) {
            for (int64_t owi = 0; owi < out_w; ++owi) {
                for (int64_t ic = 0; ic < cin; ++ic) {
                    for (int64_t m = 0; m < mult; ++m) {
                        const int64_t oc  = ic * mult + m;
                        double        acc = b_vals[oc];
                        for (int64_t k = 0; k < kernel; ++k) {
                            const int64_t iw = owi * stride + k - pad_l;
                            if (iw >= 0 && iw < width) {
                                acc +=
                                    (x_vals[(b * width + iw) * cin + ic] - kInputZeroPoint) * w_vals[oc * kernel + k];
                            }
                        }
                        acc *= kInputScale * w_scales[oc];
                        acc = std::clamp(std::nearbyint(acc / kOutputScale) + kOutputZeroPoint, -128.0, 127.0);
                        ref[(b * out_w + owi) * cout + oc] = acc;
                    }
                }
            }
        }
        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "x", x_tensor }
        },
                                  initializers, 3, "conv_gdw_int8");
        ExpectTensorNear(out.at("y"), kInt8, y_shape, ref, 1.0, 0.0);
    }
}
}  // namespace spacemit::test
