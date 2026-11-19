// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"
#include "spert.hpp"

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
constexpr double kInputScale = 1.0 / 8, kOutputScale = 1.0 / 8;
constexpr int    kInputZeroPoint = 3, kOutputZeroPoint = -9;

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
}  // namespace spacemit::test
