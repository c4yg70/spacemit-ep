// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
struct ConvTransposeCase {
    std::string name;
    Precision   precision;
    Dims        spatial, kernel, strides, dilations, pads, output_padding, output_size;
    int64_t     batch, input_channels, output_channels, groups;
};

int64_t Count(const Dims & shape) {
    return std::accumulate(shape.begin(), shape.end(), int64_t{ 1 }, std::multiplies<>());
}

Dims Coordinate(int64_t index, const Dims & shape) {
    Dims result(shape.size());
    for (size_t axis = shape.size(); axis > 0; --axis) {
        result[axis - 1] = index % shape[axis - 1];
        index /= shape[axis - 1];
    }
    return result;
}

// Scatter from every input coordinate into the ONNX output domain. The oracle
// has no dependency on production geometry, tap packing or gather scheduling.
std::vector<double> Reference(const ConvTransposeCase &   test,
                              const Dims &                output_shape,
                              const std::vector<double> & input,
                              const std::vector<double> & weight,
                              const std::vector<double> & bias,
                              const std::vector<double> & weight_scales) {
    const size_t rank = test.spatial.size();
    const Dims   output_spatial(output_shape.begin() + 1, output_shape.end() - 1);
    const auto   iv = Count(test.spatial), ov = Count(output_spatial), kv = Count(test.kernel);
    const auto   ic = test.input_channels, oc = test.output_channels, ig = ic / test.groups, og = oc / test.groups;
    const bool   quantized = test.precision == Precision::StaticInt8 || test.precision == Precision::DynamicInt8;
    std::vector<double> result(Count(output_shape), 0);
    for (int64_t batch = 0; batch < test.batch; ++batch) {
        for (int64_t position = 0; position < iv; ++position) {
            const auto coordinate = Coordinate(position, test.spatial);
            for (int64_t tap = 0; tap < kv; ++tap) {
                const auto offset          = Coordinate(tap, test.kernel);
                int64_t    output_position = 0;
                bool       inside          = true;
                for (size_t axis = 0; axis < rank; ++axis) {
                    // output_size overrides pads. These cases enlarge the
                    // natural domain, so the leading pad is zero on every axis.
                    const auto pad = test.output_size.empty() ? test.pads[axis] : 0;
                    const auto out = coordinate[axis] * test.strides[axis] + offset[axis] * test.dilations[axis] - pad;
                    if (out < 0 || out >= output_spatial[axis]) {
                        inside = false;
                        break;
                    }
                    output_position = output_position * output_spatial[axis] + out;
                }
                if (!inside) {
                    continue;
                }
                for (int64_t channel = 0; channel < ic; ++channel) {
                    const auto group = channel / ig;
                    const auto x     = input[(batch * iv + position) * ic + channel] - (quantized ? 7 : 0);
                    for (int64_t out = 0; out < og; ++out) {
                        result[(batch * ov + output_position) * oc + group * og + out] +=
                            x * weight[(channel * og + out) * kv + tap];
                    }
                }
            }
        }
    }
    for (size_t index = 0; index < result.size(); ++index) {
        const auto channel = index % oc;
        if (quantized) {
            result[index] *= 0.125 * weight_scales[channel % og];
        }
        result[index] += bias[channel];
        if (test.precision == Precision::StaticInt8) {
            result[index] = std::clamp(std::nearbyint(result[index] / 0.125) - 11, -128.0, 127.0);
        }
    }
    return result;
}

class OperatorConvTranspose : public ::testing::TestWithParam<ConvTransposeCase> {};

TEST(OperatorConvolutionQdq, NonzeroWeightZeroPointPreservesFloatingComputeWithAndWithoutOutputQ) {
    using namespace core::dtype;
    for (const bool transpose : { false, true }) {
        for (const bool tail_q : { false, true }) {
            SCOPED_TRACE(::testing::Message() << "transpose=" << transpose << " output_q=" << tail_q);
            const Dims   input{ 1, 2, 2, 1 }, output{ 1, 2, 2, 2 };
            const Dims   weights = transpose ? Dims{ 1, 2, 1, 1 } : Dims{ 2, 1, 1, 1 };
            GraphBuilder builder("asymmetric_conv_weight");
            TensorMap    initializers;
            builder.AddInput("x", input, kInt8);
            builder.AddInput("b", { 2 }, kFloat32);
            AddInitializer(builder, initializers, "w", kInt8, weights, { 2, 5 });
            AddInitializer(builder, initializers, "xs", kFloat32, {}, { .5 });
            AddInitializer(builder, initializers, "xz", kInt8, {}, { 2 });
            AddInitializer(builder, initializers, "ws", kFloat32, { 2 }, { .5, 1 });
            AddInitializer(builder, initializers, "wz", kInt8, { 2 }, { 0, 3 });
            builder.AddTensor("xr", input, kFloat32);
            builder.AddTensor("wr", weights, kFloat32);
            builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xr" });
            builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" })
                .AddAttribute("axis", transpose ? 1 : 0);
            builder.AddOutput("y", output, tail_q ? kInt8 : kFloat32);
            if (tail_q) {
                builder.AddTensor("yr", output, kFloat32);
            }
            auto & conv     = builder.AddNode("conv", transpose ? "ConvTranspose" : "Conv", { "xr", "wr", "b" },
                                              { tail_q ? "yr" : "y" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("kernel_shape", Dims{ 1, 1 });
            if (tail_q) {
                AddInitializer(builder, initializers, "ys", kFloat32, {}, { 1 });
                AddInitializer(builder, initializers, "yz", kInt8, {}, { 0 });
                builder.AddNode("q", "QuantizeLinear", { "yr", "ys", "yz" }, { "y" });
            }
            const auto result = RunGraph(builder.Build(),
                                         {
                                             { "x", MakeTensor(kInt8,    input, { 4, 6, 8, 10 }) },
                                             { "b", MakeTensor(kFloat32, { 2 }, { 1, -1 })       }
            },
                                         initializers, 2, transpose ? "conv_transpose_nd_mmt4d" : "conv_nd_mmt4d");
            ExpectTensorNear(result.at("y"), tail_q ? kInt8 : kFloat32, output, { 2, 1, 3, 3, 4, 5, 5, 7 }, 0);
        }
    }
}

TEST(OperatorConvTransposeRealOutput, UsesEachFramesZeroPointForOverlappingTaps) {
    using namespace core::dtype;
    for (int rank : { 1, 2, 3 }) {
        for (auto dtype : { kFloat16, kFloat32 }) {
            SCOPED_TRACE(::testing::Message() << "rank=" << rank << " dtype=" << core::DTypeName(dtype));
            GraphBuilder builder("runtime_transpose_encoding");
            TensorMap    initializers;
            Dims         input(rank + 2, 1), weights(rank + 2, 1);
            input[rank]     = 3;
            input.back()    = 2;
            weights.front() = 2;
            weights.back()  = 2;
            auto output     = input;
            output[rank]    = 4;
            builder.AddInput("x", input, dtype);
            builder.AddInput("bias", { 2 }, dtype);
            AddInitializer(builder, initializers, "codes", kInt8, weights, { 2, 4, -2, 2 });
            AddInitializer(builder, initializers, "ws", dtype, {}, { .5 });
            AddInitializer(builder, initializers, "zero", kInt8, {}, { 0 });
            builder.AddTensor("weight", weights, dtype);
            builder.AddNode("decode", "DequantizeLinear", { "codes", "ws", "zero" }, { "weight" }).SetSinceVersion(19);
            builder.AddOutput("y", output, dtype);
            auto & conv     = builder.AddNode("transpose", "ConvTranspose", { "x", "weight", "bias" }, { "y" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("group", 2);
            const TensorMap first{
                { "x",    MakeTensor(dtype, input, { 0, .25, 1.75, 255, 4, 8 }) },
                { "bias", MakeTensor(dtype, { 2 }, { .5, -.25 })                }
            };
            const TensorMap second{
                { "x",    MakeTensor(dtype, input, { -64, -.125, 1.125, 63.5, 2.5, -1.5 }) },
                { "bias", MakeTensor(dtype, { 2 }, { -1, 2 })                              }
            };
            const auto actual =
                RunGraphSequence(builder.Build(), { first, second }, initializers, 2, "conv_transpose_nd_mmt4d_int8");
            // The frames have (scale, signed zero point) of (1, -128) and (0.5, 0).
            // Each overlapping tap contributes its own correction before the bias is added once.
            ExpectTensorNear(actual[0].at("y"), dtype, output, { .5, -.25, 2.5, -255.25, 8.5, 246.75, 8.5, 7.75 }, 0);
            ExpectTensorNear(actual[1].at("y"), dtype, output, { -65, 2, -128, -61.5, 3.5, 67, 4, .5 }, 0);
        }
    }
}

TEST(OperatorConvTransposeRealOutput, AppliesChannelScaleAndRuntimeBiasAfterIntegerAccumulation) {
    using namespace core::dtype;
    const std::vector<double> x{ 5, 1, 7, 5 }, w{ 1, 2, 3, -1, -2, 1, 4, 2 }, scales{ .5, .25 };
    for (int rank : { 1, 2, 3 }) {
        SCOPED_TRACE(rank);
        // Exercise both overlapping taps and the 2D disjoint-tap path. The
        // per-group output scales repeat, while each bias channel is distinct.
        const auto dtype = rank == 1 ? kFloat32 : kFloat16;
        Dims       spatial(rank, 1), kernel(rank, 1), strides(rank, 1);
        spatial.back() = kernel.back() = 2;
        strides.back()                 = rank == 2 ? 2 : 1;
        const ConvTransposeCase test{ "real_output",
                                      Precision::DynamicInt8,
                                      spatial,
                                      kernel,
                                      strides,
                                      Dims(rank, 1),
                                      Dims(2 * rank, 0),
                                      Dims(rank, 0),
                                      {},
                                      1,
                                      2,
                                      4,
                                      2 };
        Dims                    input(rank + 2, 1), output(rank + 2, 1), weight{ 2, 2 };
        input[rank]   = 2;
        input.back()  = 2;
        output[rank]  = 2 + strides.back();
        output.back() = 4;
        weight.insert(weight.end(), kernel.begin(), kernel.end());

        GraphBuilder builder("conv_transpose_real_output");
        TensorMap    initializers;
        builder.AddInput("x", input, kInt8);
        builder.AddInput("bias", { 4 }, dtype);
        AddInitializer(builder, initializers, "w", kInt8, weight, w);
        AddInitializer(builder, initializers, "xs", dtype, {}, { .125 });
        AddInitializer(builder, initializers, "xz", kInt8, {}, { 7 });
        AddInitializer(builder, initializers, "ws", dtype, { 2 }, scales);
        AddInitializer(builder, initializers, "wz", kInt8, { 2 }, { 0, 0 });
        builder.AddTensor("xr", input, dtype);
        builder.AddTensor("wr", weight, dtype);
        builder.AddOutput("y", output, dtype);
        builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xr" }).SetSinceVersion(19);
        auto & wdq = builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" });
        wdq.SetSinceVersion(19);
        wdq.AddAttribute("axis", 1);
        auto & conv     = builder.AddNode("conv", "ConvTranspose", { "xr", "wr", "bias" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", 2);
        conv.AddAttribute("strides", strides);
        const std::vector<std::vector<double>> biases{
            { .25, -.5, 150,  -2   },
            { -2,  5,   -200, .125 }
        };
        std::vector<TensorMap> frames;
        for (const auto & bias : biases) {
            frames.push_back({
                { "x",    MakeTensor(kInt8, input, x)    },
                { "bias", MakeTensor(dtype, { 4 }, bias) }
            });
        }
        const auto actual = RunGraphSequence(builder.Build(), frames, initializers, 2, "conv_transpose_nd_mmt4d_int8");
        for (size_t i = 0; i < frames.size(); ++i) {
            const auto expected = Reference(test, output, x, w, biases[i], scales);
            ExpectTensorNear(actual.at(i).at("y"), dtype, output, Values(MakeTensor(dtype, output, expected)), 0);
        }
    }
}

TEST(OperatorConvolutionQdq, HalfDecodesKeepTheirRoundingAndAsymmetricWeightsInTheRealDomain) {
    using namespace core::dtype;
    const Dims input{ 1, 1, 1, 1 }, output{ 1, 1, 1, 2 };
    for (bool transpose : { false, true }) {
        for (const auto & encoding : {
                 std::pair<double, int>{ .125, 0 },
                  { .1,   0 },
                  { .5,   1 }
        }) {
            const auto [input_scale, weight_zero] = encoding;
            SCOPED_TRACE(::testing::Message()
                         << "transpose=" << transpose << " xs=" << input_scale << " wz=" << weight_zero);
            const Dims   weight = transpose ? Dims{ 1, 2, 1, 1 } : Dims{ 2, 1, 1, 1 };
            GraphBuilder builder("conv_half_decode");
            TensorMap    initializers;
            builder.AddInput("x", input, kInt8);
            AddInitializer(builder, initializers, "w", kInt8, weight, { 2, 6 });
            AddInitializer(builder, initializers, "xs", kFloat16, {}, { input_scale });
            AddInitializer(builder, initializers, "xz", kInt8, {}, { 0 });
            AddInitializer(builder, initializers, "ws", kFloat16, { 2 }, { .5, .25 });
            AddInitializer(builder, initializers, "wz", kInt8, { 2 }, { double(weight_zero), 0 });
            builder.AddTensor("xr", input, kFloat16);
            builder.AddTensor("wr", weight, kFloat16);
            builder.AddOutput("y", output, kFloat16);
            builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xr" }).SetSinceVersion(19);
            auto & wdq = builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" });
            wdq.SetSinceVersion(19);
            wdq.AddAttribute("axis", transpose ? 1 : 0);
            auto & conv     = builder.AddNode("conv", transpose ? "ConvTranspose" : "Conv", { "xr", "wr" }, { "y" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("kernel_shape", Dims{ 1, 1 });

            std::string dispatch = transpose ? "conv_transpose_nd_mmt4d" : "conv_nd_mmt4d";
            if (input_scale == .125 && weight_zero == 0) {
                dispatch += "_int8";
            }
            const auto   result   = RunGraph(builder.Build(),
                                             {
                                             { "x", MakeTensor(kInt8, input, { 3 }) }
            },
                                             initializers, 2, dispatch);
            const double xs       = Values(initializers.at("xs")).front();
            const double x        = Values(MakeTensor(kFloat16, {}, { 3 * xs })).front();
            const auto   expected = Values(MakeTensor(kFloat16, output, { x * (2 - weight_zero) * .5, x * 1.5 }));
            ExpectTensorNear(result.at("y"), kFloat16, output, expected, 0);
        }
    }
}

TEST_P(OperatorConvTranspose, PreservesScatterGeometryAndFinalizesOverlapsOnce) {
    const auto   test      = GetParam();
    const auto   dtype     = StorageType(test.precision);
    const bool   quantized = test.precision == Precision::StaticInt8;
    const size_t rank      = test.spatial.size();
    const auto   ic = test.input_channels, oc = test.output_channels, og = oc / test.groups;
    Dims         input_shape{ test.batch }, output_shape{ test.batch }, weight_shape{ ic, og };
    input_shape.insert(input_shape.end(), test.spatial.begin(), test.spatial.end());
    input_shape.push_back(ic);
    weight_shape.insert(weight_shape.end(), test.kernel.begin(), test.kernel.end());
    for (size_t axis = 0; axis < rank; ++axis) {
        output_shape.push_back(test.output_size.empty() ?
                                   (test.spatial[axis] - 1) * test.strides[axis] +
                                       (test.kernel[axis] - 1) * test.dilations[axis] + 1 + test.output_padding[axis] -
                                       test.pads[axis] - test.pads[axis + rank] :
                                   test.output_size[axis]);
    }
    output_shape.push_back(oc);
    std::vector<double> weights(Count(weight_shape)), scales(og), bias(oc);
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = (int64_t(i * 13 + i / 7) % 13 - 6) * (quantized ? 1 : 0.03125);
    }
    for (int64_t i = 0; i < og; ++i) {
        scales[i] = i % 2 ? 0.0625 : 0.125;
    }
    for (int64_t i = 0; i < oc; ++i) {
        bias[i] = (i * 11 % 15 - 7) * 0.0625;
    }
    if (quantized) {
        bias.back() = 32;  // Final saturation also applies to cells without input contributions.
    }

    GraphBuilder builder("operator_conv_transpose");
    TensorMap    initializers;
    builder.AddInput("x", input_shape, dtype);
    builder.AddOutput("y", output_shape, dtype);
    AddInitializer(builder, initializers, "w", dtype, weight_shape, weights);
    std::string x = "x", w = "w", y = "y";
    if (quantized) {
        AddInitializer(builder, initializers, "xs", core::dtype::kFloat32, { 1 }, { 0.125 });
        AddInitializer(builder, initializers, "xz", core::dtype::kInt8, { 1 }, { 7 });
        AddInitializer(builder, initializers, "ws", core::dtype::kFloat32, { og }, scales);
        AddInitializer(builder, initializers, "wz", core::dtype::kInt8, { og }, std::vector<double>(og, 0));
        AddInitializer(builder, initializers, "ys", core::dtype::kFloat32, { 1 }, { 0.125 });
        AddInitializer(builder, initializers, "yz", core::dtype::kInt8, { 1 }, { -11 });
        AddInitializer(builder, initializers, "b", core::dtype::kFloat32, { oc }, bias);
        builder.AddTensor("xr", input_shape, core::dtype::kFloat32);
        builder.AddTensor("wr", weight_shape, core::dtype::kFloat32);
        builder.AddTensor("yr", output_shape, core::dtype::kFloat32);
        builder.AddNode("input_dq", "DequantizeLinear", { "x", "xs", "xz" }, { "xr" });
        builder.AddNode("weight_dq", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" })
            .AddAttribute("axis", rank == 3 ? -4 : 1);
        x = "xr";
        w = "wr";
        y = "yr";
    } else {
        builder.AddInput("b", { oc }, dtype);
    }
    auto & conv     = builder.AddNode("conv_transpose", "ConvTranspose", { x, w, "b" }, { y });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("data_format", rank == 1 ? "NWC" : rank == 2 ? "NHWC" : "NDHWC");
    conv.AddAttribute("kernel_shape", test.kernel);
    conv.AddAttribute("strides", test.strides);
    conv.AddAttribute("dilations", test.dilations);
    conv.AddAttribute("pads", test.pads);
    conv.AddAttribute("output_padding", test.output_padding);
    conv.AddAttribute("group", static_cast<int>(test.groups));
    if (!test.output_size.empty()) {
        conv.AddAttribute("output_shape", test.output_size);
    }
    if (quantized) {
        builder.AddNode("output_q", "QuantizeLinear", { y, "ys", "yz" }, { "y" });
    }

    std::vector<TensorMap>           inputs;
    std::vector<std::vector<double>> expected;
    for (int frame = 0; frame < 2; ++frame) {
        std::vector<double> data(Count(input_shape)), current_bias = bias;
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = (int64_t(i * 7 + i / 11 + frame * 3) % 15 - 7) * (quantized ? 1 : 0.125) + (quantized ? 7 : 0);
        }
        TensorMap values{
            { "x", MakeTensor(dtype, input_shape, data) }
        };
        if (!quantized) {
            for (auto & value : current_bias) {
                value += frame * 0.125;
            }
            values.emplace("b", MakeTensor(dtype, { oc }, current_bias));
            current_bias = Values(values.at("b"));
        }
        expected.push_back(
            Reference(test, output_shape, Values(values.at("x")), Values(initializers.at("w")), current_bias, scales));
        inputs.push_back(std::move(values));
    }
    const auto actual = RunGraphSequence(builder.Build(), inputs, initializers, 3);
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t frame = 0; frame < actual.size(); ++frame) {
        SCOPED_TRACE(frame);
        ExpectTensorNear(actual[frame].at("y"), dtype, output_shape, expected[frame],
                         quantized                      ? 0 :
                         dtype == core::dtype::kFloat16 ? 0.005 :
                                                          1e-5,
                         dtype == core::dtype::kFloat16 ? 0.005 : 0);
    }
}

std::vector<ConvTransposeCase> Cases() {
    std::vector<ConvTransposeCase> result;
    for (auto precision : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
        result.push_back({
            "one_dimensional_grouped_tails",
            precision,
            { 7 },
            { 3 },
            { 2 },
            { 2 },
            { 1, 2 },
            { 1 },
            {},
            2,
            18,
            38,
            2
        });
        result.push_back({
            "two_dimensional_upsample",
            precision,
            { 5, 7 },
            { 2, 2 },
            { 2, 2 },
            { 1, 1 },
            { 0, 0, 0, 0 },
            { 0, 0 },
            {},
            1,
            32,
            32,
            1
        });
        result.push_back({
            "two_dimensional_dilated_overlap",
            precision,
            { 3, 5 },
            { 3, 2 },
            { 1, 2 },
            { 2, 1 },
            { 1, 0, 2, 1 },
            { 0, 1 },
            {},
            2,
            10,
            14,
            2
        });
        result.push_back({
            "three_dimensional_depth_overlap",
            precision,
            { 3, 4, 5 },
            { 2, 3, 2 },
            { 1, 2, 1 },
            { 2, 1, 2 },
            { 1, 1, 0, 0, 2, 1 },
            { 0, 1, 0 },
            {},
            2,
            6,
            10,
            2
        });
        result.push_back({
            "three_dimensional_output_domain_holes",
            precision,
            { 2, 2, 3 },
            { 2, 2, 2 },
            { 2, 2, 2 },
            { 1, 1, 1 },
            { 1, 1, 1, 1, 1, 1 },
            { 0, 0, 0 },
            { 7, 8, 10 },
            1,
            5,
            9,
            1
        });
    }
    return result;
}

INSTANTIATE_TEST_SUITE_P(Fast,
                         OperatorConvTranspose,
                         ::testing::ValuesIn(Cases()),
                         [](const ::testing::TestParamInfo<ConvTransposeCase> & info) {
                             return info.param.name + "_" + PrecisionName(info.param.precision);
                         });

TEST(OperatorConvTransposeDynamic, DynamicSpatial1DRebindsAcrossLengths) {
    constexpr auto dynamic = core::kSpineDynamicDim;
    const int64_t  ic = 4, oc = 4, k = 4;
    GraphBuilder   builder("conv1d_transpose_dynamic");
    TensorMap      initializers;
    builder.AddInput("x", { dynamic, dynamic, ic }, core::dtype::kFloat32);
    std::vector<double> weight(ic * oc * k);
    for (size_t i = 0; i < weight.size(); ++i) {
        weight[i] = static_cast<double>(static_cast<int>(i % 7) - 3) * 0.25;
    }
    const std::vector<double> bias{ 0.1, -0.2, 0.3, -0.4 };
    AddInitializer(builder, initializers, "w", core::dtype::kFloat32, { ic, oc, k }, weight);
    AddInitializer(builder, initializers, "b", core::dtype::kFloat32, { oc }, bias);
    builder.AddOutput("y", { dynamic, dynamic, oc }, core::dtype::kFloat32);
    auto & conv     = builder.AddNode("ct", "ConvTranspose", { "x", "w", "b" }, { "y" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("data_format", std::string("NWC"));
    conv.AddAttribute("kernel_shape", Dims{ k });
    conv.AddAttribute("strides", Dims{ 2 });
    conv.AddAttribute("dilations", Dims{ 1 });
    conv.AddAttribute("pads", Dims{ 1, 1 });
    conv.AddAttribute("group", 1);

    const auto make_input = [&](int64_t batch, int64_t length) {
        std::vector<double> vals(batch * length * ic);
        for (size_t i = 0; i < vals.size(); ++i) {
            vals[i] = static_cast<double>(static_cast<int>(i % 11) - 5) * 0.125;
        }
        return vals;
    };
    const std::vector<std::pair<int64_t, int64_t>> frames{
        { 1, 5 },
        { 2, 9 },
        { 1, 5 }
    };
    std::vector<TensorMap>           inputs;
    std::vector<std::vector<double>> raw_inputs;
    for (const auto & [batch, length] : frames) {
        raw_inputs.push_back(make_input(batch, length));
        inputs.push_back({
            { "x", MakeTensor(core::dtype::kFloat32, { batch, length, ic }, raw_inputs.back()) }
        });
    }
    const auto results = RunGraphSequence(builder.Build(), inputs, initializers);
    for (size_t i = 0; i < frames.size(); ++i) {
        const auto [batch, length] = frames[i];
        const ConvTransposeCase spec{
            "dyn", Precision::F32, { length },
              { k },
              { 2 },
              { 1 },
              { 1, 1 },
              { 0 },
              {},
              batch, ic, oc, 1
        };
        const Dims out_shape{ batch, length * 2, oc };
        const auto expected = Reference(spec, out_shape, raw_inputs[i], weight, bias, {});
        ExpectTensorNear(results[i].at("y"), core::dtype::kFloat32, out_shape, expected, 1e-4);
    }
}
}  // namespace
}  // namespace spacemit::test
