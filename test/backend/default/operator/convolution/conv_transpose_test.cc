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
    const bool   quantized = test.precision == Precision::StaticInt8;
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
        if (quantized) {
            result[index] = std::clamp(std::nearbyint(result[index] / 0.125) - 11, -128.0, 127.0);
        }
    }
    return result;
}

class OperatorConvTranspose : public ::testing::TestWithParam<ConvTransposeCase> {};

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

INSTANTIATE_TEST_SUITE_P(All,
                         OperatorConvTranspose,
                         ::testing::ValuesIn(Cases()),
                         [](const ::testing::TestParamInfo<ConvTransposeCase> & info) {
                             return info.param.name + "_" + PrecisionName(info.param.precision);
                         });
}  // namespace
}  // namespace spacemit::test
