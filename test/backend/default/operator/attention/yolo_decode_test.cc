// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "operator_test_utils.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
struct DecodeCase {
    DType dtype;
    bool  large;
};

float RoundDecode(double value, DType dtype) {
    return dtype == core::dtype::kFloat16 ? float(_Float16(value)) : float(value);
}

class OperatorYoloDecode : public ::testing::TestWithParam<DecodeCase> {};

TEST(OperatorYoloDecodeImport, UsesFunctionProjectionOffsetsAndCenterDivisor) {
    using namespace core::dtype;
    GraphBuilder builder("custom_yolo_decode");
    TensorMap    initializers;
    builder.AddInput("raw", { 1, 9, 2 }, kFloat16);
    AddInitializer(builder, initializers, "projection", kFloat32, { 2 }, { 1, 3 });
    builder.AddInput("left", { 1, 2, 2 }, kFloat32);
    builder.AddInput("right", { 1, 2, 2 }, kFloat32);
    builder.AddInput("scale", { 1, 2 }, kFloat32);
    builder.AddOutput("y", { -1, -1, -1 }, kFloat16);
    auto & node = builder.AddNode("decode", "YoloDecode", { "raw", "projection", "left", "right", "scale" }, { "y" });
    node.OpDomain() = "spacemit_functions";
    node.SetSinceVersion(1);
    node.AddAttribute("num_class", 1);
    node.AddAttribute("reg_max", 2);

    // Equal bin logits project to (1 + 3) / 2 on all four sides.
    std::vector<double> raw(18, 0.);
    raw.back() = std::log(3.);
    TensorMap inputs{
        { "raw",   MakeTensor(kFloat16, { 1, 9, 2 }, raw)              },
        { "left",  MakeTensor(kFloat32, { 1, 2, 2 }, { 2, 4, 7, 9 })   },
        { "right", MakeTensor(kFloat32, { 1, 2, 2 }, { 5, 9, 11, 15 }) },
        { "scale", MakeTensor(kFloat32, { 1, 2 },    { .5, 2 })        },
    };
    auto graph = builder.Build();
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
    const auto outputs = RunGraph(std::move(graph), inputs, initializers, 2, "yolo_decode");
    ExpectTensorNear(outputs.at("y"), kFloat16, { 1, 5, 2 }, { 1.75, 13, 4.5, 24, 3.5, 18, 4, 20, .5, .75 }, .001);
}

TEST_P(OperatorYoloDecode, FusedDflMatchesReferenceWithLiveBroadcastOperands) {
    const auto    test = GetParam();
    const int64_t n = test.large ? 2 : 1, g = test.large ? 6 : 4, x = test.large ? 7 : 4;
    const int64_t c = test.large ? 5 : 3, f = test.large ? 67 : 7, channels = g * x + c;
    const auto    dtype = test.dtype;
    const Dims    raw_shape{ n, channels, f }, left_shape{ test.large ? n : 1, g / 2, test.large ? 1 : f };
    const Dims    right_shape{ test.large ? 1 : n, g / 2, test.large ? f : 1 }, scale_shape{ 1, test.large ? 1 : f };
    const Dims    output_shape{ n, g + c, f }, divisor_shape = test.large ? Dims{ 1 } : Dims{};
    GraphBuilder  builder("default_yolo_decode");
    TensorMap     initializers;
    builder.AddInput("x", raw_shape, dtype);
    builder.AddInput("left_offset", left_shape, dtype);
    builder.AddInput("right_offset", right_shape, dtype);
    builder.AddInput("divisor", divisor_shape, dtype);
    builder.AddInput("scale", scale_shape, dtype);
    AddInitializer(builder, initializers, "pre_scale", dtype, { 1 }, { .5 });
    AddInitializer(builder, initializers, "post_bias", dtype, { 1 }, { .125 });
    std::vector<double> weight(x);
    for (int64_t i = 0; i < x; ++i) {
        weight[i] = double((i * 3) % 11 - 2) / 8;
    }
    AddInitializer(builder, initializers, "projection", dtype, { 1, x, 1, 1 }, weight);
    AddInitializer(builder, initializers, "sections", core::dtype::kInt64, { 2 }, { double(g * x), double(c) });
    AddInitializer(builder, initializers, "shape1", core::dtype::kInt64, { 4 },
                   { double(n), double(g), double(x), double(f) });
    AddInitializer(builder, initializers, "shape2", core::dtype::kInt64, { 3 }, { double(n), double(g), double(f) });
    AddInitializer(builder, initializers, "axis", core::dtype::kInt64, { 1 }, { 1 });
    AddInitializer(builder, initializers, "start", core::dtype::kInt64, { 1 }, { 0 });
    AddInitializer(builder, initializers, "middle", core::dtype::kInt64, { 1 }, { double(g / 2) });
    AddInitializer(builder, initializers, "end", core::dtype::kInt64, { 1 }, { double(g) });
    const auto add = [&](const std::string & name, const std::string & op, const Dims & shape,
                         std::vector<std::string> inputs) -> framework::SpineNode & {
        builder.AddTensor(name, shape, dtype);
        return builder.AddNode(name, op, std::move(inputs), { name });
    };
    add("raw", "Mul", raw_shape, { "x", "pre_scale" });
    builder.AddTensor("bins", { n, g * x, f }, dtype);
    builder.AddTensor("classes", { n, c, f }, dtype);
    builder.AddNode("split", "Split", { "raw", "sections" }, { "bins", "classes" }).AddAttribute("axis", 1);
    add("scores", "Sigmoid", { n, c, f }, { "classes" });
    add("distribution", "Reshape", { n, g, x, f }, { "bins", "shape1" });
    add("probability", "Softmax", { n, g, x, f }, { "distribution" }).AddAttribute("axis", 2);
    add("transposed", "Transpose", { n, g, f, x }, { "probability" }).AddAttribute("perm", Dims{ 0, 1, 3, 2 });
    auto & conv     = add("projected", "Conv", { n, g, f, 1 }, { "transposed", "projection" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("kernel_shape", Dims{ 1, 1 });
    conv.AddAttribute("strides", Dims{ 1, 1 });
    conv.AddAttribute("pads", Dims{ 0, 0, 0, 0 });
    add("reordered", "Transpose", { n, 1, g, f }, { "projected" }).AddAttribute("perm", Dims{ 0, 3, 1, 2 });
    add("distance", "Reshape", { n, g, f }, { "reordered", "shape2" });
    add("first", "Slice", { n, g / 2, f }, { "distance", "start", "middle", "axis" });
    add("second", "Slice", { n, g / 2, f }, { "distance", "middle", "end", "axis" });
    add("left", "Sub", { n, g / 2, f }, { "left_offset", "first" });
    add("right", "Add", { n, g / 2, f }, { "right_offset", "second" });
    add("width", "Sub", { n, g / 2, f }, { "right", "left" });
    add("sum", "Add", { n, g / 2, f }, { "left", "right" });
    add("center", "Div", { n, g / 2, f }, { "sum", "divisor" });
    add("boxes", "Concat", { n, g, f }, { "center", "width" }).AddAttribute("axis", 1);
    add("scaled", "Mul", { n, g, f }, { "boxes", "scale" });
    add("decoded", "Concat", output_shape, { "scaled", "scores" }).AddAttribute("axis", 1);
    builder.AddOutput("y", output_shape, dtype);
    builder.AddNode("post", "Add", { "decoded", "post_bias" }, { "y" });

    const auto count = [](const Dims & shape) {
        return std::accumulate(shape.begin(), shape.end(), int64_t(1), std::multiplies<int64_t>());
    };
    std::vector<TensorMap>           frames;
    std::vector<std::vector<double>> expected;
    for (int frame = 0; frame < 2; ++frame) {
        TensorMap tensors;
        for (const auto & entry : std::vector<std::pair<std::string, Dims>>{
                 { "x",            raw_shape   },
                 { "left_offset",  left_shape  },
                 { "right_offset", right_shape },
                 { "scale",        scale_shape }
        }) {
            std::vector<double> values(count(entry.second));
            for (size_t i = 0; i < values.size(); ++i) {
                if (entry.first == "x") {
                    values[i] = (int64_t((i * 17 + frame * 13) % 79) - 39) / 16.;
                } else if (entry.first == "scale") {
                    values[i] = .5 + ((i + frame) % 5) / 8.;
                } else {
                    values[i] = (entry.first == "left_offset" ? .75 : 1.25) + ((i + frame * 3) % 7) / 16.;
                }
            }
            tensors.emplace(entry.first, MakeTensor(dtype, entry.second, values));
        }
        tensors.emplace("divisor", MakeTensor(dtype, divisor_shape, { frame ? 3. : 2. }));
        auto raw = Values(tensors.at("x"));
        for (auto & value : raw) {
            value = RoundDecode(value * .5, dtype);
        }
        const auto projection = Values(initializers.at("projection")), left = Values(tensors.at("left_offset"));
        const auto right = Values(tensors.at("right_offset")), scales = Values(tensors.at("scale"));
        const auto divisor = Values(tensors.at("divisor"))[0];
        std::vector<double> output(count(output_shape));
        const auto          round = [dtype](double value) {
            return RoundDecode(value, dtype);
        };
        const auto offset = [](int64_t b, int64_t side, int64_t point, const Dims & shape) {
            return ((shape[0] == 1 ? 0 : b) * shape[1] + side) * shape[2] + (shape[2] == 1 ? 0 : point);
        };
        for (int64_t b = 0; b < n; ++b) {
            for (int64_t point = 0; point < f; ++point) {
                std::vector<double> distance(g);
                for (int64_t side = 0; side < g; ++side) {
                    double maximum = -std::numeric_limits<double>::infinity(), sum = 0, dot = 0;
                    for (int64_t bin = 0; bin < x; ++bin) {
                        maximum = std::max(maximum, raw[(b * channels + side * x + bin) * f + point]);
                    }
                    for (int64_t bin = 0; bin < x; ++bin) {
                        sum += std::exp(raw[(b * channels + side * x + bin) * f + point] - maximum);
                    }
                    for (int64_t bin = 0; bin < x; ++bin) {
                        dot += round(std::exp(raw[(b * channels + side * x + bin) * f + point] - maximum) / sum) *
                               projection[bin];
                    }
                    distance[side] = round(dot);
                }
                const double scale = scales[scale_shape[1] == 1 ? 0 : point];
                for (int64_t side = 0; side < g / 2; ++side) {
                    const auto a = round(left[offset(b, side, point, left_shape)] - distance[side]);
                    const auto z = round(right[offset(b, side, point, right_shape)] + distance[g / 2 + side]);
                    output[(b * (g + c) + side) * f + point] =
                        round(round(round(round(a + z) / divisor) * scale) + .125);
                    output[(b * (g + c) + g / 2 + side) * f + point] = round(round(round(z - a) * scale) + .125);
                }
                for (int64_t cls = 0; cls < c; ++cls) {
                    const double value                          = raw[(b * channels + g * x + cls) * f + point];
                    output[(b * (g + c) + g + cls) * f + point] = round(round(1 / (1 + std::exp(-value))) + .125);
                }
            }
        }
        frames.push_back(std::move(tensors));
        expected.push_back(std::move(output));
    }
    const auto results = RunGraphSequence(builder.Build(), frames, initializers, test.large ? 3 : 1, "yolo_decode");
    ASSERT_EQ(results.size(), expected.size());
    for (size_t frame = 0; frame < results.size(); ++frame) {
        ExpectTensorNear(results[frame].at("y"), dtype, output_shape, expected[frame],
                         dtype == core::dtype::kFloat16 ? .01 : 1e-4, dtype == core::dtype::kFloat16 ? .005 : 1e-4);
    }
}

INSTANTIATE_TEST_SUITE_P(All,
                         OperatorYoloDecode,
                         ::testing::Values(DecodeCase{ core::dtype::kFloat32, false },
                                           DecodeCase{ core::dtype::kFloat16, false },
                                           DecodeCase{ core::dtype::kFloat32, true },
                                           DecodeCase{ core::dtype::kFloat16, true }),
                         [](const auto & info) {
                             return std::string(info.param.dtype == core::dtype::kFloat32 ? "F32" : "F16") +
                                    (info.param.large ? "_BatchPositionTail" : "_Small");
                         });
}  // namespace
}  // namespace spacemit::test
