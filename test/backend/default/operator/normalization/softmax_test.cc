// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
struct SoftmaxCase {
    Dims      shape;
    int       axis;
    Precision precision;
};

class OperatorSoftmax : public ::testing::TestWithParam<SoftmaxCase> {};

TEST_P(OperatorSoftmax, NormalizesOnlyTheRequestedAxisThroughExecutor) {
    const auto   test       = GetParam();
    const bool   quantized  = test.precision == Precision::StaticInt8;
    const auto   dtype      = StorageType(test.precision);
    const auto   real_dtype = quantized ? core::dtype::kFloat32 : dtype;
    GraphBuilder builder("softmax");
    TensorMap    initializers;
    builder.AddInput("x", test.shape, dtype);
    builder.AddOutput("y", test.shape, dtype);
    std::vector<double> values(core::ShapeSize(test.shape));
    for (size_t i = 0; i < values.size(); ++i) {
        // Large positive logits require stable max subtraction; quantized
        // storage exercises explicit DQ/Softmax/Q boundaries instead.
        values[i] = quantized ? static_cast<int>((i * 17) % 127) - 63 :
                                (test.axis == -1 ? 80 : 0) + (static_cast<int>((i * 17) % 61) - 30) * .25;
    }
    const auto  input   = MakeTensor(dtype, test.shape, values);
    auto        decoded = Values(input);
    std::string in = "x", out = "y";
    if (quantized) {
        AddInitializer(builder, initializers, "xs", core::dtype::kFloat32, {}, { .125 });
        AddInitializer(builder, initializers, "xz", core::dtype::kInt8, {}, { -3 });
        AddInitializer(builder, initializers, "ys", core::dtype::kFloat32, {}, { 1. / 128 });
        AddInitializer(builder, initializers, "yz", core::dtype::kInt8, {}, { -128 });
        builder.AddTensor("real_x", test.shape, real_dtype);
        builder.AddTensor("real_y", test.shape, real_dtype);
        builder.AddNode("dq", "DequantizeLinear", { "x", "xs", "xz" }, { "real_x" });
        in  = "real_x";
        out = "real_y";
        for (auto & value : decoded) {
            value = (value + 3) * .125;
        }
    }
    auto & op = builder.AddNode("softmax", "Softmax", { in }, { out });
    op.AddAttribute("axis", test.axis);
    op.SetSinceVersion(13);
    if (quantized) {
        builder.AddNode("q", "QuantizeLinear", { out, "ys", "yz" }, { "y" });
    }
    const auto          axis     = test.axis < 0 ? test.axis + test.shape.size() : test.axis;
    const int64_t       outer    = core::ShapeSize(test.shape.begin(), test.shape.begin() + axis);
    const int64_t       channels = test.shape[axis];
    const int64_t       inner    = core::ShapeSize(test.shape.begin() + axis + 1, test.shape.end());
    std::vector<double> expected(decoded.size());
    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t i = 0; i < inner; ++i) {
            double maximum = -std::numeric_limits<double>::infinity(), sum = 0;
            for (int64_t c = 0; c < channels; ++c) {
                maximum = std::max(maximum, decoded[(o * channels + c) * inner + i]);
            }
            for (int64_t c = 0; c < channels; ++c) {
                sum += std::exp(decoded[(o * channels + c) * inner + i] - maximum);
            }
            for (int64_t c = 0; c < channels; ++c) {
                const auto   index = (o * channels + c) * inner + i;
                const double value = std::exp(decoded[index] - maximum) / sum;
                expected[index]    = quantized ? std::clamp(std::nearbyint(value * 128) - 128, -128., 127.) : value;
            }
        }
    }
    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 initializers, 3, "softmax");
    ExpectTensorNear(actual.at("y"), dtype, test.shape, expected,
                     quantized                        ? 1 :
                     test.precision == Precision::F16 ? 4e-4 :
                                                        2e-6,
                     quantized ? 0 : 3e-3);
}

std::vector<SoftmaxCase> SoftmaxCases() {
    std::vector<SoftmaxCase> cases;
    for (const auto precision : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
        cases.push_back({
            { 2, 32, 67 },
            -1, precision
        });
        cases.push_back({
            { 4, 27, 31 },
            1, precision
        });
        cases.push_back({
            { 2, 32, 67 },
            0, precision
        });
        cases.push_back({
            { 1, 1001 },
            -1, precision
        });
        // Long CN rows cross worker partitions and resource-sized scratch
        // tiles. Reduction channels must remain complete at every boundary.
        cases.push_back({
            { 2, 65, 1027 },
            1, precision
        });
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(SourceGraphs, OperatorSoftmax, ::testing::ValuesIn(SoftmaxCases()));
}  // namespace
}  // namespace spacemit::test
