// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
class OperatorDynamicQuantize : public ::testing::TestWithParam<std::pair<DType, DType>> {};

TEST_P(OperatorDynamicQuantize, PublishesAllThreeResultsAndRefreshesEncodingEveryFrame) {
    const auto [input_dtype, dtype] = GetParam();
    GraphBuilder builder("dynamic_quantize");
    builder.AddInput("x", { 3 }, input_dtype);
    builder.AddOutput("y", { 3 }, dtype);
    builder.AddOutput("scale", {}, core::dtype::kFloat32);
    builder.AddOutput("zp", {}, dtype);
    auto & node = builder.AddNode("dynamic_q", "DynamicQuantizeLinear", { "x" }, { "y", "scale", "zp" });
    if (dtype == core::dtype::kInt8) {
        node.AddAttribute("dtype", int(ONNX_NAMESPACE::TensorProto_DataType_INT8));
    }
    const std::vector<std::vector<double>> values{
        { -3,   0,   5   },
        { 1,    3,   5   },
        { -5,   -3,  -1  },
        { 0,    0,   0   },
        { 0,    0.5, 255 },
        { -128, 1.5, 127 }
    };
    std::vector<TensorMap> frames;
    for (const auto & v : values) {
        frames.push_back({
            { "x", MakeTensor(input_dtype, { 3 }, v) }
        });
    }
    // More workers than elements exercises empty worker participation in the
    // global encoding phases without adding synchronization assertions here.
    const auto actual = RunGraphSequence(builder.Build(), frames, {}, 4);
    const int  qmin = dtype == core::dtype::kInt8 ? -128 : 0, qmax = qmin + 255;
    for (size_t i = 0; i < values.size(); ++i) {
        const float         low   = std::min(0.0, *std::min_element(values[i].begin(), values[i].end()));
        const float         high  = std::max(0.0, *std::max_element(values[i].begin(), values[i].end()));
        const float         scale = high == low ? 1 : (high - low) / 255;
        const auto          zp    = std::nearbyint(std::clamp(float(qmin) - low / scale, float(qmin), float(qmax)));
        std::vector<double> expected;
        for (double v : values[i]) {
            expected.push_back(std::clamp(std::nearbyint(float(v) / scale) + zp, float(qmin), float(qmax)));
        }
        ExpectTensorNear(actual[i].at("y"), dtype, { 3 }, expected, 0);
        ExpectTensorNear(actual[i].at("scale"), core::dtype::kFloat32, {}, { scale }, 1e-8);
        ExpectTensorNear(actual[i].at("zp"), dtype, {}, { zp }, 0);
    }
}

INSTANTIATE_TEST_SUITE_P(SourceGraphs,
                         OperatorDynamicQuantize,
                         ::testing::Values(std::make_pair(core::dtype::kFloat32, core::dtype::kUInt8),
                                           std::make_pair(core::dtype::kFloat32, core::dtype::kInt8),
                                           std::make_pair(core::dtype::kFloat16, core::dtype::kUInt8),
                                           std::make_pair(core::dtype::kFloat16, core::dtype::kInt8)));
}  // namespace
}  // namespace spacemit::test
