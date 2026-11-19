// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spine_graph_test_builder.h"
#include "tile_compiler_e2e_test_utils.h"
#include <gtest/gtest.h>

namespace onnxruntime::spacemit {
namespace {
using DType = DLDataType;

template <typename T> std::vector<uint8_t> EncodeDynamicConvValues(const std::vector<T> & values) {
    std::vector<uint8_t> bytes(values.size() * sizeof(T));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

class TileCompilerDynamicConvTest : public ::testing::TestWithParam<DType> {};

// This covers generated code's distinct input/output byte widths and grouped
// output offsets. Integer accumulation is dequantized directly to real output.
TEST_P(TileCompilerDynamicConvTest, GroupedIntegerInputsWriteRealOutputs) {
    const auto          dtype   = GetParam();
    constexpr int       batches = 2, height = 5, width = 7, ic = 6, oc = 10, groups = 2;
    constexpr int       kernel = 3, input_zero = 3;
    constexpr float     input_scale = .125f, weight_scale = .0625f;
    std::vector<int8_t> input(batches * height * width * ic), weight(oc * (ic / groups) * kernel * kernel);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<int8_t>(int(i % 9) - 4 + input_zero);
    }
    for (size_t i = 0; i < weight.size(); ++i) {
        weight[i] = static_cast<int8_t>(int(i * 5 % 7) - 3);
    }

    SpineGraphTestBuilder builder("dynamic_conv_codegen");
    builder.AddInput("x", { batches, height, width, ic }, ::spacemit::core::dtype::kInt8);
    builder.AddInitializer("w", { oc, ic / groups, kernel, kernel }, ::spacemit::core::dtype::kInt8);
    builder.AddInitializer("xs", {}, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("xz", {}, ::spacemit::core::dtype::kInt8);
    builder.AddInitializer("ws", { oc }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("wz", { oc }, ::spacemit::core::dtype::kInt8);
    builder.AddTensor("x_real", { batches, height, width, ic }, dtype);
    builder.AddTensor("w_real", { oc, ic / groups, kernel, kernel }, dtype);
    builder.AddOutput("y", { batches, height, width, oc }, dtype);
    builder.AddNode("input_dq", "DequantizeLinear", { "x", "xs", "xz" }, { "x_real" });
    builder.AddNode("weight_dq", "DequantizeLinear", { "w", "ws", "wz" }, { "w_real" }).AddAttribute("axis", 0);
    auto & conv     = builder.AddNode("conv", "Conv", { "x_real", "w_real" }, { "y" });
    conv.OpDomain() = ::spacemit::framework::kMSInternalNHWCDomain;
    conv.AddAttribute("group", groups);
    conv.AddAttribute("pads", std::vector<int>{ 1, 1, 1, 1 });
    const test_helpers::InitializerData constants{
        { "w", EncodeDynamicConvValues(weight) },
        { "xs", EncodeDynamicConvValues<float>({ input_scale }) },
        { "xz", EncodeDynamicConvValues<int8_t>({ input_zero }) },
        { "ws", EncodeDynamicConvValues(std::vector<float>(oc, weight_scale)) },
        { "wz", EncodeDynamicConvValues(std::vector<int8_t>(oc, 0)) }
    };
    test_helpers::E2EModelRunner runner(
        builder.Build(), dtype == ::spacemit::core::dtype::kFloat16 ? ModelPrecision::kF16 : ModelPrecision::kF32, true,
        3, "", constants,
        {
            { "x", EncodeDynamicConvValues(input) }
    });
    ASSERT_TRUE(runner.IsSingleCinnRegion());
    ASSERT_EQ(runner.OutputDtype(), dtype);
    runner.Predict();
    const auto actual = runner.OutputFloats();
    ASSERT_EQ(actual.size(), batches * height * width * oc);
    for (int n = 0; n < batches; ++n) {
        for (int h = 0; h < height; ++h) {
            for (int w = 0; w < width; ++w) {
                for (int c = 0; c < oc; ++c) {
                    int       sum   = 0;
                    const int group = c / (oc / groups);
                    for (int kh = 0; kh < kernel; ++kh) {
                        for (int kw = 0; kw < kernel; ++kw) {
                            const int ih = h + kh - 1, iw = w + kw - 1;
                            if (ih < 0 || ih >= height || iw < 0 || iw >= width) {
                                continue;
                            }
                            for (int k = 0; k < ic / groups; ++k) {
                                const int xi = ((n * height + ih) * width + iw) * ic + group * (ic / groups) + k;
                                const int wi = ((c * (ic / groups) + k) * kernel + kh) * kernel + kw;
                                sum += (int(input[xi]) - input_zero) * int(weight[wi]);
                            }
                        }
                    }
                    float expected = sum * input_scale * weight_scale;
                    if (dtype == ::spacemit::core::dtype::kFloat16) {
                        expected = Ort::Float16_t(expected).ToFloat();
                    }
                    const auto index = ((n * height + h) * width + w) * oc + c;
                    EXPECT_FLOAT_EQ(actual[index], expected) << "output element " << index;
                }
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(RealOutput,
                         TileCompilerDynamicConvTest,
                         ::testing::Values(::spacemit::core::dtype::kFloat32, ::spacemit::core::dtype::kFloat16),
                         [](const ::testing::TestParamInfo<DType> & info) {
                             return info.param == ::spacemit::core::dtype::kFloat32 ? "f32" : "f16";
                         });
}  // namespace
}  // namespace onnxruntime::spacemit
