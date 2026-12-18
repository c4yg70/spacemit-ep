// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
constexpr double kInputScale = 1.0 / 8, kOutputScale = 1.0 / 8;
constexpr int    kInputZero = 3, kOutputZero = -9;

struct ConvExpandCase {
    int64_t batch, height, width, input_channels, output_channels, kernel, pad;
    int64_t workers{ 3 };
};

class OperatorConvExpand : public ::testing::TestWithParam<ConvExpandCase> {};

TEST_P(OperatorConvExpand, CapturesTransposeAndConvAndPreservesQuantizedValues) {
    const auto test                                                 = GetParam();
    const auto [batch, height, width, ic, oc, kernel, pad, workers] = test;
    constexpr int64_t   stride                                      = 2;
    const auto          oh                                          = (height + 2 * pad - kernel) / stride + 1;
    const auto          ow                                          = (width + 2 * pad - kernel) / stride + 1;
    const Dims          input_shape{ batch, ic, height, width };
    const Dims          channel_last_shape{ batch, height, width, ic };
    const Dims          weight_shape{ oc, ic, kernel, kernel };
    const Dims          output_shape{ batch, oh, ow, oc };
    std::vector<double> input(batch * ic * height * width), weight(oc * ic * kernel * kernel);
    std::vector<double> bias(oc), weight_scales(oc), bias_scales(oc);
    for (size_t i = 0; i < input.size(); ++i) {
        const auto index = static_cast<int64_t>(i);
        input[i]         = kInputZero + (index * 7 + index / 11) % 9 - 4;
    }
    for (size_t i = 0; i < weight.size(); ++i) {
        const auto index = static_cast<int64_t>(i);
        weight[i]        = (index * 5 + index / 7) % 7 - 3;
    }
    for (int64_t c = 0; c < oc; ++c) {
        bias[c]          = (c * 7) % 19 - 9;
        weight_scales[c] = c % 2 ? 1.0 / 8 : 1.0 / 16;
        bias_scales[c]   = kInputScale * weight_scales[c];
    }

    // Build the source pattern, not a specialized PIR op. The sole-consumer
    // NCHW-to-NHWC transpose and stride-two INT8 Conv must be captured by the
    // shared optimizer, including the zero-point padding and C4/width expansion.
    GraphBuilder builder("operator_conv_expand");
    TensorMap    initializers;
    builder.AddInput("x", input_shape, core::dtype::kInt8);
    builder.AddOutput("y", output_shape, core::dtype::kInt8);
    AddInitializer(builder, initializers, "w", core::dtype::kInt8, weight_shape, weight);
    AddInitializer(builder, initializers, "b", core::dtype::kInt32, { oc }, bias);
    AddInitializer(builder, initializers, "xs", core::dtype::kFloat32, {}, { kInputScale });
    AddInitializer(builder, initializers, "xz", core::dtype::kInt8, {}, { kInputZero });
    AddInitializer(builder, initializers, "ws", core::dtype::kFloat32, { oc }, weight_scales);
    AddInitializer(builder, initializers, "wz", core::dtype::kInt8, { oc }, std::vector<double>(oc, 0));
    AddInitializer(builder, initializers, "bs", core::dtype::kFloat32, { oc }, bias_scales);
    AddInitializer(builder, initializers, "bz", core::dtype::kInt32, { oc }, std::vector<double>(oc, 0));
    AddInitializer(builder, initializers, "ys", core::dtype::kFloat32, {}, { kOutputScale });
    AddInitializer(builder, initializers, "yz", core::dtype::kInt8, {}, { kOutputZero });
    builder.AddTensor("x_real", input_shape, core::dtype::kFloat32);
    builder.AddTensor("x_nhwc", channel_last_shape, core::dtype::kFloat32);
    builder.AddTensor("w_real", weight_shape, core::dtype::kFloat32);
    builder.AddTensor("b_real", { oc }, core::dtype::kFloat32);
    builder.AddTensor("y_real", output_shape, core::dtype::kFloat32);
    builder.AddNode("input_dq", "DequantizeLinear", { "x", "xs", "xz" }, { "x_real" });
    builder.AddNode("layout", "Transpose", { "x_real" }, { "x_nhwc" })
        .AddAttribute("perm", std::vector<int>{ 0, 2, 3, 1 });
    builder.AddNode("weight_dq", "DequantizeLinear", { "w", "ws", "wz" }, { "w_real" }).AddAttribute("axis", 0);
    builder.AddNode("bias_dq", "DequantizeLinear", { "b", "bs", "bz" }, { "b_real" }).AddAttribute("axis", 0);
    auto & conv     = builder.AddNode("conv", "Conv", { "x_nhwc", "w_real", "b_real" }, { "y_real" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("kernel_shape", std::vector<int64_t>{ kernel, kernel });
    conv.AddAttribute("strides", std::vector<int64_t>{ stride, stride });
    conv.AddAttribute("pads", std::vector<int64_t>{ pad, pad, pad, pad });
    conv.AddAttribute("dilations", std::vector<int>{ 1, 1 });
    conv.AddAttribute("group", 1);
    builder.AddNode("output_q", "QuantizeLinear", { "y_real", "ys", "yz" }, { "y" });

    // Independent convolution on the original NCHW input and OIHW weight.
    // Skipping out-of-bounds taps represents real-zero padding, not int8(0).
    std::vector<double> expected(batch * oh * ow * oc);
    for (int64_t n = 0; n < batch; ++n) {
        for (int64_t h = 0; h < oh; ++h) {
            for (int64_t w = 0; w < ow; ++w) {
                for (int64_t c = 0; c < oc; ++c) {
                    double sum = bias[c];
                    for (int64_t i = 0; i < ic; ++i) {
                        for (int64_t kh = 0; kh < kernel; ++kh) {
                            const auto ih = h * stride + kh - pad;
                            if (ih < 0 || ih >= height) {
                                continue;
                            }
                            for (int64_t kw = 0; kw < kernel; ++kw) {
                                const auto iw = w * stride + kw - pad;
                                if (iw >= 0 && iw < width) {
                                    const auto x = input[((n * ic + i) * height + ih) * width + iw];
                                    const auto v = weight[((c * ic + i) * kernel + kh) * kernel + kw];
                                    sum += (x - kInputZero) * v;
                                }
                            }
                        }
                    }
                    const auto code = std::nearbyint(sum * bias_scales[c] / kOutputScale) + kOutputZero;
                    expected[((n * oh + h) * ow + w) * oc + c] = std::clamp(code, -128.0, 127.0);
                }
            }
        }
    }

    const auto outputs = RunGraph(builder.Build(),
                                  {
                                      { "x", MakeTensor(core::dtype::kInt8, input_shape, input) }
    },
                                  initializers, workers, "conv2d_expand_im2col_mmt4d_int8");
    ASSERT_EQ(outputs.size(), 1u);
    // Keep the ordinary Conv allowance for the existing HP epilogue's
    // output-zero-point-before-rounding contract.
    ExpectTensorNear(outputs.at("y"), core::dtype::kInt8, output_shape, expected, 1.0);
}

std::vector<ConvExpandCase> ConvExpandCases() {
    std::vector<ConvExpandCase> cases;
    // Logical NHWC inputs [1,224,224,3] and [1,640,640,3]. The source graph
    // exposes their NCHW storage so its transpose remains available to capture.
    for (const int64_t spatial : { 224, 640 }) {
        cases.push_back({ 1, spatial, spatial, 3, 128, 3, 1 });
        cases.push_back({ 1, spatial, spatial, 3, 17, 6, 2 });
        cases.push_back({ 1, spatial, spatial, 3, 65, 7, 3 });
    }
    // SqueezeNet first Conv (k=3, s=2, p=0 -> 111x111 odd output): exercises
    // multi-tile full-MB fast paths with a guarded tail at 1 worker and exact
    // per-worker row partitioning at 4 workers.
    cases.push_back({ 1, 224, 224, 3, 64, 3, 0, 1 });
    cases.push_back({ 1, 224, 224, 3, 64, 3, 0, 4 });
    // Full-MB tiles read the external C4 tensor directly. An odd output width
    // and a second image also require guarded partial tiles at batch tails.
    cases.push_back({ 2, 17, 19, 3, 17, 7, 3, 4 });
    return cases;
}

INSTANTIATE_TEST_SUITE_P(CapturedPatterns,
                         OperatorConvExpand,
                         ::testing::ValuesIn(ConvExpandCases()),
                         [](const ::testing::TestParamInfo<ConvExpandCase> & info) {
                             const auto & t = info.param;
                             return "K" + std::to_string(t.kernel) + "S2P" + std::to_string(t.pad) + "_B" +
                                    std::to_string(t.batch) + "_H" + std::to_string(t.height) + "_W" +
                                    std::to_string(t.width) + "_IC" + std::to_string(t.input_channels) + "_OC" +
                                    std::to_string(t.output_channels) + "_T" + std::to_string(t.workers);
                         });
}  // namespace
}  // namespace spacemit::test
