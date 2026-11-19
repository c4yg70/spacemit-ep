// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
struct QuantizeCase {
    DType input, output;
    int   axis;  // -2 denotes scalar encoding; -1 is a real negative ONNX axis.
    Dims  shape;
};

class OperatorQuantizeLinear : public ::testing::TestWithParam<QuantizeCase> {};

TEST_P(OperatorQuantizeLinear, RoundsBeforeZeroPointAndSaturatesThroughExecutor) {
    const auto                test            = GetParam();
    const auto &              shape           = test.shape;
    const bool                scalar          = test.axis == -2;
    const int                 axis            = test.axis < 0 ? test.axis + static_cast<int>(shape.size()) : test.axis;
    const int64_t             channels        = scalar ? 1 : shape[axis];
    const int64_t             channel_stride  = scalar ? 1 : core::ShapeSize(shape.begin() + axis + 1, shape.end());
    const Dims                encoding_shape  = scalar ? Dims{} : Dims{ channels };
    const bool                unsigned_output = test.output == core::dtype::kUInt8;
    const double              minimum = unsigned_output ? 0 : -128, maximum = unsigned_output ? 255 : 127;
    std::vector<double>       scales(channels), zeros(channels);
    const std::vector<double> scale_pattern{ .125, .25, .5, 1 };
    for (int channel = 0; channel < channels; ++channel) {
        scales[channel] = scale_pattern[channel % scale_pattern.size()];
        zeros[channel]  = (unsigned_output ? 128 : 0) + (scalar ? 3 : channel % 9 - 4);
    }
    const auto channel_at = [&](size_t index) {
        return scalar ? size_t{ 0 } : index / channel_stride % channels;
    };
    // Include ties with odd/nonzero zero points, non-ties, and both saturation
    // ends. Power-of-two scales preserve these values in both F32 and F16.
    const std::vector<double> centered{ -160.25, -128.75, -127.5, -126.25, -4.5,  -3.5,   -2.25,  -.5,
                                        .5,      1.25,    2.5,    3.5,     126.5, 127.25, 160.75, 7.875 };
    std::vector<double>       values(core::ShapeSize(shape));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = centered[(i * 5 + i / shape.back()) % centered.size()] * scales[channel_at(i)];
    }
    const auto input    = MakeTensor(test.input, shape, values);
    auto       expected = Values(input);
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto channel = channel_at(i);
        expected[i] = std::clamp(std::nearbyint(expected[i] / scales[channel]) + zeros[channel], minimum, maximum);
    }
    GraphBuilder builder("operator_quantize_linear");
    TensorMap    initializers;
    builder.AddInput("x", shape, test.input);
    builder.AddOutput("y", shape, test.output);
    const auto scale_dtype =
        test.input == core::dtype::kFloat16 && scalar ? core::dtype::kFloat16 : core::dtype::kFloat32;
    AddInitializer(builder, initializers, "scale", scale_dtype, encoding_shape, scales);
    AddInitializer(builder, initializers, "zero", test.output, encoding_shape, zeros);
    auto & quantize = builder.AddNode("quantize", "QuantizeLinear", { "x", "scale", "zero" }, { "y" });
    if (!scalar) {
        quantize.AddAttribute("axis", test.axis);
    }
    quantize.SetSinceVersion(23);
    quantize.AddAttribute("precision", scalar ? 0 : int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
    quantize.AddAttribute("output_dtype", unsigned_output ? int(ONNX_NAMESPACE::TensorProto_DataType_UINT8) :
                                                            int(ONNX_NAMESPACE::TensorProto_DataType_INT8));
    quantize.AddAttribute("saturate", 1);
    quantize.AddAttribute("block_size", 0);
    // The data is runtime-bound and Q has no adjacent DQ that could collapse.
    const auto output = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 initializers);
    ASSERT_EQ(output.size(), 1u);
    ExpectTensorNear(output.at("y"), test.output, shape, expected, 0);
}

TEST(OperatorQuantizeLinearPrecision, DividesInDeclaredTypeBeforeRoundingEvenAfterPointwiseFusion) {
    const Dims shape{ 2, 32, 67 };
    // The first value is half-divide 2.5 -> 2 but float-divide 2.50061 -> 3.
    // The second scale has an FP32 reciprocal/divide disagreement at -28.5.
    for (const auto real : { core::dtype::kFloat16, core::dtype::kFloat32 }) {
        for (const int precision : { 0, int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16),
                                     int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT) }) {
            for (const int version : { 19, 21, 23 }) {
                // Before ONNX23, data and scale share a type and there is no precision override.
                if (version < 23 && (real != core::dtype::kFloat16 || precision != 0)) {
                    continue;
                }
                for (const int producer : { 0, 1, 2 }) {  // standalone, Relu, Add
                    SCOPED_TRACE(::testing::Message()
                                 << version << ":" << core::DTypeName(real) << ":" << precision << ":" << producer);
                    const bool   half        = precision != ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
                    const auto   scale_dtype = half ? core::dtype::kFloat16 : core::dtype::kFloat32;
                    const double scale       = Values(MakeTensor(scale_dtype, {}, { half ? .1 : .912125289440155 }))[0];
                    GraphBuilder builder("quantize_division");
                    TensorMap    initializers, inputs;
                    builder.AddOutput("y", shape, core::dtype::kInt8);
                    AddInitializer(builder, initializers, "ys", scale_dtype, {}, { scale });
                    AddInitializer(builder, initializers, "yz", core::dtype::kInt8, {}, { 3 });
                    std::string         value = "x";
                    std::vector<double> reference(core::ShapeSize(shape));
                    if (!producer) {
                        for (size_t i = 0; i < reference.size(); ++i) {
                            reference[i] = half ? (i % 2 ? -.25 : .25) : -25.99557113647461;
                        }
                        builder.AddInput("x", shape, real);
                        inputs["x"] = MakeTensor(real, shape, reference);
                        reference   = Values(inputs["x"]);
                    } else {
                        builder.AddInput("x", shape, core::dtype::kInt8);
                        std::vector<double> codes(reference.size());
                        for (size_t i = 0; i < codes.size(); ++i) {
                            codes[i] = int(i % 19) - 9;
                        }
                        inputs["x"] = MakeTensor(core::dtype::kInt8, shape, codes);
                        AddInitializer(builder, initializers, "xs", real, {}, { .25 });
                        AddInitializer(builder, initializers, "xz", core::dtype::kInt8, {}, { 0 });
                        builder.AddTensor("decoded", shape, real);
                        builder.AddNode("dq", "DequantizeLinear", { "x", "xs", "xz" }, { "decoded" });
                        builder.AddTensor("real", shape, real);
                        builder.AddNode("pointwise", producer == 1 ? "Relu" : "Add",
                                        producer == 1 ? std::vector<std::string>{ "decoded" } :
                                                        std::vector<std::string>{ "decoded", "decoded" },
                                        { "real" });
                        for (size_t i = 0; i < codes.size(); ++i) {
                            reference[i] = producer == 1 ? std::max(0., codes[i] * .25) : codes[i] * .5;
                        }
                        reference = Values(MakeTensor(real, shape, reference));
                        value     = "real";
                    }
                    auto & q = builder.AddNode("q", "QuantizeLinear", { value, "ys", "yz" }, { "y" });
                    q.SetSinceVersion(version);
                    if (version >= 23) {
                        q.AddAttribute("precision", precision);
                    }
                    for (auto & x : reference) {
                        if (half) {
                            x = Values(MakeTensor(core::dtype::kFloat16, {}, { x }))[0];
                            x = Values(MakeTensor(core::dtype::kFloat16, {}, { x / scale }))[0];
                        } else {
                            x = static_cast<float>(x) / static_cast<float>(scale);
                        }
                        x = std::clamp(std::nearbyint(x) + 3, -128., 127.);
                    }
                    const auto outputs = RunGraph(builder.Build(), inputs, initializers, 3,
                                                  producer == 1 ? "unary_int8" :
                                                  producer == 2 ? "binary_int8" :
                                                                  "quantize");
                    ExpectTensorNear(outputs.at("y"), core::dtype::kInt8, shape, reference, 0);
                }
            }
        }
    }
}

std::vector<QuantizeCase> QuantizeCases() {
    std::vector<QuantizeCase> cases;
    for (const auto & shape : {
             Dims{ 2, 32, 67 },
             Dims{ 4, 27, 31 }
    }) {
        for (const auto input : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
            for (const auto output : { core::dtype::kInt8, core::dtype::kUInt8 }) {
                for (const auto axis : { -2, -1, 1 }) {
                    cases.push_back({ input, output, axis, shape });
                }
            }
        }
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(Encodings,
                         OperatorQuantizeLinear,
                         ::testing::ValuesIn(QuantizeCases()),
                         [](const ::testing::TestParamInfo<QuantizeCase> & info) {
                             const auto & test = info.param;
                             return core::DTypeName(test.input) + "_to_" + core::DTypeName(test.output) + "_" +
                                    (test.axis == -2 ? "PerTensor" :
                                     test.axis == -1 ? "LastAxis" :
                                                       "MiddleAxis") +
                                    "_" + std::to_string(test.shape[0]) + "x" + std::to_string(test.shape[1]) + "x" +
                                    std::to_string(test.shape[2]);
                         });
}  // namespace
}  // namespace spacemit::test
