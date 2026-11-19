// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
struct DequantizeCase {
    DType input, output;
    int   axis;  // -2 denotes scalar encoding; -1 is a real negative ONNX axis.
    Dims  shape;
};

class OperatorDequantizeLinear : public ::testing::TestWithParam<DequantizeCase> {};

TEST_P(OperatorDequantizeLinear, PreservesDeclaredPrecisionAndAxisEncodingThroughExecutor) {
    const auto                test           = GetParam();
    const auto &              shape          = test.shape;
    const bool                scalar         = test.axis == -2;
    const int                 axis           = test.axis < 0 ? test.axis + static_cast<int>(shape.size()) : test.axis;
    const int64_t             channels       = scalar ? 1 : shape[axis];
    const int64_t             channel_stride = scalar ? 1 : core::ShapeSize(shape.begin() + axis + 1, shape.end());
    const Dims                encoding_shape = scalar ? Dims{} : Dims{ channels };
    std::vector<double>       scales(channels), zeros(channels);
    const std::vector<double> scale_pattern{ .125, .25, .5, 1 };
    for (int channel = 0; channel < channels; ++channel) {
        scales[channel] = scale_pattern[channel % scale_pattern.size()];
        zeros[channel]  = (test.input == core::dtype::kUInt8 ? 128 : 0) + (scalar ? 3 : channel % 9 - 4);
    }
    std::vector<double> codes;
    switch (core::DTypeKey(test.input)) {
        case core::DTypeKey(core::dtype::kInt8):
            codes = { -128, -127, -81, -33, -7, -1, 0, 1, 3, 7, 31, 63, 95, 126, 127 };
            break;
        case core::DTypeKey(core::dtype::kUInt8):
            codes = { 0, 1, 47, 95, 121, 127, 128, 129, 131, 135, 159, 191, 223, 254, 255 };
            break;
        case core::DTypeKey(core::dtype::kInt16):
            codes = { -32768, -32767, -1025, -257, -128, -1, 0, 1, 127, 255, 1025, 32766, 32767 };
            break;
        case core::DTypeKey(core::dtype::kInt32):
            codes = { -16777215, -65537, -32769, -257, -1, 0, 1, 255, 32768, 65537, 16777215 };
            break;
        default:
            SPINE_THROW_INVALID_ARGUMENT("unsupported Dequantize test input dtype");
    }
    std::vector<double> values(core::ShapeSize(shape));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = codes[(i * 7 + i / shape.back()) % codes.size()];
    }
    const auto input    = MakeTensor(test.input, shape, values);
    auto       expected = Values(input);
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto channel = scalar ? size_t{ 0 } : i / channel_stride % channels;
        expected[i]        = (expected[i] - zeros[channel]) * scales[channel];
    }
    expected = Values(MakeTensor(test.output, shape, expected));
    GraphBuilder builder("operator_dequantize_linear");
    TensorMap    initializers;
    builder.AddInput("x", shape, test.input);
    // Cover half scalar/vector scale storage and F32 scales with half results.
    // The result precision is always explicit, independently of scale dtype.
    builder.AddOutput("y", shape, test.output);
    const auto scale_dtype = test.output == core::dtype::kFloat16 && (!scalar || shape[0] == 2) ?
                                 core::dtype::kFloat16 :
                                 core::dtype::kFloat32;
    AddInitializer(builder, initializers, "scale", scale_dtype, encoding_shape, scales);
    AddInitializer(builder, initializers, "zero", test.input, encoding_shape, zeros);
    auto & dequantize = builder.AddNode("dequantize", "DequantizeLinear", { "x", "scale", "zero" }, { "y" });
    if (!scalar) {
        dequantize.AddAttribute("axis", test.axis);
    }
    dequantize.SetSinceVersion(23);
    dequantize.AddAttribute("output_dtype", test.output == core::dtype::kFloat16 ?
                                                int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) :
                                                int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
    dequantize.AddAttribute("block_size", 0);
    const auto output = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 initializers);
    ASSERT_EQ(output.size(), 1u);
    // Power-of-two scales isolate dtype/axis correctness. The reference has
    // already been rounded to the declared output storage, including INT32 DQ.
    ExpectTensorNear(output.at("y"), test.output, shape, expected, 0);
}

std::vector<DequantizeCase> DequantizeCases() {
    const std::vector<std::pair<DType, DType>> pairs{
        { core::dtype::kInt8,  core::dtype::kFloat32 },
        { core::dtype::kInt8,  core::dtype::kFloat16 },
        { core::dtype::kUInt8, core::dtype::kFloat32 },
        { core::dtype::kUInt8, core::dtype::kFloat16 },
        { core::dtype::kInt16, core::dtype::kFloat32 },
        { core::dtype::kInt32, core::dtype::kFloat32 },
    };
    std::vector<DequantizeCase> cases;
    for (const auto & shape : {
             Dims{ 2, 32, 67 },
             Dims{ 4, 27, 31 }
    }) {
        for (const auto & [input, output] : pairs) {
            for (const auto axis : { -2, -1, 1 }) {
                cases.push_back({ input, output, axis, shape });
            }
        }
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(Encodings,
                         OperatorDequantizeLinear,
                         ::testing::ValuesIn(DequantizeCases()),
                         [](const ::testing::TestParamInfo<DequantizeCase> & info) {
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
