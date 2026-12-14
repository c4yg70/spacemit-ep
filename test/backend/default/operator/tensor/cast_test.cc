// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "operator_test_utils.h"

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
struct CastCase {
    DType input, output;
    Dims  shape;
};

const char * TypeName(DType dtype) {
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kFloat32):
            return "f32";
        case core::DTypeKey(core::dtype::kFloat16):
            return "f16";
        case core::DTypeKey(core::dtype::kUInt8):
            return "u8";
        case core::DTypeKey(core::dtype::kInt32):
            return "i32";
        case core::DTypeKey(core::dtype::kInt64):
            return "i64";
        default:
            SPINE_THROW_INVALID_ARGUMENT("invalid Cast test dtype");
    }
}

int OnnxType(DType dtype) {
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kFloat32):
            return ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
        case core::DTypeKey(core::dtype::kFloat16):
            return ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
        case core::DTypeKey(core::dtype::kUInt8):
            return ONNX_NAMESPACE::TensorProto_DataType_UINT8;
        case core::DTypeKey(core::dtype::kInt32):
            return ONNX_NAMESPACE::TensorProto_DataType_INT32;
        case core::DTypeKey(core::dtype::kInt64):
            return ONNX_NAMESPACE::TensorProto_DataType_INT64;
        default:
            SPINE_THROW_INVALID_ARGUMENT("invalid Cast test dtype");
    }
}

std::vector<double> CastPattern(const CastCase & test) {
    if (test.input == core::dtype::kFloat32 || test.input == core::dtype::kFloat16) {
        return { -15.75, -7.5, -3.25, -1, -0.0, .5, 1.75, 7.25, 15.875, 127.5, 255 };
    }
    if (test.input == core::dtype::kUInt8) {
        return { 0, 1, 7, 127, 128, 254, 255 };
    }
    if (test.output == core::dtype::kUInt8) {
        return { -257, -1, 0, 1, 127, 255, 256, 511 };
    }
    if (test.output == core::dtype::kFloat16) {
        return { -2049, -1025, -17, -1, 0, 1, 17, 1025, 2049, 65504 };
    }
    if (test.input == core::dtype::kInt64 && test.output == core::dtype::kFloat32) {
        return { -4294967297.0, -16777217, -2049, -1, 0, 1, 2049, 16777217, 4294967297.0 };
    }
    // All integer-to-I32 inputs are representable. Float-to-integer overflow
    // has no portable C++ oracle and is deliberately not manufactured here.
    return { -65537, -2049, -127, -1, 0, 1, 127, 2049, 65537, 16777217 };
}

class OperatorCast : public ::testing::TestWithParam<CastCase> {};

TEST_P(OperatorCast, ConvertsRuntimeValuesWithDeclaredStorageSemantics) {
    const auto          test    = GetParam();
    const auto &        shape   = test.shape;
    const auto          pattern = CastPattern(test);
    std::vector<double> values(core::ShapeSize(shape));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = pattern[(i * 3 + i / shape.back()) % pattern.size()];
    }
    const auto input    = MakeTensor(test.input, shape, values);
    auto       expected = Values(input);
    for (auto & value : expected) {
        if (test.output == core::dtype::kUInt8) {
            // Unsigned integer narrowing is modulo 256, including negatives.
            value = std::fmod(std::fmod(value, 256) + 256, 256);
        } else if (test.output == core::dtype::kInt32 || test.output == core::dtype::kInt64) {
            value = std::trunc(value);
        }
    }
    // Account only for final storage rounding; no production Cast kernel or
    // dispatch helper participates in the independent reference.
    expected = Values(MakeTensor(test.output, shape, expected));
    GraphBuilder builder("operator_cast");
    builder.AddInput("x", shape, test.input);
    builder.AddOutput("y", shape, test.output);
    builder.AddNode("cast", "Cast", { "x" }, { "y" }).AddAttribute("to", OnnxType(test.output));
    const auto output = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 {});
    ASSERT_EQ(output.size(), 1u);
    ExpectTensorNear(output.at("y"), test.output, shape, expected, 0);
}

TEST(OperatorCastRegression, BooleanDestinationTestsNonzeroBeforeNarrowing) {
    const Dims   shape{ 5 };
    GraphBuilder builder("cast_to_bool");
    builder.AddInput("x", shape, core::dtype::kInt32);
    auto &                    output = builder.AddOutput("y", shape, core::dtype::kUInt8);
    ONNX_NAMESPACE::TypeProto type;
    type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_BOOL);
    type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(shape[0]);
    output.SetDeclaredType(std::move(type));
    builder.AddOutput("z", shape, core::dtype::kInt32);
    builder.AddNode("cast", "Cast", { "x" }, { "y" })
        .AddAttribute("to", static_cast<int>(ONNX_NAMESPACE::TensorProto_DataType_BOOL));
    builder.AddNode("cast_back", "Cast", { "y" }, { "z" })
        .AddAttribute("to", static_cast<int>(ONNX_NAMESPACE::TensorProto_DataType_INT32));
    const auto input  = MakeTensor(core::dtype::kInt32, shape, { 0, 1, -256, 256, INT32_MIN });
    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 {}, 3, "cast");
    EXPECT_EQ(actual.at("y").shape, shape);
    EXPECT_EQ(actual.at("y").dtype, core::dtype::kBool);
    EXPECT_EQ(actual.at("y").bytes, (std::vector<uint8_t>{ 0, 1, 1, 1, 1 }));
    ExpectTensorNear(actual.at("z"), core::dtype::kInt32, shape, { 0, 1, 1, 1, 1 }, 0);
}

TEST(OperatorCastRegression, FloatToBooleanTreatsSignedZeroFalseAndNonzeroOrNanTrue) {
    const Dims shape{ 6 };
    for (const auto input_dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        GraphBuilder builder("float_cast_to_bool");
        builder.AddInput("x", shape, input_dtype);
        builder.AddOutput("y", shape, core::dtype::kBool);
        builder.AddNode("cast", "Cast", { "x" }, { "y" })
            .AddAttribute("to", static_cast<int>(ONNX_NAMESPACE::TensorProto_DataType_BOOL));
        auto graph = builder.Build();
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        const auto input  = MakeTensor(input_dtype, shape,
                                       { 0.0, -0.0, 0.25, -1.5, std::numeric_limits<double>::infinity(),
                                         std::numeric_limits<double>::quiet_NaN() });
        const auto actual = RunGraph(std::move(graph),
                                     {
                                         { "x", input }
        },
                                     {}, 2, "cast");
        EXPECT_EQ(actual.at("y").shape, shape);
        EXPECT_EQ(actual.at("y").dtype, core::dtype::kBool);
        EXPECT_EQ(actual.at("y").bytes, (std::vector<uint8_t>{ 0, 0, 1, 1, 1, 1 }));
    }
}

// Original nonidentity pairs covered by this operator regression matrix.
std::vector<CastCase> CastCases() {
    const std::vector<std::pair<DType, DType>> pairs{
        { core::dtype::kUInt8,   core::dtype::kFloat32 },
        { core::dtype::kUInt8,   core::dtype::kInt32   },
        { core::dtype::kUInt8,   core::dtype::kInt64   },
        { core::dtype::kInt32,   core::dtype::kFloat32 },
        { core::dtype::kInt32,   core::dtype::kUInt8   },
        { core::dtype::kInt32,   core::dtype::kInt64   },
        { core::dtype::kInt64,   core::dtype::kFloat32 },
        { core::dtype::kInt64,   core::dtype::kFloat16 },
        { core::dtype::kInt64,   core::dtype::kUInt8   },
        { core::dtype::kInt64,   core::dtype::kInt32   },
        { core::dtype::kFloat32, core::dtype::kFloat16 },
        { core::dtype::kFloat32, core::dtype::kInt32   },
        { core::dtype::kFloat32, core::dtype::kInt64   },
        { core::dtype::kFloat16, core::dtype::kFloat32 },
        { core::dtype::kFloat16, core::dtype::kInt32   },
        { core::dtype::kFloat16, core::dtype::kInt64   },
    };
    std::vector<CastCase> cases;
    for (const auto & shape : {
             Dims{ 2, 32, 67 },
             Dims{ 4, 27, 31 }
    }) {
        for (const auto & [input, output] : pairs) {
            cases.push_back({ input, output, shape });
        }
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(SupportedPairs,
                         OperatorCast,
                         ::testing::ValuesIn(CastCases()),
                         [](const ::testing::TestParamInfo<CastCase> & info) {
                             const auto & test = info.param;
                             return std::string(TypeName(test.input)) + "_to_" + TypeName(test.output) + "_" +
                                    std::to_string(test.shape[0]) + "x" + std::to_string(test.shape[1]) + "x" +
                                    std::to_string(test.shape[2]);
                         });
}  // namespace
}  // namespace spacemit::test
