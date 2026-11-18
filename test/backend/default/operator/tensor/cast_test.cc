// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
struct CastCase {
    DType input, output;
    Dims  shape;
};

const char * TypeName(DType dtype) {
    switch (dtype) {
        case DType::kFloat32:
            return "f32";
        case DType::kFloat16:
            return "f16";
        case DType::kUInt8:
            return "u8";
        case DType::kInt32:
            return "i32";
        case DType::kInt64:
            return "i64";
        default:
            SPINE_THROW_INVALID_ARGUMENT("invalid Cast test dtype");
    }
}

int OnnxType(DType dtype) {
    switch (dtype) {
        case DType::kFloat32:
            return ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
        case DType::kFloat16:
            return ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
        case DType::kUInt8:
            return ONNX_NAMESPACE::TensorProto_DataType_UINT8;
        case DType::kInt32:
            return ONNX_NAMESPACE::TensorProto_DataType_INT32;
        case DType::kInt64:
            return ONNX_NAMESPACE::TensorProto_DataType_INT64;
        default:
            SPINE_THROW_INVALID_ARGUMENT("invalid Cast test dtype");
    }
}

std::vector<double> CastPattern(const CastCase & test) {
    if (test.input == DType::kFloat32 || test.input == DType::kFloat16) {
        return { -15.75, -7.5, -3.25, -1, -0.0, .5, 1.75, 7.25, 15.875, 127.5, 255 };
    }
    if (test.input == DType::kUInt8) {
        return { 0, 1, 7, 127, 128, 254, 255 };
    }
    if (test.output == DType::kUInt8) {
        return { -257, -1, 0, 1, 127, 255, 256, 511 };
    }
    if (test.output == DType::kFloat16) {
        return { -2049, -1025, -17, -1, 0, 1, 17, 1025, 2049, 65504 };
    }
    if (test.input == DType::kInt64 && test.output == DType::kFloat32) {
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
        if (test.output == DType::kUInt8) {
            // Unsigned integer narrowing is modulo 256, including negatives.
            value = std::fmod(std::fmod(value, 256) + 256, 256);
        } else if (test.output == DType::kInt32 || test.output == DType::kInt64) {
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

// Exact published nonidentity pairs. I32 -> F16 is intentionally absent: the
// existing public scalar entry reads I64 and native dispatch rejects that pair.
std::vector<CastCase> CastCases() {
    const std::vector<std::pair<DType, DType>> pairs{
        { DType::kUInt8,   DType::kFloat32 },
        { DType::kUInt8,   DType::kInt32   },
        { DType::kUInt8,   DType::kInt64   },
        { DType::kInt32,   DType::kFloat32 },
        { DType::kInt32,   DType::kUInt8   },
        { DType::kInt32,   DType::kInt64   },
        { DType::kInt64,   DType::kFloat32 },
        { DType::kInt64,   DType::kFloat16 },
        { DType::kInt64,   DType::kUInt8   },
        { DType::kInt64,   DType::kInt32   },
        { DType::kFloat32, DType::kFloat16 },
        { DType::kFloat32, DType::kInt32   },
        { DType::kFloat32, DType::kInt64   },
        { DType::kFloat16, DType::kFloat32 },
        { DType::kFloat16, DType::kInt32   },
        { DType::kFloat16, DType::kInt64   },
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
