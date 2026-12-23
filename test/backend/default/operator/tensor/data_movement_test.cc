// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "backend/spine_executor_factory.h"
#include "operator_test_utils.h"
#include "paddle/frontend/op_utils.h"
#include "spe_kernel_cxx.h"
#include "spert_arch_info.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {

// =============================================================================
// Cast
// =============================================================================

struct CastCase {
    DType input, output;
    Dims  shape;
};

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
    builder.AddNode("cast", "Cast", { "x" }, { "y" }).AddAttribute("to", ToOnnxDType(test.output));
    const auto output = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 {});
    ASSERT_EQ(output.size(), 1u);
    ExpectTensorNear(output.at("y"), test.output, shape, expected, 0);
}

std::vector<CastCase> CastFastCases() {
    const Dims                                 compact{ 2, 7, 19 };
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
    cases.reserve(pairs.size());
    for (const auto & [input, output] : pairs) {
        cases.push_back({ input, output, compact });
    }
    return cases;
}

std::vector<CastCase> CastFullCases() {
    const Dims large{ 2, 32, 67 };
    return {
        { core::dtype::kUInt8,   core::dtype::kFloat32, large },
        { core::dtype::kFloat32, core::dtype::kFloat16, large },
        { core::dtype::kFloat16, core::dtype::kFloat32, large },
        { core::dtype::kInt64,   core::dtype::kInt32,   large },
    };
}

std::string FormatCastCaseName(const ::testing::TestParamInfo<CastCase> & info) {
    const auto & test = info.param;
    return core::DTypeName(test.input) + "_to_" + core::DTypeName(test.output) + "_" + std::to_string(test.shape[0]) +
           "x" + std::to_string(test.shape[1]) + "x" + std::to_string(test.shape[2]);
}

INSTANTIATE_TEST_SUITE_P(Fast, OperatorCast, ::testing::ValuesIn(CastFastCases()), FormatCastCaseName);
INSTANTIATE_TEST_SUITE_P(Full, OperatorCast, ::testing::ValuesIn(CastFullCases()), FormatCastCaseName);

TEST(OperatorCastRegression, BooleanDestinationTestsNonzeroBeforeNarrowing) {
    const Dims   shape{ 5 };
    GraphBuilder builder("cast_to_bool");
    builder.AddInput("x", shape, core::dtype::kInt32);
    auto & output = builder.AddOutput("y", shape, core::dtype::kUInt8);
    DeclareTensorType(output, ONNX_NAMESPACE::TensorProto_DataType_BOOL, shape);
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

TEST(OperatorExtendedCast, NewlyOpenedTypesAndBoolSemantics) {
    // Representative coverage across INT8, INT16, UINT16, UINT32, UINT64, FLOAT64, and BOOL.
    const Dims shape{ 6 };

    struct Pair {
        DType               src;
        DType               dst;
        std::vector<double> in_vals;
        std::vector<double> expected;
    };

    const std::vector<Pair> cases{
        { core::dtype::kFloat64,
         core::dtype::kFloat16,
         { -3.5, -0.5, 0.0, 1.25, 16.0, 255.0 },
         { -3.5, -0.5, 0.0, 1.25, 16.0, 255.0 }                                                                        },
        { core::dtype::kFloat16,
         core::dtype::kFloat64,
         { -3.5, -0.5, 0.0, 1.25, 16.0, 255.0 },
         { -3.5, -0.5, 0.0, 1.25, 16.0, 255.0 }                                                                        },
        { core::dtype::kInt8,    core::dtype::kUInt16,  { 0, 1, 7, 127, 15, 42 },       { 0, 1, 7, 127, 15, 42 }       },
        { core::dtype::kUInt16,  core::dtype::kInt16,   { 0, 1, 100, 1000, 32767, 5 },  { 0, 1, 100, 1000, 32767, 5 }  },
        { core::dtype::kInt16,   core::dtype::kUInt32,  { 0, 1, 255, 1024, 32767, 9 },  { 0, 1, 255, 1024, 32767, 9 }  },
        { core::dtype::kUInt32,
         core::dtype::kUInt64,
         { 0, 1, 65536, 1000000, 42, 7 },
         { 0, 1, 65536, 1000000, 42, 7 }                                                                               },
        { core::dtype::kUInt64,  core::dtype::kFloat64, { 0, 1, 1024, 1048576, 99, 7 }, { 0, 1, 1024, 1048576, 99, 7 } },
        { core::dtype::kFloat64,
         core::dtype::kBool,
         { 0.0, -0.0, 0.5, -1.5, 256.0, std::numeric_limits<double>::quiet_NaN() },
         { 0, 0, 1, 1, 1, 1 }                                                                                          },
        { core::dtype::kBool,    core::dtype::kFloat16, { 0, 1, 0, 1, 1, 0 },           { 0, 1, 0, 1, 1, 0 }           },
        { core::dtype::kBool,    core::dtype::kUInt64,  { 0, 1, 1, 0, 1, 0 },           { 0, 1, 1, 0, 1, 0 }           },
    };

    for (const auto & c : cases) {
        GraphBuilder builder("cast_ext");
        auto &       in  = builder.AddInput("x", shape, c.src == core::dtype::kBool ? core::dtype::kUInt8 : c.src);
        auto &       out = builder.AddOutput("y", shape, c.dst == core::dtype::kBool ? core::dtype::kUInt8 : c.dst);
        if (c.src == core::dtype::kBool) {
            DeclareTensorType(in, ONNX_NAMESPACE::TensorProto_DataType_BOOL, shape);
        }
        if (c.dst == core::dtype::kBool) {
            DeclareTensorType(out, ONNX_NAMESPACE::TensorProto_DataType_BOOL, shape);
        }
        builder.AddNode("cast", "Cast", { "x" }, { "y" }).AddAttribute("to", ToOnnxDType(c.dst));
        auto graph = builder.Build();
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        auto input = MakeTensor(c.src, shape, c.in_vals);
        if (c.src == core::dtype::kBool) {
            input.dtype = core::dtype::kUInt8;
        }
        const auto actual = RunGraph(std::move(graph),
                                     {
                                         { "x", input }
        },
                                     {}, 2, "cast");
        ExpectTensorNear(actual.at("y"), c.dst, shape, c.expected, 0);
    }
}

// =============================================================================
// Concat
// =============================================================================

struct ConcatCase {
    DType   dtype;
    Dims    shape;
    int64_t axis;
    bool    constant;
};

class OperatorConcat : public ::testing::TestWithParam<ConcatCase> {};

TEST_P(OperatorConcat, PreservesVariadicOperandStorageAndOrder) {
    const auto test = GetParam();
    const auto axis = test.axis < 0 ? test.axis + test.shape.size() : test.axis;
    const Dims lengths{ 2, 0, 5, 1 };
    auto       shape = test.shape;
    shape[axis]      = std::accumulate(lengths.begin(), lengths.end(), int64_t{ 0 });
    GraphBuilder builder("operator_concat");
    auto         declared_output = shape;
    if (test.axis == -1 && !test.constant) {
        declared_output[axis] = -1;
    }
    builder.AddOutput("y", declared_output, test.dtype);
    TensorMap                inputs, initializers;
    std::vector<std::string> names;
    const auto               bytes = core::DTypeBytes(test.dtype);
    Tensor                   expected{ test.dtype, shape, std::vector<uint8_t>(core::ShapeSize(shape) * bytes) };
    int64_t                  start = 0;
    for (size_t i = 0; i < lengths.size(); ++i) {
        names.push_back("x" + std::to_string(i));
        auto in_shape    = test.shape;
        in_shape[axis]   = lengths[i];
        const auto input = MakeBytePatternTensor(test.dtype, in_shape, 17 + 41 * i);
        if (test.constant && i + 1 < lengths.size()) {
            builder.AddInitializer(names.back(), in_shape, test.dtype);
            initializers.emplace(names.back(), input);
        } else {
            auto declared = in_shape;
            if (test.axis == -1 && !test.constant) {
                declared[axis] = -1;
            }
            builder.AddInput(names.back(), declared, test.dtype);
            inputs.emplace(names.back(), input);
        }
        for (int64_t linear = 0; linear < core::ShapeSize(in_shape); ++linear) {
            auto    remaining   = linear;
            int64_t destination = 0, pitch = 1;
            for (size_t d = in_shape.size(); d-- > 0;) {
                const auto index = remaining % in_shape[d];
                remaining /= in_shape[d];
                destination += (index + (d == axis ? start : 0)) * pitch;
                pitch *= shape[d];
            }
            std::copy_n(input.bytes.begin() + linear * bytes, bytes, expected.bytes.begin() + destination * bytes);
        }
        start += lengths[i];
    }
    if (test.constant) {
        auto prepared_shape = shape;
        prepared_shape[axis] -= lengths.back();
        builder.AddTensor("prepared", prepared_shape, test.dtype);
        builder.AddNode("constant_concat", "Concat", { names[0], names[1], names[2] }, { "prepared" })
            .AddAttribute("axis", static_cast<int>(test.axis));
        builder.AddNode("concat", "Concat", { "prepared", names.back() }, { "y" })
            .AddAttribute("axis", static_cast<int>(test.axis));
    } else {
        builder.AddNode("concat", "Concat", names, { "y" }).AddAttribute("axis", static_cast<int>(test.axis));
    }
    const auto outputs = RunGraph(builder.Build(), inputs, initializers);
    EXPECT_EQ(outputs.at("y").dtype, test.dtype);
    EXPECT_EQ(outputs.at("y").shape, shape);
    EXPECT_EQ(outputs.at("y").bytes, expected.bytes);
}

std::vector<ConcatCase> ConcatFastCases() {
    std::vector<ConcatCase> cases;
    for (auto dtype : kRepresentativeDataMovementTypes) {
        for (auto axis : { int64_t{ 0 }, int64_t{ 1 }, int64_t{ -1 } }) {
            cases.push_back({
                dtype, { 2, 7, 19 },
                 axis, false
            });
        }
        cases.push_back({
            dtype, { 3, 9, 17 },
             -1, true
        });
    }
    for (auto dtype : kRemainingDataMovementTypes) {
        cases.push_back({
            dtype, { 2, 7, 19 },
             -1, false
        });
    }
    return cases;
}

std::vector<ConcatCase> ConcatFullCases() {
    return {
        { core::dtype::kInt8,    { 2, 32, 67 }, 0,  false },
        { core::dtype::kFloat16, { 2, 32, 67 }, 1,  false },
        { core::dtype::kFloat32, { 2, 32, 67 }, -1, false },
        { core::dtype::kUInt8,   { 4, 27, 31 }, -1, true  },
        { core::dtype::kBool,    { 4, 27, 31 }, -1, true  },
        { core::dtype::kInt32,   { 2, 32, 67 }, -1, false },
    };
}

std::string FormatConcatCaseName(const ::testing::TestParamInfo<ConcatCase> & info) {
    return core::DTypeName(info.param.dtype) + "_" + (info.param.constant ? "Prerun_" : "Runtime_") +
           std::to_string(info.index);
}

INSTANTIATE_TEST_SUITE_P(Fast, OperatorConcat, ::testing::ValuesIn(ConcatFastCases()), FormatConcatCaseName);
INSTANTIATE_TEST_SUITE_P(Full, OperatorConcat, ::testing::ValuesIn(ConcatFullCases()), FormatConcatCaseName);

// =============================================================================
// Split
// =============================================================================

struct SplitCase {
    DType       dtype;
    Dims        shape;
    int64_t     axis;
    Dims        sections;
    std::string mode;
};

class OperatorSplit : public ::testing::TestWithParam<SplitCase> {};

TEST_P(OperatorSplit, PreservesEveryOutputStorageAndSectionOrder) {
    const auto   test  = GetParam();
    const auto   axis  = test.axis < 0 ? test.axis + test.shape.size() : test.axis;
    const auto   input = MakeBytePatternTensor(test.dtype, test.shape);
    GraphBuilder builder("operator_split");
    const bool   symbolic       = test.mode == "Equal" || test.mode == "NumOutputs";
    auto         declared_input = test.shape;
    if (symbolic) {
        declared_input[axis] = -1;
    }
    builder.AddInput("x", declared_input, test.dtype);
    std::vector<std::string> names;
    std::vector<Tensor>      expected;
    const auto               bytes = core::DTypeBytes(test.dtype);
    int64_t                  start = 0;
    for (size_t i = 0; i < test.sections.size(); ++i) {
        auto shape  = test.shape;
        shape[axis] = test.sections[i];
        names.push_back("y" + std::to_string(i));
        auto declared_output = shape;
        if (symbolic) {
            declared_output[axis] = -1;
        }
        builder.AddOutput(names.back(), declared_output, test.dtype);
        Tensor tensor{ test.dtype, shape, std::vector<uint8_t>(core::ShapeSize(shape) * bytes) };
        // Independent coordinate mapping, including unequal and empty sections.
        for (int64_t linear = 0; linear < core::ShapeSize(shape); ++linear) {
            auto    remaining = linear;
            int64_t source = 0, pitch = 1;
            for (size_t d = shape.size(); d-- > 0;) {
                const auto index = remaining % shape[d];
                remaining /= shape[d];
                source += (index + (d == axis ? start : 0)) * pitch;
                pitch *= test.shape[d];
            }
            std::copy_n(input.bytes.begin() + source * bytes, bytes, tensor.bytes.begin() + linear * bytes);
        }
        expected.push_back(std::move(tensor));
        start += test.sections[i];
    }
    TensorMap                initializers;
    std::vector<std::string> operands{ "x" };
    if (test.mode == "Input") {
        AddInitializer(builder, initializers, "sections", core::dtype::kInt64,
                       { static_cast<int64_t>(test.sections.size()) },
                       std::vector<double>(test.sections.begin(), test.sections.end()));
        operands.push_back("sections");
    }
    auto & op = builder.AddNode("split", "Split", operands, names);
    op.AddAttribute("axis", static_cast<int>(test.axis));
    if (test.mode == "Attribute") {
        op.AddAttribute("split", test.sections);
    }
    if (test.mode == "NumOutputs") {
        op.AddAttribute("num_outputs", static_cast<int>(names.size()));
    }
    const auto outputs = RunGraph(builder.Build(),
                                  {
                                      { "x", input }
    },
                                  initializers);
    for (size_t i = 0; i < names.size(); ++i) {
        EXPECT_EQ(outputs.at(names[i]).dtype, test.dtype);
        EXPECT_EQ(outputs.at(names[i]).shape, expected[i].shape);
        EXPECT_EQ(outputs.at(names[i]).bytes, expected[i].bytes) << names[i];
    }
}

std::vector<SplitCase> SplitFastCases() {
    std::vector<SplitCase> cases;
    for (auto dtype : kRepresentativeDataMovementTypes) {
        cases.push_back({
            dtype, { 2, 11, 19 },
             1, { 2, 4,  5  },
             "Input"
        });
        cases.push_back({
            dtype, { 3, 9, 17 },
             -1, { 3, 5, 9  },
             "Attribute"
        });
        cases.push_back({
            dtype, { 4, 9, 17 },
             0, { 2, 2 },
             "Equal"
        });
        cases.push_back({
            dtype, { 2, 11, 19 },
             -1, { 7, 7,  5  },
             "NumOutputs"
        });
        cases.push_back({
            dtype, { 2, 11, 19 },
             1, { 0, 11 },
             "Input"
        });
    }
    for (auto dtype : kRemainingDataMovementTypes) {
        cases.push_back({
            dtype, { 2, 11, 19 },
             1, { 2, 4,  5  },
             "Input"
        });
    }
    return cases;
}

std::vector<SplitCase> SplitFullCases() {
    return {
        { core::dtype::kInt8,    { 2, 32, 67 }, 1,  { 3, 11, 18 },  "Input"      },
        { core::dtype::kFloat16, { 2, 32, 67 }, -1, { 23, 23, 21 }, "NumOutputs" },
        { core::dtype::kFloat32, { 4, 27, 31 }, -1, { 5, 9, 17 },   "Attribute"  },
        { core::dtype::kFloat32, { 4, 27, 31 }, 0,  { 2, 2 },       "Equal"      },
        { core::dtype::kUInt8,   { 4, 27, 31 }, -1, { 5, 9, 17 },   "Attribute"  },
        { core::dtype::kBool,    { 2, 32, 67 }, -1, { 23, 23, 21 }, "NumOutputs" },
        { core::dtype::kInt16,   { 4, 27, 31 }, 0,  { 2, 2 },       "Equal"      },
        { core::dtype::kInt32,   { 2, 32, 67 }, 1,  { 0, 32 },      "Input"      },
    };
}

std::string FormatSplitCaseName(const ::testing::TestParamInfo<SplitCase> & info) {
    return core::DTypeName(info.param.dtype) + "_" + info.param.mode + "_" + std::to_string(info.index);
}

INSTANTIATE_TEST_SUITE_P(Fast, OperatorSplit, ::testing::ValuesIn(SplitFastCases()), FormatSplitCaseName);
INSTANTIATE_TEST_SUITE_P(Full, OperatorSplit, ::testing::ValuesIn(SplitFullCases()), FormatSplitCaseName);

// =============================================================================
// Slice & Shape-Derived Slice/Reshape Contracts
// =============================================================================

struct SliceCase {
    DType       dtype;
    Dims        shape, starts, ends, axes, steps;
    std::string name;
    bool        attributes;
};

class OperatorSlice : public ::testing::TestWithParam<SliceCase> {};

TEST_P(OperatorSlice, PreservesSelectedCoordinatesAndStorageBits) {
    const auto                        test  = GetParam();
    const auto                        input = MakeBytePatternTensor(test.dtype, test.shape);
    std::vector<std::vector<int64_t>> indices(test.shape.size());
    for (size_t d = 0; d < test.shape.size(); ++d) {
        indices[d].resize(test.shape[d]);
        std::iota(indices[d].begin(), indices[d].end(), 0);
    }
    // Reference builds explicit selected coordinates, independently of native
    // row scheduling and production shape-inference helpers.
    for (size_t i = 0; i < test.starts.size(); ++i) {
        auto axis = test.axes.empty() ? static_cast<int64_t>(i) : test.axes[i];
        if (axis < 0) {
            axis += test.shape.size();
        }
        const auto dim = test.shape[axis], step = test.steps.empty() ? 1 : test.steps[i];
        auto       start = test.starts[i], end = test.ends[i];
        if (start < 0) {
            start += dim;
        }
        if (end < 0) {
            end += dim;
        }
        start = std::clamp<int64_t>(start, 0, step > 0 ? dim : dim - 1);
        end   = std::clamp<int64_t>(end, step > 0 ? 0 : -1, step > 0 ? dim : dim - 1);
        indices[axis].clear();
        for (auto x = start; step > 0 ? x < end : x > end; x += step) {
            indices[axis].push_back(x);
        }
    }
    Dims shape;
    for (const auto & selected : indices) {
        shape.push_back(selected.size());
    }
    const auto bytes = core::DTypeBytes(test.dtype);
    Tensor     expected{ test.dtype, shape, std::vector<uint8_t>(core::ShapeSize(shape) * bytes) };
    for (int64_t linear = 0; linear < core::ShapeSize(shape); ++linear) {
        auto    remaining = linear;
        int64_t source = 0, pitch = 1;
        for (size_t d = shape.size(); d-- > 0;) {
            source += indices[d][remaining % shape[d]] * pitch;
            remaining /= shape[d];
            pitch *= test.shape[d];
        }
        std::copy_n(input.bytes.begin() + source * bytes, bytes, expected.bytes.begin() + linear * bytes);
    }
    GraphBuilder builder("operator_slice");
    auto         declared_input = test.shape, declared_output = shape;
    if (test.name == "ClampedDefaults") {
        declared_input[1] = declared_output[1] = -1;
    }
    builder.AddInput("x", declared_input, test.dtype);
    builder.AddOutput("y", declared_output, test.dtype);
    TensorMap                initializers;
    std::vector<std::string> operands{ "x" };
    if (!test.attributes) {
        const auto add = [&](const char * name, const Dims & values) {
            builder.AddInitializer(name, { static_cast<int64_t>(values.size()) }, core::dtype::kInt64);
            Tensor tensor{ core::dtype::kInt64,
                           { static_cast<int64_t>(values.size()) },
                           std::vector<uint8_t>(values.size() * 8) };
            std::memcpy(tensor.bytes.data(), values.data(), tensor.bytes.size());
            initializers.emplace(name, std::move(tensor));
            operands.push_back(name);
        };
        add("starts", test.starts);
        add("ends", test.ends);
        if (!test.axes.empty()) {
            add("axes", test.axes);
        }
        if (!test.steps.empty()) {
            if (test.axes.empty()) {
                operands.push_back("");
            }
            add("steps", test.steps);
        }
    }
    auto & op = builder.AddNode("slice", "Slice", operands, { "y" });
    if (test.attributes) {
        op.AddAttribute("starts", test.starts);
        op.AddAttribute("ends", test.ends);
        op.AddAttribute("axes", test.axes);
    }
    const auto outputs = RunGraph(builder.Build(),
                                  {
                                      { "x", input }
    },
                                  initializers);
    EXPECT_EQ(outputs.at("y").dtype, test.dtype);
    EXPECT_EQ(outputs.at("y").shape, shape);
    EXPECT_EQ(outputs.at("y").bytes, expected.bytes);
}

std::vector<SliceCase> SliceFastCases() {
    std::vector<SliceCase> cases;
    for (auto dtype : kRepresentativeDataMovementTypes) {
        cases.push_back({
            dtype, { 2, 7, 19 },
             { 1, 3 },
             { 6, 17 },
             { 1, 2 },
             {},
             "Rectangle", false
        });
        cases.push_back({
            dtype, { 3, 9, 17 },
             { 1 },
             { 9 },
             { 1 },
             { 3 },
             "Rows", false
        });
        cases.push_back({
            dtype, { 2, 7, 19 },
             { 2 },
             { 18 },
             { -1 },
             { 3 },
             "Elements", false
        });
        cases.push_back({
            dtype, { 3, 9, 17 },
             { -1, -2 },
             { INT64_MIN, INT64_MIN },
             { 1, -1 },
             { -2, -3 },
             "Reverse", false
        });
        cases.push_back({
            dtype, { 2, 7, 19 },
             { 0, -5 },
             { INT64_MAX, INT64_MAX },
             {},
             {},
             "ClampedDefaults", false
        });
        cases.push_back({
            dtype, { 3, 9, 17 },
             { 6 },
             { 2 },
             { 1 },
             {},
             "Empty", false
        });
        cases.push_back({
            dtype, { 2, 7, 19 },
             { 2 },
             { 6 },
             { 1 },
             {},
             "Attribute", true
        });
    }
    for (auto dtype : kRemainingDataMovementTypes) {
        cases.push_back({
            dtype, { 2, 7, 19 },
             { 1, 3 },
             { 6, 17 },
             { 1, 2 },
             {},
             "Rectangle", false
        });
    }
    return cases;
}

std::vector<SliceCase> SliceFullCases() {
    std::vector<SliceCase> cases;
    for (auto dtype : kRepresentativeDataMovementTypes) {
        cases.push_back({
            dtype, { 2, 32, 67 },
             { 3, 5 },
             { 29, 61 },
             { 1, 2 },
             {},
             "Rectangle", false
        });
        cases.push_back({
            dtype, { 2, 32, 67 },
             { 2 },
             { 64 },
             { -1 },
             { 3 },
             "Elements", false
        });
        cases.push_back({
            dtype, { 4, 27, 31 },
             { -1, -2 },
             { INT64_MIN, INT64_MIN },
             { 1, -1 },
             { -2, -3 },
             "Reverse", false
        });
        cases.push_back({
            dtype, { 2, 32, 67 },
             { 0, -9 },
             { INT64_MAX, INT64_MAX },
             {},
             {},
             "ClampedDefaults", false
        });
    }
    cases.push_back({
        core::dtype::kUInt8,
        { 4, 27, 31 },
        { -1, -2 },
        { INT64_MIN, INT64_MIN },
        { 1, -1 },
        { -2, -3 },
        "Reverse",
        false
    });
    cases.push_back({
        core::dtype::kBool, { 2, 32, 67 },
         { 2 },
         { 64 },
         { -1 },
         { 3 },
         "Elements", false
    });
    cases.push_back({
        core::dtype::kInt16, { 2, 32, 67 },
         { 0, -9 },
         { INT64_MAX, INT64_MAX },
         {},
         {},
         "ClampedDefaults", false
    });
    cases.push_back({
        core::dtype::kInt32, { 4, 27, 31 },
         { 1 },
         { 27 },
         { 1 },
         { 3 },
         "Rows", false
    });
    return cases;
}

std::string FormatSliceCaseName(const ::testing::TestParamInfo<SliceCase> & info) {
    return core::DTypeName(info.param.dtype) + "_" + info.param.name;
}

INSTANTIATE_TEST_SUITE_P(Fast, OperatorSlice, ::testing::ValuesIn(SliceFastCases()), FormatSliceCaseName);
INSTANTIATE_TEST_SUITE_P(Full, OperatorSlice, ::testing::ValuesIn(SliceFullCases()), FormatSliceCaseName);

TEST(OperatorSliceShapeDerived, RefusesLossyNarrowingBeforeResolvingBounds) {
    using namespace core::dtype;
    for (int64_t start : { int64_t{ 1 }, INT64_C(4294967297) }) {
        GraphBuilder builder("slice_narrow_bound");
        builder.AddInput("x", { 6 }, kFloat32);
        builder.AddInitializer("wide", { 1 }, kInt64);
        builder.AddTensor("start", { 1 }, kInt32);
        builder.AddInitializer("end", { 1 }, kInt32);
        builder.AddOutput("y", { -1 }, kFloat32);
        builder.AddNode("narrow", "Cast", { "wide" }, { "start" })
            .AddAttribute("to", static_cast<int>(ONNX_NAMESPACE::TensorProto_DataType_INT32));
        builder.AddNode("slice", "Slice", { "x", "start", "end" }, { "y" }).SetSinceVersion(13);
        auto       graph = builder.Build();
        const auto add   = [&](const char * name, auto value, int dtype) {
            auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
            data->set_name(name);
            data->set_data_type(dtype);
            data->add_dims(1);
            data->set_raw_data(&value, sizeof(value));
            graph->AddInitializerData(std::move(data), true);
        };
        add("wide", start, ONNX_NAMESPACE::TensorProto::INT64);
        add("end", int32_t{ 4 }, ONNX_NAMESPACE::TensorProto::INT32);
        auto * slice = graph->GetSpineTensor("y")->GetProducer().GetNode();
        ASSERT_NE(slice, nullptr);
        Dims       starts;
        const bool known = ::onnxruntime::spacemit::ResolveShapeDerivedSlice(*slice, *graph, &starts);
        if (start == 1) {
            ASSERT_TRUE(known);
            EXPECT_EQ(starts, (Dims{ 1 }));
            auto out = RunGraph(std::move(graph),
                                {
                                    { "x", MakeTensor(kFloat32, { 6 }, { 0, 1, 2, 3, 4, 5 }) }
            },
                                {});
            ExpectTensorNear(out.at("y"), kFloat32, { 3 }, { 1, 2, 3 }, 0);
        } else {
            // Inferring directly from the I64 source would silently make
            // this Slice empty. Keep conversion semantics with the provider.
            EXPECT_FALSE(known);
            EXPECT_TRUE(starts.empty());
        }
    }
}

std::shared_ptr<ONNX_NAMESPACE::TensorProto> ShapeVector(const char * name, const Dims & values) {
    auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
    data->set_name(name);
    data->set_data_type(ONNX_NAMESPACE::TensorProto::INT64);
    data->add_dims(values.size());
    for (auto value : values) {
        data->add_int64_data(value);
    }
    return data;
}

TEST(OperatorReshapeShapeDerived, OnlyStaticProofReadsTheDataAxis) {
    using namespace core::dtype;
    GraphBuilder builder("reshape_admission");
    builder.AddInput("x", { -1, 1 }, kFloat32);
    for (auto name : { "start", "end", "axes" }) {
        builder.AddInitializer(name, { 1 }, kInt64);
    }
    builder.AddTensor("view", { -1, 1 }, kFloat32);
    builder.AddTensor("target", { 1 }, kInt64);
    builder.AddOutput("y", { -1 }, kFloat32);
    builder.AddNode("slice", "Slice", { "x", "start", "end", "axes" }, { "view" });
    builder.AddNode("shape", "Shape", { "x" }, { "target" }).AddAttribute("end", 1);
    auto & reshape = builder.AddNode("reshape", "Reshape", { "view", "target" }, { "y" });
    auto   graph   = builder.Build();
    graph->AddInitializerData(ShapeVector("start", { 0 }), true);
    graph->AddInitializerData(ShapeVector("end", { 1 }), true);
    auto axes  = ShapeVector("axes", { 1 });
    int  reads = 0;
    graph->AddDeferredInitializer(*graph->GetSpineTensor("axes"), [&] {
        ++reads;
        return axes.get();
    });

    // Admission accepts either a runtime or a static target. Only producing
    // the zero marker needs proof that Slice preserved the original axis.
    EXPECT_TRUE(operator_impl::IsDefaultNodeSupported(reshape, *graph));
    EXPECT_EQ(reads, 0);
    Dims target;
    ASSERT_TRUE(::onnxruntime::spacemit::ResolveShapeDerivedReshape(reshape, *graph, &target, true));
    EXPECT_EQ(target, (Dims{ 0 }));
    EXPECT_GT(reads, 0);
    EXPECT_TRUE(::onnxruntime::spacemit::ResolveShapeDerivedReshape(reshape, *graph));
}

TEST(OperatorReshapeShapeDerived, RuntimeAdmissionStillChecksTheTailAfterAnUnknownAxis) {
    using namespace core::dtype;
    const auto check = [](const Dims & tail, bool allowzero, bool valid) {
        SCOPED_TRACE(::testing::PrintToString(tail));
        GraphBuilder builder("reshape_dynamic_prefix");
        const auto   rank = static_cast<int64_t>(tail.size() + 1);
        builder.AddInput("x", { -1 }, kFloat32);
        builder.AddInput("data", { -1 }, kFloat32);
        builder.AddInitializer("tail", { rank - 1 }, kInt64);
        builder.AddTensor("prefix", { 1 }, kInt64);
        builder.AddTensor("target", { rank }, kInt64);
        builder.AddOutput("y", Dims(rank, -1), kFloat32);
        builder.AddNode("shape", "Shape", { "x" }, { "prefix" });
        builder.AddNode("concat", "Concat", { "prefix", "tail" }, { "target" }).AddAttribute("axis", 0);
        auto & reshape = builder.AddNode("reshape", "Reshape", { "data", "target" }, { "y" });
        reshape.AddAttribute("allowzero", static_cast<int>(allowzero));
        auto graph = builder.Build();
        graph->AddInitializerData(ShapeVector("tail", tail), true);

        EXPECT_EQ(operator_impl::IsDefaultNodeSupported(reshape, *graph), valid);
        // Independent dynamic inputs cannot justify replacing the first axis with zero.
        Dims target{ 17 };
        EXPECT_EQ(::onnxruntime::spacemit::ResolveShapeDerivedReshape(reshape, *graph, &target, true), valid);
        EXPECT_EQ(target, (Dims{ 17 }));
        EXPECT_FALSE(::onnxruntime::spacemit::ResolveShapeDerivedReshape(reshape, *graph));
    };
    check({ -1 }, false, true);
    check({ -2 }, false, false);
    check({ -1, -1 }, false, false);
    check({ 0 }, false, false);  // no corresponding axis to copy
    check({ 0, -1 }, true, false);
}

TEST(OperatorReshapeShapeDerived, ShapeSelectionsDoNotResolveDiscardedAxes) {
    using namespace core::dtype;
    const auto check = [](bool gather, bool valid) {
        SCOPED_TRACE(gather);
        SCOPED_TRACE(valid);
        GraphBuilder builder("selected_shape_axes");
        builder.AddInput("x", { 1, -1, 3, 4 }, kFloat32);
        builder.AddInput("data", { 12 }, kFloat32);
        builder.AddTensor("view", { 1, -1, 3, 4 }, kFloat32);
        builder.AddTensor("shape", { 3 }, kInt64);
        builder.AddTensor("target", { 2 }, kInt64);
        builder.AddOutput("y", { 4, 3 }, kFloat32);
        for (auto name : { "lo", "hi", "axes" }) {
            builder.AddInitializer(name, { 1 }, kInt64);
        }
        builder.AddNode("view", "Slice", { "x", "lo", "hi", "axes" }, { "view" });
        builder.AddNode("shape", "Shape", { "view" }, { "shape" }).AddAttribute("start", -3);
        if (gather) {
            builder.AddInitializer("indices", { 2 }, kInt64);
            builder.AddNode("select", "Gather", { "shape", "indices" }, { "target" }).AddAttribute("axis", -1);
        } else {
            for (auto name : { "start", "end", "step" }) {
                builder.AddInitializer(name, { 1 }, kInt64);
            }
            builder.AddNode("select", "Slice", { "shape", "start", "end", "", "step" }, { "target" });
        }
        auto & reshape = builder.AddNode("reshape", "Reshape", { "data", "target" }, { "y" });
        auto   graph   = builder.Build();
        graph->AddInitializerData(ShapeVector("lo", { 0 }), true);
        graph->AddInitializerData(ShapeVector("hi", { 1 }), true);
        if (gather) {
            graph->AddInitializerData(ShapeVector("indices", { valid ? -1 : -4, 1 }), true);
        } else {
            graph->AddInitializerData(ShapeVector("start", { -1 }), true);
            graph->AddInitializerData(ShapeVector("end", { 0 }), true);
            graph->AddInitializerData(ShapeVector("step", { valid ? -1 : 0 }), true);
        }
        // Resolving the omitted dynamic axis would fetch this unrelated parameter.
        int  reads = 0;
        auto axes  = ShapeVector("axes", { 0 });
        graph->AddDeferredInitializer(*graph->GetSpineTensor("axes"), [&] {
            ++reads;
            return axes.get();
        });
        Dims target;
        EXPECT_EQ(operator_impl::IsDefaultNodeSupported(reshape, *graph), valid);
        EXPECT_EQ(::onnxruntime::spacemit::ResolveShapeDerivedReshape(reshape, *graph, &target), valid);
        EXPECT_EQ(target, (valid ? Dims{ 4, 3 } : Dims{}));
        EXPECT_EQ(reads, 0);
    };
    for (bool gather : { false, true }) {
        check(gather, true);
        check(gather, false);  // out-of-range index or zero step
    }
}

TEST(OperatorReshapeShapeDerived, SelectionCannotBypassANarrowingCast) {
    using namespace core::dtype;
    for (int64_t extent : { int64_t{ 3 }, INT64_C(4294967297) }) {
        SCOPED_TRACE(extent);
        GraphBuilder builder("shape_cast_then_select");
        builder.AddInput("x", { 2, extent }, kFloat32);
        builder.AddInput("data", { 2 }, kFloat32);
        builder.AddInitializer("index", { 1 }, kInt64);
        builder.AddTensor("shape", { 2 }, kInt64);
        builder.AddTensor("narrow", { 2 }, kInt32);
        builder.AddTensor("selected", { 1 }, kInt32);
        builder.AddTensor("target", { 1 }, kInt64);
        builder.AddOutput("y", { 2 }, kFloat32);
        builder.AddNode("shape", "Shape", { "x" }, { "shape" });
        builder.AddNode("narrow", "Cast", { "shape" }, { "narrow" })
            .AddAttribute("to", static_cast<int>(ONNX_NAMESPACE::TensorProto::INT32));
        builder.AddNode("select", "Gather", { "narrow", "index" }, { "selected" });
        builder.AddNode("widen", "Cast", { "selected" }, { "target" })
            .AddAttribute("to", static_cast<int>(ONNX_NAMESPACE::TensorProto::INT64));
        auto & reshape = builder.AddNode("reshape", "Reshape", { "data", "target" }, { "y" });
        auto   graph   = builder.Build();
        graph->AddInitializerData(ShapeVector("index", { 0 }), true);

        // The cast still applies to the second axis before Gather discards it.
        Dims target;
        EXPECT_EQ(operator_impl::IsDefaultNodeSupported(reshape, *graph), extent == 3);
        EXPECT_EQ(::onnxruntime::spacemit::ResolveShapeDerivedReshape(reshape, *graph, &target), extent == 3);
        EXPECT_EQ(target, extent == 3 ? Dims{ 2 } : Dims{});
    }
}

TEST(OperatorReshapeShapeDerived, SelectedAxisKeepsTheOriginalRecursionBudget) {
    using namespace core::dtype;
    // Gather and Shape use two levels before the first producer. A known
    // extent can still be read at the limit, but no further op may be traced.
    for (int identities : { 22, 23 }) {
        SCOPED_TRACE(identities);
        GraphBuilder builder("selected_axis_depth");
        builder.AddInput("x", { 4, 2 }, kFloat32);
        builder.AddInput("data", { 4 }, kFloat32);
        builder.AddTensor("transposed", { -1, -1 }, kFloat32);
        builder.AddNode("transpose", "Transpose", { "x" }, { "transposed" });
        std::string last = "transposed";
        for (int i = 0; i < identities; ++i) {
            const auto name = "id" + std::to_string(i);
            builder.AddTensor(name, { -1, -1 }, kFloat32);
            builder.AddNode(name, "Identity", { last }, { name });
            last = name;
        }
        builder.AddInitializer("index", { 1 }, kInt64);
        builder.AddTensor("shape", { 2 }, kInt64);
        builder.AddTensor("target", { 1 }, kInt64);
        builder.AddOutput("y", { 4 }, kFloat32);
        builder.AddNode("shape", "Shape", { last }, { "shape" });
        builder.AddNode("select", "Gather", { "shape", "index" }, { "target" });
        auto & reshape = builder.AddNode("reshape", "Reshape", { "data", "target" }, { "y" });
        reshape.AddAttribute("allowzero", 1);
        auto graph = builder.Build();
        graph->AddInitializerData(ShapeVector("index", { -1 }), true);
        Dims target;
        EXPECT_EQ(::onnxruntime::spacemit::ResolveShapeDerivedReshape(reshape, *graph, &target), identities == 22);
        EXPECT_EQ(target, identities == 22 ? Dims{ 4 } : Dims{});
    }
}

TEST(OperatorReshapeShapeDerived, AxisProofCannotChangeLaterTargetValues) {
    using namespace core::dtype;
    using ::onnxruntime::spacemit::ResolveShapeDerivedReshape;
    for (int64_t extent : { 0, 4 }) {
        SCOPED_TRACE(extent);
        GraphBuilder builder("reshape_proof_isolation");
        builder.AddInput("x", { extent }, kFloat32);
        builder.AddInput("mask", { -1 }, kFloat32);
        std::string last = "x";
        for (int i = 0; i < 24; ++i) {
            const auto name = "relu" + std::to_string(i);
            builder.AddTensor(name, { -1 }, kFloat32);
            builder.AddNode(name, "Relu", { last }, { name });
            last = name;
        }
        builder.AddTensor("data", { -1 }, kFloat32);
        builder.AddNode("data", "Add", { last, "mask" }, { "data" });
        builder.AddTensor("first", { 1 }, kInt64);
        builder.AddTensor("second", { 1 }, kInt64);
        builder.AddNode("first", "Shape", { "data" }, { "first" });
        builder.AddNode("second", "Shape", { last }, { "second" });
        builder.AddTensor("target", { 2 }, kInt64);
        builder.AddNode("concat", "Concat", { "first", "second" }, { "target" }).AddAttribute("axis", 0);
        builder.AddOutput("y", { -1, -1 }, kFloat32);
        auto & reshape = builder.AddNode("reshape", "Reshape", { "data", "target" }, { "y" });
        auto   graph   = builder.Build();

        // Tracing the first term through Add reaches x one level earlier
        // than evaluating the second term. The latter must remain dynamic.
        Dims target{ 17 };
        EXPECT_TRUE(ResolveShapeDerivedReshape(reshape, *graph, nullptr, true));
        EXPECT_TRUE(ResolveShapeDerivedReshape(reshape, *graph, &target, true));
        EXPECT_EQ(target, (Dims{ 17 }));
        EXPECT_FALSE(ResolveShapeDerivedReshape(reshape, *graph));
        EXPECT_TRUE(ResolveShapeDerivedReshape(reshape, *graph, nullptr, true));
    }
}

TEST(OperatorReshapeShapeDerived, ScalarShapeAndUnitBroadcastHaveAnEmptyTarget) {
    using namespace core::dtype;
    for (bool reverse : { false, true }) {
        GraphBuilder builder("source_empty_shape");
        builder.AddInput("x", {}, kFloat32);
        builder.AddTensor("shape", { 0 }, kInt64);
        builder.AddInitializer("one", { 1 }, kInt64);
        builder.AddTensor("target", { 0 }, kInt64);
        builder.AddOutput("y", {}, kFloat32);
        builder.AddNode("shape", "Shape", { "x" }, { "shape" }).SetSinceVersion(19);
        std::vector<std::string> operands{ "one", "shape" };
        if (reverse) {
            std::reverse(operands.begin(), operands.end());
        }
        builder.AddNode("add", "Add", operands, { "target" });
        builder.AddNode("reshape", "Reshape", { "x", "target" }, { "y" });
        auto graph = builder.Build();
        graph->AddInitializerData(ShapeVector("one", { 1 }), true);
        const auto * reshape = graph->GetSpineTensor("y")->GetProducer().GetNode();
        ASSERT_NE(reshape, nullptr);
        Dims target{ 1 };
        EXPECT_TRUE(::onnxruntime::spacemit::ResolveShapeDerivedReshape(*reshape, *graph, &target));
        EXPECT_TRUE(target.empty());
    }
}

TEST(OperatorSliceShapeDerived, FoldsRoPEAndMlpShapeExpressionsAcrossDynamicInputs) {
    using namespace core::dtype;
    const auto add_i64 = [](GraphBuilder & builder, TensorMap & inits, const char * name, const Dims & shape,
                            const std::vector<int64_t> & values) {
        builder.AddInitializer(name, shape, kInt64);
        Tensor t{ kInt64, shape, std::vector<uint8_t>(values.size() * sizeof(int64_t)) };
        std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
        inits.emplace(name, std::move(t));
    };

    // 1. RoPE half-head Slice: Unsqueeze(Div(Gather(Shape(x), 3), 2), [0])
    {
        GraphBuilder builder("rope_shape_derived_slice");
        TensorMap    inits;
        builder.AddInput("x", { -1, 4, -1, 8 }, kFloat16);
        builder.AddTensor("sh", { 4 }, kInt64);
        builder.AddTensor("d", {}, kInt64);
        builder.AddTensor("half", {}, kInt64);
        builder.AddTensor("half1d", { 1 }, kInt64);
        builder.AddOutput("lo", { -1, 4, -1, 4 }, kFloat16);
        builder.AddOutput("hi", { -1, 4, -1, 4 }, kFloat16);

        add_i64(builder, inits, "idx3", {}, { 3 });
        add_i64(builder, inits, "two", {}, { 2 });
        add_i64(builder, inits, "zero", { 1 }, { 0 });
        add_i64(builder, inits, "inf", { 1 }, { INT64_MAX });
        add_i64(builder, inits, "axis3", { 1 }, { 3 });
        add_i64(builder, inits, "step1", { 1 }, { 1 });

        builder.AddNode("shape", "Shape", { "x" }, { "sh" }).SetSinceVersion(19);
        builder.AddNode("gather", "Gather", { "sh", "idx3" }, { "d" }).SetSinceVersion(13);
        builder.AddNode("div", "Div", { "d", "two" }, { "half" }).SetSinceVersion(14);
        builder.AddNode("unsq", "Unsqueeze", { "half", "zero" }, { "half1d" }).SetSinceVersion(13);
        builder.AddNode("slice_lo", "Slice", { "x", "zero", "half1d", "axis3", "step1" }, { "lo" }).SetSinceVersion(13);
        builder.AddNode("slice_hi", "Slice", { "x", "half1d", "inf", "axis3", "step1" }, { "hi" }).SetSinceVersion(13);

        auto graph = builder.Build();
        AttachInitializers(*graph, inits);
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

        std::vector<TensorMap> frames;
        std::vector<Dims>      shapes{
                 { 1, 4, 5, 8 },
                 { 2, 4, 3, 8 },
                 { 1, 4, 5, 8 }
        };
        for (size_t f = 0; f < shapes.size(); ++f) {
            frames.push_back({
                { "x", MakeBytePatternTensor(kFloat16, shapes[f], static_cast<uint8_t>(f * 7)) }
            });
        }
        const auto results = RunGraphSequence(std::move(graph), frames, {}, 3);
        ASSERT_EQ(results.size(), shapes.size());
        for (size_t f = 0; f < shapes.size(); ++f) {
            const auto & x    = frames[f].at("x");
            const Dims   half = { shapes[f][0], shapes[f][1], shapes[f][2], 4 };
            EXPECT_EQ(results[f].at("lo").shape, half);
            EXPECT_EQ(results[f].at("hi").shape, half);
            const int64_t rows = shapes[f][0] * shapes[f][1] * shapes[f][2];
            for (int64_t r = 0; r < rows; ++r) {
                EXPECT_EQ(std::memcmp(results[f].at("lo").bytes.data() + r * 8, x.bytes.data() + r * 16, 8), 0);
                EXPECT_EQ(std::memcmp(results[f].at("hi").bytes.data() + r * 8, x.bytes.data() + r * 16 + 8, 8), 0);
            }
        }
    }

    // 2. GeGLU MLP Slice: Div(Add(Gather(Shape(x), [-1]), [1]), [2]) and Mul(..., [2])
    {
        GraphBuilder builder("mlp_shape_derived_slice");
        TensorMap    inits;
        builder.AddInput("x", { -1, -1, 12 }, kFloat16);
        builder.AddTensor("sh", { 3 }, kInt64);
        builder.AddTensor("last", { 1 }, kInt64);
        builder.AddTensor("plus1", { 1 }, kInt64);
        builder.AddTensor("mid", { 1 }, kInt64);
        builder.AddTensor("end", { 1 }, kInt64);
        builder.AddOutput("a", { -1, -1, 6 }, kFloat16);
        builder.AddOutput("b", { -1, -1, 6 }, kFloat16);

        add_i64(builder, inits, "idx_m1", { 1 }, { -1 });
        add_i64(builder, inits, "one", { 1 }, { 1 });
        add_i64(builder, inits, "two", { 1 }, { 2 });
        add_i64(builder, inits, "zero", { 1 }, { 0 });

        builder.AddNode("shape", "Shape", { "x" }, { "sh" }).SetSinceVersion(19);
        builder.AddNode("gather", "Gather", { "sh", "idx_m1" }, { "last" }).SetSinceVersion(13);
        builder.AddNode("add", "Add", { "last", "one" }, { "plus1" }).SetSinceVersion(14);
        builder.AddNode("div", "Div", { "plus1", "two" }, { "mid" }).SetSinceVersion(14);
        builder.AddNode("mul", "Mul", { "mid", "two" }, { "end" }).SetSinceVersion(14);
        builder.AddNode("sl_a", "Slice", { "x", "zero", "mid", "idx_m1", "one" }, { "a" }).SetSinceVersion(13);
        builder.AddNode("sl_b", "Slice", { "x", "mid", "end", "idx_m1", "one" }, { "b" }).SetSinceVersion(13);

        auto graph = builder.Build();
        AttachInitializers(*graph, inits);
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

        const auto x   = MakeBytePatternTensor(kFloat16, { 2, 5, 12 }, 3);
        const auto out = RunGraph(std::move(graph),
                                  {
                                      { "x", x }
        },
                                  {}, 3);
        EXPECT_EQ(out.at("a").shape, (Dims{ 2, 5, 6 }));
        EXPECT_EQ(out.at("b").shape, (Dims{ 2, 5, 6 }));
        for (int64_t r = 0; r < 10; ++r) {
            EXPECT_EQ(std::memcmp(out.at("a").bytes.data() + r * 12, x.bytes.data() + r * 24, 12), 0);
            EXPECT_EQ(std::memcmp(out.at("b").bytes.data() + r * 12, x.bytes.data() + r * 24 + 12, 12), 0);
        }
    }
}

TEST(OperatorReshapeShapeDerived, PreservesTrailingAxesThroughRank16) {
    using namespace core::dtype;
    const auto input = MakeBytePatternTensor(kFloat16, { 6 });
    for (int64_t rank = 10; rank <= 16; ++rank) {
        SCOPED_TRACE(rank);
        GraphBuilder builder("high_rank_reshape");
        builder.AddInput("x", { 6 }, kFloat16);
        builder.AddInput("dims", { rank }, kInt64);
        builder.AddOutput("y", Dims(rank, -1), kFloat16);
        auto & reshape = builder.AddNode("reshape", "Reshape", { "x", "dims" }, { "y" });
        reshape.SetSinceVersion(14);
        ASSERT_TRUE(operator_impl::IsDefaultNodeSupported(reshape, builder.Graph()));

        // Both non-unit extents must survive shape inference, including the last slot.
        Dims target(rank, 1);
        target[rank - 2]     = 2;
        target[rank - 1]     = 3;
        const auto      dims = MakeTensor(kInt64, { rank }, std::vector<double>(target.begin(), target.end()));
        const TensorMap inputs{
            { "x",    input },
            { "dims", dims  }
        };
        const auto out = RunGraph(builder.Build(), inputs, {});
        EXPECT_EQ(out.at("y").dtype, kFloat16);
        EXPECT_EQ(out.at("y").shape, target);
        EXPECT_EQ(out.at("y").bytes, input.bytes);
    }
}

TEST(OperatorReshapeShapeDerived, RejectsRuntimeTargetBeyondRank16BeforeImport) {
    GraphBuilder builder("oversized_reshape");
    builder.AddInput("x", { 6 }, core::dtype::kFloat16);
    builder.AddInput("dims", { 17 }, core::dtype::kInt64);
    builder.AddOutput("y", Dims(17, -1), core::dtype::kFloat16);
    auto & reshape = builder.AddNode("reshape", "Reshape", { "x", "dims" }, { "y" });
    reshape.SetSinceVersion(14);
    EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(reshape, builder.Graph()));
}

TEST(OperatorReshapeShapeDerived, RejectsInvalidTargetAndRebuildsOnTheSameExecutor) {
    GraphBuilder builder("runtime_shape_recovery");
    builder.AddInput("x", { 2, 12 }, core::dtype::kFloat32);
    builder.AddInput("dims", { 3 }, core::dtype::kInt64);
    builder.AddOutput("y", { -1, -1, -1 }, core::dtype::kFloat32);
    builder.AddNode("reshape", "Reshape", { "x", "dims" }, { "y" }).SetSinceVersion(14);
    backend::SpineExecutorConfiguration config;
    config.kind                = backend::SpineImplBackendKind::kDefaultImpl;
    config.runtime.num_threads = 2;
    const auto arch            = SpineCoreArchID(spert::backend_info(config.runtime.backend_handle).core_arch_id);
    SpineCoreInfo::GetSpineCoreArchInfo(config.runtime.core_arch_info, arch);
    auto executor = backend::CreateSpineGraphExecutor(builder.Build(), config);
    executor->Compile();
    std::array<float, 24>         data{};
    std::array<int64_t, 3>        target{ 3, 2, 4 };
    framework::SpineGraphIOTensor x(
        {
            core::dtype::kFloat32, { 2, 12 }
    },
        data.data());
    framework::SpineGraphIOTensor dims({ core::dtype::kInt64, { 3 } }, target.data());
    executor->BindInputs({ &x.View(), &dims.View() });
    executor->PrepareForRun();
    EXPECT_EQ(executor->GetOutputInfo("y").shape, (Dims{ 3, 2, 4 }));
    // Keep both descriptors and addresses identical. Only their contents change.
    target[0] = 5;
    EXPECT_ANY_THROW(executor->PrepareForRun());
    EXPECT_ANY_THROW(executor->GetOutputInfo("y"));
    target = { 4, 3, 2 };
    executor->PrepareForRun();
    EXPECT_EQ(executor->GetOutputInfo("y").shape, (Dims{ 4, 3, 2 }));
}

TEST(OperatorReshapeShapeDerived, ExecutesRuntimeShapeExpressionsAndDynamicShapeInputs) {
    using namespace core::dtype;
    const auto add_i64 = [](GraphBuilder & builder, TensorMap & inits, const char * name, const Dims & shape,
                            const std::vector<int64_t> & values) {
        builder.AddInitializer(name, shape, kInt64);
        Tensor t{ kInt64, shape, std::vector<uint8_t>(values.size() * sizeof(int64_t)) };
        std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
        inits.emplace(name, std::move(t));
    };

    // 1. Runtime Reshape after broadcast Add with an independent mask input
    //    (cannot fold statically because data.dim[0] mixes x and mask).
    {
        GraphBuilder builder("runtime_shape_derived_reshape");
        TensorMap    inits;
        builder.AddInput("x", { -1, -1, 12 }, kFloat16);
        builder.AddInput("mask", { -1, -1, 12 }, kFloat16);
        builder.AddTensor("sh", { 3 }, kInt64);
        builder.AddTensor("b0", {}, kInt64);
        builder.AddTensor("b1", { 1 }, kInt64);
        builder.AddTensor("tgt", { 3 }, kInt64);
        builder.AddTensor("added", { -1, -1, 12 }, kFloat16);
        builder.AddOutput("y", { -1, -1, 6 }, kFloat16);

        add_i64(builder, inits, "zero_s", {}, { 0 });
        add_i64(builder, inits, "zero_1d", { 1 }, { 0 });
        add_i64(builder, inits, "m1", { 1 }, { -1 });
        add_i64(builder, inits, "six", { 1 }, { 6 });

        builder.AddNode("shape", "Shape", { "x" }, { "sh" }).SetSinceVersion(19);
        builder.AddNode("gather", "Gather", { "sh", "zero_s" }, { "b0" }).SetSinceVersion(13);
        builder.AddNode("unsq", "Unsqueeze", { "b0", "zero_1d" }, { "b1" }).SetSinceVersion(13);
        builder.AddNode("concat", "Concat", { "b1", "m1", "six" }, { "tgt" }).AddAttribute("axis", 0);
        builder.AddNode("add", "Add", { "x", "mask" }, { "added" }).SetSinceVersion(14);
        builder.AddNode("reshape", "Reshape", { "added", "tgt" }, { "y" }).SetSinceVersion(19);

        auto graph = builder.Build();
        AttachInitializers(*graph, inits);
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

        std::vector<TensorMap> frames;
        std::vector<Dims>      in_shapes{
                 { 1, 3, 12 },
                 { 2, 5, 12 },
                 { 1, 3, 12 }
        };
        for (const auto & s : in_shapes) {
            const auto n = static_cast<size_t>(core::ShapeSize(s));
            frames.push_back({
                { "x",    MakeTensor(kFloat16, s, std::vector<double>(n, 1.5)) },
                { "mask", MakeTensor(kFloat16, s, std::vector<double>(n, 0.5)) }
            });
        }
        const auto results = RunGraphSequence(std::move(graph), frames, {}, 3);
        ASSERT_EQ(results.size(), in_shapes.size());
        for (size_t i = 0; i < in_shapes.size(); ++i) {
            const Dims expected_shape{ in_shapes[i][0], in_shapes[i][1] * 2, 6 };
            ExpectTensorNear(results[i].at("y"), kFloat16, expected_shape,
                             std::vector<double>(static_cast<size_t>(core::ShapeSize(expected_shape)), 2.0), 1e-3);
        }
    }

    // 2. Runtime 1D INT64 subgraph input whose VALUES change while its shape [3]
    //    stays identical must recompile and reshape accurately.
    {
        GraphBuilder builder("runtime_input_reshape");
        builder.AddInput("x", { -1, -1 }, kFloat32);
        builder.AddInput("shape_in", { 3 }, kInt64);
        builder.AddOutput("y", { -1, -1, -1 }, kFloat32);
        builder.AddNode("reshape", "Reshape", { "x", "shape_in" }, { "y" }).SetSinceVersion(19);
        auto graph = builder.Build();
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

        const auto make_shape = [](const std::vector<int64_t> & vals) {
            Tensor t{ kInt64, { 3 }, std::vector<uint8_t>(3 * sizeof(int64_t)) };
            std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
            return t;
        };
        const auto             data = MakeBytePatternTensor(kFloat32, { 4, 6 }, 11);
        std::vector<TensorMap> frames{
            { { "x", data }, { "shape_in", make_shape({ 1, -1, 6 }) } },
            { { "x", data }, { "shape_in", make_shape({ 2, 3, 4 }) }  },
            { { "x", data }, { "shape_in", make_shape({ 1, -1, 6 }) } },
        };
        const auto results = RunGraphSequence(std::move(graph), frames, {}, 3);
        ASSERT_EQ(results.size(), 3u);
        EXPECT_EQ(results[0].at("y").shape, (Dims{ 1, 4, 6 }));
        EXPECT_EQ(results[0].at("y").bytes, data.bytes);
        EXPECT_EQ(results[1].at("y").shape, (Dims{ 2, 3, 4 }));
        EXPECT_EQ(results[1].at("y").bytes, data.bytes);
        EXPECT_EQ(results[2].at("y").shape, (Dims{ 1, 4, 6 }));
        EXPECT_EQ(results[2].at("y").bytes, data.bytes);
    }
}

// =============================================================================
// Pad
// =============================================================================

TEST(OperatorPad, OmittedConstantValueDefaultsToZeroAcrossOptionalPortLayouts) {
    // Covers 2-input Pad, 3-input Pad with omitted constant_value (""),
    // 4-input Pad with omitted constant_value ("") and INT64/INT32 axes,
    // and 4-input Pad with explicit constant_value and omitted axes ("").
    struct Case {
        std::string         label;
        std::vector<double> pads;
        bool                has_value_slot;
        bool                explicit_value;
        double              fill;
        bool                has_axes_slot;
        bool                explicit_axes;
        DType               axes_dtype;
        std::vector<double> axes;
        Dims                out_shape;
        std::vector<double> expected;
    };

    const std::vector<Case> cases{
        { "two_inputs",
         { 0, 1, 0, 2 },
         false, false,
         0.0,  false,
         false,              core::dtype::kInt64,
         {},
         { 2, 6 },
         { 0, 1, 2, 3, 0, 0, 0, 4, 5, 6, 0, 0 }       },
        { "three_inputs_omitted_constant_value",
         { 0, 1, 0, 2 },
         true,  false,
         0.0,  false,
         false,              core::dtype::kInt64,
         {},
         { 2, 6 },
         { 0, 1, 2, 3, 0, 0, 0, 4, 5, 6, 0, 0 }       },
        { "four_inputs_omitted_value_int64_axes",
         { 1, 2 },
         true,  false,
         0.0,  true,
         true,               core::dtype::kInt64,
         { -1 },
         { 2, 6 },
         { 0, 1, 2, 3, 0, 0, 0, 4, 5, 6, 0, 0 }       },
        { "four_inputs_omitted_value_int32_axes",
         { 1, 2 },
         true,  false,
         0.0,  true,
         true,               core::dtype::kInt32,
         { 1 },
         { 2, 6 },
         { 0, 1, 2, 3, 0, 0, 0, 4, 5, 6, 0, 0 }       },
        { "four_inputs_explicit_value_omitted_axes",
         { 0, 1, 0, 1 },
         true,  true,
         -2.5,
         true,        false,
         core::dtype::kInt64,
         {},
         { 2, 5 },
         { -2.5, 1, 2, 3, -2.5, -2.5, 4, 5, 6, -2.5 } },
    };

    const auto input = MakeTensor(core::dtype::kFloat32, { 2, 3 }, { 1, 2, 3, 4, 5, 6 });
    for (const auto & test : cases) {
        SCOPED_TRACE(test.label);
        GraphBuilder builder("pad_" + test.label);
        TensorMap    initializers;
        builder.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        AddInitializer(builder, initializers, "pads", core::dtype::kInt64, { int64_t(test.pads.size()) }, test.pads);
        std::vector<std::string> node_inputs{ "x", "pads" };
        if (test.has_value_slot) {
            if (test.explicit_value) {
                AddInitializer(builder, initializers, "val", core::dtype::kFloat32, {}, { test.fill });
                node_inputs.push_back("val");
            } else {
                node_inputs.push_back("");
            }
        }
        if (test.has_axes_slot) {
            if (test.explicit_axes) {
                AddInitializer(builder, initializers, "axes", test.axes_dtype, { int64_t(test.axes.size()) },
                               test.axes);
                node_inputs.push_back("axes");
            } else {
                node_inputs.push_back("");
            }
        }
        builder.AddOutput("y", test.out_shape, core::dtype::kFloat32);
        auto & node = builder.AddNode("pad", "Pad", node_inputs, { "y" });
        node.SetSinceVersion(test.explicit_axes ? 18 : 11);
        node.AddAttribute("mode", std::string("constant"));

        auto graph = builder.Build();
        AttachInitializers(*graph, initializers);
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        const auto outputs = RunGraph(std::move(graph),
                                      {
                                          { "x", input }
        },
                                      {});
        ExpectTensorNear(outputs.at("y"), core::dtype::kFloat32, test.out_shape, test.expected, 0);
    }
}

TEST(OperatorPad, EdgeAndReflectModesAcceptOmittedConstantValueAndDynamicLengths) {
    for (const std::string mode : { "edge", "reflect" }) {
        SCOPED_TRACE(mode);
        GraphBuilder builder("pad_" + mode);
        TensorMap    initializers;
        builder.AddInput("x", { 1, 2, core::kSpineDynamicDim }, core::dtype::kFloat16);
        AddInitializer(builder, initializers, "pads", core::dtype::kInt64, { 6 }, { 0, 0, 1, 0, 0, 2 });
        builder.AddOutput("y", { 1, 2, core::kSpineDynamicDim }, core::dtype::kFloat16);
        auto & node = builder.AddNode("pad", "Pad", { "x", "pads", "" }, { "y" });
        node.SetSinceVersion(11);
        node.AddAttribute("mode", mode);

        auto graph = builder.Build();
        AttachInitializers(*graph, initializers);
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

        const auto frame0 = MakeTensor(core::dtype::kFloat16, { 1, 2, 3 }, { 1, 2, 3, 4, 5, 6 });
        const auto frame1 = MakeTensor(core::dtype::kFloat16, { 1, 2, 4 }, { 10, 20, 30, 40, 50, 60, 70, 80 });
        const auto frames = RunGraphSequence(std::move(graph),
                                             {
                                                 { { "x", frame0 } },
                                                 { { "x", frame1 } },
                                             },
                                             {});
        const std::vector<double> expected0 = mode == "edge" ?
                                                  std::vector<double>{ 1, 1, 2, 3, 3, 3, 4, 4, 5, 6, 6, 6 } :
                                                  std::vector<double>{ 2, 1, 2, 3, 2, 1, 5, 4, 5, 6, 5, 4 };
        const std::vector<double> expected1 =
            mode == "edge" ? std::vector<double>{ 10, 10, 20, 30, 40, 40, 40, 50, 50, 60, 70, 80, 80, 80 } :
                             std::vector<double>{ 20, 10, 20, 30, 40, 30, 20, 60, 50, 60, 70, 80, 70, 60 };
        ExpectTensorNear(frames[0].at("y"), core::dtype::kFloat16, { 1, 2, 6 }, expected0, 0);
        ExpectTensorNear(frames[1].at("y"), core::dtype::kFloat16, { 1, 2, 7 }, expected1, 0);
    }
}

TEST(OperatorPad, RejectsUnsupportedModesAndNonConstantControlInputs) {
    // Unsupported mode ("wrap") must be rejected.
    {
        GraphBuilder builder("pad_wrap");
        TensorMap    initializers;
        builder.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        AddInitializer(builder, initializers, "pads", core::dtype::kInt64, { 4 }, { 0, 1, 0, 1 });
        builder.AddOutput("y", { 2, 5 }, core::dtype::kFloat32);
        auto & node = builder.AddNode("pad", "Pad", { "x", "pads", "" }, { "y" });
        node.SetSinceVersion(11);
        node.AddAttribute("mode", std::string("wrap"));
        auto graph = builder.Build();
        AttachInitializers(*graph, initializers);
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNode(0), *graph));
    }

    // Non-constant constant_value in constant mode must be rejected.
    {
        GraphBuilder builder("pad_runtime_val");
        TensorMap    initializers;
        builder.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        AddInitializer(builder, initializers, "pads", core::dtype::kInt64, { 4 }, { 0, 1, 0, 1 });
        builder.AddInput("val", {}, core::dtype::kFloat32);
        builder.AddOutput("y", { 2, 5 }, core::dtype::kFloat32);
        auto & node = builder.AddNode("pad", "Pad", { "x", "pads", "val" }, { "y" });
        node.SetSinceVersion(11);
        node.AddAttribute("mode", std::string("constant"));
        auto graph = builder.Build();
        AttachInitializers(*graph, initializers);
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNode(0), *graph));
    }

    // Invalid axes dtype (float) must be rejected.
    {
        GraphBuilder builder("pad_float_axes");
        TensorMap    initializers;
        builder.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        AddInitializer(builder, initializers, "pads", core::dtype::kInt64, { 2 }, { 1, 1 });
        AddInitializer(builder, initializers, "axes", core::dtype::kFloat32, { 1 }, { 1.0 });
        builder.AddOutput("y", { 2, 5 }, core::dtype::kFloat32);
        auto & node = builder.AddNode("pad", "Pad", { "x", "pads", "", "axes" }, { "y" });
        node.SetSinceVersion(18);
        auto graph = builder.Build();
        AttachInitializers(*graph, initializers);
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNode(0), *graph));
    }
}

// =============================================================================
// DepthToSpace
// =============================================================================

class OperatorDepthToSpace : public ::testing::TestWithParam<std::tuple<DType, std::string, bool>> {};

TEST_P(OperatorDepthToSpace, PreservesBitsThroughDcrAndCrdChannelMapping) {
    const auto [dtype, mode, nhwc] = GetParam();
    const Dims   input_shape       = nhwc ? Dims{ 2, 2, 3, 12 } : Dims{ 2, 12, 2, 3 };
    const Dims   output_shape      = nhwc ? Dims{ 2, 4, 6, 3 } : Dims{ 2, 3, 4, 6 };
    GraphBuilder builder("depth_to_space");
    builder.AddInput("x", input_shape, dtype);
    builder.AddOutput("y", output_shape, dtype);
    auto & node = builder.AddNode("rearrange", "DepthToSpace", { "x" }, { "y" });
    node.AddAttribute("blocksize", 2);
    node.AddAttribute("mode", mode);
    if (nhwc) {
        node.OpDomain() = framework::kMSInternalNHWCDomain;
    }
    const auto input    = MakeBytePatternTensor(dtype, input_shape, 19);
    auto       expected = MakeBytePatternTensor(dtype, output_shape);
    const auto bytes    = core::DTypeBytes(dtype);
    for (int n = 0; n < 2; ++n) {
        for (int h = 0; h < 4; ++h) {
            for (int w = 0; w < 6; ++w) {
                for (int c = 0; c < 3; ++c) {
                    const int offset = (h % 2) * 2 + w % 2;
                    const int ic     = mode == "DCR" ? offset * 3 + c : c * 4 + offset;
                    const int src =
                        nhwc ? ((n * 2 + h / 2) * 3 + w / 2) * 12 + ic : ((n * 12 + ic) * 2 + h / 2) * 3 + w / 2;
                    const int dst = nhwc ? ((n * 4 + h) * 6 + w) * 3 + c : ((n * 3 + c) * 4 + h) * 6 + w;
                    std::memcpy(expected.bytes.data() + dst * bytes, input.bytes.data() + src * bytes, bytes);
                }
            }
        }
    }
    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 {}, 3);
    EXPECT_EQ(actual.at("y").shape, output_shape);
    EXPECT_EQ(actual.at("y").bytes, expected.bytes);
}

std::vector<std::tuple<DType, std::string, bool>> DepthToSpaceFastCases() {
    std::vector<std::tuple<DType, std::string, bool>> cases;
    for (auto dtype : kRepresentativeDataMovementTypes) {
        for (const char * mode : { "DCR", "CRD" }) {
            for (bool nhwc : { false, true }) {
                cases.emplace_back(dtype, mode, nhwc);
            }
        }
    }
    cases.emplace_back(core::dtype::kUInt8, "DCR", true);
    cases.emplace_back(core::dtype::kInt32, "CRD", false);
    return cases;
}

INSTANTIATE_TEST_SUITE_P(Fast, OperatorDepthToSpace, ::testing::ValuesIn(DepthToSpaceFastCases()));

// =============================================================================
// ConstantOfShape & Extended Transpose
// =============================================================================

void AttachTensorAttr(framework::SpineNode & node,
                      const std::string &    attr_name,
                      int                    onnx_dtype,
                      const void *           data,
                      size_t                 nbytes) {
    auto & attr = node.Attributes()[attr_name];
    attr.set_name(attr_name);
    attr.set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_TENSOR);
    auto * t = attr.mutable_t();
    t->set_data_type(onnx_dtype);
    t->add_dims(1);
    t->set_raw_data(data, nbytes);
}

TEST(OperatorConstantOfShape, AllTwelveScalarTypesIncludingLargeUInt64) {
    const Dims out_shape{ 2, 3 };
    auto       run_case = [&](DType dtype, const std::vector<uint8_t> & scalar_bytes) {
        GraphBuilder builder("cos_typed");
        TensorMap    initializers;
        AddInitializer(builder, initializers, "shape", core::dtype::kInt64, { 2 }, { 2, 3 });
        auto & out = builder.AddOutput("y", out_shape, dtype == core::dtype::kBool ? core::dtype::kUInt8 : dtype);
        if (dtype == core::dtype::kBool) {
            DeclareTensorType(out, ONNX_NAMESPACE::TensorProto_DataType_BOOL, out_shape);
        }
        auto & node = builder.AddNode("cos", "ConstantOfShape", { "shape" }, { "y" });
        AttachTensorAttr(node, "value", ToOnnxDType(dtype), scalar_bytes.data(), scalar_bytes.size());

        auto graph = builder.Build();
        AttachInitializers(*graph, initializers);
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        const auto actual = RunGraph(std::move(graph), {}, {}, 2);

        std::vector<uint8_t> expected;
        for (int i = 0; i < 6; ++i) {
            expected.insert(expected.end(), scalar_bytes.begin(), scalar_bytes.end());
        }
        EXPECT_EQ(actual.at("y").shape, out_shape);
        EXPECT_EQ(actual.at("y").dtype, dtype);
        EXPECT_EQ(actual.at("y").bytes, expected);
    };

    auto to_bytes = [](auto v) {
        std::vector<uint8_t> b(sizeof(v));
        std::memcpy(b.data(), &v, sizeof(v));
        return b;
    };

    run_case(core::dtype::kBool, std::vector<uint8_t>{ 1 });
    run_case(core::dtype::kInt8, to_bytes(int8_t{ -42 }));
    run_case(core::dtype::kUInt8, to_bytes(uint8_t{ 213 }));
    run_case(core::dtype::kInt16, to_bytes(int16_t{ -12345 }));
    run_case(core::dtype::kUInt16, to_bytes(uint16_t{ 54321 }));
    run_case(core::dtype::kFloat16, to_bytes(static_cast<_spe_fp16_>(3.5f)));
    run_case(core::dtype::kInt32, to_bytes(int32_t{ -987654 }));
    run_case(core::dtype::kUInt32, to_bytes(uint32_t{ 3000000123U }));
    run_case(core::dtype::kFloat32, to_bytes(float{ -2.75f }));
    run_case(core::dtype::kInt64, to_bytes(int64_t{ -1234567890123LL }));
    // Value strictly > INT64_MAX to verify lossless 64-bit unsigned payload.
    run_case(core::dtype::kUInt64, to_bytes(uint64_t{ 0xfedcba9876543210ULL }));
    run_case(core::dtype::kFloat64, to_bytes(double{ 1.234567890123 }));
}

TEST(OperatorConstantOfShape, DefaultFloatZeroRankZeroAndConsumedByAdd) {
    // Omitted value attribute -> float32 0.0f, rank-0 empty shape -> scalar
    {
        GraphBuilder builder("cos_default_scalar");
        TensorMap    initializers;
        builder.AddInitializer("shape", { 0 }, core::dtype::kInt64);
        initializers.emplace("shape", Tensor{ core::dtype::kInt64, { 0 }, {} });
        builder.AddOutput("y", {}, core::dtype::kFloat32);
        builder.AddNode("cos", "ConstantOfShape", { "shape" }, { "y" });
        auto graph = builder.Build();
        AttachInitializers(*graph, initializers);
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        const auto actual = RunGraph(std::move(graph), {}, {}, 2);
        ExpectTensorNear(actual.at("y"), core::dtype::kFloat32, {}, { 0.0 }, 0);
    }
    // ConstantOfShape feeding runtime Add
    {
        GraphBuilder builder("cos_add");
        TensorMap    initializers;
        AddInitializer(builder, initializers, "shape", core::dtype::kInt64, { 2 }, { 2, 3 });
        builder.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        builder.AddTensor("fill", { 2, 3 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
        auto &      cos      = builder.AddNode("cos", "ConstantOfShape", { "shape" }, { "fill" });
        const float fill_val = 5.5f;
        AttachTensorAttr(cos, "value", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, &fill_val, sizeof(fill_val));
        builder.AddNode("add", "Add", { "x", "fill" }, { "y" });

        auto graph = builder.Build();
        AttachInitializers(*graph, initializers);
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        const auto actual = RunGraph(std::move(graph),
                                     {
                                         { "x", MakeTensor(core::dtype::kFloat32, { 2, 3 }, { 1, 2, 3, 4, 5, 6 }) }
        },
                                     {}, 2);
        ExpectTensorNear(actual.at("y"), core::dtype::kFloat32, { 2, 3 }, { 6.5, 7.5, 8.5, 9.5, 10.5, 11.5 }, 0);
    }
}

TEST(OperatorConstantOfShape, RejectsNonConstantRuntimeShape) {
    GraphBuilder builder("cos_dynamic_rejected");
    builder.AddInput("shape", { 2 }, core::dtype::kInt64);
    builder.AddOutput("y", { core::kSpineDynamicDim, core::kSpineDynamicDim }, core::dtype::kFloat32);
    builder.AddNode("cos", "ConstantOfShape", { "shape" }, { "y" });
    auto graph = builder.Build();
    EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph));
    EXPECT_ANY_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
}

TEST(OperatorExtendedTranspose, AllTwelveScalarTypesPreserveExactBytes) {
    const std::array<DType, 12> all_dtypes{
        core::dtype::kBool,    core::dtype::kInt8,    core::dtype::kUInt8,  core::dtype::kInt16,
        core::dtype::kUInt16,  core::dtype::kFloat16, core::dtype::kInt32,  core::dtype::kUInt32,
        core::dtype::kFloat32, core::dtype::kInt64,   core::dtype::kUInt64, core::dtype::kFloat64,
    };
    const Dims             in_shape{ 2, 3, 4 };
    const Dims             out_shape{ 4, 2, 3 };
    const std::vector<int> perm{ 2, 0, 1 };

    for (const auto dtype : all_dtypes) {
        GraphBuilder builder("transpose_all_dtypes");
        auto &       in  = builder.AddInput("x", in_shape, dtype == core::dtype::kBool ? core::dtype::kUInt8 : dtype);
        auto &       out = builder.AddOutput("y", out_shape, dtype == core::dtype::kBool ? core::dtype::kUInt8 : dtype);
        if (dtype == core::dtype::kBool) {
            DeclareTensorType(in, ONNX_NAMESPACE::TensorProto_DataType_BOOL, in_shape);
            DeclareTensorType(out, ONNX_NAMESPACE::TensorProto_DataType_BOOL, out_shape);
        }
        builder.AddNode("tr", "Transpose", { "x" }, { "y" }).AddAttribute("perm", perm);
        auto graph = builder.Build();
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

        auto input = MakeBytePatternTensor(dtype, in_shape, 17);
        if (dtype == core::dtype::kBool) {
            input.dtype = core::dtype::kUInt8;
        }
        const size_t         eb = core::DTypeBytes(dtype);
        std::vector<uint8_t> expected(input.bytes.size());
        for (int64_t i0 = 0; i0 < 2; ++i0) {
            for (int64_t i1 = 0; i1 < 3; ++i1) {
                for (int64_t i2 = 0; i2 < 4; ++i2) {
                    const size_t src = static_cast<size_t>((i0 * 3 + i1) * 4 + i2) * eb;
                    const size_t dst = static_cast<size_t>((i2 * 2 + i0) * 3 + i1) * eb;
                    std::memcpy(expected.data() + dst, input.bytes.data() + src, eb);
                }
            }
        }
        const auto actual = RunGraph(std::move(graph),
                                     {
                                         { "x", input }
        },
                                     {}, 3);
        EXPECT_EQ(actual.at("y").shape, out_shape);
        EXPECT_EQ(actual.at("y").dtype, dtype);
        EXPECT_EQ(actual.at("y").bytes, expected);
    }
}
}  // namespace
}  // namespace spacemit::test
