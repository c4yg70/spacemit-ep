// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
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

std::vector<SplitCase> SplitCases() {
    std::vector<SplitCase> cases;
    for (auto dtype : kDataMovementTypes) {
        cases.push_back({
            dtype, { 2, 32, 67 },
             1, { 3, 11, 18 },
             "Input"
        });
        cases.push_back({
            dtype, { 4, 27, 31 },
             -1, { 5, 9,  17 },
             "Attribute"
        });
        cases.push_back({
            dtype, { 4, 27, 31 },
             0, { 2, 2 },
             "Equal"
        });
        cases.push_back({
            dtype, { 2,  32, 67 },
             -1, { 23, 23, 21 },
             "NumOutputs"
        });
        cases.push_back({
            dtype, { 2, 32, 67 },
             1, { 0, 32 },
             "Input"
        });
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(StorageWidths,
                         OperatorSplit,
                         ::testing::ValuesIn(SplitCases()),
                         [](const ::testing::TestParamInfo<SplitCase> & info) {
                             return core::DTypeName(info.param.dtype) + "_" + info.param.mode + "_" +
                                    std::to_string(info.index);
                         });
}  // namespace
}  // namespace spacemit::test
