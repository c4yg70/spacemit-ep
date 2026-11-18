// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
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
    const auto               bytes = core::SpineDTypeToBytes(test.dtype);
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

std::vector<ConcatCase> ConcatCases() {
    std::vector<ConcatCase> cases;
    for (auto dtype : kDataMovementTypes) {
        for (auto axis : { int64_t{ 0 }, int64_t{ 1 }, int64_t{ -1 } }) {
            cases.push_back({
                dtype, { 2, 32, 67 },
                 axis, false
            });
        }
        cases.push_back({
            dtype, { 4, 27, 31 },
             -1, true
        });
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(StorageWidths,
                         OperatorConcat,
                         ::testing::ValuesIn(ConcatCases()),
                         [](const ::testing::TestParamInfo<ConcatCase> & info) {
                             return core::SpineDTypeToString(info.param.dtype) + "_" +
                                    (info.param.constant ? "Prerun_" : "Runtime_") + std::to_string(info.index);
                         });
}  // namespace
}  // namespace spacemit::test
