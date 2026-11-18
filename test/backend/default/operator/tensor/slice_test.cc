// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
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
    const auto bytes = core::SpineDTypeToBytes(test.dtype);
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
            builder.AddInitializer(name, { static_cast<int64_t>(values.size()) }, DType::kInt64);
            Tensor tensor{ DType::kInt64,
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

std::vector<SliceCase> SliceCases() {
    std::vector<SliceCase> cases;
    for (auto dtype : kDataMovementTypes) {
        cases.push_back({
            dtype, { 2, 32, 67 },
             { 3, 5 },
             { 29, 61 },
             { 1, 2 },
             {},
             "Rectangle", false
        });
        cases.push_back({
            dtype, { 4, 27, 31 },
             { 1 },
             { 27 },
             { 1 },
             { 3 },
             "Rows", false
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
        cases.push_back({
            dtype, { 4, 27, 31 },
             { 12 },
             { 4 },
             { 1 },
             {},
             "Empty", false
        });
        cases.push_back({
            dtype, { 2, 32, 67 },
             { 5 },
             { 19 },
             { 1 },
             {},
             "Attribute", true
        });
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(StorageWidths,
                         OperatorSlice,
                         ::testing::ValuesIn(SliceCases()),
                         [](const ::testing::TestParamInfo<SliceCase> & info) {
                             return core::SpineDTypeToString(info.param.dtype) + "_" + info.param.name;
                         });
}  // namespace
}  // namespace spacemit::test
