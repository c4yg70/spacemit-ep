// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
struct GatherCase {
    DType data_dtype;
    DType index_dtype;
    Dims  indices;
};

class OperatorGather : public ::testing::TestWithParam<GatherCase> {};

TEST(OperatorGatherDense, LastAxisRowsSplitAcrossWorkers) {
    GraphBuilder builder("gather_dense_rows");
    TensorMap    initializers;
    builder.AddInput("x", { 4, 7 }, core::dtype::kFloat16);
    builder.AddOutput("y", { 4, 2, 3 }, core::dtype::kFloat16);
    AddInitializer(builder, initializers, "indices", core::dtype::kInt64, { 2, 3 }, { -1, 0, 2, 2, -7, 4 });
    auto & op = builder.AddNode("gather", "Gather", { "x", "indices" }, { "y" });
    op.AddAttribute("axis", -1);

    const auto           input = MakeBytePatternTensor(core::dtype::kFloat16, { 4, 7 }, 19);
    std::vector<uint8_t> expected;
    const auto           bytes = core::DTypeBytes(input.dtype);
    for (int64_t row = 0; row < 4; ++row) {
        for (int index : { 6, 0, 2, 2, 0, 4 }) {
            const auto first = input.bytes.begin() + (row * 7 + index) * bytes;
            expected.insert(expected.end(), first, first + bytes);
        }
    }
    // Eight outputs per worker split the six-element rows at two different columns.
    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 initializers, 3, "gather");
    EXPECT_EQ(actual.at("y").bytes, expected);
}

TEST_P(OperatorGather, PreservesStorageAndLogicalIndexRank) {
    const auto test = GetParam();
    const Dims shape{ 2, 5, 67 };
    Dims       out_shape{ 2 };
    out_shape.insert(out_shape.end(), test.indices.begin(), test.indices.end());
    out_shape.push_back(67);
    std::vector<double>         indices(core::ShapeSize(test.indices));
    const std::array<double, 4> pattern{ -1, 0, -3, 1 };
    for (size_t i = 0; i < indices.size(); ++i) {
        indices[i] = pattern[i % pattern.size()];
    }
    GraphBuilder builder("gather");
    TensorMap    initializers;
    builder.AddInput("x", shape, test.data_dtype);
    builder.AddOutput("y", out_shape, test.data_dtype);
    AddInitializer(builder, initializers, "indices", test.index_dtype, test.indices, indices);
    auto & op = builder.AddNode("gather", "Gather", { "x", "indices" }, { "y" });
    op.AddAttribute("axis", -2);
    const auto input    = MakeBytePatternTensor(test.data_dtype, shape, 19);
    auto       expected = MakeBytePatternTensor(test.data_dtype, out_shape);
    const auto bytes    = core::DTypeBytes(test.data_dtype);
    for (int64_t outer = 0; outer < 2; ++outer) {
        for (size_t i = 0; i < indices.size(); ++i) {
            const int64_t index = static_cast<int64_t>(indices[i]) < 0 ? indices[i] + 5 : indices[i];
            std::memcpy(expected.bytes.data() + (outer * indices.size() + i) * 67 * bytes,
                        input.bytes.data() + (outer * 5 + index) * 67 * bytes, 67 * bytes);
        }
    }
    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 initializers, 3, test.indices.empty() ? "" : "gather");
    ASSERT_EQ(actual.at("y").shape, out_shape);
    ASSERT_EQ(actual.at("y").dtype, test.data_dtype);
    EXPECT_EQ(actual.at("y").bytes, expected.bytes);
}

std::vector<GatherCase> GatherCases() {
    std::vector<GatherCase> cases;
    for (auto data : { core::dtype::kInt8, core::dtype::kFloat16, core::dtype::kInt32, core::dtype::kInt64 }) {
        for (auto index : { core::dtype::kInt32, core::dtype::kInt64 }) {
            cases.push_back({
                data, index, { 2, 2 }
            });
        }
    }
    cases.push_back({ core::dtype::kInt64, core::dtype::kInt64, {} });
    cases.push_back({ core::dtype::kFloat32, core::dtype::kInt64, {} });
    cases.push_back({ core::dtype::kFloat32, core::dtype::kInt64, { 1 } });
    return cases;
}

INSTANTIATE_TEST_SUITE_P(SourceGraphs, OperatorGather, ::testing::ValuesIn(GatherCases()));

TEST(OperatorGatherDynamic, RuntimeIndicesAndDynamicShapesRebind) {
    constexpr auto dynamic = core::kSpineDynamicDim;
    GraphBuilder   builder("gather_runtime_indices");
    TensorMap      initializers;
    AddInitializer(builder, initializers, "table", core::dtype::kFloat32, { 4, 3 },
                   { 10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42 });
    builder.AddInput("ids", { dynamic, dynamic }, core::dtype::kInt64);
    builder.AddOutput("y", { dynamic, dynamic, 3 }, core::dtype::kFloat32);
    builder.AddNode("gather", "Gather", { "table", "ids" }, { "y" }).AddAttribute("axis", 0);

    const auto results = RunGraphSequence(builder.Build(),
                                          {
                                              { { "ids", MakeTensor(core::dtype::kInt64, { 1, 2 }, { 2, -1 }) } },
                                              { { "ids", MakeTensor(core::dtype::kInt64, { 2, 2 }, { 0, 3, -4, 1 }) } },
                                              { { "ids", MakeTensor(core::dtype::kInt64, { 1, 2 }, { 1, 0 }) } },
                                          },
                                          initializers);
    ExpectTensorNear(results[0].at("y"), core::dtype::kFloat32, { 1, 2, 3 }, { 30, 31, 32, 40, 41, 42 }, 0);
    ExpectTensorNear(results[1].at("y"), core::dtype::kFloat32, { 2, 2, 3 },
                     { 10, 11, 12, 40, 41, 42, 10, 11, 12, 20, 21, 22 }, 0);
    ExpectTensorNear(results[2].at("y"), core::dtype::kFloat32, { 1, 2, 3 }, { 20, 21, 22, 10, 11, 12 }, 0);
}

TEST(OperatorGatherDynamic, ScalarGatherFromShapeVectorProducesRankZeroOutput) {
    GraphBuilder builder("gather_shape_scalar");
    TensorMap    initializers;
    builder.AddInput("shape_vec", { 3 }, core::dtype::kInt64);
    AddInitializer(builder, initializers, "idx", core::dtype::kInt64, {}, { 1 });
    builder.AddOutput("dim", {}, core::dtype::kInt64);
    builder.AddNode("gather", "Gather", { "shape_vec", "idx" }, { "dim" }).AddAttribute("axis", 0);

    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "shape_vec", MakeTensor(core::dtype::kInt64, { 3 }, { 2, 7, 560 }) }
    },
                                 initializers, 2, "gather");
    ASSERT_EQ(actual.at("dim").shape, Dims{});
    ExpectTensorNear(actual.at("dim"), core::dtype::kInt64, {}, { 7 }, 0);
}
}  // namespace
}  // namespace spacemit::test
