// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
class OperatorArgReduce : public ::testing::TestWithParam<std::tuple<std::string, DType, bool>> {};

TEST_P(OperatorArgReduce, HonorsFirstAndLastTiesOnNonLastAxis) {
    const auto [kind, dtype, last] = GetParam();
    GraphBuilder builder("arg_reduce_ties");
    builder.AddInput("x", { 2, 4, 3 }, dtype);
    builder.AddOutput("y", { 2, 3 }, DType::kInt64);
    auto & node = builder.AddNode("arg", kind, { "x" }, { "y" });
    node.AddAttribute("axis", -2);
    node.AddAttribute("keepdims", 0);
    node.AddAttribute("select_last_index", int(last));
    std::vector<double> input(24), expected(6);
    for (int n = 0; n < 2; ++n) {
        for (int c = 0; c < 3; ++c) {
            const int first = c % 2, second = first + 2;
            for (int r = 0; r < 4; ++r) {
                const double v             = r == first || r == second ? 9 : r;
                input[(n * 4 + r) * 3 + c] = kind == "ArgMax" ? v : -v;
            }
            expected[n * 3 + c] = last ? second : first;
        }
    }
    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "x", MakeTensor(dtype, { 2, 4, 3 }, input) }
    },
                                 {}, 3);
    ExpectTensorNear(actual.at("y"), DType::kInt64, { 2, 3 }, expected, 0);
}

TEST(OperatorArgReduceScalar, DefaultsAxisZeroAndPreservesHalfExtremeTies) {
    for (const std::string kind : { "ArgMax", "ArgMin" }) {
        for (const bool last : { false, true }) {
            for (const double extreme : { double(INFINITY), 65504.0 }) {
                GraphBuilder builder("arg_scalar_extreme");
                builder.AddInput("x", { 3 }, DType::kFloat16);
                builder.AddOutput("y", {}, DType::kInt64);
                auto & node = builder.AddNode("arg", kind, { "x" }, { "y" });
                node.AddAttribute("keepdims", 0);
                node.AddAttribute("select_last_index", int(last));
                // Finite-initialized extrema can lose a valid tie when every
                // value is -inf/lowest for ArgMax or +inf/highest for ArgMin.
                const double value  = kind == "ArgMax" ? -extreme : extreme;
                const auto   actual = RunGraph(builder.Build(),
                                               {
                                                 { "x", MakeTensor(DType::kFloat16, { 3 }, { value, value, value }) }
                },
                                               {});
                ExpectTensorNear(actual.at("y"), DType::kInt64, {}, { last ? 2.0 : 0.0 }, 0);
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(SourceGraphs,
                         OperatorArgReduce,
                         ::testing::Combine(::testing::Values("ArgMax", "ArgMin"),
                                            ::testing::Values(DType::kFloat32, DType::kFloat16, DType::kInt8),
                                            ::testing::Bool()));
}  // namespace
}  // namespace spacemit::test
