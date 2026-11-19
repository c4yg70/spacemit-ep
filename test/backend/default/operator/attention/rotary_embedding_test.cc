// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
class OperatorRotary : public ::testing::TestWithParam<std::tuple<DType, bool, bool>> {};

TEST_P(OperatorRotary, RotatesEveryBatchCacheAndPreservesUnrotatedSuffix) {
    const auto [dtype, interleaved, rank_four] = GetParam();
    const Dims   shape                         = rank_four ? Dims{ 2, 2, 3, 6 } : Dims{ 2, 3, 12 };
    GraphBuilder builder("rotary_embedding");
    builder.AddInput("x", shape, dtype);
    builder.AddInput("cos", { 2, 3, 2 }, dtype);
    builder.AddInput("sin", { 2, 3, 2 }, dtype);
    builder.AddOutput("y", shape, dtype);
    auto & node = builder.AddNode("rotary", "RotaryEmbedding", { "x", "cos", "sin" }, { "y" });
    node.SetSinceVersion(23);
    node.AddAttribute("num_heads", 2);
    node.AddAttribute("rotary_embedding_dim", 4);
    node.AddAttribute("interleaved", int(interleaved));
    std::vector<TensorMap>           frames;
    std::vector<std::vector<double>> references;
    const auto                       round = [&](double value) {
        return Values(MakeTensor(dtype, {}, { value })).front();
    };
    for (int frame = 0; frame < 2; ++frame) {
        std::vector<double> input(72), cosine(12), sine(12);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = round((int(i % 17) - 8 + frame) * 0.173 + (i % 3) * 0.007);
        }
        for (size_t i = 0; i < cosine.size(); ++i) {
            cosine[i] = round(0.3125 + (i % 5) * 0.119);
            sine[i]   = round((int(i % 7) - 3 + frame) * 0.137 + 0.021);
        }
        auto expected                = input;
        bool staged_rounding_matters = false;
        for (int b = 0; b < 2; ++b) {
            for (int h = 0; h < 2; ++h) {
                for (int s = 0; s < 3; ++s) {
                    const int base = rank_four ? ((b * 2 + h) * 3 + s) * 6 : ((b * 3 + s) * 2 + h) * 6;
                    for (int r = 0; r < 2; ++r) {
                        const int first  = base + (interleaved ? r * 2 : r);
                        const int second = first + (interleaved ? 1 : 2);
                        const int cache  = (b * 3 + s) * 2 + r;
                        // Existing project Rotary rounds each product to the
                        // tensor dtype before its final add/subtract.
                        expected[first] =
                            round(round(input[first] * cosine[cache]) - round(input[second] * sine[cache]));
                        expected[second] =
                            round(round(input[first] * sine[cache]) + round(input[second] * cosine[cache]));
                        staged_rounding_matters |=
                            expected[first] != round(input[first] * cosine[cache] - input[second] * sine[cache]);
                    }
                }
            }
        }
        if (dtype == core::dtype::kFloat16) {
            EXPECT_TRUE(staged_rounding_matters);
        }
        frames.push_back({
            { "x",   MakeTensor(dtype, shape,       input)  },
            { "cos", MakeTensor(dtype, { 2, 3, 2 }, cosine) },
            { "sin", MakeTensor(dtype, { 2, 3, 2 }, sine)   }
        });
        references.push_back(expected);
    }
    const auto actual = RunGraphSequence(builder.Build(), frames, {}, 3);
    for (size_t frame = 0; frame < actual.size(); ++frame) {
        ExpectTensorNear(actual[frame].at("y"), dtype, shape, references[frame], 0);
    }
}

INSTANTIATE_TEST_SUITE_P(SourceGraphs,
                         OperatorRotary,
                         ::testing::Combine(::testing::Values(core::dtype::kFloat32, core::dtype::kFloat16),
                                            ::testing::Bool(),
                                            ::testing::Bool()));
}  // namespace
}  // namespace spacemit::test
