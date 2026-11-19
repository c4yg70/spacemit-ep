// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"
#include <gtest/gtest.h>

namespace spacemit::test {
TEST(OperatorLogSoftmax, PreservesSingleAxisAndLegacyFlattenedSuffixSemantics) {
    const Dims shape{ 2, 32, 67 };
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const int version : { 11, 13 }) {
            for (const int requested : { 1, -1, -99 }) {
                GraphBuilder builder("log_softmax");
                builder.AddInput("x", shape, dtype);
                builder.AddOutput("y", shape, dtype);
                auto & node = builder.AddNode("log_softmax", "LogSoftmax", { "x" }, { "y" });
                node.SetSinceVersion(version);
                if (requested != -99) {
                    node.AddAttribute("axis", requested);
                }
                int axis = requested == -99 ? (version < 13 ? 1 : 2) : requested;
                if (axis < 0) {
                    axis += 3;
                }
                std::vector<double> values(core::ShapeSize(shape));
                for (size_t i = 0; i < values.size(); ++i) {
                    values[i] = 80 + (int(i * 17 % 71) - 35) * .25;
                }
                auto input          = MakeTensor(dtype, shape, values);
                values              = Values(input);
                const auto outer    = core::ShapeSize(shape.begin(), shape.begin() + axis);
                const auto inner    = version < 13 ? 1 : core::ShapeSize(shape.begin() + axis + 1, shape.end());
                const auto channels = version < 13 ? core::ShapeSize(shape.begin() + axis, shape.end()) : shape[axis];
                std::vector<double> expected(values.size());
                for (int64_t o = 0; o < outer; ++o) {
                    for (int64_t i = 0; i < inner; ++i) {
                        double maximum = -INFINITY, sum = 0;
                        for (int64_t c = 0; c < channels; ++c) {
                            maximum = std::max(maximum, values[(o * channels + c) * inner + i]);
                        }
                        for (int64_t c = 0; c < channels; ++c) {
                            sum += std::exp(values[(o * channels + c) * inner + i] - maximum);
                        }
                        for (int64_t c = 0; c < channels; ++c) {
                            const auto index = (o * channels + c) * inner + i;
                            expected[index]  = values[index] - maximum - std::log(sum);
                        }
                    }
                }
                const auto actual = RunGraph(builder.Build(),
                                             {
                                                 { "x", input }
                },
                                             {}, 3, "log_softmax");
                ExpectTensorNear(actual.at("y"), dtype, shape, expected, dtype == core::dtype::kFloat16 ? .015 : 1e-5);
            }
        }
    }
}

TEST(OperatorLogSoftmax, LegacyReshapesTrackAllLiveDimensionsOnOneExecutor) {
    GraphBuilder builder("dynamic_legacy_log_softmax");
    builder.AddInput("x", { -1, -1, -1 }, core::dtype::kFloat32);
    builder.AddOutput("y", { -1, -1, -1 }, core::dtype::kFloat32);
    auto & node = builder.AddNode("log_softmax", "LogSoftmax", { "x" }, { "y" });
    node.SetSinceVersion(11);
    node.AddAttribute("axis", -2);
    std::vector<TensorMap>           batches;
    std::vector<std::vector<double>> references;
    for (const Dims shape : {
             Dims{ 2, 3, 7 },
             Dims{ 3, 2, 5 },
             Dims{ 2, 3, 7 }
    }) {
        std::vector<double> values(core::ShapeSize(shape)), expected(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = (int(i * 17 % 31) - 15) * .25;
        }
        const int64_t channels = shape[1] * shape[2];
        for (int64_t row = 0; row < shape[0]; ++row) {
            const auto first   = values.begin() + row * channels;
            const auto maximum = *std::max_element(first, first + channels);
            double     sum     = 0;
            for (int64_t c = 0; c < channels; ++c) {
                sum += std::exp(first[c] - maximum);
            }
            for (int64_t c = 0; c < channels; ++c) {
                expected[row * channels + c] = first[c] - maximum - std::log(sum);
            }
        }
        batches.push_back({
            { "x", MakeTensor(core::dtype::kFloat32, shape, values) }
        });
        references.push_back(std::move(expected));
    }
    const auto actual = RunGraphSequence(builder.Build(), batches, {}, 3, "shape64");
    ASSERT_EQ(actual.size(), batches.size());
    for (size_t frame = 0; frame < actual.size(); ++frame) {
        ExpectTensorNear(actual[frame].at("y"), core::dtype::kFloat32, batches[frame].at("x").shape, references[frame],
                         1e-5);
    }
}

TEST(OperatorLogSoftmax, LegacyReshapesPreserveEmptyPrefixAndSuffixShapes) {
    for (const Dims shape : {
             Dims{ 0, 3, 7 },
             Dims{ 2, 0, 7 }
    }) {
        GraphBuilder builder("empty_legacy_log_softmax");
        builder.AddInput("x", shape, core::dtype::kFloat32);
        builder.AddOutput("y", shape, core::dtype::kFloat32);
        builder.AddNode("log_softmax", "LogSoftmax", { "x" }, { "y" }).SetSinceVersion(11);
        const auto actual = RunGraph(builder.Build(),
                                     {
                                         { "x", MakeTensor(core::dtype::kFloat32, shape, {}) }
        },
                                     {});
        ExpectTensorNear(actual.at("y"), core::dtype::kFloat32, shape, {}, 0);
    }
}
}  // namespace spacemit::test
