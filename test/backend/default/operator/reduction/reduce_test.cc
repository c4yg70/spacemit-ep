// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
class OperatorReduce : public ::testing::TestWithParam<std::tuple<std::string, DType>> {};

TEST_P(OperatorReduce, ReducesNonconsecutiveAxesWithoutConfusingSurvivingCoordinates) {
    const auto [kind, dtype] = GetParam();
    GraphBuilder builder("reduce_nonconsecutive");
    TensorMap    initializers;
    builder.AddInput("x", { core::kSpineDynamicDim, 3, 4 }, dtype);
    builder.AddOutput("y", { 3 }, dtype);
    AddInitializer(builder, initializers, "axes", core::dtype::kInt64, { 2 }, { 0, -1 });
    auto & node = builder.AddNode("reduce", kind, { "x", "axes" }, { "y" });
    node.SetSinceVersion(kind == "ReduceSum" ? 13 : 18);
    node.AddAttribute("keepdims", 0);
    std::vector<TensorMap>           frames;
    std::vector<std::vector<double>> references;
    for (int frame = 0; frame < 3; ++frame) {
        const int           batch = 2 + frame % 2;
        std::vector<double> input(batch * 12), expected(3, kind == "ReduceMax" ? -INFINITY : 0);
        for (int n = 0; n < batch; ++n) {
            for (int c = 0; c < 3; ++c) {
                for (int k = 0; k < 4; ++k) {
                    const double value         = (n * 17 + c * 3 - k * 2 + frame) * 0.25;
                    input[(n * 3 + c) * 4 + k] = value;
                    if (kind == "ReduceL2") {
                        expected[c] = std::hypot(expected[c], value);
                    } else {
                        expected[c] = kind == "ReduceMax" ? std::max(expected[c], value) : expected[c] + value;
                    }
                }
            }
        }
        if (kind == "ReduceMean") {
            for (auto & value : expected) {
                value /= batch * 4;
            }
        }
        frames.push_back({
            { "x", MakeTensor(dtype, { batch, 3, 4 }, input) }
        });
        references.push_back(Values(MakeTensor(dtype, { 3 }, expected)));
    }
    const auto actual = RunGraphSequence(builder.Build(), frames, initializers, 3);
    for (size_t i = 0; i < actual.size(); ++i) {
        ExpectTensorNear(actual[i].at("y"), dtype, { 3 }, references[i], 0.002);
    }
}

TEST_P(OperatorReduce, KeepsFullReductionAsLogicalScalar) {
    const auto [kind, dtype] = GetParam();
    GraphBuilder builder("reduce_scalar");
    builder.AddInput("x", { 2, 3 }, dtype);
    builder.AddOutput("y", {}, dtype);
    auto & node = builder.AddNode("reduce", kind, { "x" }, { "y" });
    node.AddAttribute("keepdims", 0);
    const auto   actual   = RunGraph(builder.Build(),
                                     {
                                     { "x", MakeTensor(dtype, { 2, 3 }, { 1, -2, 3, 4, -5, 8 }) }
    },
                                     {});
    const double expected = kind == "ReduceMax" ? 8 :
                            kind == "ReduceSum" ? 9 :
                            kind == "ReduceL2"  ? std::sqrt(119.0) :
                                                  1.5;
    ExpectTensorNear(actual.at("y"), dtype, {}, Values(MakeTensor(dtype, {}, { expected })), 0);
}

INSTANTIATE_TEST_SUITE_P(SourceGraphs,
                         OperatorReduce,
                         ::testing::Combine(::testing::Values("ReduceMean", "ReduceMax", "ReduceSum", "ReduceL2"),
                                            ::testing::Values(core::dtype::kFloat32, core::dtype::kFloat16)));

TEST(OperatorReduceL2, TinyHalfSquaresAreAccumulatedInFloat) {
    GraphBuilder builder("l2_tiny");
    const auto   dtype = core::dtype::kFloat16;
    builder.AddInput("x", { 1, 64 }, dtype);
    builder.AddOutput("y", { 1, 1 }, dtype);
    auto & node = builder.AddNode("reduce", "ReduceL2", { "x" }, { "y" });
    node.SetSinceVersion(13);
    node.AddAttribute("axes", Dims{ -1 });
    const auto input  = MakeTensor(dtype, { 1, 64 }, std::vector<double>(64, 0x1p-14));
    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 {});
    ExpectTensorNear(actual.at("y"), dtype, { 1, 1 }, { 0x1p-11 }, 0);
}

TEST(OperatorReduceL2, ChannelAndLastAxisKeepDims) {
    for (auto dtype : { core::dtype::kFloat16, core::dtype::kFloat32 }) {
        for (bool last : { false, true }) {
            GraphBuilder builder("reduce_l2");
            const Dims   shape  = last ? Dims{ 3, 2 } : Dims{ 1, 2, 1, 3 };
            const Dims   result = last ? Dims{ 3, 1 } : Dims{ 1, 1, 1, 3 };
            builder.AddInput("x", shape, dtype);
            builder.AddOutput("y", result, dtype);
            TensorMap weights;
            AddInitializer(builder, weights, "axis", core::dtype::kInt64, { 1 }, { 1 });
            auto & node = builder.AddNode("l2", "ReduceL2", { "x", "axis" }, { "y" });
            node.SetSinceVersion(18);
            const auto input =
                last ? std::vector<double>{ -300, 400, 0, 0, -3, -4 } : std::vector<double>{ -300, 0, -3, 400, 0, -4 };
            const auto actual = RunGraph(builder.Build(),
                                         {
                                             { "x", MakeTensor(dtype, shape, input) }
            },
                                         weights, 4, "reduce");
            ExpectTensorNear(actual.at("y"), dtype, result, { 500, 0, 5 }, 0);
        }
    }
}

TEST(OperatorReduceL2, NoopEmptyAxesStillTakesAbsoluteValue) {
    for (auto dtype : { core::dtype::kFloat16, core::dtype::kFloat32 }) {
        GraphBuilder builder("noop_l2");
        builder.AddInput("x", { 2 }, dtype);
        builder.AddOutput("y", { 2 }, dtype);
        auto & node = builder.AddNode("l2", "ReduceL2", { "x" }, { "y" });
        node.SetSinceVersion(18);
        node.AddAttribute("noop_with_empty_axes", 1);
        const auto actual = RunGraph(builder.Build(),
                                     {
                                         { "x", MakeTensor(dtype, { 2 }, { -3, 4 }) }
        },
                                     {});
        ExpectTensorNear(actual.at("y"), dtype, { 2 }, { 3, 4 }, 0);
    }
}

TEST(OperatorReduceHalf, MeanDoesNotRoundAnOverflowingPartialSumToHalf) {
    GraphBuilder builder("reduce_half_mean");
    builder.AddInput("x", { 128, 3 }, core::dtype::kFloat16);
    builder.AddOutput("y", { 3 }, core::dtype::kFloat16);
    auto & node = builder.AddNode("reduce", "ReduceMean", { "x" }, { "y" });
    node.AddAttribute("axes", Dims{ 0 });
    node.AddAttribute("keepdims", 0);
    std::vector<double> values(384);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = 1024 + (i % 3) * 2;
    }
    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "x", MakeTensor(core::dtype::kFloat16, { 128, 3 }, values) }
    },
                                 {});
    ExpectTensorNear(actual.at("y"), core::dtype::kFloat16, { 3 }, { 1024, 1026, 1028 }, 0);
}

TEST(OperatorReduceMax, AllNegativeInfinityIsNotReplacedByFiniteLowest) {
    for (auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        GraphBuilder builder("reduce_infinity");
        builder.AddInput("x", { 3, 2 }, dtype);
        builder.AddOutput("y", { 2 }, dtype);
        auto & node = builder.AddNode("reduce", "ReduceMax", { "x" }, { "y" });
        node.AddAttribute("axes", Dims{ 0 });
        node.AddAttribute("keepdims", 0);
        const auto actual =
            RunGraph(builder.Build(),
                     {
                         { "x", MakeTensor(dtype, { 3, 2 }, { -INFINITY, -3, -INFINITY, -2, -INFINITY, -4 }) }
        },
                     {});
        EXPECT_EQ(Values(actual.at("y")), (std::vector<double>{ -INFINITY, -2 }));
    }
}

TEST(OperatorReduceMeanFusion, MatchesStagedHalfReferenceWithinDeclaredRoundingTolerance) {
    const auto round = [](double value) {
        return Values(MakeTensor(core::dtype::kFloat16, {}, { value })).front();
    };
    std::vector<double> input(60), staged(3), fused(3);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = round((int(i * 7 % 29) - 14) * 0.119 + ((i / 5) % 3) * 0.021);
    }
    for (size_t channel = 0; channel < 3; ++channel) {
        double first_means = 0, total = 0;
        for (size_t row = 0; row < 4; ++row) {
            double sum = 0;
            for (size_t column = 0; column < 5; ++column) {
                sum += input[(channel * 4 + row) * 5 + column];
            }
            total += sum;
            first_means += round(sum / 5);
        }
        staged[channel] = round(first_means / 4);
        fused[channel]  = round(total / 20);
    }
    ASSERT_NE(staged, fused) << "the fixture must observe the removed intermediate half rounding";
    GraphBuilder builder("mean_chain_half_rounding");
    builder.AddInput("x", { 1, 3, 4, 5 }, core::dtype::kFloat16);
    builder.AddTensor("mid", { 1, 3, 4 }, core::dtype::kFloat16);
    builder.AddOutput("y", { 1, 3 }, core::dtype::kFloat16);
    auto & first = builder.AddNode("first", "ReduceMean", { "x" }, { "mid" });
    first.AddAttribute("axes", Dims{ 3 });
    first.AddAttribute("keepdims", 0);
    auto & second = builder.AddNode("second", "ReduceMean", { "mid" }, { "y" });
    second.AddAttribute("axes", Dims{ 2 });
    second.AddAttribute("keepdims", 0);
    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "x", MakeTensor(core::dtype::kFloat16, { 1, 3, 4, 5 }, input) }
    },
                                 {});
    // This is a numerical reassociation contract, not bitwise equivalence to
    // two independently rounded half means. Structural tests prove fusion.
    ExpectTensorNear(actual.at("y"), core::dtype::kFloat16, { 1, 3 }, staged, 2e-4);
}

TEST(OperatorReduceMax, SignedInt8NeedsNoEncodingOperands) {
    GraphBuilder builder("integer_max");
    builder.AddInput("x", { 2, 3 }, core::dtype::kInt8);
    builder.AddOutput("y", { 3 }, core::dtype::kInt8);
    auto & reduce = builder.AddNode("max", "ReduceMax", { "x" }, { "y" });
    reduce.AddAttribute("axes", Dims{ 0 });
    reduce.AddAttribute("keepdims", 0);
    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "x", MakeTensor(core::dtype::kInt8, { 2, 3 }, { -128, 7, 0, -11, 2, 99 }) }
    },
                                 {}, 3, "reduce_int8");
    ExpectTensorNear(actual.at("y"), core::dtype::kInt8, { 3 }, { -11, 7, 99 }, 0);
}

TEST(OperatorReduceInt8, FusesEncodingsWithoutRequantizingPartialSums) {
    const Dims shape{ 2, 3, 67 };
    for (const std::string kind : { "ReduceMean", "ReduceMax", "ReduceSum" }) {
        for (const Dims axes : {
                 Dims{ 0, 2 },
                 Dims{ 1 },
                 Dims{ 2 }, // Each worker reduces two 67-element rows in one CN call.
                 Dims{ 0, 1, 2 }
        }) {
            for (bool keep : { false, true }) {
                GraphBuilder builder("quantized_reduce");
                TensorMap    constants;
                Dims         out_shape;
                for (int i = 0; i < 3; ++i) {
                    if (std::find(axes.begin(), axes.end(), i) == axes.end()) {
                        out_shape.push_back(shape[i]);
                    } else if (keep) {
                        out_shape.push_back(1);
                    }
                }
                builder.AddInput("x", shape, core::dtype::kInt8);
                builder.AddTensor("real_x", shape, core::dtype::kFloat32);
                builder.AddTensor("real_y", out_shape, core::dtype::kFloat32);
                builder.AddOutput("y", out_shape, core::dtype::kInt8);
                AddInitializer(builder, constants, "xs", core::dtype::kFloat32, {}, { .125 });
                AddInitializer(builder, constants, "xz", core::dtype::kInt8, {}, { -3 });
                AddInitializer(builder, constants, "ys", core::dtype::kFloat32, {},
                               { kind == "ReduceSum" ? .5 : .0625 });
                AddInitializer(builder, constants, "yz", core::dtype::kInt8, {}, { 7 });
                builder.AddNode("dq", "DequantizeLinear", { "x", "xs", "xz" }, { "real_x" });
                auto & reduce = builder.AddNode("reduce", kind, { "real_x" }, { "real_y" });
                reduce.AddAttribute("axes", axes);
                reduce.AddAttribute("keepdims", int(keep));
                builder.AddNode("q", "QuantizeLinear", { "real_y", "ys", "yz" }, { "y" });
                std::vector<double> values(core::ShapeSize(shape));
                std::vector<double> real(core::ShapeSize(out_shape), kind == "ReduceMax" ? -INFINITY : 0);
                int64_t             count = 1;
                for (auto axis : axes) {
                    count *= shape[axis];
                }
                for (int64_t i = 0; i < int64_t(values.size()); ++i) {
                    values[i] = (i * 19 % 255) - 128;
                    const int64_t coordinates[]{ i / (3 * 67), i / 67 % 3, i % 67 };
                    int64_t       out = 0;
                    for (int d = 0; d < 3; ++d) {
                        if (std::find(axes.begin(), axes.end(), d) == axes.end()) {
                            out = out * shape[d] + coordinates[d];
                        }
                    }
                    const auto decoded = (values[i] + 3) * .125;
                    real[out]          = kind == "ReduceMax" ? std::max(real[out], decoded) : real[out] + decoded;
                }
                for (auto & value : real) {
                    if (kind == "ReduceMean") {
                        value /= count;
                    }
                    value = std::clamp(std::nearbyint(value / (kind == "ReduceSum" ? .5 : .0625)) + 7, -128., 127.);
                }
                const auto actual = RunGraph(builder.Build(),
                                             {
                                                 { "x", MakeTensor(core::dtype::kInt8, shape, values) }
                },
                                             constants, 3, "reduce_int8");
                ExpectTensorNear(actual.at("y"), core::dtype::kInt8, out_shape, real, 1);
            }
        }
    }
}

}  // namespace
}  // namespace spacemit::test
