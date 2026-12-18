// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "operator_test_utils.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
struct LayerNormCase {
    Precision precision;
    int64_t   axis;
    bool      bias;
    Dims      shape{ 2, 32, 67 };
};

class OperatorLayerNorm : public ::testing::TestWithParam<LayerNormCase> {};

TEST_P(OperatorLayerNorm, NormalizesTheSuffixWithOptionalAffineBias) {
    const auto          test       = GetParam();
    const bool          quantized  = test.precision == Precision::StaticInt8;
    const auto          dtype      = StorageType(test.precision);
    const auto          real_dtype = quantized ? core::dtype::kFloat32 : dtype;
    const auto &        shape      = test.shape;
    const int64_t       axis       = test.axis < 0 ? test.axis + shape.size() : test.axis;
    const Dims          affine(shape.begin() + axis, shape.end());
    const auto          channels = core::ShapeSize(affine);
    std::vector<double> values(core::ShapeSize(shape)), gamma(channels), beta(channels);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = quantized ? static_cast<int>((i * 17) % 101) - 50 : (static_cast<int>((i * 17) % 101) - 50) / 16.;
    }
    for (int64_t i = 0; i < channels; ++i) {
        gamma[i] = .75 + (i % 5) / 16.;
        beta[i]  = (static_cast<int>(i % 7) - 3) / 32.;
    }
    GraphBuilder builder("layernorm");
    TensorMap    initializers;
    builder.AddInput("x", shape, dtype);
    builder.AddOutput("y", shape, dtype);
    AddInitializer(builder, initializers, "gamma", real_dtype, affine, gamma);
    if (test.bias) {
        AddInitializer(builder, initializers, "beta", real_dtype, affine, beta);
    }
    std::string in = "x", out = "y";
    if (quantized) {
        AddInitializer(builder, initializers, "xs", core::dtype::kFloat32, {}, { .0625 });
        AddInitializer(builder, initializers, "xz", core::dtype::kInt8, {}, { 3 });
        AddInitializer(builder, initializers, "ys", core::dtype::kFloat32, {}, { .03125 });
        AddInitializer(builder, initializers, "yz", core::dtype::kInt8, {}, { -7 });
        builder.AddTensor("real_x", shape, real_dtype);
        builder.AddTensor("real_y", shape, real_dtype);
        builder.AddNode("dq", "DequantizeLinear", { "x", "xs", "xz" }, { "real_x" });
        in  = "real_x";
        out = "real_y";
    }
    auto & op = builder.AddNode("layernorm", "LayerNormalization", { in, "gamma", test.bias ? "beta" : "" }, { out });
    op.AddAttribute("axis", static_cast<int>(test.axis));
    op.AddAttribute("epsilon", 1e-5f);
    op.AddAttribute("stash_type", 0);
    if (quantized) {
        builder.AddNode("q", "QuantizeLinear", { out, "ys", "yz" }, { "y" });
    }
    const auto input   = MakeTensor(dtype, shape, values);
    auto       decoded = Values(input);
    const auto g       = Values(initializers.at("gamma"));
    const auto b       = test.bias ? Values(initializers.at("beta")) : std::vector<double>(channels, 0);
    if (quantized) {
        for (auto & value : decoded) {
            value = (value - 3) * .0625;
        }
    }
    std::vector<double> expected(decoded.size());
    for (size_t row = 0; row < decoded.size() / channels; ++row) {
        double mean = 0, variance = 0;
        for (int64_t c = 0; c < channels; ++c) {
            mean += decoded[row * channels + c];
        }
        mean /= channels;
        for (int64_t c = 0; c < channels; ++c) {
            const double centered = decoded[row * channels + c] - mean;
            variance += centered * centered;
        }
        variance /= channels;
        for (int64_t c = 0; c < channels; ++c) {
            const double value = (decoded[row * channels + c] - mean) / std::sqrt(variance + 1e-5) * g[c] + b[c];
            expected[row * channels + c] = quantized ? std::clamp(std::nearbyint(value * 32) - 7, -128., 127.) : value;
        }
    }
    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 initializers, 3, quantized ? "layernorm_int8" : "layernorm");
    ExpectTensorNear(actual.at("y"), dtype, shape, expected,
                     quantized                        ? 1 :
                     test.precision == Precision::F16 ? .002 :
                                                        2e-6,
                     quantized ? 0 : 1e-5);
}

TEST(OperatorLayerNormFusion, ExecutesSharedFrontendFusedNormalization) {
    const Dims shape{ 2, 32, 67 };
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const int axis : { 1, 2 }) {
            const auto    channels = shape[axis];
            const int64_t inner    = axis == 1 ? shape[2] : 1;
            Dims          reduced  = shape;
            reduced[axis]          = 1;
            const Dims   affine    = axis == 1 ? Dims{ 1, 32, 1 } : Dims{ 67 };
            GraphBuilder builder("layernorm_fusion");
            TensorMap    initializers;
            builder.AddInput("x", shape, dtype);
            builder.AddOutput("y", shape, dtype);
            for (const auto & name : { "centered", "square", "normalized", "scaled" }) {
                builder.AddTensor(name, shape, dtype);
            }
            for (const auto & name : { "mean", "variance", "stabilized", "root" }) {
                builder.AddTensor(name, reduced, dtype);
            }
            AddInitializer(builder, initializers, "exponent", dtype, {}, { 2 });
            AddInitializer(builder, initializers, "epsilon", dtype, {}, { 1e-5 });
            AddInitializer(builder, initializers, "gamma", dtype, affine, std::vector<double>(channels, 1));
            AddInitializer(builder, initializers, "beta", dtype, affine, std::vector<double>(channels, .125));
            const auto reduce = [&](const std::string & name, const std::string & input, const std::string & output) {
                auto & node = builder.AddNode(name, "ReduceMean", { input }, { output });
                node.AddAttribute("axes", std::vector<int64_t>{ axis });
                node.AddAttribute("keepdims", 1);
            };
            reduce("mean", "x", "mean");
            builder.AddNode("center", "Sub", { "x", "mean" }, { "centered" });
            builder.AddNode("square", "Pow", { "centered", "exponent" }, { "square" });
            reduce("variance", "square", "variance");
            builder.AddNode("stabilize", "Add", { "variance", "epsilon" }, { "stabilized" });
            builder.AddNode("root", "Sqrt", { "stabilized" }, { "root" });
            builder.AddNode("normalize", "Div", { "centered", "root" }, { "normalized" });
            builder.AddNode("scale", "Mul", { "normalized", "gamma" }, { "scaled" });
            builder.AddNode("shift", "Add", { "scaled", "beta" }, { "y" });
            std::vector<double> values(core::ShapeSize(shape)), expected(values.size());
            const double        variance = (channels * channels - 1.) / 12. / 64.;
            for (size_t i = 0; i < values.size(); ++i) {
                values[i]   = (static_cast<int>((i / inner) % channels) - (channels - 1) / 2.) / 8.;
                expected[i] = values[i] / std::sqrt(variance + 1e-5) + .125;
            }
            const auto actual = RunGraph(builder.Build(),
                                         {
                                             { "x", MakeTensor(dtype, shape, values) }
            },
                                         initializers, 3, "layernorm");
            ExpectTensorNear(actual.at("y"), dtype, shape, expected, dtype == core::dtype::kFloat16 ? .002 : 2e-6);
        }
    }
}

TEST(OperatorLayerNormGeometry, ReusesDispatchAcrossOuterShapeChanges) {
    GraphBuilder builder("layernorm_geometry");
    TensorMap    initializers;
    builder.AddInput("x", { -1, -1, 32, 67 }, core::dtype::kFloat32);
    builder.AddOutput("y", { -1, -1, 32, 67 }, core::dtype::kFloat32);
    AddInitializer(builder, initializers, "gamma", core::dtype::kFloat32, { 32, 67 }, std::vector<double>(32 * 67, 1));
    auto & op = builder.AddNode("layernorm", "LayerNormalization", { "x", "gamma" }, { "y" });
    op.AddAttribute("axis", 2);
    op.AddAttribute("epsilon", 1e-5f);
    std::vector<TensorMap>           inputs;
    std::vector<std::vector<double>> expected;
    const double                     variance = (32. * 32. - 1.) / 12. / 64.;
    for (const auto batch : { 2, 4 }) {
        const Dims          shape{ batch, batch == 2 ? 3 : 1, 32, 67 };
        std::vector<double> values(core::ShapeSize(shape));
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = (static_cast<int>(i % 32) - 15.5) / 8.;
        }
        inputs.push_back({
            { "x", MakeTensor(core::dtype::kFloat32, shape, values) }
        });
        for (auto & value : values) {
            value /= std::sqrt(variance + 1e-5);
        }
        expected.push_back(std::move(values));
    }
    const auto actual = RunGraphSequence(builder.Build(), inputs, initializers, 3, "layernorm");
    for (size_t i = 0; i < actual.size(); ++i) {
        ExpectTensorNear(actual[i].at("y"), core::dtype::kFloat32, inputs[i].at("x").shape, expected[i], 2e-6);
    }
}

TEST(OperatorLayerNormGeometry, AdmitsAndExecutesSymbolicSuffixMatchingStaticAffine) {
    GraphBuilder builder("layernorm_symbolic_suffix");
    TensorMap    initializers;
    builder.AddInput("x", { -1, -1, -1 }, core::dtype::kFloat16);
    builder.AddOutput("y", { -1, -1, -1 }, core::dtype::kFloat16);
    constexpr int64_t   channels = 16;
    std::vector<double> gamma(channels), beta(channels);
    for (int64_t i = 0; i < channels; ++i) {
        gamma[i] = 0.75 + (i % 5) / 16.0;
        beta[i]  = (static_cast<int>(i % 7) - 3) / 32.0;
    }
    AddInitializer(builder, initializers, "gamma", core::dtype::kFloat16, { channels }, gamma);
    AddInitializer(builder, initializers, "beta", core::dtype::kFloat16, { channels }, beta);
    auto & op = builder.AddNode("layernorm", "LayerNormalization", { "x", "gamma", "beta" }, { "y" });
    op.AddAttribute("axis", -1);
    op.AddAttribute("epsilon", 1e-5f);
    auto graph = builder.Build();
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

    const auto                       g = Values(initializers.at("gamma"));
    const auto                       b = Values(initializers.at("beta"));
    std::vector<TensorMap>           inputs;
    std::vector<std::vector<double>> expected;
    for (const Dims shape : {
             Dims{ 2, 3, channels },
             Dims{ 1, 5, channels },
             Dims{ 2, 3, channels }
    }) {
        std::vector<double> raw(core::ShapeSize(shape));
        for (size_t i = 0; i < raw.size(); ++i) {
            raw[i] = (static_cast<int>((i * 11) % 37) - 18) / 8.0;
        }
        const auto          in      = MakeTensor(core::dtype::kFloat16, shape, raw);
        const auto          decoded = Values(in);
        std::vector<double> ref(decoded.size());
        for (size_t row = 0; row < decoded.size() / channels; ++row) {
            double mean = 0.0, var = 0.0;
            for (int64_t c = 0; c < channels; ++c) {
                mean += decoded[row * channels + c];
            }
            mean /= channels;
            for (int64_t c = 0; c < channels; ++c) {
                const double diff = decoded[row * channels + c] - mean;
                var += diff * diff;
            }
            var /= channels;
            for (int64_t c = 0; c < channels; ++c) {
                ref[row * channels + c] = (decoded[row * channels + c] - mean) / std::sqrt(var + 1e-5) * g[c] + b[c];
            }
        }
        inputs.push_back({
            { "x", in }
        });
        expected.push_back(std::move(ref));
    }
    const auto actual = RunGraphSequence(std::move(graph), inputs, initializers, 2, "layernorm");
    for (size_t i = 0; i < actual.size(); ++i) {
        ExpectTensorNear(actual[i].at("y"), core::dtype::kFloat16, inputs[i].at("x").shape, expected[i], 0.002, 1e-5);
    }
}

INSTANTIATE_TEST_SUITE_P(SourceGraphs,
                         OperatorLayerNorm,
                         ::testing::Values(LayerNormCase{ Precision::F32, -1, true },
                                           LayerNormCase{ Precision::F16, 1, true },
                                           LayerNormCase{ Precision::F32, 1, false },
                                           LayerNormCase{ Precision::StaticInt8, -1, true },
                                           LayerNormCase{ Precision::StaticInt8, 1, true },
                                           LayerNormCase{ Precision::F32, 0, true },
                                           LayerNormCase{ Precision::F16, 0, false, { 67 } }));
}  // namespace
}  // namespace spacemit::test
