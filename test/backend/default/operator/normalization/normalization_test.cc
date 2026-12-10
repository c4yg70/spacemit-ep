// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "operator_test_utils.h"
#include "spe_kernel_data_types.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
struct NormalizationCase {
    std::string op;
    DType       dtype;
    bool        quantized{ false };
    int64_t     version{ 21 };
    bool        channels_last{ true };
};

std::vector<NormalizationCase> Cases() {
    std::vector<NormalizationCase> result;
    for (const auto * op : { "RMSNormalization", "SimplifiedLayerNormalization", "SkipSimplifiedLayerNormalization",
                             "InstanceNormalization", "GroupNormalization" }) {
        for (auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
            result.push_back({ op, dtype });
        }
        result.push_back({ op, core::dtype::kFloat32, true });
        result.push_back({ op, core::dtype::kFloat16, true });
    }
    result.push_back({ "GroupNormalization", core::dtype::kFloat16, false, 18 });
    result.push_back({ "GroupNormalization", core::dtype::kFloat32, false, 18, false });
    result.push_back({ "InstanceNormalization", core::dtype::kFloat16, false, 21, false });
    return result;
}

class OperatorNormalization : public ::testing::TestWithParam<NormalizationCase> {};

TEST_P(OperatorNormalization, PreservesNormalizationRegionsAndAffineSemantics) {
    const auto test         = GetParam();
    const bool spatial      = test.op == "InstanceNormalization" || test.op == "GroupNormalization";
    const bool skip         = test.op == "SkipSimplifiedLayerNormalization";
    const bool group_legacy = test.op == "GroupNormalization" && test.version < 21;
    const bool half         = test.quantized || test.dtype == core::dtype::kFloat16;
    const auto round        = [&](float v) {
        return half ? float(_spe_fp16_(v)) : v;
    };
    const Dims    shape    = spatial ? (test.channels_last ? Dims{ 2, 5, 7, 8 } : Dims{ 2, 8, 5, 7 }) : Dims{ 2, 3, 7 };
    const int64_t groups   = spatial ? (test.op == "InstanceNormalization" ? 8 : 4) : 1;
    const int64_t channels = spatial ? 8 / groups * 35 : skip ? 7 : 21;
    const int64_t rows     = core::ShapeSize(shape) / channels;
    const auto    storage  = test.quantized ? core::dtype::kInt8 : test.dtype;
    const Dims    affine_shape = spatial                                   ? Dims{ group_legacy ? groups : 8 } :
                                 test.op == "SimplifiedLayerNormalization" ? Dims{ 3, 7 } :
                                                                             Dims{ 7 };
    const int64_t affine_count = core::ShapeSize(affine_shape);
    std::vector<double> values(core::ShapeSize(shape)), gamma(affine_count), beta(affine_count), skip_values(21);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = test.quantized ? int((i * 13) % 101) - 47 : (int((i * 13) % 101) - 47) / 32.;
    }
    for (size_t i = 0; i < skip_values.size(); ++i) {
        skip_values[i] = test.quantized ? int((i * 7) % 19) - 11 : (int((i * 7) % 19) - 11) / 64.;
    }
    for (size_t i = 0; i < gamma.size(); ++i) {
        gamma[i] = .75 + (i % 5) / 16.;
        beta[i]  = (int(i % 7) - 3) / 32.;
    }
    const auto x               = MakeTensor(storage, shape, values);
    auto       decoded         = Values(x);
    auto       residual_values = Values(MakeTensor(storage, { 1, 3, 7 }, skip_values));
    const auto real_gamma      = Values(MakeTensor(test.dtype, affine_shape, gamma));
    const auto real_beta       = Values(MakeTensor(test.dtype, affine_shape, beta));
    if (test.quantized) {
        for (auto & v : decoded) {
            v = round(float(v - 3) * .0625f);
        }
        for (auto & v : residual_values) {
            v = round(float(v + 5) * .03125f);
        }
    }
    GraphBuilder builder("normalization");
    TensorMap    initializers, feeds{
           { "x", x }
    };
    builder.AddInput("x", shape, storage);
    builder.AddOutput("y", shape, storage);
    AddInitializer(builder, initializers, "gamma", test.dtype, affine_shape, gamma);
    if (skip || spatial) {
        AddInitializer(builder, initializers, "beta", test.dtype, affine_shape, beta);
    }
    std::string input = "x", output = "y", skip_input = "skip";
    if (skip) {
        builder.AddInput("skip", { 1, 3, 7 }, storage);
        feeds["skip"] = MakeTensor(storage, { 1, 3, 7 }, skip_values);
    }
    if (test.quantized) {
        for (const auto & pair : std::vector<std::pair<std::string, double>>{
                 { "xs", .0625  },
                 { "ss", .03125 },
                 { "ys", .03125 }
        }) {
            AddInitializer(builder, initializers, pair.first, core::dtype::kFloat32, {}, { pair.second });
        }
        AddInitializer(builder, initializers, "xz", core::dtype::kInt8, {}, { 3 });
        AddInitializer(builder, initializers, "sz", core::dtype::kInt8, {}, { -5 });
        AddInitializer(builder, initializers, "yz", core::dtype::kInt8, {}, { -7 });
        builder.AddTensor("real_x", shape, test.dtype);
        builder.AddTensor("real_y", shape, test.dtype);
        builder.AddNode("dq_x", "DequantizeLinear", { "x", "xs", "xz" }, { "real_x" });
        input  = "real_x";
        output = "real_y";
        if (skip) {
            builder.AddTensor("real_skip", { 1, 3, 7 }, test.dtype);
            builder.AddNode("dq_skip", "DequantizeLinear", { "skip", "ss", "sz" }, { "real_skip" });
            skip_input = "real_skip";
        }
    }
    auto & op = builder.AddNode("normalize", test.op,
                                skip    ? std::vector<std::string>{ input, skip_input, "gamma", "beta" } :
                                spatial ? std::vector<std::string>{ input, "gamma", "beta" } :
                                          std::vector<std::string>{ input, "gamma" },
                                { output });
    op.SetSinceVersion(test.op == "RMSNormalization" ? 23 : test.version);
    op.AddAttribute("epsilon", 1e-4f);
    if (skip) {
        op.OpDomain() = "com.microsoft";
    } else if (!spatial) {
        op.AddAttribute("axis", 1);
    }
    if (spatial) {
        op.AddAttribute("data_format", std::string(test.channels_last ? "NHWC" : "NCHW"));
    }
    if (test.op == "GroupNormalization") {
        op.AddAttribute("num_groups", int(groups));
    }
    if (test.quantized) {
        builder.AddNode("q", "QuantizeLinear", { output, "ys", "yz" }, { "y" });
    }
    const auto index = [&](int64_t row, int64_t c) {
        if (!spatial || !test.channels_last) {
            return row * channels + c;
        }
        return (row / groups * 35 + c / (8 / groups)) * 8 + row % groups * (8 / groups) + c % (8 / groups);
    };
    const auto affine = [&](int64_t row, int64_t c) {
        if (!spatial) {
            return test.op == "SimplifiedLayerNormalization" ? c : c % 7;
        }
        return group_legacy ? row % groups :
                              row % groups * (8 / groups) + (test.channels_last ? c % (8 / groups) : c / 35);
    };
    std::vector<double> expected(decoded.size());
    for (int64_t row = 0; row < rows; ++row) {
        std::vector<float> data(channels);
        float              mean = 0, square = 0;
        for (int64_t c = 0; c < channels; ++c) {
            data[c] = float(decoded[index(row, c)]);
            if (skip) {
                data[c] += float(residual_values[index(row, c) % 21]) + round(float(real_beta[c]));
            }
            if (spatial) {
                mean += data[c];
            }
        }
        mean /= float(channels);
        if (group_legacy) {
            mean = round(mean);
        }
        const bool group = test.op == "GroupNormalization";
        for (auto v : data) {
            const float z = v - (group ? 0.f : mean);
            square += group_legacy ? round(z * z) : z * z;
        }
        float variance = square / float(channels);
        if (group_legacy) {
            variance = round(variance);
        }
        if (group) {
            variance -= group_legacy ? round(mean * mean) : mean * mean;
        }
        if (group_legacy) {
            variance = round(variance);
        }
        float stabilized = variance + (group_legacy ? round(1e-4f) : 1e-4f);
        if (group_legacy) {
            stabilized = round(stabilized);
        }
        float deviation = std::sqrt(stabilized);
        if (group_legacy) {
            deviation = round(deviation);
        }
        for (int64_t c = 0; c < channels; ++c) {
            float v = group_legacy ? round(data[c] - mean) : data[c] - mean;
            v /= deviation;
            const bool cast_normalized = test.op == "RMSNormalization" || group;
            if (cast_normalized) {
                v = round(v);
            }
            v *= test.quantized ? round(float(real_gamma[affine(row, c)])) : float(real_gamma[affine(row, c)]);
            if (cast_normalized) {
                v = round(v);
            }
            if (spatial) {
                v += test.quantized ? round(float(real_beta[affine(row, c)])) : float(real_beta[affine(row, c)]);
            }
            if (half) {
                v = round(v);
            }
            expected[index(row, c)] = test.quantized ? std::clamp(std::nearbyint(double(v) * 32) - 7, -128., 127.) : v;
        }
    }
    const std::map<std::string, std::string> names{
        { "RMSNormalization",                 "rms_norm"                   },
        { "SimplifiedLayerNormalization",     "simplified_layer_norm"      },
        { "SkipSimplifiedLayerNormalization", "skip_simplified_layer_norm" },
        { "InstanceNormalization",            "instance_norm"              },
        { "GroupNormalization",               "group_norm"                 }
    };
    const auto actual =
        RunGraph(builder.Build(), feeds, initializers, 3, names.at(test.op) + (test.quantized ? "_int8" : ""));
    ExpectTensorNear(actual.at("y"), storage, shape, expected, test.quantized ? 1. : half ? .005 : 2e-5, 1e-5);
}

INSTANTIATE_TEST_SUITE_P(SourceGraphs, OperatorNormalization, ::testing::ValuesIn(Cases()));

TEST(OperatorNormalizationQuantization, HonorsDeclaredDivisionPrecisionAtRoundingBoundary) {
    // RMS(1) is one. FP16 division rounds to 2.5 (RNE -> 2),
    // whereas FP32 division remains above 2.5 (RNE -> 3).
    for (const auto precision :
         { ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, ONNX_NAMESPACE::TensorProto_DataType_FLOAT }) {
        GraphBuilder builder("normalization_division_precision");
        TensorMap    initializers;
        const Dims   shape{ 2, 3, 7 };
        builder.AddInput("x", shape, core::dtype::kInt8);
        builder.AddTensor("decoded", shape, core::dtype::kFloat32);
        builder.AddTensor("normalized", shape, core::dtype::kFloat32);
        builder.AddOutput("y", shape, core::dtype::kInt8);
        AddInitializer(builder, initializers, "xs", core::dtype::kFloat32, {}, { 1 });
        AddInitializer(builder, initializers, "xz", core::dtype::kInt8, {}, { 0 });
        AddInitializer(builder, initializers, "ys", core::dtype::kFloat32, {}, { .029998779296875 });
        AddInitializer(builder, initializers, "yz", core::dtype::kInt8, {}, { -7 });
        AddInitializer(builder, initializers, "gamma", core::dtype::kFloat32, { 7 },
                       std::vector<double>(7, .07501220703125));
        builder.AddNode("dq", "DequantizeLinear", { "x", "xs", "xz" }, { "decoded" });
        auto & norm = builder.AddNode("norm", "RMSNormalization", { "decoded", "gamma" }, { "normalized" });
        norm.SetSinceVersion(23);
        norm.AddAttribute("epsilon", 0.f);
        auto & q = builder.AddNode("q", "QuantizeLinear", { "normalized", "ys", "yz" }, { "y" });
        q.SetSinceVersion(23);
        q.AddAttribute("precision", int(precision));
        const auto actual = RunGraph(builder.Build(),
                                     {
                                         { "x", MakeTensor(core::dtype::kInt8, shape, std::vector<double>(42, 1)) }
        },
                                     initializers, 3, "rms_norm_int8");
        ExpectTensorNear(actual.at("y"), core::dtype::kInt8, shape,
                         std::vector<double>(42, precision == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 ? -5 : -4),
                         0);
    }
}

TEST(OperatorNormalizationOutputs, KeepsSkipStatisticsAndResidualWithOptionalHoles) {
    for (const bool statistics : { false, true }) {
        GraphBuilder        builder("skip_statistics");
        TensorMap           initializers;
        const Dims          shape{ 2, 3, 7 }, stats{ 2, 3, 1 };
        std::vector<double> x(42), skip(42), expected(42), residual(42), inverse(6);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i]        = (int(i % 13) - 6) / 8.;
            skip[i]     = (int(i % 5) - 2) / 16.;
            residual[i] = x[i] + skip[i] + .125;
        }
        builder.AddInput("x", shape, core::dtype::kFloat16);
        builder.AddInput("skip", shape, core::dtype::kFloat16);
        builder.AddOutput("y", shape, core::dtype::kFloat16);
        builder.AddOutput("residual", shape, core::dtype::kFloat16);
        if (statistics) {
            builder.AddOutput("mean", stats, core::dtype::kFloat32);
            builder.AddOutput("inverse", stats, core::dtype::kFloat32);
        }
        AddInitializer(builder, initializers, "gamma", core::dtype::kFloat16, { 7 }, std::vector<double>(7, 1));
        AddInitializer(builder, initializers, "bias", core::dtype::kFloat16, { 7 }, std::vector<double>(7, .125));
        auto & op = builder.AddNode("skipnorm", "SkipSimplifiedLayerNormalization", { "x", "skip", "gamma", "bias" },
                                    { "y", statistics ? "mean" : "", statistics ? "inverse" : "", "residual" });
        op.OpDomain() = "com.microsoft";
        op.AddAttribute("epsilon", 1e-5f);
        for (size_t row = 0; row < 6; ++row) {
            double square = 0;
            for (size_t c = 0; c < 7; ++c) {
                square += residual[row * 7 + c] * residual[row * 7 + c];
            }
            inverse[row] = 1 / std::sqrt(square / 7 + 1e-5);
            for (size_t c = 0; c < 7; ++c) {
                expected[row * 7 + c] = residual[row * 7 + c] * inverse[row];
            }
        }
        const auto actual = RunGraph(builder.Build(),
                                     {
                                         { "x",    MakeTensor(core::dtype::kFloat16, shape, x)    },
                                         { "skip", MakeTensor(core::dtype::kFloat16, shape, skip) }
        },
                                     initializers, 3, "skip_simplified_layer_norm");
        ExpectTensorNear(actual.at("y"), core::dtype::kFloat16, shape, expected, .002);
        ExpectTensorNear(actual.at("residual"), core::dtype::kFloat16, shape, residual, 0);
        if (statistics) {
            ExpectTensorNear(actual.at("mean"), core::dtype::kFloat32, stats, std::vector<double>(6, 0), 0);
            ExpectTensorNear(actual.at("inverse"), core::dtype::kFloat32, stats, inverse, 2e-6);
        }
    }
}

TEST(OperatorNormalizationOutputs, SimplifiedMixedScaleTypeAndSuffixStatistics) {
    GraphBuilder        builder("simplified_mixed");
    TensorMap           initializers;
    const Dims          shape{ 2, 3, 7 }, stats{ 2, 1, 1 };
    std::vector<double> x(42), expected(42), inverse(2);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = (int(i % 17) - 8) / 16.;
    }
    builder.AddInput("x", shape, core::dtype::kFloat16);
    builder.AddOutput("y", shape, core::dtype::kFloat32);
    builder.AddOutput("inverse", stats, core::dtype::kFloat32);
    AddInitializer(builder, initializers, "gamma", core::dtype::kFloat32, { 3, 7 }, std::vector<double>(21, 1.25));
    auto & op = builder.AddNode("rms", "SimplifiedLayerNormalization", { "x", "gamma" }, { "y", "inverse" });
    op.AddAttribute("axis", 1);
    op.AddAttribute("epsilon", 1e-5f);
    for (size_t row = 0; row < 2; ++row) {
        double sq = 0;
        for (size_t c = 0; c < 21; ++c) {
            sq += x[row * 21 + c] * x[row * 21 + c];
        }
        inverse[row] = 1 / std::sqrt(sq / 21 + 1e-5);
        for (size_t c = 0; c < 21; ++c) {
            expected[row * 21 + c] = x[row * 21 + c] * inverse[row] * 1.25;
        }
    }
    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "x", MakeTensor(core::dtype::kFloat16, shape, x) }
    },
                                 initializers, 3, "simplified_layer_norm");
    ExpectTensorNear(actual.at("y"), core::dtype::kFloat32, shape, expected, 2e-6);
    ExpectTensorNear(actual.at("inverse"), core::dtype::kFloat32, stats, inverse, 2e-6);
}

TEST(OperatorBatchNorm, PreservesInferenceSemanticsAcrossDtypesAndLayouts) {
    struct Case {
        DType       x_dtype;
        DType       param_dtype;
        Dims        shape;
        std::string domain;
        int64_t     version;
        int64_t     channel_axis;
    };

    const std::vector<Case> cases{
        { core::dtype::kFloat32, core::dtype::kFloat32, { 2, 5, 7, 13 }, "com.ms.internal.nhwc", 11, 3 },
        { core::dtype::kFloat16, core::dtype::kFloat16, { 2, 5, 7, 13 }, "com.ms.internal.nhwc", 17, 3 },
        { core::dtype::kFloat32, core::dtype::kFloat32, { 2, 13, 5, 7 }, "",                     11, 1 },
        { core::dtype::kFloat16, core::dtype::kFloat16, { 2, 13, 5, 7 }, "",                     17, 1 },
        { core::dtype::kFloat16, core::dtype::kFloat32, { 1, 4, 3, 19 }, "com.ms.internal.nhwc", 15, 3 },
        { core::dtype::kFloat32, core::dtype::kFloat32, { 5, 17 },       "",                     11, 1 },
        { core::dtype::kFloat16, core::dtype::kFloat16, { 19 },          "",                     15, 0 },
    };
    constexpr float kEpsilon = 1e-4f;
    for (const auto & tc : cases) {
        const int64_t channels = tc.shape[tc.channel_axis];
        const int64_t total    = core::ShapeSize(tc.shape);
        int64_t       divisor  = 1;
        for (size_t d = static_cast<size_t>(tc.channel_axis) + 1; d < tc.shape.size(); ++d) {
            divisor *= tc.shape[d];
        }
        std::vector<double> x_vals(total), scale(channels), bias(channels), mean(channels), var(channels);
        for (int64_t i = 0; i < total; ++i) {
            x_vals[i] = (int((i * 19) % 73) - 36) / 16.;
        }
        for (int64_t c = 0; c < channels; ++c) {
            scale[c] = 0.5 + (c % 7) * 0.25;
            bias[c]  = (int(c % 9) - 4) * 0.125;
            mean[c]  = (int(c % 11) - 5) * 0.25;
            var[c]   = 0.05 + (c % 5) * 0.3;
        }
        const auto x_t    = MakeTensor(tc.x_dtype, tc.shape, x_vals);
        const auto s_t    = MakeTensor(tc.param_dtype, { channels }, scale);
        const auto b_t    = MakeTensor(tc.param_dtype, { channels }, bias);
        const auto m_t    = MakeTensor(tc.param_dtype, { channels }, mean);
        const auto v_t    = MakeTensor(tc.param_dtype, { channels }, var);
        const auto x_real = Values(x_t);
        const auto s_real = Values(s_t);
        const auto b_real = Values(b_t);
        const auto m_real = Values(m_t);
        const auto v_real = Values(v_t);

        std::vector<double> expected(total);
        for (int64_t i = 0; i < total; ++i) {
            const int64_t c = (i / divisor) % channels;
            const double  y = (x_real[i] - m_real[c]) / std::sqrt(v_real[c] + kEpsilon) * s_real[c] + b_real[c];
            expected[i]     = tc.x_dtype == core::dtype::kFloat16 ? double(float(_spe_fp16_(float(y)))) : y;
        }

        GraphBuilder builder("batch_norm");
        TensorMap    initializers;
        builder.AddInput("x", tc.shape, tc.x_dtype);
        builder.AddOutput("y", tc.shape, tc.x_dtype);
        AddInitializer(builder, initializers, "scale", tc.param_dtype, { channels }, scale);
        AddInitializer(builder, initializers, "bias", tc.param_dtype, { channels }, bias);
        AddInitializer(builder, initializers, "mean", tc.param_dtype, { channels }, mean);
        AddInitializer(builder, initializers, "var", tc.param_dtype, { channels }, var);
        auto & op     = builder.AddNode("bn", "BatchNormalization", { "x", "scale", "bias", "mean", "var" }, { "y" });
        op.OpDomain() = tc.domain;
        op.SetSinceVersion(tc.version);
        op.AddAttribute("epsilon", kEpsilon);
        op.AddAttribute("momentum", 0.9f);

        const auto actual = RunGraph(builder.Build(),
                                     {
                                         { "x", x_t }
        },
                                     initializers, 4, "batch_norm");
        const bool half   = tc.x_dtype == core::dtype::kFloat16;
        ExpectTensorNear(actual.at("y"), tc.x_dtype, tc.shape, expected, half ? 2e-3 : 1e-5, half ? 2e-3 : 1e-5);
    }
}

TEST(OperatorBatchNorm, RuntimeParametersAndDynamicShapesRebindCleanly) {
    GraphBuilder builder("batch_norm_dynamic");
    builder.AddInput("x", { -1, -1, -1, -1 }, core::dtype::kFloat32);
    builder.AddInput("scale", { -1 }, core::dtype::kFloat32);
    builder.AddInput("bias", { -1 }, core::dtype::kFloat32);
    builder.AddInput("mean", { -1 }, core::dtype::kFloat32);
    builder.AddInput("var", { -1 }, core::dtype::kFloat32);
    builder.AddOutput("y", { -1, -1, -1, -1 }, core::dtype::kFloat32);
    auto & op     = builder.AddNode("bn", "BatchNormalization", { "x", "scale", "bias", "mean", "var" }, { "y" });
    op.OpDomain() = "com.ms.internal.nhwc";
    op.SetSinceVersion(15);
    op.AddAttribute("epsilon", 1e-5f);

    const std::vector<Dims> shapes{
        { 1, 3, 4, 8  },
        { 1, 3, 4, 8  },
        { 2, 5, 3, 12 },
        { 1, 3, 4, 8  },
    };
    std::vector<TensorMap>           runs;
    std::vector<std::vector<double>> expected_list;
    for (size_t r = 0; r < shapes.size(); ++r) {
        const auto &        shape    = shapes[r];
        const int64_t       channels = shape.back();
        const int64_t       total    = core::ShapeSize(shape);
        std::vector<double> x(total), scale(channels), bias(channels), mean(channels), var(channels), expected(total);
        for (int64_t i = 0; i < total; ++i) {
            x[i] = (int((i * 11 + int(r) * 7) % 41) - 20) / 8.;
        }
        for (int64_t c = 0; c < channels; ++c) {
            scale[c] = 0.5 + ((c + int(r)) % 5) * 0.25;
            bias[c]  = (int((c + int(r)) % 7) - 3) * 0.1;
            mean[c]  = (int((c + int(r)) % 9) - 4) * 0.2;
            var[c]   = 0.1 + ((c + int(r)) % 4) * 0.25;
        }
        for (int64_t i = 0; i < total; ++i) {
            const int64_t c = i % channels;
            expected[i]     = (x[i] - mean[c]) / std::sqrt(var[c] + 1e-5) * scale[c] + bias[c];
        }
        runs.push_back({
            { "x",     MakeTensor(core::dtype::kFloat32, shape,        x)     },
            { "scale", MakeTensor(core::dtype::kFloat32, { channels }, scale) },
            { "bias",  MakeTensor(core::dtype::kFloat32, { channels }, bias)  },
            { "mean",  MakeTensor(core::dtype::kFloat32, { channels }, mean)  },
            { "var",   MakeTensor(core::dtype::kFloat32, { channels }, var)   },
        });
        expected_list.push_back(std::move(expected));
    }

    const auto results = RunGraphSequence(builder.Build(), runs, {}, 4, "batch_norm");
    ASSERT_EQ(results.size(), shapes.size());
    for (size_t r = 0; r < shapes.size(); ++r) {
        ExpectTensorNear(results[r].at("y"), core::dtype::kFloat32, shapes[r], expected_list[r], 1e-5, 1e-5);
    }
}

TEST(OperatorBatchNorm, CapabilityAdmitsValidAndRejectsInvalidSchemas) {
    const auto make_graph = [](DType x_dtype, DType param_dtype, const Dims & x_shape, int64_t param_c,
                               const std::string & domain, int64_t version, bool extra_out,
                               std::function<void(framework::SpineNode &)> configure) {
        GraphBuilder builder("bn_cap");
        builder.AddInput("x", x_shape, x_dtype);
        builder.AddInput("s", { param_c }, param_dtype);
        builder.AddInput("b", { param_c }, param_dtype);
        builder.AddInput("m", { param_c }, param_dtype);
        builder.AddInput("v", { param_c }, param_dtype);
        builder.AddOutput("y", x_shape, x_dtype);
        std::vector<std::string> outs{ "y" };
        if (extra_out) {
            builder.AddOutput("rm", { param_c }, param_dtype);
            outs.push_back("rm");
        }
        auto & node     = builder.AddNode("bn", "BatchNormalization", { "x", "s", "b", "m", "v" }, outs);
        node.OpDomain() = domain;
        node.SetSinceVersion(version);
        if (configure) {
            configure(node);
        }
        return builder.Build();
    };
    const auto supported = [](const std::unique_ptr<framework::SpineGraph> & graph) {
        return operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph);
    };

    EXPECT_TRUE(supported(make_graph(core::dtype::kFloat32, core::dtype::kFloat32, { 1, 4, 4, 8 }, 8,
                                     "com.ms.internal.nhwc", 11, false, nullptr)));
    EXPECT_TRUE(
        supported(make_graph(core::dtype::kFloat16, core::dtype::kFloat16, { 1, 8, 4, 4 }, 8, "", 17, false, nullptr)));
    EXPECT_TRUE(supported(make_graph(core::dtype::kFloat16, core::dtype::kFloat32, { 1, 4, 4, 8 }, 8,
                                     "com.ms.internal.nhwc", 14, false, nullptr)));
    EXPECT_FALSE(supported(make_graph(core::dtype::kFloat16, core::dtype::kFloat32, { 1, 4, 4, 8 }, 8,
                                      "com.ms.internal.nhwc", 9, false, nullptr)));
    EXPECT_FALSE(
        supported(make_graph(core::dtype::kFloat32, core::dtype::kFloat32, { 1, 4, 4, 8 }, 8, "com.ms.internal.nhwc",
                             15, false, [](auto & n) { n.AddAttribute("training_mode", 1); })));
    EXPECT_FALSE(supported(make_graph(core::dtype::kFloat32, core::dtype::kFloat32, { 1, 4, 4, 8 }, 8,
                                      "com.ms.internal.nhwc", 15, true, nullptr)));
    EXPECT_FALSE(
        supported(make_graph(core::dtype::kFloat32, core::dtype::kFloat32, { 1, 4, 4, 8 }, 8, "com.ms.internal.nhwc", 7,
                             false, [](auto & n) { n.AddAttribute("spatial", 0); })));
    EXPECT_FALSE(
        supported(make_graph(core::dtype::kFloat32, core::dtype::kFloat32, { 1, 4, 4, 8 }, 8, "com.ms.internal.nhwc",
                             15, false, [](auto & n) { n.AddAttribute("epsilon", -1e-5f); })));
    EXPECT_FALSE(supported(make_graph(core::dtype::kFloat32, core::dtype::kFloat32, { 1, 4, 4, 8 }, 6,
                                      "com.ms.internal.nhwc", 15, false, nullptr)));
}
}  // namespace
}  // namespace spacemit::test
