// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/operator_manager.h"
#include "operator_test_utils.h"
#include <array>

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
constexpr double kInputScale = 1.0 / 16, kOutputScale = 1.0 / 32;
constexpr int    kInputZero  = 3;
constexpr float  kLeakyAlpha = .125f, kHardAlpha = .25f, kHardBeta = .375f;
constexpr float  kSwishAlpha = .75f, kEluAlpha = .75f, kCeluAlpha = .75f;
constexpr float  kSeluAlpha = 1.5f, kSeluGamma = 1.125f;
constexpr double kClipMin = -.75, kClipMax = 1.25;

TEST(OperatorUnaryRegistry, RegistryExcludesTileOnlyAndLoweredVariantNames) {
    for (const auto * name : { "relu", "leaky_relu", "hard_sigmoid", "hard_swish", "sigmoid",  "swish",    "gelu",
                               "elu",  "celu",       "selu",         "clip",       "sqrt",     "rsqrt",    "abs",
                               "neg",  "log",        "erf",          "reciprocal", "softplus", "softsign", "sin",
                               "cos",  "tan",        "sinh",         "cosh",       "tanh",     "floor",    "ceil" }) {
        EXPECT_TRUE(operator_impl::OperatorManager::Has(std::string("pd_op.") + name)) << name;
    }
    for (const auto * name : { "pd_op.exp", "pd_op.gelu_tanh", "pd_op.unknown" }) {
        EXPECT_FALSE(operator_impl::OperatorManager::Has(name)) << name;
    }
}

struct UnaryCase {
    std::string op;
    std::string approximate;
    Precision   precision;
    Dims        shape;
    std::string domain{};
    bool        half_qdq{ false };
};

std::vector<double> UnaryInputs(const std::string & op) {
    if (op == "Sqrt" || op == "RSqrt" || op == "Log") {
        std::vector<double> values{
            .25, .375, .5, .625, .75, .875, 1, 1.125, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 3, 3.5, 4
        };
        if (op == "Sqrt") {
            values[0] = 0;
        }
        return values;
    }
    if (op == "Tan" || op == "Sinh" || op == "Cosh") {
        const double        step = op == "Tan" ? .125 : .25;
        std::vector<double> values;
        for (int i = -8; i <= 8; ++i) {
            values.push_back(i * step);
        }
        return values;
    }
    std::vector<double> values{ -4, -3, -2, -1.5, -1, -.75, -.25, 0, .25, .5, .75, 1, 1.5, 2, 2.5, 3, 4 };
    if (op == "Reciprocal") {
        values[7] = -.5;
    }
    return values;
}

// Mathematical references deliberately do not share kernel configuration,
// dispatch code or the implementation's Gelu approximation.
double UnaryReference(const UnaryCase & test, double x) {
    const auto & op = test.op;
    if (op == "Relu") {
        return std::max(x, 0.0);
    }
    if (op == "LeakyRelu") {
        return x >= 0 ? x : kLeakyAlpha * x;
    }
    if (op == "HardSigmoid") {
        return std::clamp(kHardAlpha * x + kHardBeta, 0.0, 1.0);
    }
    if (op == "HardSwish") {
        return x * std::clamp(x / 6 + .5, 0.0, 1.0);
    }
    if (op == "Sigmoid") {
        return 1 / (1 + std::exp(-x));
    }
    if (op == "Swish") {
        return x / (1 + std::exp(-kSwishAlpha * x));
    }
    if (op == "Gelu") {
        if (test.approximate == "tanh") {
            const double sqrt_two_over_pi = std::sqrt(2 / std::acos(-1.0));
            return .5 * x * (1 + std::tanh(sqrt_two_over_pi * (x + .044715 * x * x * x)));
        }
        return .5 * x * (1 + std::erf(x / std::sqrt(2.0)));
    }
    if (op == "Elu") {
        return x >= 0 ? x : kEluAlpha * std::expm1(x);
    }
    if (op == "Celu") {
        return std::max(x, 0.0) + std::min(0.0, kCeluAlpha * std::expm1(x / kCeluAlpha));
    }
    if (op == "Selu") {
        return kSeluGamma * (x >= 0 ? x : kSeluAlpha * std::expm1(x));
    }
    if (op == "Clip") {
        return std::clamp(x, kClipMin, kClipMax);
    }
    if (op == "Sqrt") {
        return std::sqrt(x);
    }
    if (op == "RSqrt") {
        return 1 / std::sqrt(x);
    }
    if (op == "Abs") {
        return std::abs(x);
    }
    if (op == "Neg") {
        return -x;
    }
    if (op == "Log") {
        return std::log(x);
    }
    if (op == "Erf") {
        return std::erf(x);
    }
    if (op == "Reciprocal") {
        return 1 / x;
    }
    if (op == "Softplus") {
        return std::max(x, 0.0) + std::log1p(std::exp(-std::abs(x)));
    }
    if (op == "Softsign") {
        return x / (1 + std::abs(x));
    }
    if (op == "Sin") {
        return std::sin(x);
    }
    if (op == "Cos") {
        return std::cos(x);
    }
    if (op == "Tan") {
        return std::tan(x);
    }
    if (op == "Sinh") {
        return std::sinh(x);
    }
    if (op == "Cosh") {
        return std::cosh(x);
    }
    if (op == "Tanh") {
        return std::tanh(x);
    }
    if (op == "Floor") {
        return std::floor(x);
    }
    if (op == "Ceil") {
        return std::ceil(x);
    }
    SPINE_THROW_INVALID_ARGUMENT("missing unary test reference: {}", op);
}

class OperatorUnary : public ::testing::TestWithParam<UnaryCase> {};

TEST_P(OperatorUnary, ExecutesSourceGraphAgainstIndependentReference) {
    const auto   test        = GetParam();
    const bool   quantized   = test.precision == Precision::StaticInt8;
    const auto   dtype       = StorageType(test.precision);
    const auto   real_dtype  = quantized ? (test.half_qdq ? core::dtype::kFloat16 : core::dtype::kFloat32) : dtype;
    const double input_scale = test.half_qdq ? Values(MakeTensor(core::dtype::kFloat16, {}, { .1 }))[0] : kInputScale;
    const auto   pattern     = UnaryInputs(test.op);
    // Both signs must survive fusion and dispatch; symmetry is not an INT8 requirement.
    const int    output_zero = test.shape[0] == 2 ? -127 : 17;
    const auto & shape       = test.shape;
    std::vector<double> values(core::ShapeSize(shape));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = pattern[i % pattern.size()];
    }
    GraphBuilder builder("unary_" + test.op);
    TensorMap    initializers, inputs;
    builder.AddInput("x", shape, dtype);
    builder.AddOutput("y", shape, dtype);

    auto stored = values;
    if (quantized) {
        for (auto & value : stored) {
            value = std::nearbyint(value / input_scale) + kInputZero;
        }
    }
    inputs.emplace("x", MakeTensor(dtype, shape, stored));
    auto decoded = Values(inputs.at("x"));
    if (quantized) {
        for (auto & value : decoded) {
            value = (value - kInputZero) * input_scale;
        }
    }

    if (test.half_qdq) {
        decoded = Values(MakeTensor(real_dtype, shape, decoded));
    }

    std::string data = "x", result = "y";
    if (quantized) {
        AddInitializer(builder, initializers, "xs", real_dtype, {}, { input_scale });
        AddInitializer(builder, initializers, "xz", core::dtype::kInt8, {}, { kInputZero });
        AddInitializer(builder, initializers, "ys", real_dtype, {}, { kOutputScale });
        AddInitializer(builder, initializers, "yz", core::dtype::kInt8, {}, { output_zero });
        builder.AddTensor("x_real", shape, real_dtype);
        builder.AddTensor("y_real", shape, real_dtype);
        builder.AddNode("input_dq", "DequantizeLinear", { "x", "xs", "xz" }, { "x_real" });
        data   = "x_real";
        result = "y_real";
    }

    {
        std::vector<std::string> operands{ data };
        if (test.op == "Clip") {
            AddInitializer(builder, initializers, "minimum", real_dtype, {}, { kClipMin });
            AddInitializer(builder, initializers, "maximum", real_dtype, {}, { kClipMax });
            operands.insert(operands.end(), { "minimum", "maximum" });
        }
        auto & node     = builder.AddNode("unary", test.op, operands, { result });
        node.OpDomain() = test.domain;
        if (test.op == "LeakyRelu") {
            node.AddAttribute("alpha", kLeakyAlpha);
        }
        if (test.op == "HardSigmoid") {
            node.AddAttribute("alpha", kHardAlpha);
            node.AddAttribute("beta", kHardBeta);
        }
        if (test.op == "Swish") {
            node.AddAttribute("alpha", kSwishAlpha);
        }
        if (test.op == "Elu") {
            node.AddAttribute("alpha", kEluAlpha);
        }
        if (test.op == "Celu") {
            node.AddAttribute("alpha", kCeluAlpha);
        }
        if (test.op == "Selu") {
            node.AddAttribute("alpha", kSeluAlpha);
            node.AddAttribute("gamma", kSeluGamma);
        }
        if (test.op == "Gelu" && test.domain != "com.microsoft") {
            node.AddAttribute("approximate", test.approximate);
        }
    }
    if (quantized) {
        auto & q = builder.AddNode("output_q", "QuantizeLinear", { result, "ys", "yz" }, { "y" });
        if (test.half_qdq) {
            q.SetSinceVersion(23);
        }
    }

    std::vector<double> expected;
    for (const auto value : decoded) {
        auto output = UnaryReference(test, value);
        if (test.half_qdq) {
            output = Values(MakeTensor(real_dtype, {}, { output }))[0];
        }
        if (quantized) {
            auto normalized = output / kOutputScale;
            if (test.half_qdq) {
                normalized = Values(MakeTensor(real_dtype, {}, { normalized }))[0];
            }
            output = std::clamp(std::nearbyint(normalized) + output_zero, -128.0, 127.0);
        }
        expected.push_back(output);
    }
    // Compare with the stored output precision, without changing the formula
    // or granting Gelu a separate tolerance for its current implementation.
    if (!quantized) {
        expected = Values(MakeTensor(dtype, shape, expected));
    }
    const auto output = RunGraph(builder.Build(), inputs, initializers, 3, test.half_qdq ? "unary_int8" : "");
    ASSERT_EQ(output.size(), 1u);
    const double atol = quantized ? 1.0 : test.precision == Precision::F16 ? 2e-3 : 2e-5;
    const double rtol = quantized ? 0.0 : test.precision == Precision::F16 ? 2e-3 : 2e-5;
    // One integer code accounts for the existing fixed-point rounding ABI.
    ExpectTensorNear(output.at("y"), dtype, shape, expected, atol, rtol);
}

TEST(OperatorQuantizedClip, IndependentEncodingsRoundBeforeOddZeroPoint) {
    for (const auto bounds : {
             std::array<double, 2>{ -.5, 1.5 },
              std::array<double, 2>{ 1.5, -.5 }
    }) {
        SCOPED_TRACE(::testing::Message() << bounds[0] << "," << bounds[1]);
        const Dims   shape{ 1, 7 };
        GraphBuilder builder("quantized_clip_independent_encodings");
        TensorMap    initializers;
        builder.AddInput("x", shape, core::dtype::kInt8);
        builder.AddTensor("decoded", shape, core::dtype::kFloat32);
        builder.AddTensor("clipped", shape, core::dtype::kFloat32);
        builder.AddOutput("y", shape, core::dtype::kInt8);
        AddInitializer(builder, initializers, "xs", core::dtype::kFloat32, {}, { .5 });
        AddInitializer(builder, initializers, "xz", core::dtype::kInt8, {}, { -2 });
        AddInitializer(builder, initializers, "ys", core::dtype::kFloat32, {}, { 1.0 });
        AddInitializer(builder, initializers, "yz", core::dtype::kInt8, {}, { 3 });
        AddInitializer(builder, initializers, "minimum", core::dtype::kFloat32, {}, { bounds[0] });
        AddInitializer(builder, initializers, "maximum", core::dtype::kFloat32, {}, { bounds[1] });
        builder.AddNode("decode", "DequantizeLinear", { "x", "xs", "xz" }, { "decoded" });
        builder.AddNode("clip", "Clip", { "decoded", "minimum", "maximum" }, { "clipped" });
        builder.AddNode("encode", "QuantizeLinear", { "clipped", "ys", "yz" }, { "y" });
        const auto output =
            RunGraph(builder.Build(),
                     {
                         { "x", MakeTensor(core::dtype::kInt8, shape, { -128, -3, -2, -1, 0, 1, 127 }) }
        },
                     initializers);
        const std::vector<double> expected =
            bounds[0] < bounds[1] ? std::vector<double>{ 3, 3, 3, 3, 4, 5, 5 } : std::vector<double>(7, 3);
        ExpectTensorNear(output.at("y"), core::dtype::kInt8, shape, expected, 0.0);
    }
}

TEST(OperatorQuantizedClip, PropagatedOutputEncodingPreservesRoundingAndFloatObservation) {
    const Dims shape{ 2, 32, 67 };
    for (float scale : { .1f, .5f }) {
        SCOPED_TRACE(scale);
        const int           zero    = 5;
        const float         minimum = -.25f, maximum = 1.25f;
        std::vector<double> pattern{ -1000.0, 1000.0 };
        // Include both neighbors of every code midpoint, plus the Clip bounds.
        // The reference evaluates the exported float Clip -> Q directly.
        for (int code = -130; code <= 130; ++code) {
            const float midpoint = (static_cast<float>(code - zero) + .5f) * scale;
            pattern.insert(pattern.end(),
                           { std::nextafter(midpoint, -INFINITY), midpoint, std::nextafter(midpoint, INFINITY) });
        }
        for (float bound : { minimum, maximum }) {
            pattern.insert(pattern.end(), { std::nextafter(bound, -INFINITY), bound, std::nextafter(bound, INFINITY) });
        }
        std::vector<double> input(core::ShapeSize(shape)), clipped(input.size()), expected(input.size());
        const float         inverse = 1.0 / static_cast<double>(scale);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i]         = pattern[i % pattern.size()];
            const float real = std::clamp(static_cast<float>(input[i]), minimum, maximum);
            clipped[i]       = real;
            expected[i]      = std::clamp(std::nearbyint(real * inverse) + zero, -128.f, 127.f);
        }
        GraphBuilder builder("clip_output_encoding_propagation");
        TensorMap    initializers;
        builder.AddInput("x", shape, core::dtype::kFloat32);
        builder.AddOutput("clipped", shape, core::dtype::kFloat32);
        builder.AddOutput("y", shape, core::dtype::kInt8);
        AddInitializer(builder, initializers, "minimum", core::dtype::kFloat32, {}, { minimum });
        AddInitializer(builder, initializers, "maximum", core::dtype::kFloat32, {}, { maximum });
        AddInitializer(builder, initializers, "scale", core::dtype::kFloat32, {}, { scale });
        AddInitializer(builder, initializers, "zero", core::dtype::kInt8, {}, { zero });
        builder.AddNode("clip", "Clip", { "x", "minimum", "maximum" }, { "clipped" });
        builder.AddNode("encode", "QuantizeLinear", { "clipped", "scale", "zero" }, { "y" });
        const auto output = RunGraph(builder.Build(),
                                     {
                                         { "x", MakeTensor(core::dtype::kFloat32, shape, input) }
        },
                                     initializers);
        ExpectTensorNear(output.at("y"), core::dtype::kInt8, shape, expected, 0.0);
        ExpectTensorNear(output.at("clipped"), core::dtype::kFloat32, shape, clipped, 0.0);
    }
}

TEST(OperatorClipInt, IntegerAndFloat64ClipUseSeparateClipIntDispatch) {
    // INT64 Clip with omitted min (tests INT64_MIN default) and constant max
    {
        GraphBuilder builder("clip_int_i64");
        TensorMap    initializers;
        const Dims   shape{ 2, 4 };
        builder.AddInput("x", shape, core::dtype::kInt64);
        builder.AddOutput("y", shape, core::dtype::kInt64);
        AddInitializer(builder, initializers, "hi", core::dtype::kInt64, {}, { 25.0 });
        builder.AddNode("clip", "Clip", { "x", "", "hi" }, { "y" }).SetSinceVersion(13);
        const auto output =
            RunGraph(builder.Build(),
                     {
                         { "x", MakeTensor(core::dtype::kInt64, shape,
                          { -10000000000.0, -50.0, -1.0, 0.0, 1.0, 10.0, 50.0, 10000000000.0 }) }
        },
                     initializers);
        ExpectTensorNear(output.at("y"), core::dtype::kInt64, shape,
                         { -10000000000.0, -50.0, -1.0, 0.0, 1.0, 10.0, 25.0, 25.0 }, 0.0);
    }
    // Runtime INT32 bounds (both min and max supplied at runtime)
    {
        GraphBuilder builder("clip_int_i32_runtime");
        const Dims   shape{ 2, 3 };
        builder.AddInput("x", shape, core::dtype::kInt32);
        builder.AddInput("lo", {}, core::dtype::kInt32);
        builder.AddInput("hi", {}, core::dtype::kInt32);
        builder.AddOutput("y", shape, core::dtype::kInt32);
        builder.AddNode("clip", "Clip", { "x", "lo", "hi" }, { "y" }).SetSinceVersion(13);
        const auto output =
            RunGraph(builder.Build(),
                     {
                         { "x",  MakeTensor(core::dtype::kInt32, shape, { -10.0, -3.0, 0.0, 4.0, 9.0, 20.0 }) },
                         { "lo", MakeTensor(core::dtype::kInt32, {},    { -2.0 })                             },
                         { "hi", MakeTensor(core::dtype::kInt32, {},    { 7.0 })                              }
        },
                     {});
        ExpectTensorNear(output.at("y"), core::dtype::kInt32, shape, { -2.0, -2.0, 0.0, 4.0, 7.0, 7.0 }, 0.0);
    }
    // Raw unquantized INT8 Clip (must route to clip, not QDQ int8 unary)
    {
        GraphBuilder builder("clip_int_i8_raw");
        TensorMap    initializers;
        const Dims   shape{ 6 };
        builder.AddInput("x", shape, core::dtype::kInt8);
        builder.AddOutput("y", shape, core::dtype::kInt8);
        AddInitializer(builder, initializers, "lo", core::dtype::kInt8, {}, { -10.0 });
        AddInitializer(builder, initializers, "hi", core::dtype::kInt8, {}, { 10.0 });
        builder.AddNode("clip", "Clip", { "x", "lo", "hi" }, { "y" }).SetSinceVersion(13);
        const auto output =
            RunGraph(builder.Build(),
                     {
                         { "x", MakeTensor(core::dtype::kInt8, shape, { -128.0, -10.0, -1.0, 5.0, 10.0, 127.0 }) }
        },
                     initializers);
        ExpectTensorNear(output.at("y"), core::dtype::kInt8, shape, { -10.0, -10.0, -1.0, 5.0, 10.0, 10.0 }, 0.0);
    }
    // FLOAT64 Clip with exact double bounds
    {
        GraphBuilder builder("clip_int_f64");
        TensorMap    initializers;
        const Dims   shape{ 4 };
        builder.AddInput("x", shape, core::dtype::kFloat64);
        builder.AddOutput("y", shape, core::dtype::kFloat64);
        AddInitializer(builder, initializers, "lo", core::dtype::kFloat64, {}, { -1.25 });
        AddInitializer(builder, initializers, "hi", core::dtype::kFloat64, {}, { 2.5 });
        builder.AddNode("clip", "Clip", { "x", "lo", "hi" }, { "y" }).SetSinceVersion(13);
        const auto output =
            RunGraph(builder.Build(),
                     {
                         { "x", MakeTensor(core::dtype::kFloat64, shape, { -10.0, -0.5, 2.5, 99.0 }) }
        },
                     initializers);
        ExpectTensorNear(output.at("y"), core::dtype::kFloat64, shape, { -1.25, -0.5, 2.5, 2.5 }, 0.0);
    }
}

std::vector<UnaryCase> UnaryCases() {
    std::vector<UnaryCase> cases;
    for (const auto & shape : {
             Dims{ 2, 32, 67 },
             Dims{ 4, 27, 31 }
    }) {
        for (const auto precision : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
            for (const auto * op :
                 { "Relu", "LeakyRelu", "HardSigmoid", "HardSwish",  "Sigmoid",  "Swish",    "Gelu",
                   "Elu",  "Celu",      "Selu",        "Clip",       "Sqrt",     "RSqrt",    "Abs",
                   "Neg",  "Log",       "Erf",         "Reciprocal", "Softplus", "Softsign", "Sin",
                   "Cos",  "Tan",       "Sinh",        "Cosh",       "Tanh",     "Floor",    "Ceil" }) {
                if (std::string_view(op) == "Gelu") {
                    for (const auto * domain : { "com.microsoft", "" }) {
                        cases.push_back({ op, "none", precision, shape, domain });
                    }
                    cases.push_back({ op, "tanh", precision, shape });
                } else {
                    cases.push_back({ op, "none", precision, shape });
                }
            }
        }
    }
    const auto count = cases.size();
    for (size_t i = 0; i < count; ++i) {
        if (cases[i].precision == Precision::StaticInt8) {
            auto half     = cases[i];
            half.half_qdq = true;
            cases.push_back(std::move(half));
        }
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(AllOperations,
                         OperatorUnary,
                         ::testing::ValuesIn(UnaryCases()),
                         [](const ::testing::TestParamInfo<UnaryCase> & info) {
                             const auto & test   = info.param;
                             auto         domain = test.domain;
                             std::replace(domain.begin(), domain.end(), '.', '_');
                             return test.op + (test.op == "Gelu" ? "_" + test.approximate : "") +
                                    (domain.empty() ? "" : "_" + domain) + "_" + PrecisionName(test.precision) +
                                    (test.half_qdq ? "_F16Compute" : "") + "_" + std::to_string(test.shape[0]) + "x" +
                                    std::to_string(test.shape[1]) + "x" + std::to_string(test.shape[2]);
                         });
}  // namespace
}  // namespace spacemit::test
