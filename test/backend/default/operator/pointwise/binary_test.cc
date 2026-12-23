// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/native_kernel.h"
#include "backend/default/spine_default_capability.h"
#include "backend/default/spine_default_graph_executor.h"
#include "backend/spine_executor_factory.h"
#include "backend/tile_compiler/spine_tile_compiler_capability.h"
#include "operator_test_utils.h"
#include "pir_item_fixture.h"

#include <cmath>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>

namespace spacemit::test {
namespace {
constexpr double kLhsScale = 1.0 / 16, kRhsScale = 1.0 / 8, kOutputScale = 1.0 / 16;
constexpr int    kLhsZero = 3, kRhsZero = -5;

enum class Geometry { SameShape, RightBroadcast, LeftScalar, Multidirectional, RightScalar };

struct BinaryCase {
    std::string op;
    Precision   precision;
    Geometry    geometry;
    Dims        shape;
    bool        half_qdq{ false };
};

const char * GeometryName(Geometry geometry) {
    switch (geometry) {
        case Geometry::SameShape:
            return "SameShape";
        case Geometry::RightBroadcast:
            return "RightBroadcast";
        case Geometry::LeftScalar:
            return "LeftScalar";
        case Geometry::Multidirectional:
            return "Multidirectional";
        case Geometry::RightScalar:
            return "RightScalar";
    }
    SPINE_THROW_INVALID_ARGUMENT("invalid binary test geometry");
}

std::vector<double> BinaryInputs(const std::string & op, const Dims & shape, bool rhs) {
    std::vector<double> pattern = rhs ? std::vector<double>{ -1.5, -1, -.75, -.25, .5, .75, 1.5, 2 } :
                                        std::vector<double>{ -2, -1.5, -1, -.5, .25, .75, 1.25, 2 };
    if (op == "Pow") {
        pattern = rhs ? std::vector<double>{ -1.5, -1, -.5, .5, 1, 1.5, 2 } :
                        std::vector<double>{ .5, .75, 1, 1.25, 1.5, 1.75, 2 };
    } else if (op == "PRelu" && rhs) {
        pattern = { -.5, .125, .25, .5, .75, 1, 1.25 };
    }
    std::vector<double> values(core::ShapeSize(shape));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = pattern[(i * 3 + (rhs ? 1 : 0)) % pattern.size()];
    }
    return values;
}

// Convert one output coordinate to a source coordinate using the ONNX trailing
// broadcast rule, independently of the production stride/scheduling helpers.
size_t BroadcastIndex(size_t flat, const Dims & output, const Dims & input) {
    size_t index = 0, stride = 1;
    for (size_t axis = output.size(); axis > 0; --axis) {
        const auto coordinate = flat % static_cast<size_t>(output[axis - 1]);
        flat /= output[axis - 1];
        if (axis > output.size() - input.size()) {
            const auto extent = input[axis - 1 - (output.size() - input.size())];
            if (extent != 1) {
                index += coordinate * stride;
            }
            stride *= extent;
        }
    }
    return index;
}

double BinaryReference(const std::string & op, double lhs, double rhs) {
    if (op == "Add") {
        return lhs + rhs;
    }
    if (op == "Sub") {
        return lhs - rhs;
    }
    if (op == "Mul") {
        return lhs * rhs;
    }
    if (op == "Div") {
        return lhs / rhs;
    }
    if (op == "Pow") {
        return std::pow(lhs, rhs);
    }
    if (op == "PRelu") {
        return lhs >= 0 ? lhs : lhs * rhs;
    }
    SPINE_THROW_INVALID_ARGUMENT("missing binary test reference: {}", op);
}

class OperatorBinary : public ::testing::TestWithParam<BinaryCase> {};

TEST_P(OperatorBinary, PreservesBroadcastAndOperandOrderThroughExecutor) {
    const auto   test         = GetParam();
    const bool   quantized    = test.precision == Precision::StaticInt8;
    // Exercise asymmetric output encodings through the existing geometry matrix.
    const int    output_zero  = !quantized ? 0 : test.geometry == Geometry::SameShape ? -128 : 7;
    const auto   dtype        = StorageType(test.precision);
    const auto   real_dtype   = quantized ? (test.half_qdq ? core::dtype::kFloat16 : core::dtype::kFloat32) : dtype;
    const double lhs_scale    = test.half_qdq ? Values(MakeTensor(core::dtype::kFloat16, {}, { .1 }))[0] : kLhsScale;
    const double rhs_scale    = test.half_qdq ? Values(MakeTensor(core::dtype::kFloat16, {}, { .2 }))[0] : kRhsScale;
    const auto & output_shape = test.shape;
    Dims         lhs_shape = output_shape, rhs_shape = output_shape;
    if (test.geometry == Geometry::RightBroadcast) {
        rhs_shape = { output_shape.back() };
    }
    if (test.geometry == Geometry::LeftScalar) {
        lhs_shape = {};
    }
    if (test.geometry == Geometry::RightScalar) {
        rhs_shape = {};
    }
    if (test.geometry == Geometry::Multidirectional) {
        lhs_shape = { output_shape[0], 1, output_shape[2] };
        rhs_shape = { 1, output_shape[1], 1 };
    }
    // An initializer RHS exercises preparation ownership; the other geometries
    // keep both operands runtime-bound. PRelu never expands its data operand.
    const bool constant_rhs =
        !test.half_qdq && (test.geometry == Geometry::RightBroadcast || test.geometry == Geometry::RightScalar);
    GraphBuilder builder("binary_" + test.op);
    TensorMap    inputs, initializers;
    builder.AddInput("a", lhs_shape, dtype);
    builder.AddOutput("y", output_shape, dtype);
    auto lhs = BinaryInputs(test.op, lhs_shape, false);
    auto rhs = BinaryInputs(test.op, rhs_shape, true);
    if (quantized) {
        for (auto & value : lhs) {
            value = std::nearbyint(value / lhs_scale) + kLhsZero;
        }
        for (auto & value : rhs) {
            value = std::nearbyint(value / rhs_scale) + kRhsZero;
        }
    }
    inputs.emplace("a", MakeTensor(dtype, lhs_shape, lhs));
    lhs = Values(inputs.at("a"));
    if (constant_rhs) {
        AddInitializer(builder, initializers, "b", dtype, rhs_shape, rhs);
        rhs = Values(initializers.at("b"));
    } else {
        builder.AddInput("b", rhs_shape, dtype);
        inputs.emplace("b", MakeTensor(dtype, rhs_shape, rhs));
        rhs = Values(inputs.at("b"));
    }

    std::string lhs_name = "a", rhs_name = "b", result = "y";
    if (quantized) {
        AddInitializer(builder, initializers, "as", real_dtype, { 1 }, { lhs_scale });
        AddInitializer(builder, initializers, "az", core::dtype::kInt8, { 1 }, { kLhsZero });
        AddInitializer(builder, initializers, "bs", real_dtype, { 1 }, { rhs_scale });
        AddInitializer(builder, initializers, "bz", core::dtype::kInt8, { 1 }, { kRhsZero });
        AddInitializer(builder, initializers, "ys", real_dtype, { 1 }, { kOutputScale });
        AddInitializer(builder, initializers, "yz", core::dtype::kInt8, { 1 }, { output_zero });
        builder.AddTensor("a_real", lhs_shape, real_dtype);
        builder.AddTensor("b_real", rhs_shape, real_dtype);
        builder.AddTensor("y_real", output_shape, real_dtype);
        builder.AddNode("lhs_dq", "DequantizeLinear", { "a", "as", "az" }, { "a_real" });
        builder.AddNode("rhs_dq", "DequantizeLinear", { "b", "bs", "bz" }, { "b_real" });
        lhs_name = "a_real";
        rhs_name = "b_real";
        result   = "y_real";
        for (auto & value : lhs) {
            value = (value - kLhsZero) * lhs_scale;
        }
        for (auto & value : rhs) {
            value = (value - kRhsZero) * rhs_scale;
        }
    }
    if (test.half_qdq) {
        lhs = Values(MakeTensor(real_dtype, lhs_shape, lhs));
        rhs = Values(MakeTensor(real_dtype, rhs_shape, rhs));
    }
    builder.AddNode("binary", test.op, { lhs_name, rhs_name }, { result });
    if (quantized) {
        auto & q = builder.AddNode("output_q", "QuantizeLinear", { result, "ys", "yz" }, { "y" });
        if (test.half_qdq) {
            q.SetSinceVersion(23);
        }
    }

    std::vector<double> expected(core::ShapeSize(output_shape));
    for (size_t i = 0; i < expected.size(); ++i) {
        auto value = BinaryReference(test.op, lhs[BroadcastIndex(i, output_shape, lhs_shape)],
                                     rhs[BroadcastIndex(i, output_shape, rhs_shape)]);
        if (test.half_qdq) {
            value = Values(MakeTensor(real_dtype, {}, { value }))[0];
        }
        if (quantized) {
            auto normalized = value / kOutputScale;
            if (test.half_qdq) {
                normalized = Values(MakeTensor(real_dtype, {}, { normalized }))[0];
            }
            value = std::clamp(std::nearbyint(normalized) + output_zero, -128.0, 127.0);
        }
        expected[i] = value;
    }
    if (!quantized) {
        expected = Values(MakeTensor(dtype, output_shape, expected));
    }
    const auto output = RunGraph(builder.Build(), inputs, initializers, 3, test.half_qdq ? "binary_int8" : "");
    ASSERT_EQ(output.size(), 1u);
    const double atol = quantized ? 1.0 : test.precision == Precision::F16 ? 2e-3 : 2e-5;
    const double rtol = quantized ? 0.0 : test.precision == Precision::F16 ? 2e-3 : 2e-5;
    // Keep the existing one-code allowance for fixed-point INT8 rounding.
    ExpectTensorNear(output.at("y"), dtype, output_shape, expected, atol, rtol);
}

TEST(OperatorBinaryQdq, PreservesCancellationAndSaturationOutsideNativeScaleRange) {
    const Dims      shape{ 2, 32, 67 };
    constexpr float output_scale = 0x1p-24f;
    constexpr int   output_zero  = 7;
    GraphBuilder    builder("binary_qdq_large_ratio");
    TensorMap       inputs, initializers;
    builder.AddInput("a", shape, core::dtype::kInt8);
    builder.AddInput("b", shape, core::dtype::kInt8);
    builder.AddOutput("y", shape, core::dtype::kInt8);
    AddInitializer(builder, initializers, "as", core::dtype::kFloat32, { 1 }, { 1 });
    AddInitializer(builder, initializers, "az", core::dtype::kInt8, { 1 }, { kLhsZero });
    AddInitializer(builder, initializers, "bs", core::dtype::kFloat32, { 1 }, { 1 });
    AddInitializer(builder, initializers, "bz", core::dtype::kInt8, { 1 }, { kRhsZero });
    AddInitializer(builder, initializers, "ys", core::dtype::kFloat32, { 1 }, { output_scale });
    AddInitializer(builder, initializers, "yz", core::dtype::kInt8, { 1 }, { output_zero });
    for (const auto * name : { "a_real", "b_real", "y_real" }) {
        builder.AddTensor(name, shape, core::dtype::kFloat32);
    }
    builder.AddNode("lhs_decode", "DequantizeLinear", { "a", "as", "az" }, { "a_real" });
    builder.AddNode("rhs_decode", "DequantizeLinear", { "b", "bs", "bz" }, { "b_real" });
    builder.AddNode("add", "Add", { "a_real", "b_real" }, { "y_real" });
    builder.AddNode("encode", "QuantizeLinear", { "y_real", "ys", "yz" }, { "y" });
    const std::array<double, 6> lhs_codes{ 3, 4, 2, 127, -128, 5 };
    const std::array<double, 6> rhs_codes{ -5, -6, -4, 127, -128, -3 };
    std::vector<double>         lhs(core::ShapeSize(shape)), rhs(lhs.size()), expected(lhs.size());
    for (size_t i = 0; i < lhs.size(); ++i) {
        lhs[i]      = lhs_codes[i % lhs_codes.size()];
        rhs[i]      = rhs_codes[i % rhs_codes.size()];
        expected[i] = std::clamp(std::nearbyint((lhs[i] - kLhsZero + rhs[i] - kRhsZero) / output_scale) + output_zero,
                                 -128.0, 127.0);
    }
    inputs.emplace("a", MakeTensor(core::dtype::kInt8, shape, lhs));
    inputs.emplace("b", MakeTensor(core::dtype::kInt8, shape, rhs));
    const auto output = RunGraph(builder.Build(), inputs, initializers);
    ExpectTensorNear(output.at("y"), core::dtype::kInt8, shape, expected, 0);
}

std::vector<BinaryCase> BinaryCases() {
    std::vector<BinaryCase> cases;
    for (const auto & shape : {
             Dims{ 2, 32, 67 },
             Dims{ 4, 27, 31 }
    }) {
        for (const auto precision : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
            for (const auto * op : { "Add", "Sub", "Mul", "Div", "Pow", "PRelu" }) {
                cases.push_back({ op, precision, Geometry::SameShape, shape });
                cases.push_back({ op, precision, Geometry::RightBroadcast, shape });
                if (std::string_view(op) == "PRelu") {
                    cases.push_back({ op, precision, Geometry::RightScalar, shape });
                } else {
                    cases.push_back({ op, precision, Geometry::LeftScalar, shape });
                    cases.push_back({ op, precision, Geometry::Multidirectional, shape });
                    if (std::string_view(op) == "Sub" || std::string_view(op) == "Div" ||
                        std::string_view(op) == "Pow") {
                        cases.push_back({ op, precision, Geometry::RightScalar, shape });
                    }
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

TEST(OperatorBinaryInt64, SupportsAddSubMulDivBroadcastAndRejectsTileCompiler) {
    using namespace core::dtype;
    for (const std::string op : { "Add", "Sub", "Mul", "Div" }) {
        for (const auto geometry : { Geometry::SameShape, Geometry::RightScalar, Geometry::Multidirectional }) {
            SCOPED_TRACE(op + "_" + GeometryName(geometry));
            const Dims output_shape = { 2, 3, 4 };
            Dims       lhs_shape = output_shape, rhs_shape = output_shape;
            if (geometry == Geometry::RightScalar) {
                rhs_shape = {};
            } else if (geometry == Geometry::Multidirectional) {
                lhs_shape = { 2, 1, 4 };
                rhs_shape = { 1, 3, 1 };
            }
            GraphBuilder builder("binary_i64_" + op);
            TensorMap    inputs, initializers;
            builder.AddInput("a", lhs_shape, kInt64);
            builder.AddOutput("y", output_shape, kInt64);
            const auto make_i64 = [&](const Dims & shape, bool rhs) {
                const auto           count = core::ShapeSize(shape);
                std::vector<int64_t> vals(static_cast<size_t>(count));
                for (size_t i = 0; i < vals.size(); ++i) {
                    const int64_t raw = static_cast<int64_t>((i * 5 + (rhs ? 3 : 1)) % 13) - 6;
                    vals[i]           = (rhs && op == "Div" && raw == 0) ? 2 : raw;
                }
                Tensor t{ kInt64, shape, std::vector<uint8_t>(vals.size() * sizeof(int64_t)) };
                std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
                return std::make_pair(std::move(t), std::move(vals));
            };
            auto [lhs_t, lhs_v] = make_i64(lhs_shape, false);
            auto [rhs_t, rhs_v] = make_i64(rhs_shape, true);
            inputs.emplace("a", std::move(lhs_t));
            if (geometry == Geometry::RightScalar) {
                builder.AddInitializer("b", rhs_shape, kInt64);
                initializers.emplace("b", std::move(rhs_t));
            } else {
                builder.AddInput("b", rhs_shape, kInt64);
                inputs.emplace("b", std::move(rhs_t));
            }
            auto & node  = builder.AddNode("bin", op, { "a", "b" }, { "y" });
            auto   graph = builder.Build();
            EXPECT_TRUE(operator_impl::IsDefaultNodeSupported(node, *graph));
            EXPECT_FALSE(backend::SpineTileCompilerCapability::Support(node));

            const auto out = RunGraph(std::move(graph), inputs, initializers, 3);
            ASSERT_EQ(out.at("y").dtype, kInt64);
            ASSERT_EQ(out.at("y").shape, output_shape);
            const auto * actual = reinterpret_cast<const int64_t *>(out.at("y").bytes.data());
            const size_t total  = static_cast<size_t>(core::ShapeSize(output_shape));
            for (size_t i = 0; i < total; ++i) {
                const int64_t a        = lhs_v[BroadcastIndex(i, output_shape, lhs_shape)];
                const int64_t b        = rhs_v[BroadcastIndex(i, output_shape, rhs_shape)];
                const int64_t expected = op == "Add" ? a + b : op == "Sub" ? a - b : op == "Mul" ? a * b : a / b;
                EXPECT_EQ(actual[i], expected) << "index " << i;
            }
        }
    }
}

TEST(OperatorBinaryGlu, StandaloneSchemaAndGeometry) {
    using namespace core::dtype;
    for (const std::string op : { "SwiGLU", "GeGLU" }) {
        SCOPED_TRACE(op);
        const bool   swish   = op == "SwiGLU";
        const int    version = swish ? 28 : 29;
        GraphBuilder builder("glu_schema");
        auto &       a     = builder.AddInput("a", { 2, 7 }, kFloat32);
        auto &       b     = builder.AddInput("b", { 2, 7 }, kFloat32);
        auto &       y     = builder.AddOutput("y", { 2, 7 }, kFloat32);
        auto &       node  = builder.AddNode("glu", op, { "a", "b" }, { "y" });
        auto         graph = builder.Build();
        const auto   check = [&](bool expected_default, bool expected_tile) {
            EXPECT_EQ(operator_impl::IsDefaultNodeSupported(node, *graph), expected_default);
            EXPECT_EQ(backend::SpineTileCompilerCapability::Support(node), expected_tile);
        };
        node.SetSinceVersion(version - 1);
        check(false, false);
        node.SetSinceVersion(version);
        check(true, true);
        node.OpDomain() = "com.microsoft";
        check(false, false);
        node.OpDomain() = "ai.onnx";
        check(true, true);
        node.AddAttribute(swish ? "alpha" : "approximate", 1);
        check(false, false);
        node.Attributes().clear();
        if (swish) {
            node.AddAttribute("alpha", 0.5f);
        } else {
            node.AddAttribute("approximate", std::string("fast"));
        }
        check(false, false);
        node.Attributes().clear();
        node.AddAttribute("axis", 0);
        check(false, false);
        node.Attributes().clear();
        b.SetType(kFloat16);
        check(false, false);
        a.SetType(kInt32);
        b.SetType(kInt32);
        y.SetType(kInt32);
        check(false, false);
        a.SetType(kFloat32);
        b.SetType(kFloat32);
        y.SetType(kFloat32);
        b.SetDim({ 1, 7 });
        check(false, false);
        b.SetDim({ 2, 7 });
        a.SetDim({ -1, 7 });
        y.SetDim({ 3, 7 });
        check(false, false);
        y.SetDim({ -1, 7 });
        check(true, false);
        for (auto * tensor : { &a, &b, &y }) {
            tensor->SetDim({ 1, 2, 3, 4, 5 });
        }
        check(true, false);
    }
}

TEST(OperatorBinaryGlu, StandaloneNodesPreserveOrderAndAttributes) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const std::string mode : { "swish", "none", "tanh" }) {
            SCOPED_TRACE(mode);
            const bool   swish = mode == "swish";
            GraphBuilder builder("standalone_glu");
            builder.AddInput("a", { -1, 7 }, dtype);
            builder.AddInput("b", { -1, 7 }, dtype);
            builder.AddOutput("y", { -1, 7 }, dtype);
            auto & node = builder.AddNode("glu", swish ? "SwiGLU" : "GeGLU", { "a", "b" }, { "y" });
            node.SetSinceVersion(swish ? 28 : 29);
            if (swish) {
                node.AddAttribute("alpha", 1.f);
            } else {
                node.AddAttribute("approximate", mode);
            }
            auto graph = builder.Build();
            ASSERT_TRUE(operator_impl::IsDefaultNodeSupported(node, *graph));
            std::vector<TensorMap> batches;
            for (const auto & shape : {
                     Dims{ 2, 7 },
                     Dims{ 0, 7 },
                     Dims{ 3, 7 }
            }) {
                batches.push_back({
                    { "a", MakeTensor(dtype, shape, BinaryInputs(mode, shape, false)) },
                    { "b", MakeTensor(dtype, shape, BinaryInputs(mode, shape, true))  }
                });
            }
            const auto out = RunGraphSequence(std::move(graph), batches, {}, 2, "binary");
            ASSERT_EQ(out.size(), batches.size());
            for (size_t n = 0; n < out.size(); ++n) {
                auto       expected = Values(batches[n].at("a"));
                const auto b        = Values(batches[n].at("b"));
                for (size_t i = 0; i < b.size(); ++i) {
                    const double x    = expected[i];
                    const double gelu = mode == "tanh" ? std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)) :
                                                         std::erf(x / std::sqrt(2.0));
                    expected[i]       = b[i] * (swish ? x / (1 + std::exp(-x)) : 0.5 * x * (1 + gelu));
                }
                const double tol = dtype == core::dtype::kFloat16 ? 2e-3 : 1e-5;
                ExpectTensorNear(out[n].at("y"), dtype, batches[n].at("a").shape, expected, tol, tol);
            }
        }
    }
}

TEST(OperatorBinaryGlu, DynamicInputsNeverBroadcast) {
    GraphBuilder builder("dynamic_glu");
    builder.AddInput("a", { -1, 7 }, core::dtype::kFloat32);
    builder.AddInput("b", { -1, 7 }, core::dtype::kFloat32);
    builder.AddOutput("y", { -1, 7 }, core::dtype::kFloat32);
    builder.AddNode("glu", "SwiGLU", { "a", "b" }, { "y" }).SetSinceVersion(28);
    const auto                   a = MakeTensor(core::dtype::kFloat32, { 2, 7 }, std::vector<double>(14, 1.));
    const auto                   b = MakeTensor(core::dtype::kFloat32, { 1, 7 }, std::vector<double>(7, 1.));
    const std::vector<TensorMap> batches{
        { { "a", a }, { "b", a } },
        { { "a", a }, { "b", b } }
    };
    try {
        RunGraphSequence(builder.Build(), batches, {}, 2, "binary");
        FAIL() << "SwiGLU broadcast the second input on re-dispatch";
    } catch (const std::runtime_error & e) {
        EXPECT_NE(std::string(e.what()).find("requires identical input shapes"), std::string::npos) << e.what();
    }
}

TEST(OperatorBinaryGeGLU, SliceSplitGeGLUDynamicStridedAndRejectsBroadcast) {
    constexpr double kInvSqrt2    = 0.70710678118654752440;
    constexpr double kSqrt2OverPi = 0.79788456080286535588;
    constexpr double kGeluCoefA   = 0.044715;
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const std::string approx : { "none", "tanh" }) {
            for (bool gelu_on_rhs : { false, true }) {
                SCOPED_TRACE(std::string(dtype == core::dtype::kFloat16 ? "f16_" : "f32_") + approx +
                             (gelu_on_rhs ? "_rhs" : "_lhs"));
                constexpr int64_t width = 64, half = 32;
                auto              make_case = [&]() {
                    GraphBuilder builder("default_slice_geglu");
                    TensorMap    initializers;
                    builder.AddInput("x", { -1, -1, width }, dtype);
                    builder.AddTensor("gate", { -1, -1, half }, dtype);
                    builder.AddTensor("act", { -1, -1, half }, dtype);
                    builder.AddTensor("g", { -1, -1, half }, dtype);
                    builder.AddOutput("y", { -1, -1, half }, dtype);
                    AddInitializer(builder, initializers, "st0", core::dtype::kInt64, { 1 }, { half });
                    AddInitializer(builder, initializers, "en0", core::dtype::kInt64, { 1 }, { width });
                    AddInitializer(builder, initializers, "st1", core::dtype::kInt64, { 1 }, { 0 });
                    AddInitializer(builder, initializers, "en1", core::dtype::kInt64, { 1 }, { half });
                    AddInitializer(builder, initializers, "ax", core::dtype::kInt64, { 1 }, { 2 });
                    AddInitializer(builder, initializers, "sp", core::dtype::kInt64, { 1 }, { 1 });
                    builder.AddNode("s0", "Slice", { "x", "st0", "en0", "ax", "sp" }, { "gate" });
                    builder.AddNode("s1", "Slice", { "x", "st1", "en1", "ax", "sp" }, { "act" });
                    auto & gelu = builder.AddNode("gelu", "Gelu", { "act" }, { "g" });
                    gelu.AddAttribute("approximate", approx);
                    builder.AddNode(
                        "mul", "Mul",
                        gelu_on_rhs ? std::vector<std::string>{ "gate", "g" } : std::vector<std::string>{ "g", "gate" },
                        { "y" });
                    return std::make_pair(builder.Build(), std::move(initializers));
                };

                // Verify SliceToSplit + GeGLUFusion actually fired in Default's compiled program.
                {
                    auto [probe_graph, probe_inits] = make_case();
                    for (const auto & [name, tensor] : probe_inits) {
                        auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
                        data->set_name(name);
                        data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
                        for (auto d : tensor.shape) {
                            data->add_dims(d);
                        }
                        data->set_raw_data(tensor.bytes.data(), tensor.bytes.size());
                        probe_graph->AddInitializerData(std::move(data), true);
                    }
                    backend::SpineExecutorConfiguration cfg;
                    cfg.kind                = backend::SpineImplBackendKind::kDefaultImpl;
                    cfg.runtime.num_threads = 2;
                    auto exec_owner         = backend::CreateSpineGraphExecutor(std::move(probe_graph), cfg);
                    exec_owner->Compile();
                    const auto * exec = static_cast<const operator_impl::SpineDefaultGraphExecutor *>(exec_owner.get());
                    const std::string dump = exec->DumpProgram();
                    EXPECT_NE(dump.find("pd_op.split"), std::string::npos) << dump;
                    EXPECT_NE(dump.find("pd_op.geglu"), std::string::npos) << dump;
                    EXPECT_EQ(dump.find("pd_op.slice"), std::string::npos) << dump;
                    EXPECT_EQ(dump.find("pd_op.gelu"), std::string::npos) << dump;
                }

                // Cover dynamic re-dispatch, zero-element batch {0, 5, width}, and
                // repeat shape cache hit.
                auto [run_graph, initializers] = make_case();
                const std::vector<Dims> shapes = {
                    { 2, 5, width },
                    { 3, 7, width },
                    { 0, 5, width },
                    { 2, 5, width }
                };
                std::vector<TensorMap>           batches;
                std::vector<std::vector<double>> expected_batches;
                for (size_t b = 0; b < shapes.size(); ++b) {
                    const auto &        sh = shapes[b];
                    const int64_t       n  = core::ShapeSize(sh);
                    std::vector<double> raw(static_cast<size_t>(n));
                    for (int64_t i = 0; i < n; ++i) {
                        raw[static_cast<size_t>(i)] = -3.0 + static_cast<double>((i * 11 + b * 7) % 61) * 0.1;
                    }
                    Tensor              in_tensor = MakeTensor(dtype, sh, raw);
                    const auto          vals      = Values(in_tensor);
                    const int64_t       rows      = sh[0] * sh[1];
                    std::vector<double> exp(static_cast<size_t>(rows * half));
                    for (int64_t r = 0; r < rows; ++r) {
                        for (int64_t c = 0; c < half; ++c) {
                            const double xv = vals[static_cast<size_t>(r * width + c)];
                            const double gv = vals[static_cast<size_t>(r * width + half + c)];
                            const double gu =
                                approx == "none" ?
                                    0.5 * xv * (1.0 + std::erf(xv * kInvSqrt2)) :
                                    0.5 * xv * (1.0 + std::tanh(kSqrt2OverPi * (xv + kGeluCoefA * xv * xv * xv)));
                            exp[static_cast<size_t>(r * half + c)] = gu * gv;
                        }
                    }
                    expected_batches.push_back(Values(MakeTensor(dtype, { sh[0], sh[1], half }, exp)));
                    batches.push_back({
                        { "x", std::move(in_tensor) }
                    });
                }

                const auto outputs = RunGraphSequence(std::move(run_graph), batches, initializers, 3, "binary");
                ASSERT_EQ(outputs.size(), shapes.size());
                const double atol = dtype == core::dtype::kFloat16 ? 2e-3 : 1e-5;
                const double rtol = dtype == core::dtype::kFloat16 ? 2e-3 : 1e-5;
                for (size_t b = 0; b < shapes.size(); ++b) {
                    ExpectTensorNear(outputs[b].at("y"), dtype, { shapes[b][0], shapes[b][1], half },
                                     expected_batches[b], atol, rtol);
                }
            }
        }
    }

    // Narrow-width (half=4) strided Split->GeGLU exercises PointwiseTcmStaging.
    {
        constexpr int64_t width = 8, half = 4;
        GraphBuilder      builder("default_narrow_tcm_geglu");
        TensorMap         initializers;
        builder.AddInput("x", { 4, 6, width }, core::dtype::kFloat16);
        builder.AddTensor("gate", { 4, 6, half }, core::dtype::kFloat16);
        builder.AddTensor("act", { 4, 6, half }, core::dtype::kFloat16);
        builder.AddTensor("g", { 4, 6, half }, core::dtype::kFloat16);
        builder.AddOutput("y", { 4, 6, half }, core::dtype::kFloat16);
        AddInitializer(builder, initializers, "st0", core::dtype::kInt64, { 1 }, { half });
        AddInitializer(builder, initializers, "en0", core::dtype::kInt64, { 1 }, { width });
        AddInitializer(builder, initializers, "st1", core::dtype::kInt64, { 1 }, { 0 });
        AddInitializer(builder, initializers, "en1", core::dtype::kInt64, { 1 }, { half });
        AddInitializer(builder, initializers, "ax", core::dtype::kInt64, { 1 }, { 2 });
        AddInitializer(builder, initializers, "sp", core::dtype::kInt64, { 1 }, { 1 });
        builder.AddNode("s0", "Slice", { "x", "st0", "en0", "ax", "sp" }, { "gate" });
        builder.AddNode("s1", "Slice", { "x", "st1", "en1", "ax", "sp" }, { "act" });
        builder.AddNode("gelu", "Gelu", { "act" }, { "g" }).AddAttribute("approximate", std::string("none"));
        builder.AddNode("mul", "Mul", { "g", "gate" }, { "y" });
        std::vector<double> raw(4 * 6 * width);
        for (size_t i = 0; i < raw.size(); ++i) {
            raw[i] = -2.0 + static_cast<double>(i % 41) * 0.1;
        }
        Tensor              in_t = MakeTensor(core::dtype::kFloat16, { 4, 6, width }, raw);
        const auto          vals = Values(in_t);
        std::vector<double> exp(4 * 6 * half);
        for (int64_t r = 0; r < 24; ++r) {
            for (int64_t c = 0; c < half; ++c) {
                const double xv                        = vals[static_cast<size_t>(r * width + c)];
                const double gv                        = vals[static_cast<size_t>(r * width + half + c)];
                exp[static_cast<size_t>(r * half + c)] = 0.5 * xv * (1.0 + std::erf(xv * kInvSqrt2)) * gv;
            }
        }
        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "x", std::move(in_t) }
        },
                                  initializers, 2, "binary");
        ExpectTensorNear(out.at("y"), core::dtype::kFloat16, { 4, 6, half },
                         Values(MakeTensor(core::dtype::kFloat16, { 4, 6, half }, exp)), 2e-3, 2e-3);
    }

    // Direct PIR pd_op.geglu must reject broadcasted, invalid dtype, invalid
    // approximate, rank-mismatched, and quantized forms.
    PirItems               items;
    std::vector<float>     x_buf(2 * 4 * 8, 1.0f), g_buf(2 * 1 * 8, 1.0f), y_buf(2 * 4 * 8, 0.0f);
    std::array<int64_t, 3> x_shape{ 2, 4, 8 }, g_shape{ 2, 1, 8 };
    std::array<int64_t, 2> r2_shape{ 4, 8 };
    auto                   x_t  = core::MakeTensor(x_buf.data(), core::dtype::kFloat32, 3, x_shape.data());
    auto                   g_t  = core::MakeTensor(g_buf.data(), core::dtype::kFloat32, 3, g_shape.data());
    auto                   y_t  = core::MakeTensor(y_buf.data(), core::dtype::kFloat32, 3, x_shape.data());
    auto                   r2_t = core::MakeTensor(x_buf.data(), core::dtype::kFloat32, 2, r2_shape.data());
    EXPECT_THROW(
        items.Wire("pd_op.geglu", { &x_t, &g_t }, { &y_t })->KernelDispatch(operator_impl::NativeKernelOptions{}),
        std::invalid_argument);
    EXPECT_THROW(
        items.Wire("pd_op.geglu", { &x_t, &r2_t }, { &y_t })->KernelDispatch(operator_impl::NativeKernelOptions{}),
        std::invalid_argument);
    EXPECT_THROW(items
                     .Wire("pd_op.geglu",
                           {
                               &x_t, &x_t
    },
                           { &y_t }, {}, { { "approximate", items.builder.str_attr("bad") } })
                     ->KernelDispatch(operator_impl::NativeKernelOptions{}),
                 std::invalid_argument);
    EXPECT_THROW(items
                     .Wire("pd_op.geglu",
                           {
                               &x_t, &x_t
    },
                           { &y_t }, {}, { { "approximate", items.builder.bool_attr(true) } })
                     ->KernelDispatch(operator_impl::NativeKernelOptions{}),
                 std::invalid_argument);
    EXPECT_THROW(items
                     .Wire("pd_op.geglu",
                           {
                               &x_t, &x_t
    },
                           { &y_t }, {}, { { "approximate", items.builder.bool_attr(false) } })
                     ->KernelDispatch(operator_impl::NativeKernelOptions{}),
                 std::invalid_argument);
    EXPECT_THROW(items
                     .Wire("pd_op.geglu",
                           {
                               &x_t, &x_t
    },
                           { &y_t }, {}, { { "precision", items.builder.str_attr("int8") } })
                     ->KernelDispatch(operator_impl::NativeKernelOptions{}),
                 std::invalid_argument);
    std::vector<int32_t> i32_buf(2 * 4 * 8, 1);
    auto                 i32_t = core::MakeTensor(i32_buf.data(), core::dtype::kInt32, 3, x_shape.data());
    EXPECT_THROW(
        items.Wire("pd_op.geglu", { &i32_t, &i32_t }, { &i32_t })->KernelDispatch(operator_impl::NativeKernelOptions{}),
        std::invalid_argument);
}

TEST(OperatorBinarySwiGLU, SliceSplitSwiGLUDynamicStridedAndRejectsBroadcast) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (bool swish_on_rhs : { false, true }) {
            SCOPED_TRACE(std::string(dtype == core::dtype::kFloat16 ? "f16" : "f32") +
                         (swish_on_rhs ? "_rhs" : "_lhs"));
            constexpr int64_t width = 64, half = 32;
            auto              make_case = [&]() {
                GraphBuilder builder("default_slice_swiglu");
                TensorMap    initializers;
                builder.AddInput("x", { -1, -1, width }, dtype);
                builder.AddTensor("gate", { -1, -1, half }, dtype);
                builder.AddTensor("act", { -1, -1, half }, dtype);
                builder.AddTensor("sig", { -1, -1, half }, dtype);
                builder.AddTensor("sw", { -1, -1, half }, dtype);
                builder.AddOutput("y", { -1, -1, half }, dtype);
                AddInitializer(builder, initializers, "st0", core::dtype::kInt64, { 1 }, { half });
                AddInitializer(builder, initializers, "en0", core::dtype::kInt64, { 1 }, { width });
                AddInitializer(builder, initializers, "st1", core::dtype::kInt64, { 1 }, { 0 });
                AddInitializer(builder, initializers, "en1", core::dtype::kInt64, { 1 }, { half });
                AddInitializer(builder, initializers, "ax", core::dtype::kInt64, { 1 }, { 2 });
                AddInitializer(builder, initializers, "sp", core::dtype::kInt64, { 1 }, { 1 });
                builder.AddNode("s0", "Slice", { "x", "st0", "en0", "ax", "sp" }, { "gate" });
                builder.AddNode("s1", "Slice", { "x", "st1", "en1", "ax", "sp" }, { "act" });
                builder.AddNode("sigmoid", "Sigmoid", { "act" }, { "sig" });
                builder.AddNode("swish_mul", "Mul", { "act", "sig" }, { "sw" });
                builder.AddNode(
                    "mul", "Mul",
                    swish_on_rhs ? std::vector<std::string>{ "gate", "sw" } : std::vector<std::string>{ "sw", "gate" },
                    { "y" });
                return std::make_pair(builder.Build(), std::move(initializers));
            };

            // Verify Swish + SliceToSplit + SwiGLUFusion all fired in Default's compiled program.
            {
                auto [probe_graph, probe_inits] = make_case();
                for (const auto & [name, tensor] : probe_inits) {
                    auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
                    data->set_name(name);
                    data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
                    for (auto d : tensor.shape) {
                        data->add_dims(d);
                    }
                    data->set_raw_data(tensor.bytes.data(), tensor.bytes.size());
                    probe_graph->AddInitializerData(std::move(data), true);
                }
                backend::SpineExecutorConfiguration cfg;
                cfg.kind                = backend::SpineImplBackendKind::kDefaultImpl;
                cfg.runtime.num_threads = 2;
                auto exec_owner         = backend::CreateSpineGraphExecutor(std::move(probe_graph), cfg);
                exec_owner->Compile();
                const auto * exec = static_cast<const operator_impl::SpineDefaultGraphExecutor *>(exec_owner.get());
                const std::string dump = exec->DumpProgram();
                EXPECT_NE(dump.find("pd_op.split"), std::string::npos) << dump;
                EXPECT_NE(dump.find("pd_op.swiglu"), std::string::npos) << dump;
                EXPECT_EQ(dump.find("pd_op.slice"), std::string::npos) << dump;
                EXPECT_EQ(dump.find("pd_op.sigmoid"), std::string::npos) << dump;
                EXPECT_EQ(dump.find("pd_op.swish"), std::string::npos) << dump;
            }

            auto [run_graph, initializers] = make_case();
            const std::vector<Dims> shapes = {
                { 2, 5, width },
                { 3, 7, width },
                { 0, 5, width },
                { 2, 5, width }
            };
            std::vector<TensorMap>           batches;
            std::vector<std::vector<double>> expected_batches;
            for (size_t b = 0; b < shapes.size(); ++b) {
                const auto &        sh = shapes[b];
                const int64_t       n  = core::ShapeSize(sh);
                std::vector<double> raw(static_cast<size_t>(n));
                for (int64_t i = 0; i < n; ++i) {
                    raw[static_cast<size_t>(i)] = -3.0 + static_cast<double>((i * 11 + b * 7) % 61) * 0.1;
                }
                Tensor              in_tensor = MakeTensor(dtype, sh, raw);
                const auto          vals      = Values(in_tensor);
                const int64_t       rows      = sh[0] * sh[1];
                std::vector<double> exp(static_cast<size_t>(rows * half));
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t c = 0; c < half; ++c) {
                        const double xv                        = vals[static_cast<size_t>(r * width + c)];
                        const double gv                        = vals[static_cast<size_t>(r * width + half + c)];
                        const double sw                        = xv / (1.0 + std::exp(-xv));
                        exp[static_cast<size_t>(r * half + c)] = sw * gv;
                    }
                }
                expected_batches.push_back(Values(MakeTensor(dtype, { sh[0], sh[1], half }, exp)));
                batches.push_back({
                    { "x", std::move(in_tensor) }
                });
            }

            const auto outputs = RunGraphSequence(std::move(run_graph), batches, initializers, 3, "binary");
            ASSERT_EQ(outputs.size(), shapes.size());
            const double atol = dtype == core::dtype::kFloat16 ? 2e-3 : 1e-5;
            const double rtol = dtype == core::dtype::kFloat16 ? 2e-3 : 1e-5;
            for (size_t b = 0; b < shapes.size(); ++b) {
                ExpectTensorNear(outputs[b].at("y"), dtype, { shapes[b][0], shapes[b][1], half }, expected_batches[b],
                                 atol, rtol);
            }
        }
    }

    // Narrow-width (half=4) strided Split->SwiGLU exercises PointwiseTcmStaging.
    {
        constexpr int64_t width = 8, half = 4;
        GraphBuilder      builder("default_narrow_tcm_swiglu");
        TensorMap         initializers;
        builder.AddInput("x", { 4, 6, width }, core::dtype::kFloat16);
        builder.AddTensor("gate", { 4, 6, half }, core::dtype::kFloat16);
        builder.AddTensor("act", { 4, 6, half }, core::dtype::kFloat16);
        builder.AddTensor("sig", { 4, 6, half }, core::dtype::kFloat16);
        builder.AddTensor("sw", { 4, 6, half }, core::dtype::kFloat16);
        builder.AddOutput("y", { 4, 6, half }, core::dtype::kFloat16);
        AddInitializer(builder, initializers, "st0", core::dtype::kInt64, { 1 }, { half });
        AddInitializer(builder, initializers, "en0", core::dtype::kInt64, { 1 }, { width });
        AddInitializer(builder, initializers, "st1", core::dtype::kInt64, { 1 }, { 0 });
        AddInitializer(builder, initializers, "en1", core::dtype::kInt64, { 1 }, { half });
        AddInitializer(builder, initializers, "ax", core::dtype::kInt64, { 1 }, { 2 });
        AddInitializer(builder, initializers, "sp", core::dtype::kInt64, { 1 }, { 1 });
        builder.AddNode("s0", "Slice", { "x", "st0", "en0", "ax", "sp" }, { "gate" });
        builder.AddNode("s1", "Slice", { "x", "st1", "en1", "ax", "sp" }, { "act" });
        builder.AddNode("sigmoid", "Sigmoid", { "act" }, { "sig" });
        builder.AddNode("swish_mul", "Mul", { "act", "sig" }, { "sw" });
        builder.AddNode("mul", "Mul", { "sw", "gate" }, { "y" });
        std::vector<double> raw(4 * 6 * width);
        for (size_t i = 0; i < raw.size(); ++i) {
            raw[i] = -2.0 + static_cast<double>(i % 41) * 0.1;
        }
        Tensor              in_t = MakeTensor(core::dtype::kFloat16, { 4, 6, width }, raw);
        const auto          vals = Values(in_t);
        std::vector<double> exp(4 * 6 * half);
        for (int64_t r = 0; r < 24; ++r) {
            for (int64_t c = 0; c < half; ++c) {
                const double xv                        = vals[static_cast<size_t>(r * width + c)];
                const double gv                        = vals[static_cast<size_t>(r * width + half + c)];
                exp[static_cast<size_t>(r * half + c)] = (xv / (1.0 + std::exp(-xv))) * gv;
            }
        }
        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "x", std::move(in_t) }
        },
                                  initializers, 2, "binary");
        ExpectTensorNear(out.at("y"), core::dtype::kFloat16, { 4, 6, half },
                         Values(MakeTensor(core::dtype::kFloat16, { 4, 6, half }, exp)), 2e-3, 2e-3);
    }

    // Imported ONNX Swish node (SpineGraphImporter publishes beta=1.0f) + Mul
    // must fuse into pd_op.swiglu and match reference numerically on Default.
    {
        auto make_swish_graph = []() {
            GraphBuilder builder("default_imported_swish_swiglu");
            builder.AddInput("x", { 2, 4, 16 }, core::dtype::kFloat16);
            builder.AddInput("gate", { 2, 4, 16 }, core::dtype::kFloat16);
            builder.AddTensor("sw", { 2, 4, 16 }, core::dtype::kFloat16);
            builder.AddOutput("y", { 2, 4, 16 }, core::dtype::kFloat16);
            builder.AddNode("swish", "Swish", { "x" }, { "sw" });
            builder.AddNode("mul", "Mul", { "sw", "gate" }, { "y" });
            return builder.Build();
        };
        backend::SpineExecutorConfiguration cfg;
        cfg.kind                = backend::SpineImplBackendKind::kDefaultImpl;
        cfg.runtime.num_threads = 2;
        auto exec_owner         = backend::CreateSpineGraphExecutor(make_swish_graph(), cfg);
        exec_owner->Compile();
        const auto *      exec = static_cast<const operator_impl::SpineDefaultGraphExecutor *>(exec_owner.get());
        const std::string dump = exec->DumpProgram();
        EXPECT_NE(dump.find("pd_op.swiglu"), std::string::npos) << dump;
        EXPECT_EQ(dump.find("pd_op.swish"), std::string::npos) << dump;

        std::vector<double> xraw(2 * 4 * 16), graw(2 * 4 * 16);
        for (size_t i = 0; i < xraw.size(); ++i) {
            xraw[i] = -2.5 + static_cast<double>((i * 7) % 51) * 0.1;
            graw[i] = -1.5 + static_cast<double>((i * 5) % 31) * 0.1;
        }
        Tensor              xt = MakeTensor(core::dtype::kFloat16, { 2, 4, 16 }, xraw);
        Tensor              gt = MakeTensor(core::dtype::kFloat16, { 2, 4, 16 }, graw);
        const auto          xv = Values(xt), gv = Values(gt);
        std::vector<double> exp(xv.size());
        for (size_t i = 0; i < xv.size(); ++i) {
            exp[i] = (xv[i] / (1.0 + std::exp(-xv[i]))) * gv[i];
        }
        const auto out = RunGraph(make_swish_graph(),
                                  {
                                      { "x",    std::move(xt) },
                                      { "gate", std::move(gt) }
        },
                                  {}, 2, "binary");
        ExpectTensorNear(out.at("y"), core::dtype::kFloat16, { 2, 4, 16 },
                         Values(MakeTensor(core::dtype::kFloat16, { 2, 4, 16 }, exp)), 2e-3, 2e-3);
    }

    // Direct PIR pd_op.swiglu must reject broadcasted, rank-mismatched,
    // quantized, and non-FP32/FP16 forms.
    PirItems               items;
    std::vector<float>     x_buf(2 * 4 * 8, 1.0f), g_buf(2 * 1 * 8, 1.0f), y_buf(2 * 4 * 8, 0.0f);
    std::array<int64_t, 3> x_shape{ 2, 4, 8 }, g_shape{ 2, 1, 8 };
    std::array<int64_t, 2> r2_shape{ 4, 8 };
    auto                   x_t  = core::MakeTensor(x_buf.data(), core::dtype::kFloat32, 3, x_shape.data());
    auto                   g_t  = core::MakeTensor(g_buf.data(), core::dtype::kFloat32, 3, g_shape.data());
    auto                   y_t  = core::MakeTensor(y_buf.data(), core::dtype::kFloat32, 3, x_shape.data());
    auto                   r2_t = core::MakeTensor(x_buf.data(), core::dtype::kFloat32, 2, r2_shape.data());
    EXPECT_THROW(
        items.Wire("pd_op.swiglu", { &x_t, &g_t }, { &y_t })->KernelDispatch(operator_impl::NativeKernelOptions{}),
        std::invalid_argument);
    EXPECT_THROW(
        items.Wire("pd_op.swiglu", { &x_t, &r2_t }, { &y_t })->KernelDispatch(operator_impl::NativeKernelOptions{}),
        std::invalid_argument);
    EXPECT_THROW(items
                     .Wire("pd_op.swiglu",
                           {
                               &x_t, &x_t
    },
                           { &y_t }, {}, { { "precision", items.builder.str_attr("int8") } })
                     ->KernelDispatch(operator_impl::NativeKernelOptions{}),
                 std::invalid_argument);
    std::vector<int32_t> i32_buf(2 * 4 * 8, 1);
    auto                 i32_t = core::MakeTensor(i32_buf.data(), core::dtype::kInt32, 3, x_shape.data());
    EXPECT_THROW(items.Wire("pd_op.swiglu", { &i32_t, &i32_t }, { &i32_t })
                     ->KernelDispatch(operator_impl::NativeKernelOptions{}),
                 std::invalid_argument);
}

TEST(OperatorMod, ExecutesIntegerFloorTruncFloatAndQdqAndEdges) {
    auto run_int_mod = [&]<typename T>(DType dtype, const std::vector<T> & lhs, const std::vector<T> & rhs, int fmod) {
        const Dims lhs_shape{ 2, 4 };
        const Dims rhs_shape{ 1, 4 };
        Tensor     a{ dtype, lhs_shape, std::vector<uint8_t>(lhs.size() * sizeof(T)) };
        Tensor     b{ dtype, rhs_shape, std::vector<uint8_t>(rhs.size() * sizeof(T)) };
        std::memcpy(a.bytes.data(), lhs.data(), a.bytes.size());
        std::memcpy(b.bytes.data(), rhs.data(), b.bytes.size());

        GraphBuilder builder("mod_int");
        builder.AddInput("a", lhs_shape, dtype);
        builder.AddInput("b", rhs_shape, dtype);
        builder.AddOutput("y", lhs_shape, dtype);
        auto & node = builder.AddNode("mod", "Mod", { "a", "b" }, { "y" });
        node.SetSinceVersion(13);
        node.AddAttribute("fmod", fmod);

        const auto     out = RunGraph(builder.Build(),
                                      {
                                      { "a", a },
                                      { "b", b }
        },
                                      {}, 3, "binary");
        std::vector<T> got(lhs.size());
        std::memcpy(got.data(), out.at("y").bytes.data(), out.at("y").bytes.size());
        for (size_t i = 0; i < lhs.size(); ++i) {
            const T x = lhs[i];
            const T y = rhs[i % 4];
            T       ref{};
            if constexpr (std::is_signed_v<T>) {
                if (x == std::numeric_limits<T>::min() && y == T(-1)) {
                    ref = T(0);
                } else {
                    const T rem = static_cast<T>(x % y);
                    if (fmod == 0 && rem != T(0) && ((rem < T(0)) != (y < T(0)))) {
                        ref = static_cast<T>(rem + y);
                    } else {
                        ref = rem;
                    }
                }
            } else {
                ref = static_cast<T>(x % y);
            }
            EXPECT_EQ(got[i], ref) << "fmod=" << fmod << " i=" << i;
        }
    };

    for (int fmod : { 0, 1 }) {
        run_int_mod.template operator()<int8_t>(core::dtype::kInt8, { -128, -7, -7, 7, 7, 0, 127, -1 },
                                                { -1, 3, -3, -3 }, fmod);
        run_int_mod.template operator()<uint8_t>(core::dtype::kUInt8, { 0, 7, 17, 255, 128, 13, 99, 250 },
                                                 { 3, 5, 7, 11 }, fmod);
        run_int_mod.template operator()<int16_t>(core::dtype::kInt16, { -32768, -7, -7, 7, 7, 0, 32767, -1 },
                                                 { -1, 3, -3, -3 }, fmod);
        run_int_mod.template operator()<uint16_t>(core::dtype::kUInt16, { 0, 7, 17, 65535, 32768, 13, 99, 50000 },
                                                  { 3, 5, 7, 11 }, fmod);
        run_int_mod.template operator()<int32_t>(core::dtype::kInt32, { INT32_MIN, -7, -7, 7, 7, 0, INT32_MAX, -1 },
                                                 { -1, 3, -3, -3 }, fmod);
        run_int_mod.template operator()<uint32_t>(
            core::dtype::kUInt32, { 0u, 7u, 17u, UINT32_MAX, 1u << 31, 13u, 99u, 50000u }, { 3u, 5u, 7u, 11u }, fmod);
        run_int_mod.template operator()<int64_t>(core::dtype::kInt64, { INT64_MIN, -7, -7, 7, 7, 0, INT64_MAX, -1 },
                                                 { -1, 3, -3, -3 }, fmod);
        run_int_mod.template operator()<uint64_t>(core::dtype::kUInt64,
                                                  { 0ull, 7ull, 17ull, UINT64_MAX, 1ull << 62, 13ull, 99ull, 50000ull },
                                                  { 3ull, 5ull, 7ull, 11ull }, fmod);
    }

    // Integer zero divisor throws invalid_argument.
    {
        GraphBuilder builder("mod_zero");
        builder.AddInput("a", { 4 }, core::dtype::kInt32);
        builder.AddInput("b", { 4 }, core::dtype::kInt32);
        builder.AddOutput("y", { 4 }, core::dtype::kInt32);
        builder.AddNode("mod", "Mod", { "a", "b" }, { "y" }).SetSinceVersion(13);
        EXPECT_THROW(RunGraph(builder.Build(),
                              {
                                  { "a", MakeTensor(core::dtype::kInt32, { 4 }, { 1, 2, 3, 4 }) },
                                  { "b", MakeTensor(core::dtype::kInt32, { 4 }, { 2, 0, 2, 2 }) }
        },
                              {}, 1),
                     std::exception);
    }

    // Floating Mod(fmod=1) on F32 and F16 with non-commutative broadcast.
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        const Dims   a_shape{ 2, 1, 3 }, b_shape{ 1, 2, 3 }, out_shape{ 2, 2, 3 };
        GraphBuilder builder("mod_float");
        builder.AddInput("a", a_shape, dtype);
        builder.AddInput("b", b_shape, dtype);
        builder.AddOutput("y", out_shape, dtype);
        auto & node = builder.AddNode("mod", "Mod", { "a", "b" }, { "y" });
        node.SetSinceVersion(13);
        node.AddAttribute("fmod", 1);

        const std::vector<double> av{ -5.5, -2.25, 7.5, 4.25, -3.5, 0.0 };
        const std::vector<double> bv{ 2.0, -1.5, 2.5, -2.0, 1.5, -2.5 };
        const auto                at  = MakeTensor(dtype, a_shape, av);
        const auto                bt  = MakeTensor(dtype, b_shape, bv);
        const auto                avs = Values(at), bvs = Values(bt);
        const auto                out = RunGraph(builder.Build(),
                                                 {
                                      { "a", at },
                                      { "b", bt }
        },
                                                 {}, 3, "binary");
        std::vector<double>       expected;
        for (size_t i = 0; i < 2; ++i) {
            for (size_t j = 0; j < 2; ++j) {
                for (size_t k = 0; k < 3; ++k) {
                    expected.push_back(std::fmod(avs[i * 3 + k], bvs[j * 3 + k]));
                }
            }
        }
        ExpectTensorNear(out.at("y"), dtype, out_shape, expected, dtype == core::dtype::kFloat16 ? 2e-3 : 1e-5);
    }

    // Floating Mod(fmod=1) fuses Default QDQ (DQ -> Mod(fmod=1) -> Q -> binary_int8).
    {
        const Dims   shape{ 2, 8 };
        GraphBuilder builder("mod_qdq");
        TensorMap    inits;
        builder.AddInput("a", shape, core::dtype::kInt8);
        builder.AddInput("b", shape, core::dtype::kInt8);
        builder.AddTensor("af", shape, core::dtype::kFloat32);
        builder.AddTensor("bf", shape, core::dtype::kFloat32);
        builder.AddTensor("yf", shape, core::dtype::kFloat32);
        builder.AddOutput("y", shape, core::dtype::kInt8);
        AddInitializer(builder, inits, "as", core::dtype::kFloat32, {}, { 0.25 });
        AddInitializer(builder, inits, "az", core::dtype::kInt8, {}, { 0 });
        AddInitializer(builder, inits, "bs", core::dtype::kFloat32, {}, { 0.25 });
        AddInitializer(builder, inits, "bz", core::dtype::kInt8, {}, { 0 });
        AddInitializer(builder, inits, "ys", core::dtype::kFloat32, {}, { 0.125 });
        AddInitializer(builder, inits, "yz", core::dtype::kInt8, {}, { 5 });
        builder.AddNode("dqa", "DequantizeLinear", { "a", "as", "az" }, { "af" });
        builder.AddNode("dqb", "DequantizeLinear", { "b", "bs", "bz" }, { "bf" });
        auto & mod = builder.AddNode("mod", "Mod", { "af", "bf" }, { "yf" });
        mod.SetSinceVersion(13);
        mod.AddAttribute("fmod", 1);
        builder.AddNode("qy", "QuantizeLinear", { "yf", "ys", "yz" }, { "y" });

        std::vector<double> aq(16), bq(16), expected(16);
        for (int i = 0; i < 16; ++i) {
            aq[i]          = static_cast<double>((i - 8) * 3);
            bq[i]          = static_cast<double>((i % 2 == 0 ? 1 : -1) * (4 + (i % 5)));
            const double r = std::fmod(aq[i] * 0.25, bq[i] * 0.25);
            expected[i]    = std::clamp(std::nearbyint(r / 0.125) + 5.0, -128.0, 127.0);
        }
        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "a", MakeTensor(core::dtype::kInt8, shape, aq) },
                                      { "b", MakeTensor(core::dtype::kInt8, shape, bq) }
        },
                                  inits, 2, "binary_int8");
        ExpectTensorNear(out.at("y"), core::dtype::kInt8, shape, expected, 1.0);
    }

    // Capability rejection checks
    auto cap_mod = [](DType dtype, int fmod, int opset) {
        GraphBuilder b("cap_mod");
        b.AddInput("a", { 2, 4 }, dtype);
        b.AddInput("b", { 2, 4 }, dtype);
        b.AddOutput("y", { 2, 4 }, dtype);
        auto & n = b.AddNode("m", "Mod", { "a", "b" }, { "y" });
        n.SetSinceVersion(opset);
        n.AddAttribute("fmod", fmod);
        auto g = b.Build();
        return operator_impl::IsDefaultNodeSupported(*g->GetSpineNodes().front(), *g);
    };
    EXPECT_TRUE(cap_mod(core::dtype::kInt32, 0, 10));
    EXPECT_TRUE(cap_mod(core::dtype::kFloat32, 1, 13));
    EXPECT_FALSE(cap_mod(core::dtype::kFloat32, 0, 13));
    EXPECT_FALSE(cap_mod(core::dtype::kFloat16, 0, 13));
    EXPECT_FALSE(cap_mod(core::dtype::kFloat64, 1, 13));
    EXPECT_FALSE(cap_mod(core::dtype::kBool, 0, 13));
    EXPECT_FALSE(cap_mod(core::dtype::kInt32, 2, 13));
    EXPECT_FALSE(cap_mod(core::dtype::kInt32, 0, 9));
}

INSTANTIATE_TEST_SUITE_P(AllOperations,
                         OperatorBinary,
                         ::testing::ValuesIn(BinaryCases()),
                         [](const ::testing::TestParamInfo<BinaryCase> & info) {
                             const auto & test = info.param;
                             return test.op + "_" + GeometryName(test.geometry) + "_" + PrecisionName(test.precision) +
                                    (test.half_qdq ? "_F16Compute" : "") + "_" + std::to_string(test.shape[0]) + "x" +
                                    std::to_string(test.shape[1]) + "x" + std::to_string(test.shape[2]);
                         });
}  // namespace
}  // namespace spacemit::test
