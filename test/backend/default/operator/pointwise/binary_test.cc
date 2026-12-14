// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "backend/tile_compiler/spine_tile_compiler_capability.h"
#include "operator_test_utils.h"

#include <gtest/gtest.h>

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
