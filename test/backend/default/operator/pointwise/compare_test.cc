// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "operator_test_utils.h"

#include <cmath>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>

namespace spacemit::test {
namespace {
void DeclareType(framework::SpineTensor & tensor, int dtype, const Dims & shape) {
    ONNX_NAMESPACE::TypeProto type;
    auto *                    tensor_type = type.mutable_tensor_type();
    tensor_type->set_elem_type(dtype);
    auto * onnx_shape = tensor_type->mutable_shape();
    for (const auto dim : shape) {
        auto * extent = onnx_shape->add_dim();
        if (dim >= 0) {
            extent->set_dim_value(dim);
        }
    }
    tensor.SetDeclaredType(std::move(type));
}

TEST(OperatorCompare, AllOpsBroadcastAndHandleNaNAndSignedZero) {
    struct OpSpec {
        const char *         op;
        int                  opset;
        std::vector<uint8_t> expected;
    };

    const float               nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<double> lhs{ -0.0, 2.0, -3.0, nan, 5.0, 0.0 };
    const std::vector<double> rhs{ 0.0, 1.0, 0.0 };
    // lhs [2, 3] vs rhs [3] -> pairs: (-0,0), (2,1), (-3,0), (nan,0), (5,1), (0,0)
    const std::vector<OpSpec> specs{
        { "Equal",          13, { 1, 0, 0, 0, 0, 1 } },
        { "Greater",        13, { 0, 1, 0, 0, 1, 0 } },
        { "GreaterOrEqual", 12, { 1, 1, 0, 0, 1, 1 } },
        { "Less",           13, { 0, 0, 1, 0, 0, 0 } },
        { "LessOrEqual",    12, { 1, 0, 1, 0, 0, 1 } },
    };
    for (const auto & spec : specs) {
        SCOPED_TRACE(spec.op);
        GraphBuilder builder("compare_fp32");
        DeclareType(builder.AddInput("a", { 2, 3 }, core::dtype::kFloat32), ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                    { 2, 3 });
        DeclareType(builder.AddInput("b", { 3 }, core::dtype::kFloat32), ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                    { 3 });
        DeclareType(builder.AddOutput("y", { 2, 3 }, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                    { 2, 3 });
        builder.AddNode("cmp", spec.op, { "a", "b" }, { "y" }).SetSinceVersion(spec.opset);

        const auto actual = RunGraph(builder.Build(),
                                     {
                                         { "a", MakeTensor(core::dtype::kFloat32, { 2, 3 }, lhs) },
                                         { "b", MakeTensor(core::dtype::kFloat32, { 3 },    rhs) }
        },
                                     {}, 4, "compare");
        ASSERT_EQ(actual.at("y").shape, (Dims{ 2, 3 }));
        EXPECT_EQ(actual.at("y").bytes, spec.expected);
    }
}

TEST(OperatorCompare, DynamicBroadcastScalarRhsAndInt64MaskRebind) {
    constexpr auto dynamic = core::kSpineDynamicDim;
    // Matches the Matcha-TTS / SenseVoice pattern: INT64[1, T] < INT64[N, 1] -> BOOL[N, T].
    GraphBuilder   builder("compare_int64_dynamic");
    DeclareType(builder.AddInput("a", { 1, dynamic }, core::dtype::kInt64), ONNX_NAMESPACE::TensorProto_DataType_INT64,
                { 1, dynamic });
    DeclareType(builder.AddInput("b", { dynamic, 1 }, core::dtype::kInt64), ONNX_NAMESPACE::TensorProto_DataType_INT64,
                { dynamic, 1 });
    DeclareType(builder.AddOutput("y", { dynamic, dynamic }, core::dtype::kBool),
                ONNX_NAMESPACE::TensorProto_DataType_BOOL, { dynamic, dynamic });
    builder.AddNode("less", "Less", { "a", "b" }, { "y" }).SetSinceVersion(13);

    const auto results = RunGraphSequence(builder.Build(),
                                          {
                                              { { "a", MakeTensor(core::dtype::kInt64, { 1, 3 }, { 0, 1, 2 }) },
                                               { "b", MakeTensor(core::dtype::kInt64, { 2, 1 }, { 1, 3 }) } },
                                              { { "a", MakeTensor(core::dtype::kInt64, { 1, 4 }, { 0, 1, 2, 3 }) },
                                               { "b", MakeTensor(core::dtype::kInt64, { 1, 1 }, { 2 }) }    },
                                              { { "a", MakeTensor(core::dtype::kInt64, { 1, 3 }, { 0, 1, 2 }) },
                                               { "b", MakeTensor(core::dtype::kInt64, { 2, 1 }, { 2, 0 }) } },
    },
                                          {});
    ASSERT_EQ(results[0].at("y").shape, (Dims{ 2, 3 }));
    EXPECT_EQ(results[0].at("y").bytes, (std::vector<uint8_t>{ 1, 0, 0, 1, 1, 1 }));
    ASSERT_EQ(results[1].at("y").shape, (Dims{ 1, 4 }));
    EXPECT_EQ(results[1].at("y").bytes, (std::vector<uint8_t>{ 1, 1, 0, 0 }));
    ASSERT_EQ(results[2].at("y").shape, (Dims{ 2, 3 }));
    EXPECT_EQ(results[2].at("y").bytes, (std::vector<uint8_t>{ 1, 1, 0, 0, 0, 0 }));
}

TEST(OperatorCompare, SupportsBoolEqualFloat16AndScalarOutput) {
    // Scalar Equal on FP16.
    {
        GraphBuilder builder("compare_fp16_scalar");
        DeclareType(builder.AddInput("a", {}, core::dtype::kFloat16), ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, {});
        DeclareType(builder.AddInput("b", {}, core::dtype::kFloat16), ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, {});
        DeclareType(builder.AddOutput("y", {}, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL, {});
        builder.AddNode("eq", "Equal", { "a", "b" }, { "y" }).SetSinceVersion(13);

        const auto actual = RunGraph(builder.Build(),
                                     {
                                         { "a", MakeTensor(core::dtype::kFloat16, {}, { -0.0 }) },
                                         { "b", MakeTensor(core::dtype::kFloat16, {}, { 0.0 })  }
        },
                                     {}, 2, "compare");
        ASSERT_EQ(actual.at("y").shape, Dims{});
        EXPECT_EQ(actual.at("y").bytes, (std::vector<uint8_t>{ 1 }));
    }
    // Equal on BOOL normalizes nonzero bytes.
    {
        GraphBuilder builder("compare_bool_equal");
        DeclareType(builder.AddInput("a", { 3 }, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL, { 3 });
        DeclareType(builder.AddInput("b", { 3 }, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL, { 3 });
        DeclareType(builder.AddOutput("y", { 3 }, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                    { 3 });
        builder.AddNode("eq", "Equal", { "a", "b" }, { "y" }).SetSinceVersion(13);

        const auto actual = RunGraph(builder.Build(),
                                     {
                                         { "a", Tensor{ core::dtype::kBool, { 3 }, { 0, 2, 1 } } },
                                         { "b", Tensor{ core::dtype::kBool, { 3 }, { 0, 1, 0 } } }
        },
                                     {}, 2, "compare");
        EXPECT_EQ(actual.at("y").bytes, (std::vector<uint8_t>{ 1, 1, 0 }));
    }
}

TEST(OperatorCompare, ExtendedNumericDTypesPreserveSignedUnsignedAndFloat64Semantics) {
    auto run_typed = []<typename T>(const char * op, DLDataType dt, int onnx_dt, const std::vector<T> & a,
                                    const std::vector<T> & b) {
        const Dims   shape{ static_cast<int64_t>(a.size()) };
        GraphBuilder builder(std::string("compare_ext_") + op);
        DeclareType(builder.AddInput("a", shape, dt), onnx_dt, shape);
        DeclareType(builder.AddInput("b", shape, dt), onnx_dt, shape);
        DeclareType(builder.AddOutput("y", shape, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                    shape);
        auto & node = builder.AddNode("cmp", op, { "a", "b" }, { "y" });
        node.SetSinceVersion(13);
        auto graph = builder.Build();
        EXPECT_TRUE(operator_impl::IsDefaultNodeSupported(node, *graph));
        Tensor ta{ dt, shape, std::vector<uint8_t>(a.size() * sizeof(T)) };
        Tensor tb{ dt, shape, std::vector<uint8_t>(b.size() * sizeof(T)) };
        std::memcpy(ta.bytes.data(), a.data(), ta.bytes.size());
        std::memcpy(tb.bytes.data(), b.data(), tb.bytes.size());
        return RunGraph(std::move(graph),
                        {
                            { "a", std::move(ta) },
                            { "b", std::move(tb) }
        },
                        {}, 2, "compare")
            .at("y")
            .bytes;
    };

    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(run_typed("Less", core::dtype::kFloat64, ONNX_NAMESPACE::TensorProto_DataType_DOUBLE,
                        std::vector<double>{ -1.5, 2.0, nan, 3.0 }, std::vector<double>{ 0.5, 2.0, 1.0, 2.5 }),
              (std::vector<uint8_t>{ 1, 0, 0, 0 }));
    EXPECT_EQ(run_typed("Equal", core::dtype::kFloat64, ONNX_NAMESPACE::TensorProto_DataType_DOUBLE,
                        std::vector<double>{ 1.25, nan, -0.0 }, std::vector<double>{ 1.25, nan, 0.0 }),
              (std::vector<uint8_t>{ 1, 0, 1 }));
    // Signed INT16 orders negative values below zero.
    EXPECT_EQ(run_typed("Less", core::dtype::kInt16, ONNX_NAMESPACE::TensorProto_DataType_INT16,
                        std::vector<int16_t>{ -32768, -1, 0, 100 }, std::vector<int16_t>{ 0, 1, 0, -5 }),
              (std::vector<uint8_t>{ 1, 1, 0, 0 }));
    // Unsigned integer types must treat high-bit values as larger than zero.
    EXPECT_EQ(run_typed("Greater", core::dtype::kUInt16, ONNX_NAMESPACE::TensorProto_DataType_UINT16,
                        std::vector<uint16_t>{ 65535, 0, 40000 }, std::vector<uint16_t>{ 1, 1, 40000 }),
              (std::vector<uint8_t>{ 1, 0, 0 }));
    EXPECT_EQ(run_typed("GreaterOrEqual", core::dtype::kUInt32, ONNX_NAMESPACE::TensorProto_DataType_UINT32,
                        std::vector<uint32_t>{ 0xFFFFFFFFu, 10u, 5u }, std::vector<uint32_t>{ 0u, 10u, 6u }),
              (std::vector<uint8_t>{ 1, 1, 0 }));
    EXPECT_EQ(run_typed("LessOrEqual", core::dtype::kUInt64, ONNX_NAMESPACE::TensorProto_DataType_UINT64,
                        std::vector<uint64_t>{ 0ULL, 0xFFFFFFFFFFFFFFFFULL, 42ULL },
                        std::vector<uint64_t>{ 0xFFFFFFFFFFFFFFFFULL, 1ULL, 42ULL }),
              (std::vector<uint8_t>{ 1, 0, 1 }));
}

TEST(OperatorCompare, CapabilityRejectsInvalidSchemas) {
    // Ordering on BOOL is unsupported.
    {
        GraphBuilder builder("bool_less");
        DeclareType(builder.AddInput("a", { 2 }, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL, { 2 });
        DeclareType(builder.AddInput("b", { 2 }, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL, { 2 });
        DeclareType(builder.AddOutput("y", { 2 }, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                    { 2 });
        auto & node = builder.AddNode("less", "Less", { "a", "b" }, { "y" });
        node.SetSinceVersion(13);
        const auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(node, *graph));
    }
    // Legacy broadcast attribute is rejected.
    {
        GraphBuilder builder("legacy_equal");
        DeclareType(builder.AddInput("a", { 2 }, core::dtype::kFloat32), ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                    { 2 });
        DeclareType(builder.AddInput("b", { 2 }, core::dtype::kFloat32), ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                    { 2 });
        DeclareType(builder.AddOutput("y", { 2 }, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                    { 2 });
        auto & node = builder.AddNode("eq", "Equal", { "a", "b" }, { "y" });
        node.SetSinceVersion(7);
        node.AddAttribute("broadcast", 1);
        const auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(node, *graph));
    }
    // LessOrEqual requires opset >= 12.
    {
        GraphBuilder builder("old_le");
        DeclareType(builder.AddInput("a", { 2 }, core::dtype::kFloat32), ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                    { 2 });
        DeclareType(builder.AddInput("b", { 2 }, core::dtype::kFloat32), ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                    { 2 });
        DeclareType(builder.AddOutput("y", { 2 }, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                    { 2 });
        auto & node = builder.AddNode("le", "LessOrEqual", { "a", "b" }, { "y" });
        node.SetSinceVersion(11);
        const auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(node, *graph));
    }
}
}  // namespace
}  // namespace spacemit::test
