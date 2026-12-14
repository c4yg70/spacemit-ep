// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default/spine_default_capability.h"
#include "operator_test_utils.h"
#include "spe_kernel_cxx.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {

int ToOnnxType(DType dtype) {
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kBool):
            return ONNX_NAMESPACE::TensorProto_DataType_BOOL;
        case core::DTypeKey(core::dtype::kInt8):
            return ONNX_NAMESPACE::TensorProto_DataType_INT8;
        case core::DTypeKey(core::dtype::kUInt8):
            return ONNX_NAMESPACE::TensorProto_DataType_UINT8;
        case core::DTypeKey(core::dtype::kInt16):
            return ONNX_NAMESPACE::TensorProto_DataType_INT16;
        case core::DTypeKey(core::dtype::kUInt16):
            return ONNX_NAMESPACE::TensorProto_DataType_UINT16;
        case core::DTypeKey(core::dtype::kFloat16):
            return ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
        case core::DTypeKey(core::dtype::kInt32):
            return ONNX_NAMESPACE::TensorProto_DataType_INT32;
        case core::DTypeKey(core::dtype::kUInt32):
            return ONNX_NAMESPACE::TensorProto_DataType_UINT32;
        case core::DTypeKey(core::dtype::kFloat32):
            return ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
        case core::DTypeKey(core::dtype::kInt64):
            return ONNX_NAMESPACE::TensorProto_DataType_INT64;
        case core::DTypeKey(core::dtype::kUInt64):
            return ONNX_NAMESPACE::TensorProto_DataType_UINT64;
        case core::DTypeKey(core::dtype::kFloat64):
            return ONNX_NAMESPACE::TensorProto_DataType_DOUBLE;
        default:
            SPINE_THROW_INVALID_ARGUMENT("unexpected dtype");
    }
}

void SetDeclaredType(framework::SpineTensor & tensor, int onnx_elem_type, const Dims & shape) {
    ONNX_NAMESPACE::TypeProto type;
    type.mutable_tensor_type()->set_elem_type(onnx_elem_type);
    for (int64_t dim : shape) {
        auto * d = type.mutable_tensor_type()->mutable_shape()->add_dim();
        if (dim >= 0) {
            d->set_dim_value(dim);
        }
    }
    tensor.SetDeclaredType(std::move(type));
}

void AttachTensorAttr(framework::SpineNode & node,
                      const std::string &    attr_name,
                      int                    onnx_dtype,
                      const void *           data,
                      size_t                 nbytes) {
    auto & attr = node.Attributes()[attr_name];
    attr.set_name(attr_name);
    attr.set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_TENSOR);
    auto * t = attr.mutable_t();
    t->set_data_type(onnx_dtype);
    t->add_dims(1);
    t->set_raw_data(data, nbytes);
}

void AttachInitializers(framework::SpineGraph & graph, const TensorMap & initializers) {
    for (const auto & [name, tensor] : initializers) {
        auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        data->set_name(name);
        data->set_data_type(ToOnnxType(tensor.dtype));
        for (auto dim : tensor.shape) {
            data->add_dims(dim);
        }
        data->set_raw_data(tensor.bytes.data(), tensor.bytes.size());
        graph.AddInitializerData(std::move(data), true);
    }
}

TEST(OperatorConstantOfShape, AllTwelveScalarTypesIncludingLargeUInt64) {
    const Dims out_shape{ 2, 3 };
    auto       run_case = [&](DType dtype, const std::vector<uint8_t> & scalar_bytes) {
        GraphBuilder builder("cos_typed");
        TensorMap    initializers;
        AddInitializer(builder, initializers, "shape", core::dtype::kInt64, { 2 }, { 2, 3 });
        auto & out = builder.AddOutput("y", out_shape, dtype == core::dtype::kBool ? core::dtype::kUInt8 : dtype);
        if (dtype == core::dtype::kBool) {
            SetDeclaredType(out, ONNX_NAMESPACE::TensorProto_DataType_BOOL, out_shape);
        }
        auto & node = builder.AddNode("cos", "ConstantOfShape", { "shape" }, { "y" });
        AttachTensorAttr(node, "value", ToOnnxType(dtype), scalar_bytes.data(), scalar_bytes.size());

        auto graph = builder.Build();
        AttachInitializers(*graph, initializers);
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        const auto actual = RunGraph(std::move(graph), {}, {}, 2);

        std::vector<uint8_t> expected;
        for (int i = 0; i < 6; ++i) {
            expected.insert(expected.end(), scalar_bytes.begin(), scalar_bytes.end());
        }
        EXPECT_EQ(actual.at("y").shape, out_shape);
        EXPECT_EQ(actual.at("y").dtype, dtype);
        EXPECT_EQ(actual.at("y").bytes, expected);
    };

    auto to_bytes = [](auto v) {
        std::vector<uint8_t> b(sizeof(v));
        std::memcpy(b.data(), &v, sizeof(v));
        return b;
    };

    run_case(core::dtype::kBool, std::vector<uint8_t>{ 1 });
    run_case(core::dtype::kInt8, to_bytes(int8_t{ -42 }));
    run_case(core::dtype::kUInt8, to_bytes(uint8_t{ 213 }));
    run_case(core::dtype::kInt16, to_bytes(int16_t{ -12345 }));
    run_case(core::dtype::kUInt16, to_bytes(uint16_t{ 54321 }));
    run_case(core::dtype::kFloat16, to_bytes(static_cast<_spe_fp16_>(3.5f)));
    run_case(core::dtype::kInt32, to_bytes(int32_t{ -987654 }));
    run_case(core::dtype::kUInt32, to_bytes(uint32_t{ 3000000123U }));
    run_case(core::dtype::kFloat32, to_bytes(float{ -2.75f }));
    run_case(core::dtype::kInt64, to_bytes(int64_t{ -1234567890123LL }));
    // Value strictly > INT64_MAX to verify lossless 64-bit unsigned payload.
    run_case(core::dtype::kUInt64, to_bytes(uint64_t{ 0xfedcba9876543210ULL }));
    run_case(core::dtype::kFloat64, to_bytes(double{ 1.234567890123 }));
}

TEST(OperatorConstantOfShape, DefaultFloatZeroRankZeroAndConsumedByAdd) {
    // Omitted value attribute -> float32 0.0f, rank-0 empty shape -> scalar
    {
        GraphBuilder builder("cos_default_scalar");
        TensorMap    initializers;
        builder.AddInitializer("shape", { 0 }, core::dtype::kInt64);
        initializers.emplace("shape", Tensor{ core::dtype::kInt64, { 0 }, {} });
        builder.AddOutput("y", {}, core::dtype::kFloat32);
        builder.AddNode("cos", "ConstantOfShape", { "shape" }, { "y" });
        auto graph = builder.Build();
        AttachInitializers(*graph, initializers);
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        const auto actual = RunGraph(std::move(graph), {}, {}, 2);
        ExpectTensorNear(actual.at("y"), core::dtype::kFloat32, {}, { 0.0 }, 0);
    }
    // ConstantOfShape feeding runtime Add
    {
        GraphBuilder builder("cos_add");
        TensorMap    initializers;
        AddInitializer(builder, initializers, "shape", core::dtype::kInt64, { 2 }, { 2, 3 });
        builder.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        builder.AddTensor("fill", { 2, 3 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
        auto &      cos      = builder.AddNode("cos", "ConstantOfShape", { "shape" }, { "fill" });
        const float fill_val = 5.5f;
        AttachTensorAttr(cos, "value", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, &fill_val, sizeof(fill_val));
        builder.AddNode("add", "Add", { "x", "fill" }, { "y" });

        auto graph = builder.Build();
        AttachInitializers(*graph, initializers);
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        const auto actual = RunGraph(std::move(graph),
                                     {
                                         { "x", MakeTensor(core::dtype::kFloat32, { 2, 3 }, { 1, 2, 3, 4, 5, 6 }) }
        },
                                     {}, 2);
        ExpectTensorNear(actual.at("y"), core::dtype::kFloat32, { 2, 3 }, { 6.5, 7.5, 8.5, 9.5, 10.5, 11.5 }, 0);
    }
}

TEST(OperatorConstantOfShape, RejectsNonConstantRuntimeShape) {
    GraphBuilder builder("cos_dynamic_rejected");
    builder.AddInput("shape", { 2 }, core::dtype::kInt64);
    builder.AddOutput("y", { core::kSpineDynamicDim, core::kSpineDynamicDim }, core::dtype::kFloat32);
    builder.AddNode("cos", "ConstantOfShape", { "shape" }, { "y" });
    auto graph = builder.Build();
    EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph));
    EXPECT_ANY_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
}

TEST(OperatorExtendedTranspose, AllTwelveScalarTypesPreserveExactBytes) {
    const std::array<DType, 12> all_dtypes{
        core::dtype::kBool,    core::dtype::kInt8,    core::dtype::kUInt8,  core::dtype::kInt16,
        core::dtype::kUInt16,  core::dtype::kFloat16, core::dtype::kInt32,  core::dtype::kUInt32,
        core::dtype::kFloat32, core::dtype::kInt64,   core::dtype::kUInt64, core::dtype::kFloat64,
    };
    const Dims             in_shape{ 2, 3, 4 };
    const Dims             out_shape{ 4, 2, 3 };
    const std::vector<int> perm{ 2, 0, 1 };

    for (const auto dtype : all_dtypes) {
        GraphBuilder builder("transpose_all_dtypes");
        auto &       in  = builder.AddInput("x", in_shape, dtype == core::dtype::kBool ? core::dtype::kUInt8 : dtype);
        auto &       out = builder.AddOutput("y", out_shape, dtype == core::dtype::kBool ? core::dtype::kUInt8 : dtype);
        if (dtype == core::dtype::kBool) {
            SetDeclaredType(in, ONNX_NAMESPACE::TensorProto_DataType_BOOL, in_shape);
            SetDeclaredType(out, ONNX_NAMESPACE::TensorProto_DataType_BOOL, out_shape);
        }
        builder.AddNode("tr", "Transpose", { "x" }, { "y" }).AddAttribute("perm", perm);
        auto graph = builder.Build();
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

        auto input = MakeBytePatternTensor(dtype, in_shape, 17);
        if (dtype == core::dtype::kBool) {
            input.dtype = core::dtype::kUInt8;
        }
        const size_t         eb = core::DTypeBytes(dtype);
        std::vector<uint8_t> expected(input.bytes.size());
        for (int64_t i0 = 0; i0 < 2; ++i0) {
            for (int64_t i1 = 0; i1 < 3; ++i1) {
                for (int64_t i2 = 0; i2 < 4; ++i2) {
                    const size_t src = static_cast<size_t>((i0 * 3 + i1) * 4 + i2) * eb;
                    const size_t dst = static_cast<size_t>((i2 * 2 + i0) * 3 + i1) * eb;
                    std::memcpy(expected.data() + dst, input.bytes.data() + src, eb);
                }
            }
        }
        const auto actual = RunGraph(std::move(graph),
                                     {
                                         { "x", input }
        },
                                     {}, 3);
        EXPECT_EQ(actual.at("y").shape, out_shape);
        EXPECT_EQ(actual.at("y").dtype, dtype);
        EXPECT_EQ(actual.at("y").bytes, expected);
    }
}

TEST(OperatorExtendedCast, NewlyOpenedTypesAndBoolSemantics) {
    // Representative coverage across newly opened INT8, INT16, UINT16, UINT32, UINT64, FLOAT64, and BOOL.
    const Dims shape{ 6 };

    struct Pair {
        DType               src;
        DType               dst;
        std::vector<double> in_vals;
        std::vector<double> expected;
    };

    const std::vector<Pair> cases{
        { core::dtype::kFloat64,
         core::dtype::kFloat16,
         { -3.5, -0.5, 0.0, 1.25, 16.0, 255.0 },
         { -3.5, -0.5, 0.0, 1.25, 16.0, 255.0 }                                                                        },
        { core::dtype::kFloat16,
         core::dtype::kFloat64,
         { -3.5, -0.5, 0.0, 1.25, 16.0, 255.0 },
         { -3.5, -0.5, 0.0, 1.25, 16.0, 255.0 }                                                                        },
        { core::dtype::kInt8,    core::dtype::kUInt16,  { 0, 1, 7, 127, 15, 42 },       { 0, 1, 7, 127, 15, 42 }       },
        { core::dtype::kUInt16,  core::dtype::kInt16,   { 0, 1, 100, 1000, 32767, 5 },  { 0, 1, 100, 1000, 32767, 5 }  },
        { core::dtype::kInt16,   core::dtype::kUInt32,  { 0, 1, 255, 1024, 32767, 9 },  { 0, 1, 255, 1024, 32767, 9 }  },
        { core::dtype::kUInt32,
         core::dtype::kUInt64,
         { 0, 1, 65536, 1000000, 42, 7 },
         { 0, 1, 65536, 1000000, 42, 7 }                                                                               },
        { core::dtype::kUInt64,  core::dtype::kFloat64, { 0, 1, 1024, 1048576, 99, 7 }, { 0, 1, 1024, 1048576, 99, 7 } },
        { core::dtype::kFloat64,
         core::dtype::kBool,
         { 0.0, -0.0, 0.5, -1.5, 256.0, std::numeric_limits<double>::quiet_NaN() },
         { 0, 0, 1, 1, 1, 1 }                                                                                          },
        { core::dtype::kBool,    core::dtype::kFloat16, { 0, 1, 0, 1, 1, 0 },           { 0, 1, 0, 1, 1, 0 }           },
        { core::dtype::kBool,    core::dtype::kUInt64,  { 0, 1, 1, 0, 1, 0 },           { 0, 1, 1, 0, 1, 0 }           },
    };

    for (const auto & c : cases) {
        GraphBuilder builder("cast_ext");
        auto &       in  = builder.AddInput("x", shape, c.src == core::dtype::kBool ? core::dtype::kUInt8 : c.src);
        auto &       out = builder.AddOutput("y", shape, c.dst == core::dtype::kBool ? core::dtype::kUInt8 : c.dst);
        if (c.src == core::dtype::kBool) {
            SetDeclaredType(in, ONNX_NAMESPACE::TensorProto_DataType_BOOL, shape);
        }
        if (c.dst == core::dtype::kBool) {
            SetDeclaredType(out, ONNX_NAMESPACE::TensorProto_DataType_BOOL, shape);
        }
        builder.AddNode("cast", "Cast", { "x" }, { "y" }).AddAttribute("to", ToOnnxType(c.dst));
        auto graph = builder.Build();
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        auto input = MakeTensor(c.src, shape, c.in_vals);
        if (c.src == core::dtype::kBool) {
            input.dtype = core::dtype::kUInt8;
        }
        const auto actual = RunGraph(std::move(graph),
                                     {
                                         { "x", input }
        },
                                     {}, 2, "cast");
        ExpectTensorNear(actual.at("y"), c.dst, shape, c.expected, 0);
    }
}

TEST(OperatorExtendedAbsAndClip, AllElevenNumericTypesAndEdgeCases) {
    const std::array<DType, 11> numeric_dtypes{
        core::dtype::kFloat16, core::dtype::kFloat32, core::dtype::kFloat64, core::dtype::kInt8,
        core::dtype::kUInt8,   core::dtype::kInt16,   core::dtype::kUInt16,  core::dtype::kInt32,
        core::dtype::kUInt32,  core::dtype::kInt64,   core::dtype::kUInt64,
    };
    const Dims shape{ 2, 4 };

    for (const auto dtype : numeric_dtypes) {
        const bool                is_unsigned = dtype.code == kDLUInt;
        const std::vector<double> in_vals     = is_unsigned ? std::vector<double>{ 0, 1, 5, 10, 20, 40, 80, 120 } :
                                                              std::vector<double>{ -40, -10, -1, 0, 1, 5, 20, 80 };

        // Abs
        {
            GraphBuilder builder("abs_numeric");
            builder.AddInput("x", shape, dtype);
            builder.AddOutput("y", shape, dtype);
            builder.AddNode("abs", "Abs", { "x" }, { "y" });
            auto graph = builder.Build();
            ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
            std::vector<double> expected(in_vals.size());
            std::transform(in_vals.begin(), in_vals.end(), expected.begin(), [](double v) { return std::abs(v); });
            const auto actual = RunGraph(std::move(graph),
                                         {
                                             { "x", MakeTensor(dtype, shape, in_vals) }
            },
                                         {}, 3);
            ExpectTensorNear(actual.at("y"), dtype, shape, expected, 0);
        }

        // Clip with constant scalar bounds
        {
            const double lo = is_unsigned ? 5.0 : -5.0;
            const double hi = 25.0;
            GraphBuilder builder("clip_numeric");
            TensorMap    initializers;
            builder.AddInput("x", shape, dtype);
            AddInitializer(builder, initializers, "lo", dtype, {}, { lo });
            AddInitializer(builder, initializers, "hi", dtype, {}, { hi });
            builder.AddOutput("y", shape, dtype);
            builder.AddNode("clip", "Clip", { "x", "lo", "hi" }, { "y" }).SetSinceVersion(13);
            auto graph = builder.Build();
            AttachInitializers(*graph, initializers);
            ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
            std::vector<double> expected(in_vals.size());
            std::transform(in_vals.begin(), in_vals.end(), expected.begin(),
                           [&](double v) { return std::min(std::max(v, lo), hi); });
            const auto actual = RunGraph(std::move(graph),
                                         {
                                             { "x", MakeTensor(dtype, shape, in_vals) }
            },
                                         {}, 3);
            ExpectTensorNear(actual.at("y"), dtype, shape, expected, 0);
        }
    }

    // Clip with runtime bounds + inverted min > max (ONNX: min(max(x, lo), hi) == hi)
    {
        GraphBuilder builder("clip_runtime_inverted");
        builder.AddInput("x", { 4 }, core::dtype::kInt64);
        builder.AddInput("lo", {}, core::dtype::kInt64);
        builder.AddInput("hi", {}, core::dtype::kInt64);
        builder.AddOutput("y", { 4 }, core::dtype::kInt64);
        builder.AddNode("clip", "Clip", { "x", "lo", "hi" }, { "y" }).SetSinceVersion(13);
        const auto actual = RunGraph(builder.Build(),
                                     {
                                         { "x",  MakeTensor(core::dtype::kInt64, { 4 }, { -100, 0, 50, 200 }) },
                                         { "lo", MakeTensor(core::dtype::kInt64, {},    { 30 })               },
                                         { "hi", MakeTensor(core::dtype::kInt64, {},    { 10 })               }
        },
                                     {}, 2);
        ExpectTensorNear(actual.at("y"), core::dtype::kInt64, { 4 }, { 10, 10, 10, 10 }, 0);
    }

    // Clip opset-6 attribute bounds
    {
        GraphBuilder builder("clip_opset6");
        builder.AddInput("x", { 4 }, core::dtype::kFloat64);
        builder.AddOutput("y", { 4 }, core::dtype::kFloat64);
        auto & node = builder.AddNode("clip", "Clip", { "x" }, { "y" });
        node.SetSinceVersion(6);
        node.AddAttribute("min", -1.5f);
        node.AddAttribute("max", 2.5f);
        const auto actual = RunGraph(builder.Build(),
                                     {
                                         { "x", MakeTensor(core::dtype::kFloat64, { 4 }, { -5.0, -0.5, 1.5, 8.0 }) }
        },
                                     {}, 2);
        ExpectTensorNear(actual.at("y"), core::dtype::kFloat64, { 4 }, { -1.5, -0.5, 1.5, 2.5 }, 0);
    }

    // BOOL rejected for Abs and Clip
    for (const std::string & op : { "Abs", "Clip" }) {
        GraphBuilder builder("bool_rejected_" + op);
        SetDeclaredType(builder.AddInput("x", { 4 }, core::dtype::kUInt8), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                        { 4 });
        SetDeclaredType(builder.AddOutput("y", { 4 }, core::dtype::kUInt8), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                        { 4 });
        builder.AddNode("op", op, { "x" }, { "y" });
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph)) << op;
    }
}

TEST(OperatorExtendedReduceSum, AllElevenNumericTypesTrailingNonTrailingAndNonContiguous) {
    const std::array<DType, 11> numeric_dtypes{
        core::dtype::kFloat16, core::dtype::kFloat32, core::dtype::kFloat64, core::dtype::kInt8,
        core::dtype::kUInt8,   core::dtype::kInt16,   core::dtype::kUInt16,  core::dtype::kInt32,
        core::dtype::kUInt32,  core::dtype::kInt64,   core::dtype::kUInt64,
    };
    const Dims shape{ 2, 3, 4 };

    for (const auto dtype : numeric_dtypes) {
        const bool          is_unsigned = dtype.code == kDLUInt;
        std::vector<double> input(24);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = is_unsigned ? static_cast<double>(i % 5 + 1) : static_cast<double>(static_cast<int>(i % 7) - 3);
        }

        // Trailing axis (-1): {2, 3, 4} -> {2, 3}
        {
            GraphBuilder builder("reduce_sum_trailing");
            TensorMap    initializers;
            builder.AddInput("x", shape, dtype);
            builder.AddOutput("y", { 2, 3 }, dtype);
            AddInitializer(builder, initializers, "axes", core::dtype::kInt64, { 1 }, { -1 });
            auto & node = builder.AddNode("rs", "ReduceSum", { "x", "axes" }, { "y" });
            node.SetSinceVersion(13);
            node.AddAttribute("keepdims", 0);
            auto graph = builder.Build();
            AttachInitializers(*graph, initializers);
            ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

            std::vector<double> expected(6, 0.0);
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 3; ++j) {
                    for (int k = 0; k < 4; ++k) {
                        expected[i * 3 + j] += input[(i * 3 + j) * 4 + k];
                    }
                }
            }
            const auto actual = RunGraph(std::move(graph),
                                         {
                                             { "x", MakeTensor(dtype, shape, input) }
            },
                                         {}, 3);
            ExpectTensorNear(actual.at("y"), dtype, { 2, 3 }, expected, 0);
        }

        // Non-contiguous axes {0, -1}: {2, 3, 4} -> {3}
        {
            GraphBuilder builder("reduce_sum_noncontig");
            TensorMap    initializers;
            builder.AddInput("x", shape, dtype);
            builder.AddOutput("y", { 3 }, dtype);
            AddInitializer(builder, initializers, "axes", core::dtype::kInt64, { 2 }, { 0, -1 });
            auto & node = builder.AddNode("rs", "ReduceSum", { "x", "axes" }, { "y" });
            node.SetSinceVersion(13);
            node.AddAttribute("keepdims", 0);
            auto graph = builder.Build();
            AttachInitializers(*graph, initializers);
            ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

            std::vector<double> expected(3, 0.0);
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 3; ++j) {
                    for (int k = 0; k < 4; ++k) {
                        expected[j] += input[(i * 3 + j) * 4 + k];
                    }
                }
            }
            const auto actual = RunGraph(std::move(graph),
                                         {
                                             { "x", MakeTensor(dtype, shape, input) }
            },
                                         {}, 3);
            ExpectTensorNear(actual.at("y"), dtype, { 3 }, expected, 0);
        }
    }

    // BOOL rejected for ReduceSum
    {
        GraphBuilder builder("reduce_sum_bool_rejected");
        SetDeclaredType(builder.AddInput("x", { 2, 3 }, core::dtype::kUInt8), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                        { 2, 3 });
        SetDeclaredType(builder.AddOutput("y", { 2 }, core::dtype::kUInt8), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                        { 2 });
        builder.AddNode("rs", "ReduceSum", { "x" }, { "y" }).AddAttribute("axes", Dims{ 1 });
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph));
    }
}

}  // namespace
}  // namespace spacemit::test
