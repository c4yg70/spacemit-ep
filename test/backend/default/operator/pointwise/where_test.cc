// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "operator_test_utils.h"

#include <gtest/gtest.h>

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

TEST(OperatorWhere, BroadcastsThreeOperandsWithConditionExtendingRank) {
    constexpr auto dtype = core::dtype::kFloat16;
    const Dims     condition_shape{ 2, 1, 3 }, x_shape{ 2, 1 }, y_shape{ 3 }, output_shape{ 2, 2, 3 };
    GraphBuilder   builder("where_broadcast");
    auto &         condition = builder.AddInput("condition", condition_shape, core::dtype::kUInt8);
    DeclareType(condition, ONNX_NAMESPACE::TensorProto_DataType_BOOL, condition_shape);
    builder.AddInput("x", x_shape, dtype);
    builder.AddInput("y", y_shape, dtype);
    builder.AddOutput("out", output_shape, dtype);
    builder.AddNode("where", "Where", { "condition", "x", "y" }, { "out" }).SetSinceVersion(9);

    const auto output =
        RunGraph(builder.Build(),
                 {
                     { "condition", MakeTensor(core::dtype::kUInt8, condition_shape, { 1, 0, 1, 0, 1, 0 }) },
                     { "x",         MakeTensor(dtype,               x_shape,         { 10, 20 })           },
                     { "y",         MakeTensor(dtype,               y_shape,         { -1, -2, -3 })       }
    },
                 {}, 5);
    ExpectTensorNear(output.at("out"), dtype, output_shape, { 10, -2, 10, 20, -2, 20, -1, 10, -3, -1, 20, -3 }, 0);
}

TEST(OperatorWhere, RebindsCurrentMasksAndRebuildsBroadcastOnShapeChange) {
    constexpr auto dtype   = core::dtype::kInt32;
    constexpr auto dynamic = core::kSpineDynamicDim;
    GraphBuilder   builder("where_dynamic");
    builder.AddInput("condition", { dynamic, 1 }, core::dtype::kBool);
    builder.AddInput("x", { 2 }, dtype);
    builder.AddInput("y", {}, dtype);
    builder.AddOutput("out", { dynamic, 2 }, dtype);
    builder.AddNode("where", "Where", { "condition", "x", "y" }, { "out" }).SetSinceVersion(16);

    const auto x      = MakeTensor(dtype, { 2 }, { 5, 7 });
    const auto scalar = MakeTensor(dtype, {}, { -6 });
    const auto frame  = [&](const Dims & shape, std::vector<uint8_t> mask) {
        return TensorMap{
             { "condition", Tensor{ core::dtype::kBool, shape, std::move(mask) } },
             { "x",         x                                                    },
             { "y",         scalar                                               }
        };
    };
    const auto results = RunGraphSequence(builder.Build(),
                                          { frame({ 2, 1 }, { 1, 0 }), frame({ 2, 1 }, { 0, 1 }),
                                            frame({ 3, 1 }, { 0, 1, 0 }), frame({ 2, 1 }, { 1, 0 }) },
                                          {});
    ExpectTensorNear(results[0].at("out"), dtype, { 2, 2 }, { 5, 7, -6, -6 }, 0);
    ExpectTensorNear(results[1].at("out"), dtype, { 2, 2 }, { -6, -6, 5, 7 }, 0);
    ExpectTensorNear(results[2].at("out"), dtype, { 3, 2 }, { -6, -6, 5, 7, -6, -6 }, 0);
    ExpectTensorNear(results[3].at("out"), dtype, { 2, 2 }, { 5, 7, -6, -6 }, 0);
}

TEST(OperatorWhere, PreservesScalarInt64Bits) {
    constexpr auto dtype = core::dtype::kInt64;
    GraphBuilder   builder("where_scalar");
    auto &         condition = builder.AddInput("condition", {}, core::dtype::kBool);
    DeclareType(condition, ONNX_NAMESPACE::TensorProto_DataType_BOOL, {});
    for (const auto * name : { "x", "y" }) {
        DeclareType(builder.AddInput(name, {}, dtype), ONNX_NAMESPACE::TensorProto_DataType_INT64, {});
    }
    DeclareType(builder.AddOutput("out", {}, dtype), ONNX_NAMESPACE::TensorProto_DataType_INT64, {});
    builder.AddNode("where", "Where", { "condition", "x", "y" }, { "out" }).SetSinceVersion(16);

    const auto x = MakeBytePatternTensor(dtype, {}, 71);
    const auto y = MakeBytePatternTensor(dtype, {}, 3);
    const auto results =
        RunGraphSequence(builder.Build(),
                         {
                             { { "condition", Tensor{ core::dtype::kBool, {}, { 1 } } }, { "x", x }, { "y", y } },
                             { { "condition", Tensor{ core::dtype::kBool, {}, { 0 } } }, { "x", x }, { "y", y } }
    },
                         {});
    ASSERT_EQ(results[0].at("out").dtype, dtype);
    EXPECT_TRUE(results[0].at("out").shape.empty());
    EXPECT_EQ(results[0].at("out").bytes, x.bytes);
    EXPECT_EQ(results[1].at("out").bytes, y.bytes);
}

TEST(OperatorWhere, BroadcastsUnitExtentToEmptyExtent) {
    constexpr auto dtype = core::dtype::kFloat32;
    const Dims     condition_shape{ 0, 1 }, x_shape{ 1, 3 }, y_shape{ 1 }, output_shape{ 0, 3 };
    GraphBuilder   builder("where_empty");
    builder.AddInput("condition", condition_shape, core::dtype::kBool);
    builder.AddInput("x", x_shape, dtype);
    builder.AddInput("y", y_shape, dtype);
    builder.AddOutput("out", output_shape, dtype);
    builder.AddNode("where", "Where", { "condition", "x", "y" }, { "out" });

    const auto output = RunGraph(builder.Build(),
                                 {
                                     { "condition", Tensor{ core::dtype::kBool, condition_shape, {} } },
                                     { "x", MakeTensor(dtype, x_shape, { 1, 2, 3 }) },
                                     { "y", MakeTensor(dtype, y_shape, { 4 }) }
    },
                                 {});
    ExpectTensorNear(output.at("out"), dtype, output_shape, {}, 0);
}

TEST(OperatorWhere, AppliesAttentionMaskAcrossHeadsWithScalarData) {
    constexpr auto dtype = core::dtype::kFloat16;
    const Dims     mask_shape{ 1, 1, 4, 7 }, output_shape{ 1, 3, 4, 7 };
    Tensor         mask{ core::dtype::kBool, mask_shape, std::vector<uint8_t>(28) };
    for (size_t i = 0; i < mask.bytes.size(); ++i) {
        mask.bytes[i] = i % 3 != 0;
    }
    std::vector<double> scores(84), expected(scores.size());
    for (size_t i = 0; i < scores.size(); ++i) {
        scores[i]   = i;
        expected[i] = mask.bytes[i % mask.bytes.size()] ? -128 : scores[i];
    }

    GraphBuilder builder("where_attention_mask");
    builder.AddInput("mask", mask_shape, mask.dtype);
    builder.AddInput("masked_value", { 1 }, dtype);
    builder.AddInput("scores", output_shape, dtype);
    builder.AddOutput("out", output_shape, dtype);
    builder.AddNode("where", "Where", { "mask", "masked_value", "scores" }, { "out" }).SetSinceVersion(16);
    const TensorMap inputs{
        { "mask", mask },
        { "masked_value", MakeTensor(dtype, { 1 }, { -128 }) },
        { "scores", MakeTensor(dtype, output_shape, scores) }
    };
    const auto output = RunGraph(builder.Build(), inputs, {}, 4);
    ExpectTensorNear(output.at("out"), dtype, output_shape, expected, 0);
}

TEST(OperatorWhere, SelectsCacheSlicesAcrossBatchesAndWorkers) {
    constexpr auto    dtype   = core::dtype::kFloat32;
    constexpr int64_t batches = 2, slots = 17, heads = 3, width = 8, slice = heads * width;
    const Dims        mask_shape{ 1, slots, 1, 1 }, update_shape{ batches, 1, heads, width };
    const Dims        cache_shape{ batches, slots, heads, width };
    Tensor            mask{ core::dtype::kBool, mask_shape, std::vector<uint8_t>(slots) };
    mask.bytes[3] = mask.bytes[8] = mask.bytes[16] = 1;
    std::vector<double> update(batches * slice), cache(batches * slots * slice), expected(cache.size());
    for (size_t i = 0; i < update.size(); ++i) {
        update[i] = 100 + i;
    }
    for (int64_t i = 0; i < static_cast<int64_t>(cache.size()); ++i) {
        const auto slot  = (i / slice) % slots;
        const auto batch = i / (slots * slice);
        cache[i]         = -1 - i;
        expected[i]      = mask.bytes[slot] ? update[batch * slice + i % slice] : cache[i];
    }

    GraphBuilder builder("where_cache_update");
    builder.AddInput("mask", mask_shape, mask.dtype);
    builder.AddInput("update", update_shape, dtype);
    builder.AddInput("cache", cache_shape, dtype);
    builder.AddOutput("out", cache_shape, dtype);
    builder.AddNode("where", "Where", { "mask", "update", "cache" }, { "out" }).SetSinceVersion(16);
    const TensorMap inputs{
        { "mask", mask },
        { "update", MakeTensor(dtype, update_shape, update) },
        { "cache", MakeTensor(dtype, cache_shape, cache) }
    };
    const auto output = RunGraph(builder.Build(), inputs, {}, 4);
    ExpectTensorNear(output.at("out"), dtype, cache_shape, expected, 0);
}

TEST(OperatorWhere, ChecksLogicalTypesAndBroadcastBeforePartitionCompilation) {
    constexpr auto dtype = core::dtype::kFloat32;
    const Dims     condition_shape{ 2, 1 }, x_shape{ 3 }, y_shape{ 1 }, output_shape{ 2, 3 };
    GraphBuilder   builder("where_capability");
    auto &         condition = builder.AddInput("condition", condition_shape, core::dtype::kUInt8);
    DeclareType(condition, ONNX_NAMESPACE::TensorProto_DataType_BOOL, condition_shape);
    auto & x = builder.AddInput("x", x_shape, dtype);
    DeclareType(x, ONNX_NAMESPACE::TensorProto_DataType_FLOAT, x_shape);
    auto & y = builder.AddInput("y", y_shape, dtype);
    DeclareType(y, ONNX_NAMESPACE::TensorProto_DataType_FLOAT, y_shape);
    DeclareType(builder.AddOutput("out", output_shape, dtype), ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                output_shape);
    auto & node = builder.AddNode("where", "Where", { "condition", "x", "y" }, { "out" });
    node.SetSinceVersion(16);

    const auto graph = builder.Build();
    const auto check = [&](bool supported) {
        EXPECT_EQ(operator_impl::IsDefaultNodeSupported(node, *graph), supported);
    };
    check(true);
    DeclareType(condition, ONNX_NAMESPACE::TensorProto_DataType_UINT8, condition_shape);
    check(false);
    DeclareType(condition, ONNX_NAMESPACE::TensorProto_DataType_BOOL, condition_shape);
    y.SetType(core::dtype::kInt32);
    DeclareType(y, ONNX_NAMESPACE::TensorProto_DataType_INT32, y_shape);
    check(false);
    y.SetType(dtype);
    DeclareType(y, ONNX_NAMESPACE::TensorProto_DataType_FLOAT, y_shape);
    auto * out        = node.OutputPtr(0);
    node.Outputs()[0] = nullptr;
    check(false);
    node.Outputs()[0] = out;

    // An unknown X extent cannot hide a conflict between condition and Y.
    const Dims dynamic_x{ core::kSpineDynamicDim };
    x.SetDim(dynamic_x);
    DeclareType(x, ONNX_NAMESPACE::TensorProto_DataType_FLOAT, dynamic_x);
    condition.SetDim({ 2, 3 });
    DeclareType(condition, ONNX_NAMESPACE::TensorProto_DataType_BOOL, { 2, 3 });
    check(true);
    y.SetDim({ 4 });
    DeclareType(y, ONNX_NAMESPACE::TensorProto_DataType_FLOAT, { 4 });
    check(false);
}
}  // namespace
}  // namespace spacemit::test
