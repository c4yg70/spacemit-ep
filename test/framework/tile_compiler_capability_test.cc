// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "backend/tile_compiler/spine_tile_compiler_capability.h"
#include "paddle/frontend/op_utils.h"
#include "spine_graph_test_builder.h"

namespace spacemit::backend {
namespace {

using ::onnxruntime::spacemit::SpineGraphTestBuilder;
using ::spacemit::core::SpineDims;
namespace dtype = ::spacemit::core::dtype;

template <typename T>
std::shared_ptr<ONNX_NAMESPACE::TensorProto> MakeTensorProto(const std::string &                  name,
                                                             ONNX_NAMESPACE::TensorProto_DataType elem_type,
                                                             const std::vector<int64_t> &         dims,
                                                             const std::vector<T> &               values) {
    auto proto = std::make_shared<ONNX_NAMESPACE::TensorProto>();
    proto->set_name(name);
    proto->set_data_type(elem_type);
    for (int64_t d : dims) {
        proto->add_dims(d);
    }
    if (!values.empty()) {
        proto->set_raw_data(values.data(), values.size() * sizeof(T));
    }
    return proto;
}

std::unique_ptr<framework::SpineGraph> MakeUnaryGraph(const std::string & op_type,
                                                      const SpineDims &   in_dims,
                                                      DLDataType          in_type,
                                                      const SpineDims &   out_dims,
                                                      DLDataType          out_type,
                                                      int                 since_version = 0,
                                                      const std::string & domain        = "") {
    SpineGraphTestBuilder b("unary_" + op_type);
    b.AddInput("x", in_dims, in_type);
    b.AddOutput("y", out_dims, out_type);
    auto & node = b.AddNode("n0", op_type, { "x" }, { "y" });
    if (since_version > 0) {
        node.SetSinceVersion(since_version);
    }
    if (!domain.empty()) {
        node.OpDomain() = domain;
    }
    return b.Build();
}

std::unique_ptr<framework::SpineGraph> MakeBinaryGraph(const std::string & op_type,
                                                       const SpineDims &   lhs_dims,
                                                       const SpineDims &   rhs_dims,
                                                       const SpineDims &   out_dims,
                                                       DLDataType          elem_type,
                                                       int                 since_version = 0,
                                                       const std::string & domain        = "") {
    SpineGraphTestBuilder b("binary_" + op_type);
    b.AddInput("a", lhs_dims, elem_type);
    b.AddInput("b", rhs_dims, elem_type);
    b.AddOutput("y", out_dims, elem_type);
    auto & node = b.AddNode("n0", op_type, { "a", "b" }, { "y" });
    if (since_version > 0) {
        node.SetSinceVersion(since_version);
    }
    if (!domain.empty()) {
        node.OpDomain() = domain;
    }
    return b.Build();
}

TEST(TileCompilerCapabilityDispatch, SupportedOpTypesMatchesCompleteInventoryAndClosure) {
    const std::set<std::string> expected_ops = {
        // 13 membership-only (AlwaysSupported) ops
        "Concat",
        "Conv",
        "Flatten",
        "Gelu",
        "Gemm",
        "GlobalAveragePool",
        "GlobalMaxPool",
        "LayerNormalization",
        "MatMul",
        "Relu",
        "Sigmoid",
        "Split",
        "Tanh",
        // 59 guarded ops
        "Abs",
        "Add",
        "And",
        "AveragePool",
        "BitShift",
        "BitwiseAnd",
        "BitwiseNot",
        "BitwiseOr",
        "BitwiseXor",
        "Cast",
        "Clip",
        "ConstantOfShape",
        "ConvTranspose",
        "Cos",
        "DepthToSpace",
        "DequantizeLinear",
        "Div",
        "Erf",
        "Exp",
        "Expm1",
        "Gather",
        "GatherElements",
        "GeGLU",
        "GridSample",
        "HardSigmoid",
        "HardSwish",
        "Log",
        "Log1p",
        "LogSoftmax",
        "MaxPool",
        "Mish",
        "Mod",
        "Mul",
        "Neg",
        "Not",
        "Or",
        "PRelu",
        "Pow",
        "QuantizeLinear",
        "ReduceMean",
        "ReduceSum",
        "Reshape",
        "Resize",
        "RotaryEmbedding",
        "Round",
        "Shrink",
        "Sign",
        "Sin",
        "Slice",
        "Softmax",
        "Softplus",
        "Sqrt",
        "Squeeze",
        "Sub",
        "SwiGLU",
        "ThresholdedRelu",
        "Transpose",
        "Unsqueeze",
        "Xor",
    };

    const auto &          actual_unordered = SpineTileCompilerCapability::SupportedOpTypes();
    std::set<std::string> actual(actual_unordered.begin(), actual_unordered.end());
    EXPECT_EQ(expected_ops.size(), 72U);
    EXPECT_EQ(actual, expected_ops);

    // Every logical and bitwise op recognized by op_utils must be present in the registry.
    for (const std::string & op : { "Not", "And", "Or", "Xor" }) {
        EXPECT_TRUE(::onnxruntime::spacemit::IsLogicalOp(op));
        EXPECT_EQ(actual_unordered.count(op), 1U) << op;
    }
    for (const std::string & op : { "BitwiseNot", "BitwiseAnd", "BitwiseOr", "BitwiseXor" }) {
        EXPECT_TRUE(::onnxruntime::spacemit::IsBitwiseOp(op));
        EXPECT_EQ(actual_unordered.count(op), 1U) << op;
    }

    // Unsupported or removed ops must not appear in SupportedOpTypes() or pass Support().
    for (const std::string & op :
         { "LeakyRelu", "BatchNormalization", "InstanceNormalization", "ReduceMax", "ReduceMin", "ConvInteger",
           "ArgMax", "Where", "Equal", "Pad", "Tile", "Expand", "Shape", "Identity", "", "UnknownTileOp" }) {
        EXPECT_EQ(actual_unordered.count(op), 0U) << op;
        auto g = MakeUnaryGraph(op, { 2, 3 }, dtype::kFloat32, { 2, 3 }, dtype::kFloat32);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0))) << op;
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0), g.get())) << op;
    }
}

TEST(TileCompilerCapabilityDispatch, AlwaysSupportedOpsAcceptMinimalNodes) {
    for (const std::string & op : { "Conv", "Relu", "Sigmoid", "Tanh", "Gelu", "LayerNormalization", "MatMul", "Gemm",
                                    "GlobalAveragePool", "GlobalMaxPool", "Flatten", "Split", "Concat" }) {
        auto g = MakeUnaryGraph(op, { 1, 2, 3, 4 }, dtype::kFloat32, { 1, 2, 3, 4 }, dtype::kFloat32);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0))) << op;
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0), g.get())) << op;
    }
}

TEST(TileCompilerCapabilityDispatch, PoolAndConvTransposeBoundaries) {
    // MaxPool: 4D accepted, 3D/5D rejected.
    {
        auto g4 = MakeUnaryGraph("MaxPool", { 1, 4, 4, 3 }, dtype::kFloat32, { 1, 2, 2, 3 }, dtype::kFloat32);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g4->GetSpineNode(0)));
        auto g3 = MakeUnaryGraph("MaxPool", { 1, 4, 3 }, dtype::kFloat32, { 1, 2, 3 }, dtype::kFloat32);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g3->GetSpineNode(0)));
        auto g5 = MakeUnaryGraph("MaxPool", { 1, 4, 4, 4, 3 }, dtype::kFloat32, { 1, 2, 2, 2, 3 }, dtype::kFloat32);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g5->GetSpineNode(0)));
    }

    // AveragePool: pad/auto_pad guard AND rank-4 delegation (C1).
    {
        auto   g    = MakeUnaryGraph("AveragePool", { 1, 4, 4, 3 }, dtype::kFloat32, { 1, 2, 2, 3 }, dtype::kFloat32);
        auto & node = *g->GetSpineNode(0);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(node));

        node.AddAttribute("pads", SpineDims{ 1, 1, 1, 1 });
        EXPECT_FALSE(SpineTileCompilerCapability::Support(node));

        node.AddAttribute("count_include_pad", 1);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(node));

        node.Attributes().clear();
        node.AddAttribute("auto_pad", std::string("SAME_UPPER"));
        EXPECT_FALSE(SpineTileCompilerCapability::Support(node));

        node.AddAttribute("count_include_pad", 1);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(node));

        // 3D AveragePool must still fail even when count_include_pad == 1 and pads == 0.
        auto   g3    = MakeUnaryGraph("AveragePool", { 1, 4, 3 }, dtype::kFloat32, { 1, 2, 3 }, dtype::kFloat32);
        auto & node3 = *g3->GetSpineNode(0);
        node3.AddAttribute("count_include_pad", 1);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(node3));
    }

    // ConvTranspose: valid 4D NHWC, rejected 3D, and baseline non-forwarding of graph*.
    {
        SpineGraphTestBuilder b("conv_transpose_valid");
        b.AddInput("x", { 1, 4, 4, 3 }, dtype::kFloat32);
        b.AddInitializer("w", { 3, 5, 3, 3 }, dtype::kFloat32);
        b.AddOutput("y", { 1, 6, 6, 5 }, dtype::kFloat32);
        auto & node     = b.AddNode("ct", "ConvTranspose", { "x", "w" }, { "y" });
        node.OpDomain() = framework::kMSInternalNHWCDomain;
        node.AddAttribute("kernel_shape", SpineDims{ 3, 3 });
        auto g = b.Build();
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0)));
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0), g.get()));

        // Rank-3 ConvTranspose rejected even if geometry is valid for 1D.
        SpineGraphTestBuilder b3("conv_transpose_3d");
        b3.AddInput("x", { 1, 4, 3 }, dtype::kFloat32);
        b3.AddInitializer("w", { 3, 5, 3 }, dtype::kFloat32);
        b3.AddOutput("y", { 1, 6, 5 }, dtype::kFloat32);
        auto & node3     = b3.AddNode("ct3", "ConvTranspose", { "x", "w" }, { "y" });
        node3.OpDomain() = framework::kMSInternalNHWCDomain;
        node3.AddAttribute("kernel_shape", SpineDims{ 3 });
        auto g3 = b3.Build();
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g3->GetSpineNode(0), g3.get()));

        // Condition 1 check: weight is a graph input marked IsConstant(true) (not in graph initializers).
        // Baseline Support(op, &graph) calls ResolveConvTranspose(op) with graph=nullptr, so it checks
        // tensor.IsConstant() and returns true rather than forwarding graph and failing IsInitializer().
        SpineGraphTestBuilder b_const("conv_transpose_const_flag");
        b_const.AddInput("x", { 1, 4, 4, 3 }, dtype::kFloat32);
        auto & w_in = b_const.AddInput("w", { 3, 5, 3, 3 }, dtype::kFloat32);
        w_in.SetConstant(true);
        b_const.AddOutput("y", { 1, 6, 6, 5 }, dtype::kFloat32);
        auto & node_c     = b_const.AddNode("ct_c", "ConvTranspose", { "x", "w" }, { "y" });
        node_c.OpDomain() = framework::kMSInternalNHWCDomain;
        node_c.AddAttribute("kernel_shape", SpineDims{ 3, 3 });
        auto g_const = b_const.Build();
        ASSERT_FALSE(g_const->IsInitializer("w"));
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_const->GetSpineNode(0), g_const.get()));
    }
}

TEST(TileCompilerCapabilityDispatch, ElementwiseUnaryAndBinaryBoundaries) {
    // Exp, Neg, Softplus: standard/empty domain, empty attrs, float rank 1-4.
    for (const std::string & op : { "Exp", "Neg", "Softplus" }) {
        auto g = MakeUnaryGraph(op, { 2, 4 }, dtype::kFloat32, { 2, 4 }, dtype::kFloat32);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0))) << op;

        auto g_attr = MakeUnaryGraph(op, { 2, 4 }, dtype::kFloat32, { 2, 4 }, dtype::kFloat32);
        g_attr->GetSpineNode(0)->AddAttribute("beta", 1.0f);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_attr->GetSpineNode(0))) << op;

        auto g_dom = MakeUnaryGraph(op, { 2, 4 }, dtype::kFloat32, { 2, 4 }, dtype::kFloat32, 0, "com.microsoft");
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_dom->GetSpineNode(0))) << op;

        auto g_r5 = MakeUnaryGraph(op, { 1, 1, 1, 2, 4 }, dtype::kFloat32, { 1, 1, 1, 2, 4 }, dtype::kFloat32);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_r5->GetSpineNode(0))) << op;
    }

    // Round, Mish, ThresholdedRelu, Expm1, Log1p: float-only primitives with resolver checks.
    for (const auto & [op, opset] : std::vector<std::pair<std::string, int>>{
             { "Round",           11 },
             { "Mish",            18 },
             { "ThresholdedRelu", 10 },
             { "Expm1",           29 },
             { "Log1p",           29 },
    }) {
        auto g = MakeUnaryGraph(op, { 2, 4 }, dtype::kFloat32, { 2, 4 }, dtype::kFloat32, opset);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0))) << op;
        auto g_i32 = MakeUnaryGraph(op, { 2, 4 }, dtype::kInt32, { 2, 4 }, dtype::kInt32, opset);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_i32->GetSpineNode(0))) << op;
        auto g_r5 = MakeUnaryGraph(op, { 1, 1, 2, 2, 4 }, dtype::kFloat32, { 1, 1, 2, 2, 4 }, dtype::kFloat32, opset);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_r5->GetSpineNode(0))) << op;
    }

    // Sign & Shrink: admit integer dtypes (distinguishes them from float-only SupportsFloatPrimitive).
    for (const std::string & op : { "Sign", "Shrink" }) {
        auto g_f32 = MakeUnaryGraph(op, { 2, 4 }, dtype::kFloat32, { 2, 4 }, dtype::kFloat32, 9);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_f32->GetSpineNode(0))) << op;
        auto g_i32 = MakeUnaryGraph(op, { 2, 4 }, dtype::kInt32, { 2, 4 }, dtype::kInt32, 9);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_i32->GetSpineNode(0))) << op;
        auto g_bool = MakeUnaryGraph(op, { 2, 4 }, dtype::kBool, { 2, 4 }, dtype::kBool, 9);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_bool->GetSpineNode(0))) << op;
        auto g_r5 = MakeUnaryGraph(op, { 1, 1, 2, 2, 4 }, dtype::kInt32, { 1, 1, 2, 2, 4 }, dtype::kInt32, 9);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_r5->GetSpineNode(0))) << op;
    }

    // Erf, Sqrt, Log, Sin, Cos: unary float primitive rank 1-4.
    for (const std::string & op : { "Erf", "Sqrt", "Log", "Sin", "Cos" }) {
        auto g = MakeUnaryGraph(op, { 2, 4 }, dtype::kFloat16, { 2, 4 }, dtype::kFloat16);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0))) << op;
        auto g_i32 = MakeUnaryGraph(op, { 2, 4 }, dtype::kInt32, { 2, 4 }, dtype::kInt32);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_i32->GetSpineNode(0))) << op;
        auto g_r5 = MakeUnaryGraph(op, { 1, 1, 2, 2, 4 }, dtype::kFloat32, { 1, 1, 2, 2, 4 }, dtype::kFloat32);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_r5->GetSpineNode(0))) << op;
    }

    // HardSigmoid, HardSwish: unary float16/float32 matching I/O.
    for (const std::string & op : { "HardSigmoid", "HardSwish" }) {
        auto g = MakeUnaryGraph(op, { 2, 4 }, dtype::kFloat32, { 2, 4 }, dtype::kFloat32);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0))) << op;
        auto g_i32 = MakeUnaryGraph(op, { 2, 4 }, dtype::kInt32, { 2, 4 }, dtype::kInt32);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_i32->GetSpineNode(0))) << op;
        auto g_mis = MakeUnaryGraph(op, { 2, 4 }, dtype::kFloat32, { 2, 4 }, dtype::kFloat16);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_mis->GetSpineNode(0))) << op;
    }

    // Abs & Clip: all numeric scalar dtypes (not bool), rank 1-4.
    {
        auto g_abs_ok = MakeUnaryGraph("Abs", { 2, 4 }, dtype::kInt32, { 2, 4 }, dtype::kInt32);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_abs_ok->GetSpineNode(0)));
        auto g_abs_bool = MakeUnaryGraph("Abs", { 2, 4 }, dtype::kBool, { 2, 4 }, dtype::kBool);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_abs_bool->GetSpineNode(0)));

        SpineGraphTestBuilder b_clip("clip_ok");
        b_clip.AddInput("x", { 2, 4 }, dtype::kInt32);
        b_clip.AddInitializer("min", {}, dtype::kInt32);
        b_clip.AddInitializer("max", { 1 }, dtype::kInt32);
        b_clip.AddOutput("y", { 2, 4 }, dtype::kInt32);
        b_clip.AddNode("c", "Clip", { "x", "min", "max" }, { "y" });
        auto g_clip = b_clip.Build();
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_clip->GetSpineNode(0)));

        SpineGraphTestBuilder b_clip_bad("clip_bad_bound");
        b_clip_bad.AddInput("x", { 2, 4 }, dtype::kInt32);
        b_clip_bad.AddInitializer("min", { 2 }, dtype::kInt32);
        b_clip_bad.AddOutput("y", { 2, 4 }, dtype::kInt32);
        b_clip_bad.AddNode("c", "Clip", { "x", "min" }, { "y" });
        auto g_clip_bad = b_clip_bad.Build();
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_clip_bad->GetSpineNode(0)));
    }

    // Add, Sub, Mul, Div: FP16/FP32 matching dtypes, INCLUDING rank > 4 (C4).
    for (const std::string & op : { "Add", "Sub", "Mul", "Div" }) {
        auto g = MakeBinaryGraph(op, { 1, 2, 3, 4, 5 }, { 1, 2, 3, 4, 5 }, { 1, 2, 3, 4, 5 }, dtype::kFloat32);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0))) << op;
        auto g_i32 = MakeBinaryGraph(op, { 2, 4 }, { 2, 4 }, { 2, 4 }, dtype::kInt32);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_i32->GetSpineNode(0))) << op;
    }

    // Pow, PRelu, SwiGLU, GeGLU, Mod.
    {
        auto g_pow = MakeBinaryGraph("Pow", { 2, 4 }, { 1, 4 }, { 2, 4 }, dtype::kFloat32);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_pow->GetSpineNode(0)));
        auto g_pow_r5 =
            MakeBinaryGraph("Pow", { 1, 1, 1, 2, 4 }, { 1, 1, 1, 2, 4 }, { 1, 1, 1, 2, 4 }, dtype::kFloat32);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_pow_r5->GetSpineNode(0)));

        auto g_prelu_ok = MakeBinaryGraph("PRelu", { 2, 4 }, { 4 }, { 2, 4 }, dtype::kFloat32);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_prelu_ok->GetSpineNode(0)));
        // PRelu must reject broadcasting data to slope (input 0 shape != output shape).
        auto g_prelu_bad = MakeBinaryGraph("PRelu", { 1, 4 }, { 2, 4 }, { 2, 4 }, dtype::kFloat32);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_prelu_bad->GetSpineNode(0)));

        auto g_swiglu = MakeBinaryGraph("SwiGLU", { 2, 4 }, { 2, 4 }, { 2, 4 }, dtype::kFloat32, 28);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_swiglu->GetSpineNode(0)));
        auto g_swiglu_old = MakeBinaryGraph("SwiGLU", { 2, 4 }, { 2, 4 }, { 2, 4 }, dtype::kFloat32, 27);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_swiglu_old->GetSpineNode(0)));

        auto g_geglu = MakeBinaryGraph("GeGLU", { 2, 4 }, { 2, 4 }, { 2, 4 }, dtype::kFloat32, 29);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_geglu->GetSpineNode(0)));
        auto g_geglu_old = MakeBinaryGraph("GeGLU", { 2, 4 }, { 2, 4 }, { 2, 4 }, dtype::kFloat32, 28);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_geglu_old->GetSpineNode(0)));

        auto g_mod = MakeBinaryGraph("Mod", { 2, 4 }, { 1, 4 }, { 2, 4 }, dtype::kInt32, 10);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_mod->GetSpineNode(0)));
        auto g_mod_r5 =
            MakeBinaryGraph("Mod", { 1, 1, 1, 2, 4 }, { 1, 1, 1, 2, 4 }, { 1, 1, 1, 2, 4 }, dtype::kInt32, 10);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_mod_r5->GetSpineNode(0)));
    }
}

TEST(TileCompilerCapabilityDispatch, LogicalBitwiseCastAndQdqBoundaries) {
    // Logical ops: bool rank <= 4.
    {
        auto g_not = MakeUnaryGraph("Not", { 2, 4 }, dtype::kBool, { 2, 4 }, dtype::kBool, 1);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_not->GetSpineNode(0)));
        auto g_not_i32 = MakeUnaryGraph("Not", { 2, 4 }, dtype::kInt32, { 2, 4 }, dtype::kInt32, 1);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_not_i32->GetSpineNode(0)));

        for (const std::string & op : { "And", "Or", "Xor" }) {
            auto g = MakeBinaryGraph(op, { 2, 4 }, { 1, 4 }, { 2, 4 }, dtype::kBool, 7);
            EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0))) << op;
            auto g_r5 = MakeBinaryGraph(op, { 1, 1, 1, 2, 4 }, { 1, 1, 1, 2, 4 }, { 1, 1, 1, 2, 4 }, dtype::kBool, 7);
            EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_r5->GetSpineNode(0))) << op;
        }
    }

    // Bitwise ops: integer opset 18 rank <= 4; BitShift: uint + direction.
    {
        auto g_bnot = MakeUnaryGraph("BitwiseNot", { 2, 4 }, dtype::kInt32, { 2, 4 }, dtype::kInt32, 18);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_bnot->GetSpineNode(0)));
        auto g_bnot_f32 = MakeUnaryGraph("BitwiseNot", { 2, 4 }, dtype::kFloat32, { 2, 4 }, dtype::kFloat32, 18);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_bnot_f32->GetSpineNode(0)));

        for (const std::string & op : { "BitwiseAnd", "BitwiseOr", "BitwiseXor" }) {
            auto g = MakeBinaryGraph(op, { 2, 4 }, { 1, 4 }, { 2, 4 }, dtype::kUInt8, 18);
            EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0))) << op;
            auto g_old = MakeBinaryGraph(op, { 2, 4 }, { 2, 4 }, { 2, 4 }, dtype::kUInt8, 17);
            EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_old->GetSpineNode(0))) << op;
        }

        auto g_bs = MakeBinaryGraph("BitShift", { 2, 4 }, { 1, 4 }, { 2, 4 }, dtype::kUInt8, 11);
        g_bs->GetSpineNode(0)->AddAttribute("direction", std::string("LEFT"));
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_bs->GetSpineNode(0)));
        auto g_bs_signed = MakeBinaryGraph("BitShift", { 2, 4 }, { 2, 4 }, { 2, 4 }, dtype::kInt32, 11);
        g_bs_signed->GetSpineNode(0)->AddAttribute("direction", std::string("LEFT"));
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_bs_signed->GetSpineNode(0)));
    }

    // Cast: any supported scalar -> scalar.
    {
        auto g = MakeUnaryGraph("Cast", { 2, 4 }, dtype::kFloat32, { 2, 4 }, dtype::kBool);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0)));
        auto g_bad = MakeUnaryGraph("Cast", { 2, 4 }, dtype::kFloat32, { 2, 4 }, DLDataType{ kDLFloat, 8, 1 });
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_bad->GetSpineNode(0)));
    }

    // QuantizeLinear / DequantizeLinear: signed int8 + constant f32 scale/zp.
    {
        SpineGraphTestBuilder bq("q_ok");
        bq.AddInput("x", { 2, 4 }, dtype::kFloat32);
        bq.AddInitializer("s", {}, dtype::kFloat32);
        bq.AddInitializer("zp", {}, dtype::kInt8);
        bq.AddOutput("y", { 2, 4 }, dtype::kInt8);
        bq.AddNode("q", "QuantizeLinear", { "x", "s", "zp" }, { "y" });
        auto gq = bq.Build();
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*gq->GetSpineNode(0)));

        SpineGraphTestBuilder bq_u8("q_u8_reject");
        bq_u8.AddInput("x", { 2, 4 }, dtype::kFloat32);
        bq_u8.AddInitializer("s", {}, dtype::kFloat32);
        bq_u8.AddInitializer("zp", {}, dtype::kUInt8);
        bq_u8.AddOutput("y", { 2, 4 }, dtype::kUInt8);
        bq_u8.AddNode("q", "QuantizeLinear", { "x", "s", "zp" }, { "y" });
        auto gq_u8 = bq_u8.Build();
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*gq_u8->GetSpineNode(0)));

        SpineGraphTestBuilder bdq("dq_ok");
        bdq.AddInput("x", { 2, 4 }, dtype::kInt8);
        bdq.AddInitializer("s", {}, dtype::kFloat32);
        bdq.AddInitializer("zp", {}, dtype::kInt8);
        bdq.AddOutput("y", { 2, 4 }, dtype::kFloat32);
        bdq.AddNode("dq", "DequantizeLinear", { "x", "s", "zp" }, { "y" });
        auto gdq = bdq.Build();
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*gdq->GetSpineNode(0)));
    }
}

TEST(TileCompilerCapabilityDispatch, SpatialReductionIndexingConstantAndShapeBoundaries) {
    // DepthToSpace.
    {
        auto g = MakeUnaryGraph("DepthToSpace", { 1, 4, 2, 2 }, dtype::kFloat32, { 1, 1, 4, 4 }, dtype::kFloat32);
        g->GetSpineNode(0)->AddAttribute("blocksize", 2);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0)));
        g->GetSpineNode(0)->AddAttribute("data_format", std::string("NHWC"));
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0)));
    }

    // GridSample.
    {
        SpineGraphTestBuilder b("gs");
        b.AddInput("x", { 1, 3, 4, 4 }, dtype::kFloat32);
        b.AddInput("grid", { 1, 2, 2, 2 }, dtype::kFloat32);
        b.AddOutput("y", { 1, 3, 2, 2 }, dtype::kFloat32);
        auto & n = b.AddNode("gs", "GridSample", { "x", "grid" }, { "y" });
        n.SetSinceVersion(20);
        auto g = b.Build();
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0)));
        n.AddAttribute("mode", std::string("cubic"));
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0)));
    }

    // Resize.
    {
        SpineGraphTestBuilder b("resize");
        b.AddInput("x", { 1, 2, 2, 4 }, dtype::kFloat32);
        b.AddInitializer("roi", { 0 }, dtype::kFloat32);
        b.AddInitializer("scales", { 4 }, dtype::kFloat32);
        b.AddOutput("y", { 1, 4, 4, 4 }, dtype::kFloat32);
        auto & n = b.AddNode("r", "Resize", { "x", "roi", "scales" }, { "y" });
        n.AddAttribute("mode", std::string("nearest"));
        auto g = b.Build();
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0)));
        n.AddAttribute("antialias", 1);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0)));
    }

    // RotaryEmbedding.
    {
        SpineGraphTestBuilder b("rope");
        b.AddInput("x", { 1, 2, 4, 8 }, dtype::kFloat32);
        b.AddInput("cos", { 1, 4, 4 }, dtype::kFloat32);
        b.AddInput("sin", { 1, 4, 4 }, dtype::kFloat32);
        b.AddOutput("y", { 1, 2, 4, 8 }, dtype::kFloat32);
        b.AddNode("rope", "RotaryEmbedding", { "x", "cos", "sin" }, { "y" });
        auto g = b.Build();
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0)));
        g->GetSpineNode(0)->AddAttribute("unknown_attr", 1);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0)));
    }

    // Softmax / LogSoftmax (including opset < 13 static positive dim guard).
    for (const std::string & op : { "Softmax", "LogSoftmax" }) {
        auto g13 = MakeUnaryGraph(op, { 2, 4 }, dtype::kFloat32, { 2, 4 }, dtype::kFloat32, 13);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g13->GetSpineNode(0))) << op;

        auto g11_ok = MakeUnaryGraph(op, { 2, 4 }, dtype::kFloat32, { 2, 4 }, dtype::kFloat32, 11);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g11_ok->GetSpineNode(0))) << op;

        auto g11_dyn = MakeUnaryGraph(op, { -1, 4 }, dtype::kFloat32, { -1, 4 }, dtype::kFloat32, 11);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g11_dyn->GetSpineNode(0))) << op;
    }

    // ReduceMean / ReduceSum.
    for (const std::string & op : { "ReduceMean", "ReduceSum" }) {
        auto g = MakeUnaryGraph(op, { 2, 4, 6 }, dtype::kFloat32, { 2, 1, 1 }, dtype::kFloat32, 11);
        g->GetSpineNode(0)->AddAttribute("axes", SpineDims{ 1, 2 });
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0))) << op;

        auto g_noncontig = MakeUnaryGraph(op, { 2, 4, 6 }, dtype::kFloat32, { 1, 4, 1 }, dtype::kFloat32, 11);
        g_noncontig->GetSpineNode(0)->AddAttribute("axes", SpineDims{ 0, 2 });
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_noncontig->GetSpineNode(0))) << op;
    }

    // Gather & GatherElements.
    {
        SpineGraphTestBuilder bg("gather");
        bg.AddInput("x", { 4, 5 }, dtype::kFloat32);
        bg.AddInitializer("idx", { 2 }, dtype::kInt64);
        bg.AddOutput("y", { 2, 5 }, dtype::kFloat32);
        bg.AddNode("g", "Gather", { "x", "idx" }, { "y" });
        auto gg = bg.Build();
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*gg->GetSpineNode(0)));

        SpineGraphTestBuilder bg_dyn("gather_dyn");
        bg_dyn.AddInput("x", { 4, 5 }, dtype::kFloat32);
        bg_dyn.AddInput("idx", { 2 }, dtype::kInt64);
        bg_dyn.AddOutput("y", { 2, 5 }, dtype::kFloat32);
        bg_dyn.AddNode("g", "Gather", { "x", "idx" }, { "y" });
        auto gg_dyn = bg_dyn.Build();
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*gg_dyn->GetSpineNode(0)));

        SpineGraphTestBuilder bge("ge");
        bge.AddInput("x", { 4, 5 }, dtype::kFloat32);
        bge.AddInitializer("idx", { 2, 5 }, dtype::kInt64);
        bge.AddOutput("y", { 2, 5 }, dtype::kFloat32);
        bge.AddNode("ge", "GatherElements", { "x", "idx" }, { "y" });
        auto gge = bge.Build();
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*gge->GetSpineNode(0)));

        SpineGraphTestBuilder bge5("ge_r5");
        bge5.AddInput("x", { 1, 1, 1, 4, 5 }, dtype::kFloat32);
        bge5.AddInitializer("idx", { 1, 1, 1, 2, 5 }, dtype::kInt64);
        bge5.AddOutput("y", { 1, 1, 1, 2, 5 }, dtype::kFloat32);
        bge5.AddNode("ge5", "GatherElements", { "x", "idx" }, { "y" });
        auto gge5 = bge5.Build();
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*gge5->GetSpineNode(0)));
    }

    // ConstantOfShape: BOTH graph != nullptr and graph == nullptr paths (C3).
    {
        SpineGraphTestBuilder b("cos_ok");
        b.AddInitializer("shape", { 2 }, dtype::kInt64);
        b.AddOutput("y", { 2, 3 }, dtype::kFloat32);
        auto & node = b.AddNode("cos", "ConstantOfShape", { "shape" }, { "y" });
        node.SetSinceVersion(9);
        auto g = b.Build();
        g->AddInitializerData(
            MakeTensorProto<int64_t>("shape", ONNX_NAMESPACE::TensorProto_DataType_INT64, { 2 }, { 2, 3 }),
            /*is_constant=*/true);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0), g.get()));
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g->GetSpineNode(0), nullptr));

        // Rank-5 shape rejected on both graph-backed and graphless paths.
        SpineGraphTestBuilder b5("cos_r5");
        b5.AddInitializer("shape", { 5 }, dtype::kInt64);
        b5.AddOutput("y", { 1, 1, 1, 2, 3 }, dtype::kFloat32);
        auto & node5 = b5.AddNode("cos5", "ConstantOfShape", { "shape" }, { "y" });
        node5.SetSinceVersion(9);
        auto g5 = b5.Build();
        g5->AddInitializerData(
            MakeTensorProto<int64_t>("shape", ONNX_NAMESPACE::TensorProto_DataType_INT64, { 5 }, { 1, 1, 1, 2, 3 }),
            /*is_constant=*/true);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g5->GetSpineNode(0), g5.get()));
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g5->GetSpineNode(0), nullptr));
    }

    // Squeeze, Unsqueeze, Transpose, Reshape, Slice.
    {
        auto g_sq = MakeUnaryGraph("Squeeze", { 2, 1, 4 }, dtype::kFloat32, { 2, 4 }, dtype::kFloat32);
        g_sq->GetSpineNode(0)->AddAttribute("axes", SpineDims{ 1 });
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_sq->GetSpineNode(0)));

        auto g_unsq = MakeUnaryGraph("Unsqueeze", { 2, 4 }, dtype::kFloat32, { 2, 1, 4 }, dtype::kFloat32);
        g_unsq->GetSpineNode(0)->AddAttribute("axes", SpineDims{ 1 });
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_unsq->GetSpineNode(0)));
        auto g_unsq_bad = MakeUnaryGraph("Unsqueeze", { 2, 4 }, dtype::kFloat32, { 2, 1, 4 }, dtype::kFloat32);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_unsq_bad->GetSpineNode(0)));

        auto g_tr = MakeUnaryGraph("Transpose", { 2, 3, 4 }, dtype::kInt8, { 4, 3, 2 }, dtype::kInt8);
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_tr->GetSpineNode(0)));
        auto g_tr5 = MakeUnaryGraph("Transpose", { 1, 1, 2, 3, 4 }, dtype::kInt8, { 1, 1, 4, 3, 2 }, dtype::kInt8);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_tr5->GetSpineNode(0)));

        // Reshape: 1-input with shape attr or 2-input with constant shape.
        auto g_rs1 = MakeUnaryGraph("Reshape", { 2, 4 }, dtype::kFloat32, { 8 }, dtype::kFloat32);
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_rs1->GetSpineNode(0)));
        g_rs1->GetSpineNode(0)->AddAttribute("shape", SpineDims{ 8 });
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_rs1->GetSpineNode(0)));

        SpineGraphTestBuilder b_rs2("reshape2");
        b_rs2.AddInput("x", { 2, 4 }, dtype::kFloat32);
        b_rs2.AddInitializer("s", { 1 }, dtype::kInt64);
        b_rs2.AddOutput("y", { 8 }, dtype::kFloat32);
        b_rs2.AddNode("rs", "Reshape", { "x", "s" }, { "y" });
        auto g_rs2 = b_rs2.Build();
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_rs2->GetSpineNode(0)));

        SpineGraphTestBuilder b_rs2_dyn("reshape2_dyn");
        b_rs2_dyn.AddInput("x", { 2, 4 }, dtype::kFloat32);
        b_rs2_dyn.AddInput("s", { 1 }, dtype::kInt64);
        b_rs2_dyn.AddOutput("y", { 8 }, dtype::kFloat32);
        b_rs2_dyn.AddNode("rs", "Reshape", { "x", "s" }, { "y" });
        auto g_rs2_dyn = b_rs2_dyn.Build();
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_rs2_dyn->GetSpineNode(0)));

        // Slice: positive constant steps accepted, negative step rejected.
        SpineGraphTestBuilder b_sl("slice");
        b_sl.AddInput("x", { 4, 6 }, dtype::kFloat32);
        b_sl.AddInitializer("starts", { 1 }, dtype::kInt64);
        b_sl.AddInitializer("ends", { 1 }, dtype::kInt64);
        b_sl.AddInitializer("axes", { 1 }, dtype::kInt64);
        b_sl.AddInitializer("steps", { 1 }, dtype::kInt64);
        b_sl.AddOutput("y", { 2, 6 }, dtype::kFloat32);
        auto & sl = b_sl.AddNode("sl", "Slice", { "x", "starts", "ends", "axes", "steps" }, { "y" });
        sl.AddAttribute("steps", SpineDims{ 2 });
        auto g_sl = b_sl.Build();
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*g_sl->GetSpineNode(0)));
        sl.Attributes().erase("steps");
        sl.AddAttribute("steps", SpineDims{ -1 });
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g_sl->GetSpineNode(0)));
    }
}

TEST(TileCompilerCapabilityDispatch, CheckAndLegalizeGraphAdaptsLayoutAndRejectsUnsupported) {
    // Standard-domain NCHW 4D AveragePool passes CheckAndLegalizeGraph via channel-last view.
    auto g_ok = MakeUnaryGraph("AveragePool", { 1, 3, 4, 4 }, dtype::kFloat32, { 1, 3, 2, 2 }, dtype::kFloat32);
    EXPECT_NO_THROW(SpineTileCompilerCapability::CheckAndLegalizeGraph(*g_ok));

    // Unsupported op throws during CheckAndLegalizeGraph.
    auto g_bad = MakeUnaryGraph("LeakyRelu", { 1, 3, 4, 4 }, dtype::kFloat32, { 1, 3, 4, 4 }, dtype::kFloat32);
    EXPECT_THROW(SpineTileCompilerCapability::CheckAndLegalizeGraph(*g_bad), std::exception);
}

}  // namespace
}  // namespace spacemit::backend
