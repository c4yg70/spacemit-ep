// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"

namespace spacemit::optimizer_test {
TEST(OptimizerDirectConv, K5S1UsesMmt4dWeightPreparation) {
    SpineGraphTestBuilder builder("optimizer_k5s1_mmt4d");
    InitializerData       data;
    builder.AddInput("x", { 1, 7, 7, 48 }, core::dtype::kInt8);
    builder.AddInitializer("w", { 64, 48, 5, 5 }, core::dtype::kInt8);
    data["w"] = Bytes(std::vector<int8_t>(64 * 48 * 25, 1));
    for (const auto name : { "x", "w", "y" }) {
        builder.AddInitializer(std::string(name) + "s", { 1 }, core::dtype::kFloat32);
        builder.AddInitializer(std::string(name) + "z", { 1 }, core::dtype::kInt8);
        data[std::string(name) + "s"] = Bytes<float>({ .25f });
        data[std::string(name) + "z"] = Bytes<int8_t>({ 0 });
    }
    builder.AddTensor("xf", { 1, 7, 7, 48 }, core::dtype::kFloat32);
    builder.AddTensor("wf", { 64, 48, 5, 5 }, core::dtype::kFloat32);
    builder.AddTensor("yf", { 1, 7, 7, 64 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 1, 7, 7, 64 }, core::dtype::kInt8);
    builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xf" });
    builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wf" });
    builder.AddNode("conv", "Conv", { "xf", "wf" }, { "yf" }).AddAttribute("pads", std::vector<int>{ 2, 2, 2, 2 });
    builder.AddNode("q", "QuantizeLinear", { "yf", "ys", "yz" }, { "y" });
    OptimizedGraph optimized(builder.Build(), data);
    ASSERT_EQ(optimized.Forward("pd_op.conv2d_im2col_mmt4d").size(), 1u);
    EXPECT_TRUE(optimized.Forward("pd_op.conv2d_direct").empty());
    EXPECT_EQ(optimized.Prepared("pd_op.conv2d_mmt4d_pack_weight").size(), 1u);
    EXPECT_TRUE(optimized.Prepared("pd_op.conv2d_direct_pack_weight").empty());
    optimized.ExpectInitIndependentOfInputs();
}

TEST(OptimizerDirectConv, K5S1FilterKeepsNeighboringDirectGeometries) {
    cinn::hlir::framework::TargetCapabilities caps;
    caps.arch_info.fields.core_ext_info.fields.ime = 2;
    caps.arch_info.fields.vector_info              = 128;
    caps.kernel_capabilities                       = cinn::backends::kSpeKernelIme2;
    auto *     context                             = pir::IrContext::Instance();
    const auto i8                                  = pir::Int8Type::get(context);
    EXPECT_FALSE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, i8, { 5, 5 }, { 1, 1 }, { 1, 1 }, 1, 48));
    EXPECT_TRUE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, i8, { 3, 3 }, { 1, 1 }, { 1, 1 }, 1, 48));
    EXPECT_TRUE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, i8, { 7, 7 }, { 2, 2 }, { 1, 1 }, 1, 48));
    caps.arch_info.fields.core_ext_info.fields.ime = 1;
    caps.arch_info.fields.vector_info              = 32;
    caps.kernel_capabilities                       = cinn::backends::kSpeKernelIme1;
    EXPECT_TRUE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, i8, { 5 }, { 1 }, { 1 }, 1, 48));
}

TEST(OptimizerDirectConv, Conv1dRetainsItsRankAndOwnsPreparedWeights) {
    SpineGraphTestBuilder builder("optimizer_direct_conv1d");
    constexpr auto        dynamic = core::kSpineDynamicDim;
    builder.AddInput("x", { dynamic, dynamic, 6 }, core::dtype::kInt8);
    builder.AddInitializer("w", { 10, 3, 3 }, core::dtype::kInt8);
    builder.AddInitializer("xs", { 1 }, core::dtype::kFloat32);
    builder.AddInitializer("xz", { 1 }, core::dtype::kInt8);
    builder.AddInitializer("ws", { 1 }, core::dtype::kFloat32);
    builder.AddInitializer("wz", { 1 }, core::dtype::kInt8);
    builder.AddTensor("xf", { dynamic, dynamic, 6 }, core::dtype::kFloat32);
    builder.AddTensor("wf", { 10, 3, 3 }, core::dtype::kFloat32);
    builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xf" });
    builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wf" });
    builder.AddInitializer("b", { 10 }, core::dtype::kFloat32);
    builder.AddOutput("y", { dynamic, dynamic, 10 }, core::dtype::kFloat32);
    auto & conv = builder.AddNode("conv", "Conv", { "xf", "wf", "b" }, { "y" });
    conv.AddAttribute("group", 2);
    conv.AddAttribute("pads", std::vector<int>{ 1, 1 });
    OptimizedGraph optimized(builder.Build(), {
                                                  { "w", Bytes(std::vector<int8_t>(90, 1)) },
                                                  { "xs", Bytes<float>({ .5f }) },
                                                  { "xz", Bytes<int8_t>({ 3 }) },
                                                  { "ws", Bytes<float>({ .25f }) },
                                                  { "wz", Bytes<int8_t>({ 0 }) },
                                                  { "b", Bytes(std::vector<float>(10, .5f)) },
    });
    const auto     caps       = DefaultTestCapabilities();
    const bool     has_direct = caps.HasIme2() && caps.VlenBits() == 1024;
    const auto     direct     = optimized.Forward(has_direct ? "pd_op.conv1d_direct" : "pd_op.conv1d_im2col_mmt4d");
    ASSERT_EQ(direct.size(), 1u);
    auto * op = direct.front();
    EXPECT_EQ(op->attribute<pir::StrAttribute>("data_format").AsString(), "NWC");
    EXPECT_EQ(pir::IntAttr(op, "group"), 2);
    EXPECT_EQ(pir::IntArrayAttr(op, "kernel_size"), (SpineDims{ 3 }));
    EXPECT_EQ(pir::IntArrayAttr(op, "logical_weight_shape"), (SpineDims{ 10, 3, 3 }));
    EXPECT_EQ(pir::ValueDims(op->operand_source(0)).size(), 3u);
    EXPECT_EQ(pir::ValueDims(op->result(0)).size(), 3u);
    EXPECT_EQ(pir::ValueDims(op->operand_source(1)).size(), has_direct ? 6u : 5u);
    EXPECT_TRUE(OptimizedGraph::OwnedByInit(op->operand_source(1)));
    EXPECT_EQ(
        optimized.Prepared(has_direct ? "pd_op.conv1d_direct_pack_weight" : "pd_op.conv1d_mmt4d_pack_weight").size(),
        1u);
    EXPECT_TRUE(optimized.Forward("pd_op.conv2d_direct").empty());
    EXPECT_EQ(optimized.imported.outputs[0], op->result(0));
    optimized.ExpectInitIndependentOfInputs();
}

TEST(OptimizerDirectConv, FloatingConv1dKeepsMmt4dWithoutARegisteredDirectKernel) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        SpineGraphTestBuilder builder("optimizer_floating_conv1d");
        builder.AddInput("x", { 1, 17, 6 }, dtype);
        builder.AddInitializer("w", { 10, 6, 3 }, dtype);
        builder.AddOutput("y", { 1, 17, 10 }, dtype);
        auto & conv = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.AddAttribute("pads", std::vector<int>{ 1, 1 });
        InitializerData data;
        data["w"] = std::vector<uint8_t>(180 * core::DTypeBytes(dtype), 0);
        OptimizedGraph optimized(builder.Build(), data);
        EXPECT_EQ(optimized.Forward("pd_op.conv1d_im2col_mmt4d").size(), 1u);
        EXPECT_TRUE(optimized.Forward("pd_op.conv1d_direct").empty());
    }
}

TEST(OptimizerDirectConv, ExcessiveLeftPaddingKeepsTheGeneralAlgorithm) {
    SpineGraphTestBuilder builder("optimizer_direct_left_padding");
    InitializerData       data;
    builder.AddInput("x", { 1, 3, 3, 16 }, core::dtype::kInt8);
    builder.AddInitializer("w", { 16, 16, 3, 3 }, core::dtype::kInt8);
    data["w"] = Bytes(std::vector<int8_t>(16 * 16 * 9, 1));
    for (const auto name : { "x", "w", "y" }) {
        builder.AddInitializer(std::string(name) + "s", { 1 }, core::dtype::kFloat32);
        builder.AddInitializer(std::string(name) + "z", { 1 }, core::dtype::kInt8);
        data[std::string(name) + "s"] = Bytes<float>({ .25f });
        data[std::string(name) + "z"] = Bytes<int8_t>({ 0 });
    }
    builder.AddTensor("xf", { 1, 3, 3, 16 }, core::dtype::kFloat32);
    builder.AddTensor("wf", { 16, 16, 3, 3 }, core::dtype::kFloat32);
    builder.AddTensor("yf", { 1, 3, 35, 16 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 1, 3, 35, 16 }, core::dtype::kInt8);
    builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xf" });
    builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wf" });
    builder.AddNode("conv", "Conv", { "xf", "wf" }, { "yf" }).AddAttribute("pads", std::vector<int>{ 1, 17, 1, 17 });
    builder.AddNode("q", "QuantizeLinear", { "yf", "ys", "yz" }, { "y" });
    OptimizedGraph optimized(builder.Build(), data);
    EXPECT_TRUE(optimized.Forward("pd_op.conv2d_direct").empty());
    ASSERT_EQ(optimized.Forward("pd_op.conv2d_im2col_mmt4d").size(), 1u);
}
}  // namespace spacemit::optimizer_test
