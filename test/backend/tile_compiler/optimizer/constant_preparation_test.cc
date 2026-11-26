// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"

namespace spacemit::optimizer_test {
TEST(OptimizerConstantPreparation, BroadcastConstantChainFoldsToOwnedExportedValue) {
    SpineGraphTestBuilder builder("optimizer_constant_output");
    builder.AddInitializer("a", { 2, 1 }, core::dtype::kFloat32);
    builder.AddInitializer("b", { 1, 3 }, core::dtype::kFloat32);
    builder.AddTensor("sum", { 2, 3 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
    builder.AddNode("add", "Add", { "a", "b" }, { "sum" });
    builder.AddNode("relu", "Relu", { "sum" }, { "y" });
    OptimizedGraph optimized(builder.Build(),
                             {
                                 { "a", Bytes<float>({ -2, 3 })    },
                                 { "b", Bytes<float>({ -1, 1, 2 }) }
    });
    EXPECT_TRUE(optimized.Forward("pd_op.add").empty());
    EXPECT_TRUE(optimized.Forward("pd_op.relu").empty());
    EXPECT_TRUE(optimized.Prepared("pd_op.add").empty());
    EXPECT_TRUE(optimized.Prepared("pd_op.relu").empty());
    ASSERT_EQ(optimized.Forward("pd_op.module_init").size(), 1u);
    auto output = optimized.imported.outputs[0];
    ASSERT_NE(output.defining_op(), nullptr);
    ASSERT_EQ(output.defining_op()->name(), "pd_op.copy");
    EXPECT_TRUE(OptimizedGraph::OwnedByInit(output.defining_op()->operand_source(0)));
    EXPECT_EQ(optimized.PreparedData(output), (std::vector<double>{ 0, 0, 0, 2, 4, 5 }));
    EXPECT_EQ(pir::ValueDims(output), (SpineDims{ 2, 3 }));
    EXPECT_EQ(optimized.imported.output_names, (std::vector<std::string>{ "y" }));
}

TEST(OptimizerConstantPreparation, RuntimeDependentMultiplyRemainsInForward) {
    SpineGraphTestBuilder builder("optimizer_runtime_dependent_binary");
    builder.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
    builder.AddInitializer("factor", { 3 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
    builder.AddNode("multiply", "Mul", { "x", "factor" }, { "y" });
    OptimizedGraph optimized(builder.Build(), {
                                                  { "factor", Bytes<float>({ 2, 3, 4 }) }
    });
    const auto     multiply = optimized.Forward("pd_op.multiply");
    ASSERT_EQ(multiply.size(), 1u);
    EXPECT_EQ(multiply.front()->operand_source(0), optimized.imported.inputs[0]);
    EXPECT_TRUE(OptimizedGraph::OwnedByInit(multiply.front()->operand_source(1)));
    EXPECT_EQ(optimized.PreparedData(multiply.front()->operand_source(1)), (std::vector<double>{ 2, 3, 4 }));
    EXPECT_TRUE(optimized.Prepared("pd_op.multiply").empty());
    ASSERT_EQ(optimized.Forward("pd_op.module_init").size(), 1u);
    EXPECT_EQ(optimized.imported.outputs[0], multiply.front()->result(0));
    optimized.ExpectInitIndependentOfInputs();
}

// A constant weight that only needs a layout permute must be prepared once;
// otherwise every inference re-permutes data that never changes.
TEST(OptimizerConstantPreparation, ConstantPermuteMovesToInit) {
    SpineGraphTestBuilder builder("optimizer_constant_permute");
    builder.AddInput("x", { 3, 2 }, core::dtype::kFloat32);
    builder.AddInitializer("w", { 2, 3 }, core::dtype::kFloat32);
    builder.AddTensor("wt", { 3, 2 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 3, 2 }, core::dtype::kFloat32);
    builder.AddNode("transpose", "Transpose", { "w" }, { "wt" }).AddAttribute("perm", std::vector<int64_t>{ 1, 0 });
    builder.AddNode("multiply", "Mul", { "x", "wt" }, { "y" });
    OptimizedGraph optimized(builder.Build(), {
                                                  { "w", Bytes<float>({ 1, 2, 3, 4, 5, 6 }) }
    });
    EXPECT_TRUE(optimized.Forward("pd_op.permute_single_axis").empty());
    EXPECT_EQ(optimized.Prepared("pd_op.permute_single_axis").size(), 1u);
    ASSERT_EQ(optimized.Forward("pd_op.multiply").size(), 1u);
    optimized.ExpectInitIndependentOfInputs();
}

// UINT8 constant weights (DynamicQuantizeLSTM) dequantize at init like INT8
// ones; leaving the DQ in Forward re-expands the whole weight every inference.
TEST(OptimizerConstantPreparation, ConstantUint8DequantizeMovesToInit) {
    SpineGraphTestBuilder builder("optimizer_constant_u8_dq");
    builder.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
    builder.AddInitializer("w", { 2, 3 }, core::dtype::kUInt8);
    builder.AddInitializer("scale", { 1 }, core::dtype::kFloat32);
    builder.AddInitializer("zero", { 1 }, core::dtype::kUInt8);
    builder.AddTensor("wf", { 2, 3 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
    builder.AddNode("dq", "DequantizeLinear", { "w", "scale", "zero" }, { "wf" });
    builder.AddNode("multiply", "Mul", { "x", "wf" }, { "y" });
    OptimizedGraph optimized(builder.Build(), {
                                                  { "w",     Bytes<uint8_t>({ 130, 126, 128, 132, 120, 140 }) },
                                                  { "scale", Bytes<float>({ 0.5f })                           },
                                                  { "zero",  Bytes<uint8_t>({ 128 })                          }
    });
    EXPECT_TRUE(optimized.Forward("pd_op.dequantize_linear").empty());
    EXPECT_EQ(optimized.Prepared("pd_op.dequantize_linear").size(), 1u);
    optimized.ExpectInitIndependentOfInputs();
}
}  // namespace spacemit::optimizer_test
