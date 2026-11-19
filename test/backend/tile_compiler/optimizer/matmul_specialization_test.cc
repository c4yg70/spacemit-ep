// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"

namespace spacemit::optimizer_test {
TEST(OptimizerRuntimeMatmul, QuantizedRuntimeRhsIsADefaultConsumerCapability) {
    SpineGraphTestBuilder builder("runtime_matmul_qdq_boundary");
    InitializerData       data;
    builder.AddInput("a", { 2, 1, 32, 67 }, core::dtype::kInt8);
    builder.AddInput("b", { 1, 3, 67, 32 }, core::dtype::kInt8);
    builder.AddTensor("ar", { 2, 1, 32, 67 }, core::dtype::kFloat32);
    builder.AddTensor("br", { 1, 3, 67, 32 }, core::dtype::kFloat32);
    builder.AddTensor("yr", { 2, 3, 32, 32 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 3, 32, 32 }, core::dtype::kInt8);
    for (const auto & name : { "a", "b", "y" }) {
        const std::string prefix(name);
        builder.AddInitializer(prefix + "s", { 1 }, core::dtype::kFloat32);
        builder.AddInitializer(prefix + "z", { 1 }, core::dtype::kInt8);
        data[prefix + "s"] = Bytes<float>({ .125f });
        data[prefix + "z"] = Bytes<int8_t>({ int8_t(prefix == "b" ? -5 : 7) });
    }
    builder.AddNode("a_dq", "DequantizeLinear", { "a", "as", "az" }, { "ar" });
    builder.AddNode("b_dq", "DequantizeLinear", { "b", "bs", "bz" }, { "br" });
    builder.AddNode("mm", "MatMul", { "ar", "br" }, { "yr" });
    builder.AddNode("y_q", "QuantizeLinear", { "yr", "ys", "yz" }, { "y" });
    auto graph  = builder.Build();
    auto shared = cinn::tile_compiler::SpineGraphImporter::Import(*graph, data);
    cinn::tile_compiler::RunPassesFrontendCommon(shared);
    size_t dqs = 0, qs = 0;
    for (auto & op : *shared.program->block()) {
        dqs += op.name() == "pd_op.dequantize_linear";
        qs += op.name() == "pd_op.quantize_linear";
        if (op.name() == "pd_op.matmul") {
            EXPECT_TRUE(pir::ValueDtype(op.result(0)).isa<pir::Float32Type>());
        }
    }
    EXPECT_EQ(dqs, 2u);
    EXPECT_EQ(qs, 1u);
    auto native = cinn::tile_compiler::SpineGraphImporter::Import(*graph, data);
    cinn::tile_compiler::FrontendOptimizer::Optimize(native, DefaultTestTarget());
    size_t matrices = 0;
    for (auto & op : *native.program->block()) {
        EXPECT_NE(op.name(), "pd_op.dequantize_linear");
        EXPECT_NE(op.name(), "pd_op.quantize_linear");
        if (op.name() != "pd_op.matmul_mmt4d") {
            continue;
        }
        ++matrices;
        EXPECT_TRUE(pir::ValueDtype(op.result(0)).isa<pir::Int8Type>());
        EXPECT_EQ(op.operand_source(0), native.inputs[0]);
        EXPECT_EQ(op.operand_source(1), native.inputs[1]);
        EXPECT_EQ(op.attribute<pir::Int64Attribute>("epilogue").data(), 140);
        EXPECT_TRUE(OptimizedGraph::OwnedByInit(op.operand_source(6)));
        EXPECT_EQ(native.quantization_context.Read(OptimizedGraph::PreparedSource(op.operand_source(6))),
                  (std::vector<double>{ -5 }));
    }
    EXPECT_EQ(matrices, 1u);
}

TEST(OptimizerRuntimeMatmul, SpecializationPreservesSymbolicAndZeroBroadcastExtents) {
    for (bool symbolic : { false, true }) {
        SCOPED_TRACE(symbolic);
        const int64_t         extent = symbolic ? core::kSpineDynamicDim : 0;
        SpineGraphTestBuilder builder("runtime_matmul_broadcast_extents");
        builder.AddInput("a", { extent, 32, 67 }, core::dtype::kFloat32);
        builder.AddInput("b", { 1, 67, 32 }, core::dtype::kFloat32);
        builder.AddOutput("y", { extent, 32, 32 }, core::dtype::kFloat32);
        builder.AddNode("mm", "MatMul", { "a", "b" }, { "y" });
        OptimizedGraph optimized(builder.Build());
        const auto     matrices = optimized.Forward("pd_op.matmul_mmt4d");
        ASSERT_EQ(matrices.size(), 1u);
        auto * mm = matrices.front();
        EXPECT_EQ(mm->operand_source(0), optimized.imported.inputs.at(0));
        EXPECT_EQ(mm->operand_source(1), optimized.imported.inputs.at(1));
        EXPECT_EQ(optimized.imported.outputs.at(0), mm->result(0));
        EXPECT_EQ(pir::ValueDims(mm->result(0)), (SpineDims{ extent, 32, 32 }));
    }
}
}  // namespace spacemit::optimizer_test
