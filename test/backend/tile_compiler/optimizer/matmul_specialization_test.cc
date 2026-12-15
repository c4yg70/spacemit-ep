// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"

namespace spacemit::optimizer_test {
TEST(OptimizerDynamicQuantizeMatMul, ImportConnectsDynamicActivationAndColumnWeightEncodings) {
    using namespace core::dtype;
    SpineGraphTestBuilder builder("dynamic_quantize_matmul_import");
    builder.AddInput("a", { 2, 3 }, kFloat32);
    builder.AddInitializer("b", { 3, 4 }, kInt8);
    builder.AddInitializer("scale", { 4 }, kFloat32);
    builder.AddInitializer("zero", { 4 }, kInt8);
    builder.AddOutput("y", { 2, 4 }, kFloat32);
    auto & node     = builder.AddNode("dq_matmul", "DynamicQuantizeMatMul", { "a", "b", "scale", "zero" }, { "y" });
    node.OpDomain() = "com.microsoft";
    node.SetSinceVersion(1);
    auto graph    = builder.Build();
    auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    ASSERT_EQ(imported.program->block()->size(), 4u);
    auto * matmul = imported.outputs.at(0).defining_op();
    ASSERT_EQ(matmul->name(), "pd_op.matmul");
    EXPECT_FALSE(matmul->operand_source(2));
    EXPECT_EQ(pir::SourceOf(*matmul), &node);

    auto * activation_dq = matmul->operand_source(0).defining_op();
    ASSERT_NE(activation_dq, nullptr);
    ASSERT_EQ(activation_dq->name(), "pd_op.dequantize_linear");
    EXPECT_EQ(activation_dq->attribute<pir::StrAttribute>("quantize_type").AsString(), "pertensor");
    EXPECT_TRUE(pir::ValueDtype(activation_dq->result(0)).isa<pir::Float32Type>());
    auto * dynamic_q = activation_dq->operand_source(0).defining_op();
    ASSERT_NE(dynamic_q, nullptr);
    ASSERT_EQ(dynamic_q->name(), "pd_op.dynamic_quantize_linear");
    EXPECT_EQ(dynamic_q->operand_source(0), imported.inputs.at(0));
    ASSERT_EQ(dynamic_q->num_results(), 3u);
    for (size_t i = 0; i < dynamic_q->num_results(); ++i) {
        EXPECT_EQ(activation_dq->operand_source(i), dynamic_q->result(i));
    }
    EXPECT_EQ(pir::ValueDims(dynamic_q->result(0)), (SpineDims{ 2, 3 }));
    EXPECT_TRUE(pir::ValueDtype(dynamic_q->result(0)).isa<pir::Int8Type>());
    EXPECT_TRUE(pir::ValueDtype(dynamic_q->result(1)).isa<pir::Float32Type>());
    EXPECT_TRUE(pir::ValueDtype(dynamic_q->result(2)).isa<pir::Int8Type>());
    EXPECT_TRUE(pir::ValueDims(dynamic_q->result(1)).empty());
    EXPECT_TRUE(pir::ValueDims(dynamic_q->result(2)).empty());

    auto * weight_dq = matmul->operand_source(1).defining_op();
    ASSERT_NE(weight_dq, nullptr);
    ASSERT_EQ(weight_dq->name(), "pd_op.dequantize_linear");
    EXPECT_EQ(pir::ValueDims(weight_dq->result(0)), (SpineDims{ 3, 4 }));
    EXPECT_TRUE(pir::ValueDtype(weight_dq->result(0)).isa<pir::Float32Type>());
    EXPECT_EQ(weight_dq->attribute<pir::Int64Attribute>("axis").data(), 1);
    for (size_t i = 0; i < imported.tensor_data.Initializers().size(); ++i) {
        EXPECT_EQ(weight_dq->operand_source(i), imported.tensor_data.Initializers()[i]);
    }

    const InitializerData data{
        { "b", std::vector<uint8_t>(12, 2) },
        { "scale", Bytes<float>({ .5f, .25f, .125f, .0625f }) },
        { "zero", std::vector<uint8_t>(4, 0) }
    };
    OptimizedGraph optimized(std::move(graph), data, /*default_consumer=*/true);
    auto *         fused = optimized.imported.outputs.at(0).defining_op();
    ASSERT_EQ(fused->name(), "pd_op.matmul_mmt4d_constant");
    ASSERT_EQ(fused->num_operands(), 9u);
    EXPECT_TRUE(pir::ValueDtype(fused->result(0)).isa<pir::Float32Type>());
    EXPECT_TRUE(OptimizedGraph::OwnedByInit(fused->operand_source(1)));
    const auto * forward_dynq = fused->operand_source(0).defining_op();
    ASSERT_NE(forward_dynq, nullptr);
    EXPECT_EQ(forward_dynq->name(), "pd_op.dynamic_quantize_linear");
    const auto * col_scale = fused->operand_source(6).defining_op();
    const auto * col_mul   = fused->operand_source(7).defining_op();
    ASSERT_NE(col_scale, nullptr);
    ASSERT_NE(col_mul, nullptr);
    ASSERT_EQ(col_scale->name(), "pd_op.col_scale");
    ASSERT_EQ(col_mul->name(), "pd_op.multiply");
    EXPECT_EQ(col_scale->operand_source(0), forward_dynq->result(1));
    EXPECT_TRUE(OptimizedGraph::OwnedByInit(col_mul->operand_source(0)));
    const auto * zp_cast = col_mul->operand_source(1).defining_op();
    ASSERT_NE(zp_cast, nullptr);
    EXPECT_EQ(zp_cast->name(), "pd_op.cast");
    EXPECT_EQ(zp_cast->operand_source(0), forward_dynq->result(2));
    EXPECT_TRUE(pir::ValueDtype(zp_cast->result(0)).isa<pir::Int32Type>());
    EXPECT_EQ(optimized.Prepared("pd_op.col_sum").size(), 1U);
    EXPECT_TRUE(optimized.Forward("pd_op.col_sum").empty());
    EXPECT_TRUE(optimized.Forward("pd_op.dequantize_linear").empty());
}

TEST(OptimizerDynamicQuantizeMatMul, FoldsPrivateFp16CastIntoInt8Dequant) {
    using namespace core::dtype;
    for (const bool expose_fp32 : { false, true }) {
        SpineGraphTestBuilder builder("dynamic_matmul_cast_boundary");
        builder.AddInput("a", { 2, 3 }, kFloat32);
        builder.AddInitializer("b", { 3, 2 }, kInt8);
        builder.AddInitializer("scale", { 1 }, kFloat32);
        if (expose_fp32) {
            builder.AddOutput("real", { 2, 2 }, kFloat32);
        } else {
            builder.AddTensor("real", { 2, 2 }, kFloat32);
        }
        builder.AddOutput("half", { 2, 2 }, kFloat16);
        auto & node     = builder.AddNode("dq_matmul", "DynamicQuantizeMatMul", { "a", "b", "scale" }, { "real" });
        node.OpDomain() = "com.microsoft";
        node.SetSinceVersion(1);
        builder.AddNode("cast", "Cast", { "real" }, { "half" }).AddAttribute("to", 10);
        const InitializerData data{
            { "b",     Bytes<int8_t>({ 2, -1, 3, 4, 5, -6 }) },
            { "scale", Bytes<float>({ .125f })               }
        };
        OptimizedGraph optimized(builder.Build(), data, /*default_consumer=*/true);
        const auto     half = optimized.imported.outputs.back();
        EXPECT_TRUE(pir::ValueDtype(half).isa<pir::Float16Type>());
        auto * producer = half.defining_op();
        if (expose_fp32) {
            ASSERT_EQ(producer->name(), "pd_op.cast");
            EXPECT_EQ(producer->operand_source(0), optimized.imported.outputs.front());
            producer = producer->operand_source(0).defining_op();
        }
        ASSERT_EQ(producer->name(), "pd_op.matmul_mmt4d_constant");
        EXPECT_EQ(producer->attribute<pir::StrAttribute>("precision").AsString(), "int8");
        EXPECT_TRUE(pir::ValueDtype(producer->result(0)).isa<pir::Float16Type>() == !expose_fp32);
        EXPECT_EQ(producer->operand_source(6).defining_op()->name(), "pd_op.col_scale");
    }
}

TEST(OptimizerDynamicQuantizeMatMul, SpecializesFp16PirMatmulWithF32Encodings) {
    using namespace core::dtype;
    SpineGraphTestBuilder builder("dynamic_matmul_fp16_pir");
    builder.AddInput("a", { 2, 3 }, kFloat32);
    builder.AddInitializer("b", { 3, 2 }, kInt8);
    builder.AddInitializer("scale", { 1 }, kFloat32);
    builder.AddOutput("y", { 2, 2 }, kFloat32);
    auto & node     = builder.AddNode("dq_matmul", "DynamicQuantizeMatMul", { "a", "b", "scale" }, { "y" });
    node.OpDomain() = "com.microsoft";
    node.SetSinceVersion(1);
    const InitializerData data{
        { "b",     Bytes<int8_t>({ 2, -1, 3, 4, 5, -6 }) },
        { "scale", Bytes<float>({ .125f })               }
    };
    auto       graph    = builder.Build();
    auto       imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
    auto *     matmul   = imported.outputs.front().defining_op();
    auto *     ctx      = matmul->ir_context();
    const auto fp16     = pir::Float16Type::get(ctx);
    auto       result   = matmul->result(0);
    for (uint32_t i = 0; i < 2; ++i) {
        auto * dq = matmul->operand_source(i).defining_op();
        matmul->operand(i).set_source(dq->operand_source(0));
        matmul->operand(3 + 2 * i).set_source(dq->operand_source(1));
        matmul->operand(4 + 2 * i).set_source(dq->operand_source(2));
        matmul->set_attribute("quantize_type_" + std::to_string(i), pir::StrAttribute::get(ctx, "pertensor"));
    }
    result.set_type(pir::MakeTensorType(ctx, fp16, pir::ValueDims(result)));
    matmul->set_attribute("precision", pir::StrAttribute::get(ctx, "int8"));
    matmul->set_attribute("out_dtype", paddle::dialect::DataTypeAttribute::get(ctx, phi::DataType::FLOAT16));
    cinn::tile_compiler::FrontendOptimizer::Optimize(imported, DefaultTestTarget());

    const auto * fused = imported.outputs.front().defining_op();
    ASSERT_EQ(fused->name(), "pd_op.matmul_mmt4d_constant");
    EXPECT_TRUE(pir::ValueDtype(fused->result(0)).isa<pir::Float16Type>());
    EXPECT_TRUE(pir::ValueDtype(fused->operand_source(0)).isa<pir::Int8Type>());
    EXPECT_TRUE(pir::ValueDtype(fused->operand_source(6)).isa<pir::Float32Type>());
    EXPECT_TRUE(pir::ValueDtype(fused->operand_source(7)).isa<pir::Int32Type>());
}

TEST(OptimizerDynamicQuantizeMatMul, AsymmetricWeightKeepsRealMatmul) {
    using namespace core::dtype;
    SpineGraphTestBuilder builder("asymmetric_dynamic_quantize_matmul");
    builder.AddInput("a", { 2, 3 }, kFloat32);
    builder.AddInitializer("b", { 3, 2 }, kInt8);
    builder.AddInitializer("scale", { 2 }, kFloat32);
    builder.AddInitializer("zero", { 2 }, kInt8);
    builder.AddOutput("y", { 2, 2 }, kFloat32);
    auto & node     = builder.AddNode("dq_matmul", "DynamicQuantizeMatMul", { "a", "b", "scale", "zero" }, { "y" });
    node.OpDomain() = "com.microsoft";
    node.SetSinceVersion(1);
    const InitializerData data{
        { "b",     Bytes<int8_t>({ -128, 2, 3, 4, 5, 6 }) },
        { "scale", Bytes<float>({ .25f, .125f })          },
        { "zero",  Bytes<int8_t>({ 1, 0 })                }
    };
    OptimizedGraph optimized(builder.Build(), data, /*default_consumer=*/true);

    auto * matmul = optimized.imported.outputs.at(0).defining_op();
    ASSERT_EQ(matmul->name(), "pd_op.matmul_mmt4d_constant");
    EXPECT_TRUE(pir::ValueDtype(matmul->operand_source(0)).isa<pir::Float32Type>());
    ASSERT_EQ(optimized.Prepared("pd_op.dequantize_linear").size(), 1u);
    EXPECT_EQ(optimized.Forward("pd_op.dequantize_linear").size(), 1u);
}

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
    auto graph = builder.Build();
    for (const bool runtime_rhs : { false, true }) {
        for (const bool dynamic_activation : { false, true }) {
            SCOPED_TRACE(::testing::Message() << runtime_rhs << ":" << dynamic_activation);
            auto shared = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
            cinn::tile_compiler::FrontendPassOptions options;
            options.qdq.dynamic_matmul = dynamic_activation;
            if (runtime_rhs) {
                options.qdq.bindings.insert(pir::QdqBinding::RuntimeMatmul);
            }
            cinn::tile_compiler::RunPassesFrontendCommon(shared, options);
            size_t dqs = 0, qs = 0;
            for (auto & op : *shared.program->block()) {
                dqs += op.name() == "pd_op.dequantize_linear";
                qs += op.name() == "pd_op.quantize_linear";
                if (op.name() == "pd_op.matmul") {
                    EXPECT_EQ(pir::ValueDtype(op.result(0)).isa<pir::Float32Type>(), !runtime_rhs);
                }
            }
            EXPECT_EQ(dqs, runtime_rhs ? 0u : 2u);
            EXPECT_EQ(qs, runtime_rhs ? 0u : 1u);
            EXPECT_EQ(shared.outputs[0].defining_op()->name(), runtime_rhs ? "pd_op.matmul" : "pd_op.quantize_linear");
            EXPECT_TRUE(HasValidSsaOrder(*shared.program->block()));
        }
    }
    auto native = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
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
        EXPECT_EQ(native.tensor_data.Read(OptimizedGraph::PreparedSource(op.operand_source(6))),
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
        const int64_t expected_extent = symbolic ? ::pir::ShapedTypeInterface::kDynamic : 0;
        EXPECT_EQ(pir::ValueDims(mm->result(0)), (SpineDims{ expected_extent, 32, 32 }));
    }
}

TEST(OptimizerDynamicQuantizeMatMul, SharedUInt8DynamicQuantizeRebasesDequantizeLinearConsumer) {
    constexpr int64_t     M = 2, K = 768, N = 4;
    SpineGraphTestBuilder builder("shared_u8_dql_dq_mmi");
    builder.AddInput("x", { M, K }, core::dtype::kFloat32);
    builder.AddTensor("q", { M, K }, core::dtype::kUInt8);
    builder.AddTensor("a_scale", {}, core::dtype::kFloat32);
    builder.AddTensor("a_zp", {}, core::dtype::kUInt8);
    builder.AddTensor("dq", { M, K }, core::dtype::kFloat32);
    builder.AddOutput("residual", { M, K }, core::dtype::kFloat32);
    builder.AddInitializer("w_i8", { K, N }, core::dtype::kInt8);
    builder.AddInitializer("w_scale", { N }, core::dtype::kFloat32);
    builder.AddTensor("mm_i32", { M, N }, core::dtype::kInt32);
    builder.AddTensor("mm_f32", { M, N }, core::dtype::kFloat32);
    builder.AddTensor("comb_scale", { N }, core::dtype::kFloat32);
    builder.AddOutput("proj", { M, N }, core::dtype::kFloat32);

    builder.AddNode("dql", "DynamicQuantizeLinear", { "x" }, { "q", "a_scale", "a_zp" }).SetSinceVersion(11);
    builder.AddNode("dq_node", "DequantizeLinear", { "q", "a_scale", "a_zp" }, { "dq" }).SetSinceVersion(13);
    builder.AddNode("sub_res", "Sub", { "x", "dq" }, { "residual" }).SetSinceVersion(13);
    builder.AddNode("mmi", "MatMulInteger", { "q", "w_i8", "a_zp" }, { "mm_i32" }).SetSinceVersion(10);
    auto & cast = builder.AddNode("cast_mm", "Cast", { "mm_i32" }, { "mm_f32" });
    cast.SetSinceVersion(13);
    cast.AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
    builder.AddNode("mul_s", "Mul", { "a_scale", "w_scale" }, { "comb_scale" }).SetSinceVersion(13);
    builder.AddNode("mul_out", "Mul", { "mm_f32", "comb_scale" }, { "proj" }).SetSinceVersion(13);

    const InitializerData data{
        { "w_i8", Bytes<int8_t>(std::vector<int8_t>(K * N, 1)) },
        { "w_scale", Bytes<float>({ 0.25f, 0.5f, 0.25f, 0.5f }) },
    };
    auto graph    = builder.Build();
    auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
    cinn::tile_compiler::FrontendOptimizer::Optimize(imported, DefaultTestTarget());

    size_t dql_count = 0, dq_count = 0;
    for (auto & op : *imported.program->block()) {
        if (op.name() == "pd_op.dynamic_quantize_linear") {
            ++dql_count;
            EXPECT_TRUE(pir::ValueDtype(op.result(0)).isa<pir::Int8Type>());
        } else if (op.name() == "pd_op.dequantize_linear") {
            ++dq_count;
            EXPECT_TRUE(pir::ValueDtype(op.operand_source(0)).isa<pir::Int8Type>());
            EXPECT_TRUE(pir::ValueDtype(op.operand_source(2)).isa<pir::Int8Type>());
        }
    }
    EXPECT_EQ(dql_count, 1u);
    EXPECT_EQ(dq_count, 1u);
    EXPECT_TRUE(HasValidSsaOrder(*imported.program->block()));
}
}  // namespace spacemit::optimizer_test
