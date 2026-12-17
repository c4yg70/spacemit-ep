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

TEST(OptimizerMatmulBiasFusion, FusesDynamicScaledMatmulIntegerBiasAddCommutative) {
    using namespace core::dtype;
    constexpr int64_t     K = 16, N = 8;
    SpineGraphTestBuilder builder("qwen3_qkv_dynamic_bias_add");
    builder.AddInput("x", { 1, core::kSpineDynamicDim, K }, kFloat32);
    builder.AddTensor("q", { 1, core::kSpineDynamicDim, K }, kUInt8);
    builder.AddTensor("a_scale", {}, kFloat32);
    builder.AddTensor("a_zp", {}, kUInt8);
    builder.AddInitializer("w_i8", { K, N }, kInt8);
    builder.AddInitializer("w_scale", { N }, kFloat32);
    builder.AddInitializer("bias", { N }, kFloat32);
    builder.AddTensor("mm_i32", { 1, core::kSpineDynamicDim, N }, kInt32);
    builder.AddTensor("mm_f32", { 1, core::kSpineDynamicDim, N }, kFloat32);
    builder.AddTensor("comb_scale", { N }, kFloat32);
    builder.AddTensor("scaled", { 1, core::kSpineDynamicDim, N }, kFloat32);
    builder.AddOutput("y", { 1, core::kSpineDynamicDim, N }, kFloat32);

    builder.AddNode("dql", "DynamicQuantizeLinear", { "x" }, { "q", "a_scale", "a_zp" }).SetSinceVersion(11);
    builder.AddNode("mmi", "MatMulInteger", { "q", "w_i8", "a_zp" }, { "mm_i32" }).SetSinceVersion(10);
    auto & cast = builder.AddNode("cast_mm", "Cast", { "mm_i32" }, { "mm_f32" });
    cast.SetSinceVersion(13);
    cast.AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
    builder.AddNode("mul_s", "Mul", { "a_scale", "w_scale" }, { "comb_scale" }).SetSinceVersion(13);
    builder.AddNode("mul_out", "Mul", { "mm_f32", "comb_scale" }, { "scaled" }).SetSinceVersion(13);
    // Commutative Add(bias, matmul_out) matching Qwen3-ASR Q/K/V projections.
    builder.AddNode("add_bias", "Add", { "bias", "scaled" }, { "y" }).SetSinceVersion(13);

    const InitializerData data{
        { "w_i8", Bytes<int8_t>(std::vector<int8_t>(K * N, 1)) },
        { "w_scale", Bytes<float>(std::vector<float>(N, 0.25f)) },
        { "bias", Bytes<float>({ 0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f, 0.7f, -0.8f }) },
    };
    OptimizedGraph optimized(builder.Build(), data, /*default_consumer=*/true);

    auto * fused = optimized.imported.outputs.at(0).defining_op();
    ASSERT_NE(fused, nullptr);
    EXPECT_EQ(fused->name(), "pd_op.matmul_mmt4d_constant");
    EXPECT_TRUE(fused->operand_source(2));
    EXPECT_TRUE(optimized.Forward("pd_op.add").empty());
    EXPECT_TRUE(HasValidSsaOrder(*optimized.imported.program->block()));
}

TEST(OptimizerMatmulBiasFusion, FusesDequantizedConstantBiasAndHoistsIntoModuleInit) {
    using namespace core::dtype;
    constexpr int64_t K = 8, N = 4;
    for (const bool squeezed_shape : { false, true }) {
        SCOPED_TRACE(squeezed_shape);
        const SpineDims       bias_shape = squeezed_shape ? SpineDims{ 1, N } : SpineDims{ N };
        SpineGraphTestBuilder builder("matmul_dq_bias_add");
        builder.AddInput("x", { core::kSpineDynamicDim, K }, kFloat32);
        builder.AddInitializer("w", { K, N }, kFloat32);
        builder.AddInitializer("bias_q", bias_shape, kInt8);
        builder.AddInitializer("bias_s", {}, kFloat32);
        builder.AddInitializer("bias_z", {}, kInt8);
        builder.AddTensor("mm_out", { core::kSpineDynamicDim, N }, kFloat32);
        builder.AddTensor("bias_dq", bias_shape, kFloat32);
        builder.AddOutput("y", { core::kSpineDynamicDim, N }, kFloat32);

        // Place DequantizeLinear AFTER MatMul to exercise SSA dominance when recreating MatMul before Add.
        builder.AddNode("mm", "MatMul", { "x", "w" }, { "mm_out" }).SetSinceVersion(13);
        builder.AddNode("dq_bias", "DequantizeLinear", { "bias_q", "bias_s", "bias_z" }, { "bias_dq" })
            .SetSinceVersion(13);
        builder.AddNode("add_bias", "Add", { "mm_out", "bias_dq" }, { "y" }).SetSinceVersion(13);

        const InitializerData data{
            { "w", Bytes<float>(std::vector<float>(K * N, 0.5f)) },
            { "bias_q", Bytes<int8_t>({ 2, -4, 6, -8 }) },
            { "bias_s", Bytes<float>({ 0.25f }) },
            { "bias_z", Bytes<int8_t>({ 0 }) },
        };
        OptimizedGraph optimized(builder.Build(), data, /*default_consumer=*/true);

        auto * fused = optimized.imported.outputs.at(0).defining_op();
        ASSERT_NE(fused, nullptr);
        EXPECT_EQ(fused->name(), "pd_op.matmul_mmt4d_constant");
        EXPECT_TRUE(fused->operand_source(2));
        EXPECT_TRUE(OptimizedGraph::OwnedByInit(fused->operand_source(2)));
        EXPECT_TRUE(optimized.Forward("pd_op.add").empty());
        EXPECT_TRUE(optimized.Forward("pd_op.dequantize_linear").empty());
        EXPECT_TRUE(optimized.Forward("pd_op.squeeze").empty());
        EXPECT_EQ(optimized.Prepared("pd_op.dequantize_linear").size(), 1u);
        EXPECT_EQ(optimized.Prepared("pd_op.squeeze").size(), squeezed_shape ? 1u : 0u);
        EXPECT_TRUE(HasValidSsaOrder(*optimized.imported.program->block()));
    }
}

TEST(OptimizerMatmulBiasFusion, RejectsNon1DPositionalAndResidualAdd) {
    using namespace core::dtype;
    constexpr int64_t K = 8, N = 4;
    for (const bool residual : { false, true }) {
        SCOPED_TRACE(residual);
        SpineGraphTestBuilder builder("matmul_non_bias_add");
        builder.AddInput("x", { 1, 4, K }, kFloat32);
        builder.AddInitializer("w", { K, N }, kFloat32);
        if (residual) {
            builder.AddInput("other", { 1, 4, N }, kFloat32);
        } else {
            builder.AddInitializer("other", { 1, 4, N }, kFloat32);
        }
        builder.AddTensor("mm_out", { 1, 4, N }, kFloat32);
        builder.AddOutput("y", { 1, 4, N }, kFloat32);
        builder.AddNode("mm", "MatMul", { "x", "w" }, { "mm_out" }).SetSinceVersion(13);
        builder.AddNode("add_other", "Add", { "mm_out", "other" }, { "y" }).SetSinceVersion(13);

        InitializerData data{
            { "w", Bytes<float>(std::vector<float>(K * N, 0.5f)) },
        };
        if (!residual) {
            data["other"] = Bytes<float>(std::vector<float>(16, 0.25f));
        }
        OptimizedGraph optimized(builder.Build(), data, /*default_consumer=*/true);

        EXPECT_EQ(optimized.Forward("pd_op.add").size(), 1u);
        auto * output_op = optimized.imported.outputs.at(0).defining_op();
        ASSERT_NE(output_op, nullptr);
        EXPECT_EQ(output_op->name(), "pd_op.add");
        EXPECT_TRUE(HasValidSsaOrder(*optimized.imported.program->block()));
    }
}

TEST(OptimizerMatmulBiasFusion, FusesConstantDerivableBiasUnderRequantDirectAndIndirectQ) {
    using namespace core::dtype;
    constexpr int64_t M = 4, K = 16, N = 8;
    enum class BiasKind {
        kF32Vec,
        kF32Squeezed,
        kDqInt8PerChannelNonZeroZp,
        kDqInt32,
        kDqUInt8,
        kDqInt8F16Scale,
        kCastFromF16Const,
    };
    for (const auto kind :
         { BiasKind::kF32Vec, BiasKind::kF32Squeezed, BiasKind::kDqInt8PerChannelNonZeroZp, BiasKind::kDqInt32,
           BiasKind::kDqUInt8, BiasKind::kDqInt8F16Scale, BiasKind::kCastFromF16Const }) {
        for (const bool indirect_q : { false, true }) {
            SCOPED_TRACE(::testing::Message() << "kind=" << static_cast<int>(kind) << " indirect_q=" << indirect_q);
            SpineGraphTestBuilder builder("matmul_qdq_bias_fusion");
            builder.AddInput("x_q", { M, K }, kInt8);
            builder.AddInitializer("x_s", {}, kFloat32);
            builder.AddInitializer("x_z", {}, kInt8);
            builder.AddInitializer("w_q", { K, N }, kInt8);
            builder.AddInitializer("w_s", { N }, kFloat32);
            builder.AddInitializer("w_z", { N }, kInt8);
            builder.AddInitializer("y_s", {}, kFloat32);
            builder.AddInitializer("y_z", {}, kInt8);
            builder.AddTensor("x_r", { M, K }, kFloat32);
            builder.AddTensor("w_r", { K, N }, kFloat32);
            builder.AddTensor("mm_r", { M, N }, kFloat32);
            builder.AddTensor("add_r", { M, N }, kFloat32);
            builder.AddOutput("y_q", { M, N }, kInt8);

            InitializerData data{
                { "x_s", Bytes<float>({ 0.0625f }) },
                { "x_z", Bytes<int8_t>({ -2 }) },
                { "w_q", Bytes<int8_t>(std::vector<int8_t>(K * N, 1)) },
                { "w_s", Bytes<float>(std::vector<float>(N, 0.125f)) },
                { "w_z", Bytes<int8_t>(std::vector<int8_t>(N, 0)) },
                { "y_s", Bytes<float>({ 0.25f }) },
                { "y_z", Bytes<int8_t>({ 3 }) },
            };

            builder.AddNode("dq_x", "DequantizeLinear", { "x_q", "x_s", "x_z" }, { "x_r" }).SetSinceVersion(13);
            auto & dqw = builder.AddNode("dq_w", "DequantizeLinear", { "w_q", "w_s", "w_z" }, { "w_r" });
            dqw.SetSinceVersion(13);
            dqw.AddAttribute("axis", 1);
            builder.AddNode("mm", "MatMul", { "x_r", "w_r" }, { "mm_r" }).SetSinceVersion(13);

            std::string bias_name = "bias";
            if (kind == BiasKind::kF32Vec || kind == BiasKind::kF32Squeezed) {
                const SpineDims bshape = kind == BiasKind::kF32Squeezed ? SpineDims{ 1, N } : SpineDims{ N };
                builder.AddInitializer("bias", bshape, kFloat32);
                data["bias"] = Bytes<float>({ 0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f, 0.7f, -0.8f });
            } else if (kind == BiasKind::kDqInt8PerChannelNonZeroZp) {
                builder.AddInitializer("bq", { 1, N }, kInt8);
                builder.AddInitializer("bs", { N }, kFloat32);
                builder.AddInitializer("bz", { N }, kInt8);
                builder.AddTensor("bias", { 1, N }, kFloat32);
                auto & dqb = builder.AddNode("dq_b", "DequantizeLinear", { "bq", "bs", "bz" }, { "bias" });
                dqb.SetSinceVersion(13);
                dqb.AddAttribute("axis", 1);
                data["bq"] = Bytes<int8_t>({ 4, -2, 6, 0, -4, 8, 2, -6 });
                data["bs"] = Bytes<float>({ 0.1f, 0.2f, 0.1f, 0.2f, 0.1f, 0.2f, 0.1f, 0.2f });
                data["bz"] = Bytes<int8_t>({ 1, -1, 2, -2, 1, -1, 2, -2 });
            } else if (kind == BiasKind::kDqInt32) {
                builder.AddInitializer("bq", { N }, kInt32);
                builder.AddInitializer("bs", {}, kFloat32);
                builder.AddInitializer("bz", {}, kInt32);
                builder.AddTensor("bias", { N }, kFloat32);
                builder.AddNode("dq_b", "DequantizeLinear", { "bq", "bs", "bz" }, { "bias" }).SetSinceVersion(13);
                data["bq"] = Bytes<int32_t>({ 10, -20, 30, -40, 50, -60, 70, -80 });
                data["bs"] = Bytes<float>({ 0.01f });
                data["bz"] = Bytes<int32_t>({ 0 });
            } else if (kind == BiasKind::kDqUInt8) {
                builder.AddInitializer("bq", { 1, N }, kUInt8);
                builder.AddInitializer("bs", {}, kFloat32);
                builder.AddInitializer("bz", {}, kUInt8);
                builder.AddTensor("bias", { 1, N }, kFloat32);
                builder.AddNode("dq_b", "DequantizeLinear", { "bq", "bs", "bz" }, { "bias" }).SetSinceVersion(13);
                data["bq"] = Bytes<uint8_t>({ 130, 126, 132, 124, 134, 122, 136, 120 });
                data["bs"] = Bytes<float>({ 0.05f });
                data["bz"] = Bytes<uint8_t>({ 128 });
            } else if (kind == BiasKind::kDqInt8F16Scale) {
                builder.AddInitializer("bq", { N }, kInt8);
                builder.AddInitializer("bs", {}, kFloat16);
                builder.AddInitializer("bz", {}, kInt8);
                builder.AddTensor("bias_f16", { N }, kFloat16);
                builder.AddTensor("bias", { N }, kFloat32);
                builder.AddNode("dq_b", "DequantizeLinear", { "bq", "bs", "bz" }, { "bias_f16" }).SetSinceVersion(19);
                auto & cast_b = builder.AddNode("cast_b", "Cast", { "bias_f16" }, { "bias" });
                cast_b.SetSinceVersion(13);
                cast_b.AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
                data["bq"] = Bytes<int8_t>({ 2, -4, 6, -8, 10, -12, 14, -16 });
                data["bs"] = Bytes<phi::dtype::float16>({ phi::dtype::float16(0.125f) });
                data["bz"] = Bytes<int8_t>({ 0 });
            } else {
                builder.AddInitializer("bias_f16", { N }, kFloat16);
                builder.AddTensor("bias", { N }, kFloat32);
                auto & cast_b = builder.AddNode("cast_b", "Cast", { "bias_f16" }, { "bias" });
                cast_b.SetSinceVersion(13);
                cast_b.AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
                data["bias_f16"] = Bytes<phi::dtype::float16>({
                    phi::dtype::float16(0.125f),
                    phi::dtype::float16(-0.25f),
                    phi::dtype::float16(0.375f),
                    phi::dtype::float16(-0.5f),
                    phi::dtype::float16(0.625f),
                    phi::dtype::float16(-0.75f),
                    phi::dtype::float16(0.875f),
                    phi::dtype::float16(-1.0f),
                });
            }

            builder.AddNode("add_b", "Add", { "mm_r", bias_name }, { "add_r" }).SetSinceVersion(13);
            std::string q_in = "add_r";
            if (indirect_q) {
                builder.AddInitializer("same_shape", { 2 }, kInt64);
                builder.AddTensor("add_reshaped", { M, N }, kFloat32);
                builder.AddNode("reshape_id", "Reshape", { "add_r", "same_shape" }, { "add_reshaped" })
                    .SetSinceVersion(13);
                data["same_shape"] = Bytes<int64_t>({ M, N });
                q_in               = "add_reshaped";
            }
            builder.AddNode("q_y", "QuantizeLinear", { q_in, "y_s", "y_z" }, { "y_q" }).SetSinceVersion(13);

            ASSERT_NO_THROW({
                OptimizedGraph optimized(builder.Build(), data, /*default_consumer=*/true);
                EXPECT_TRUE(optimized.Forward("pd_op.add").empty());
                const auto mms = optimized.Forward("pd_op.matmul_mmt4d_constant");
                ASSERT_EQ(mms.size(), 1u);
                EXPECT_TRUE(mms.front()->operand_source(2));
                if (!indirect_q) {
                    auto * fused = optimized.imported.outputs.at(0).defining_op();
                    ASSERT_NE(fused, nullptr);
                    EXPECT_EQ(fused->name(), "pd_op.matmul_mmt4d_constant");
                    EXPECT_TRUE(optimized.Forward("pd_op.quantize_linear").empty());
                }
                EXPECT_TRUE(HasValidSsaOrder(*optimized.imported.program->block()));
            });
        }
    }

    // Regression for C1 with asymmetric per-tensor weight (exercises SupportsRuntimeMatmulQdq
    // and TryFuse inside ExtendedQdqFusionPass after ConstantFoldingPass eliminates Reshape):
    // DQ(uint8) bias must fuse cleanly into the quantized runtime MatMul without throwing.
    {
        SpineGraphTestBuilder builder("matmul_indirect_q_u8_bias_runtime_qdq");
        builder.AddInput("x_q", { M, K }, kInt8);
        builder.AddInitializer("x_s", {}, kFloat32);
        builder.AddInitializer("x_z", {}, kInt8);
        builder.AddInitializer("w_q", { K, N }, kInt8);
        builder.AddInitializer("w_s", {}, kFloat32);
        builder.AddInitializer("w_z", {}, kInt8);
        builder.AddInitializer("bq", { 1, N }, kUInt8);
        builder.AddInitializer("bs", {}, kFloat32);
        builder.AddInitializer("bz", {}, kUInt8);
        builder.AddInitializer("same_shape", { 2 }, kInt64);
        builder.AddInitializer("y_s", {}, kFloat32);
        builder.AddInitializer("y_z", {}, kInt8);
        builder.AddTensor("x_r", { M, K }, kFloat32);
        builder.AddTensor("w_r", { K, N }, kFloat32);
        builder.AddTensor("mm_r", { M, N }, kFloat32);
        builder.AddTensor("bias", { 1, N }, kFloat32);
        builder.AddTensor("add_r", { M, N }, kFloat32);
        builder.AddTensor("add_reshaped", { M, N }, kFloat32);
        builder.AddOutput("y_q", { M, N }, kInt8);

        builder.AddNode("dq_x", "DequantizeLinear", { "x_q", "x_s", "x_z" }, { "x_r" }).SetSinceVersion(13);
        builder.AddNode("dq_w", "DequantizeLinear", { "w_q", "w_s", "w_z" }, { "w_r" }).SetSinceVersion(13);
        builder.AddNode("mm", "MatMul", { "x_r", "w_r" }, { "mm_r" }).SetSinceVersion(13);
        builder.AddNode("dq_b", "DequantizeLinear", { "bq", "bs", "bz" }, { "bias" }).SetSinceVersion(13);
        builder.AddNode("add_b", "Add", { "mm_r", "bias" }, { "add_r" }).SetSinceVersion(13);
        builder.AddNode("reshape_id", "Reshape", { "add_r", "same_shape" }, { "add_reshaped" }).SetSinceVersion(13);
        builder.AddNode("q_y", "QuantizeLinear", { "add_reshaped", "y_s", "y_z" }, { "y_q" }).SetSinceVersion(13);

        const InitializerData data{
            { "x_s", Bytes<float>({ 0.0625f }) },
            { "x_z", Bytes<int8_t>({ -2 }) },
            { "w_q", Bytes<int8_t>(std::vector<int8_t>(K * N, 3)) },
            { "w_s", Bytes<float>({ 0.125f }) },
            { "w_z", Bytes<int8_t>({ 1 }) },
            { "bq", Bytes<uint8_t>({ 130, 126, 132, 124, 134, 122, 136, 120 }) },
            { "bs", Bytes<float>({ 0.05f }) },
            { "bz", Bytes<uint8_t>({ 128 }) },
            { "same_shape", Bytes<int64_t>({ M, N }) },
            { "y_s", Bytes<float>({ 0.25f }) },
            { "y_z", Bytes<int8_t>({ 3 }) },
        };
        ASSERT_NO_THROW({
            OptimizedGraph optimized(builder.Build(), data, /*default_consumer=*/true);
            EXPECT_TRUE(optimized.Forward("pd_op.add").empty());
            EXPECT_TRUE(optimized.Forward("pd_op.quantize_linear").empty());
            auto * fused = optimized.imported.outputs.at(0).defining_op();
            ASSERT_NE(fused, nullptr);
            EXPECT_EQ(fused->name(), "pd_op.matmul_mmt4d");
            EXPECT_TRUE(fused->operand_source(2));
            EXPECT_TRUE(HasValidSsaOrder(*optimized.imported.program->block()));
        });
    }
}

TEST(OptimizerMatmulBiasFusion, ReadPreparedBiasHandlesReshapeAndCastOfDequantBiasWithoutThrowing) {
    using namespace core::dtype;
    constexpr int64_t M = 4, K = 16, N = 8;
    for (const bool with_cast : { false, true }) {
        SCOPED_TRACE(with_cast);
        SpineGraphTestBuilder builder("reshape_or_cast_dq_bias");
        builder.AddInput("x_q", { M, K }, kInt8);
        builder.AddInitializer("x_s", {}, kFloat32);
        builder.AddInitializer("x_z", {}, kInt8);
        builder.AddInitializer("w_q", { K, N }, kInt8);
        builder.AddInitializer("w_s", { N }, kFloat32);
        builder.AddInitializer("w_z", { N }, kInt8);
        builder.AddInitializer("y_s", {}, kFloat32);
        builder.AddInitializer("y_z", {}, kInt8);
        builder.AddInitializer("bq", { 1, N }, kInt8);
        builder.AddInitializer("bs", {}, with_cast ? kFloat16 : kFloat32);
        builder.AddInitializer("bz", {}, kInt8);
        builder.AddInitializer("vec_shape", { 1 }, kInt64);
        builder.AddTensor("x_r", { M, K }, kFloat32);
        builder.AddTensor("w_r", { K, N }, kFloat32);
        builder.AddTensor("mm_r", { M, N }, kFloat32);
        builder.AddTensor("bias_dq", { 1, N }, with_cast ? kFloat16 : kFloat32);
        builder.AddTensor("bias_f32", { 1, N }, kFloat32);
        builder.AddTensor("bias_vec", { N }, kFloat32);
        builder.AddTensor("add_r", { M, N }, kFloat32);
        builder.AddOutput("y_q", { M, N }, kInt8);

        builder.AddNode("dq_x", "DequantizeLinear", { "x_q", "x_s", "x_z" }, { "x_r" }).SetSinceVersion(13);
        auto & dqw = builder.AddNode("dq_w", "DequantizeLinear", { "w_q", "w_s", "w_z" }, { "w_r" });
        dqw.SetSinceVersion(13);
        dqw.AddAttribute("axis", 1);
        builder.AddNode("mm", "MatMul", { "x_r", "w_r" }, { "mm_r" }).SetSinceVersion(13);
        builder.AddNode("dq_b", "DequantizeLinear", { "bq", "bs", "bz" }, { "bias_dq" })
            .SetSinceVersion(with_cast ? 19 : 13);
        std::string pre_reshape = "bias_dq";
        if (with_cast) {
            auto & c = builder.AddNode("cast_b", "Cast", { "bias_dq" }, { "bias_f32" });
            c.SetSinceVersion(13);
            c.AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
            pre_reshape = "bias_f32";
        }
        builder.AddNode("reshape_b", "Reshape", { pre_reshape, "vec_shape" }, { "bias_vec" }).SetSinceVersion(13);
        builder.AddNode("add_b", "Add", { "mm_r", "bias_vec" }, { "add_r" }).SetSinceVersion(13);
        builder.AddNode("q_y", "QuantizeLinear", { "add_r", "y_s", "y_z" }, { "y_q" }).SetSinceVersion(13);

        InitializerData data{
            { "x_s", Bytes<float>({ 0.0625f }) },
            { "x_z", Bytes<int8_t>({ 0 }) },
            { "w_q", Bytes<int8_t>(std::vector<int8_t>(K * N, 1)) },
            { "w_s", Bytes<float>(std::vector<float>(N, 0.125f)) },
            { "w_z", Bytes<int8_t>(std::vector<int8_t>(N, 0)) },
            { "y_s", Bytes<float>({ 0.25f }) },
            { "y_z", Bytes<int8_t>({ 0 }) },
            { "bq", Bytes<int8_t>({ 2, -2, 4, -4, 6, -6, 8, -8 }) },
            { "bs",
             with_cast ? Bytes<phi::dtype::float16>({ phi::dtype::float16(0.125f) }) : Bytes<float>({ 0.125f }) },
            { "bz", Bytes<int8_t>({ 0 }) },
            { "vec_shape", Bytes<int64_t>({ N }) },
        };
        EXPECT_NO_THROW({
            OptimizedGraph optimized(builder.Build(), data, /*default_consumer=*/true);
            EXPECT_TRUE(optimized.Forward("pd_op.add").empty());
            EXPECT_TRUE(HasValidSsaOrder(*optimized.imported.program->block()));
        });
    }
}

TEST(OptimizerMatmulBiasFusion, FusesSharedDqBiasTransposedRhsAndTileCompilerInitHoisting) {
    using namespace core::dtype;
    constexpr int64_t M = 4, K = 8, N = 4;

    // Shared DQ([1, N]) bias consumed by two separate MatMuls fuses into both and hoists on TileCompiler too.
    for (const bool default_consumer : { false, true }) {
        SCOPED_TRACE(default_consumer);
        SpineGraphTestBuilder builder("shared_dq_bias_two_matmuls");
        builder.AddInput("x", { M, K }, kFloat32);
        builder.AddInitializer("w1", { K, N }, kFloat32);
        builder.AddInitializer("w2", { N, K }, kFloat32);
        builder.AddInitializer("bq", { 1, N }, kInt8);
        builder.AddInitializer("bs", {}, kFloat32);
        builder.AddInitializer("bz", {}, kInt8);
        builder.AddTensor("w2_t", { K, N }, kFloat32);
        builder.AddTensor("m1", { M, N }, kFloat32);
        builder.AddTensor("m2", { M, N }, kFloat32);
        builder.AddTensor("bias_dq", { 1, N }, kFloat32);
        builder.AddOutput("y1", { M, N }, kFloat32);
        builder.AddOutput("y2", { M, N }, kFloat32);

        builder.AddNode("dq_b", "DequantizeLinear", { "bq", "bs", "bz" }, { "bias_dq" }).SetSinceVersion(13);
        builder.AddNode("mm1", "MatMul", { "x", "w1" }, { "m1" }).SetSinceVersion(13);
        builder.AddNode("add1", "Add", { "m1", "bias_dq" }, { "y1" }).SetSinceVersion(13);
        auto & tr = builder.AddNode("tr_w2", "Transpose", { "w2" }, { "w2_t" });
        tr.AddAttribute("perm", std::vector<int64_t>{ 1, 0 });
        builder.AddNode("mm2", "MatMul", { "x", "w2_t" }, { "m2" }).SetSinceVersion(13);
        builder.AddNode("add2", "Add", { "m2", "bias_dq" }, { "y2" }).SetSinceVersion(13);

        const InitializerData data{
            { "w1", Bytes<float>(std::vector<float>(K * N, 0.25f)) },
            { "w2", Bytes<float>(std::vector<float>(K * N, 0.5f)) },
            { "bq", Bytes<int8_t>({ 1, -2, 3, -4 }) },
            { "bs", Bytes<float>({ 0.25f }) },
            { "bz", Bytes<int8_t>({ 0 }) },
        };
        OptimizedGraph optimized(builder.Build(), data, default_consumer);
        EXPECT_TRUE(optimized.Forward("pd_op.add").empty());
        EXPECT_TRUE(optimized.Forward("pd_op.dequantize_linear").empty());
        for (size_t i = 0; i < 2; ++i) {
            auto * out = optimized.imported.outputs.at(i).defining_op();
            ASSERT_NE(out, nullptr);
            EXPECT_EQ(out->name(), "pd_op.matmul_mmt4d_constant");
            EXPECT_TRUE(out->operand_source(2));
            EXPECT_TRUE(OptimizedGraph::OwnedByInit(out->operand_source(2)));
        }
        EXPECT_TRUE(HasValidSsaOrder(*optimized.imported.program->block()));
    }

    // TileFrontendOptions default accuracy level (1 vs 0) controls fp32_attention_to_fp16.
    EXPECT_TRUE(cinn::tile_compiler::TileFrontendOptions(1).fp32_attention_to_fp16);
    EXPECT_FALSE(cinn::tile_compiler::TileFrontendOptions(0).fp32_attention_to_fp16);
}

TEST(OptimizerMatmulBiasFusion, RejectsInvalidBroadcastNonConstantRhsAndMultiUseMatmul) {
    using namespace core::dtype;
    constexpr int64_t M = 4, K = 8, N = 4;

    // Reject scalar [], [1] when N > 1, and rank-expanding [1, 1, N] on 2D [M, N].
    for (const SpineDims bshape : {
             SpineDims{},
             SpineDims{ 1 },
             SpineDims{ 1, 1, N }
    }) {
        SCOPED_TRACE(bshape.size());
        const SpineDims       yshape = bshape.size() == 3 ? SpineDims{ 1, M, N } : SpineDims{ M, N };
        SpineGraphTestBuilder builder("invalid_bias_broadcast");
        builder.AddInput("x", { M, K }, kFloat32);
        builder.AddInitializer("w", { K, N }, kFloat32);
        builder.AddInitializer("b", bshape, kFloat32);
        builder.AddTensor("mm_out", { M, N }, kFloat32);
        builder.AddOutput("y", yshape, kFloat32);
        builder.AddNode("mm", "MatMul", { "x", "w" }, { "mm_out" }).SetSinceVersion(13);
        builder.AddNode("add_b", "Add", { "mm_out", "b" }, { "y" }).SetSinceVersion(13);
        const size_t          bcount = bshape.empty() ? 1 : (bshape.back() == 1 ? 1 : static_cast<size_t>(N));
        const InitializerData data{
            { "w", Bytes<float>(std::vector<float>(K * N,  0.5f))  },
            { "b", Bytes<float>(std::vector<float>(bcount, 0.25f)) },
        };
        OptimizedGraph optimized(builder.Build(), data, /*default_consumer=*/true);
        EXPECT_EQ(optimized.Forward("pd_op.add").size(), 1u);
    }

    // Reject [M, 1] bias when M > 1, N == 1.
    {
        SpineGraphTestBuilder builder("row_bias_reject");
        builder.AddInput("x", { M, K }, kFloat32);
        builder.AddInitializer("w", { K, 1 }, kFloat32);
        builder.AddInitializer("b", { M, 1 }, kFloat32);
        builder.AddTensor("mm_out", { M, 1 }, kFloat32);
        builder.AddOutput("y", { M, 1 }, kFloat32);
        builder.AddNode("mm", "MatMul", { "x", "w" }, { "mm_out" }).SetSinceVersion(13);
        builder.AddNode("add_b", "Add", { "mm_out", "b" }, { "y" }).SetSinceVersion(13);
        const InitializerData data{
            { "w", Bytes<float>(std::vector<float>(K, 0.5f))  },
            { "b", Bytes<float>(std::vector<float>(M, 0.25f)) },
        };
        OptimizedGraph optimized(builder.Build(), data, /*default_consumer=*/true);
        EXPECT_EQ(optimized.Forward("pd_op.add").size(), 1u);
    }

    // Reject non-constant RHS MatMul + const bias.
    {
        SpineGraphTestBuilder builder("runtime_rhs_reject");
        builder.AddInput("x", { M, K }, kFloat32);
        builder.AddInput("w", { K, N }, kFloat32);
        builder.AddInitializer("b", { N }, kFloat32);
        builder.AddTensor("mm_out", { M, N }, kFloat32);
        builder.AddOutput("y", { M, N }, kFloat32);
        builder.AddNode("mm", "MatMul", { "x", "w" }, { "mm_out" }).SetSinceVersion(13);
        builder.AddNode("add_b", "Add", { "mm_out", "b" }, { "y" }).SetSinceVersion(13);
        const InitializerData data{
            { "b", Bytes<float>(std::vector<float>(N, 0.25f)) },
        };
        OptimizedGraph optimized(builder.Build(), data, /*default_consumer=*/true);
        EXPECT_EQ(optimized.Forward("pd_op.add").size(), 1u);
    }

    // Reject multi-use MatMul output.
    {
        SpineGraphTestBuilder builder("multi_use_mm_reject");
        builder.AddInput("x", { M, K }, kFloat32);
        builder.AddInitializer("w", { K, N }, kFloat32);
        builder.AddInitializer("b", { N }, kFloat32);
        builder.AddOutput("mm_out", { M, N }, kFloat32);
        builder.AddOutput("y", { M, N }, kFloat32);
        builder.AddNode("mm", "MatMul", { "x", "w" }, { "mm_out" }).SetSinceVersion(13);
        builder.AddNode("add_b", "Add", { "mm_out", "b" }, { "y" }).SetSinceVersion(13);
        const InitializerData data{
            { "w", Bytes<float>(std::vector<float>(K * N, 0.5f))  },
            { "b", Bytes<float>(std::vector<float>(N,     0.25f)) },
        };
        OptimizedGraph optimized(builder.Build(), data, /*default_consumer=*/true);
        EXPECT_EQ(optimized.Forward("pd_op.add").size(), 1u);
    }
}
}  // namespace spacemit::optimizer_test
