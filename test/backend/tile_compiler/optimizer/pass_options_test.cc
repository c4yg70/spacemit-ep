// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"
#include "paddle/frontend/passes_infer_shape.h"

namespace spacemit::optimizer_test {
TEST(OptimizerPassOptions, DynamicMatmulCanBeEnabledWithoutDefaultConsumer) {
    SpineGraphTestBuilder builder("frontend_dynamic_matmul_options");
    builder.AddInput("a", { 2, 3 }, core::dtype::kFloat32);
    builder.AddInitializer("b", { 3, 2 }, core::dtype::kInt8);
    builder.AddInitializer("scale", { 1 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 2 }, core::dtype::kFloat32);
    auto & node     = builder.AddNode("dynamic_matmul", "DynamicQuantizeMatMul", { "a", "b", "scale" }, { "y" });
    node.OpDomain() = "com.microsoft";
    node.SetSinceVersion(1);
    const InitializerData data{
        { "b",     Bytes<int8_t>({ 2, -1, 3, 4, 5, -6 }) },
        { "scale", Bytes<float>({ .125f })               }
    };
    auto graph = builder.Build();
    for (const bool enabled : { false, true }) {
        for (const bool default_consumer : { false, true }) {
            for (const bool dynamic_matmul : { false, true }) {
                SCOPED_TRACE(::testing::Message() << enabled << ":" << default_consumer << ":" << dynamic_matmul);
                auto imported = cinn::tile_compiler::SpineGraphImporter::Import(*graph, data);
                cinn::tile_compiler::FrontendPassOptions options;
                options.qdq_fusion.enabled          = enabled;
                options.qdq_fusion.default_consumer = default_consumer;
                options.qdq_fusion.dynamic_matmul   = dynamic_matmul;
                cinn::tile_compiler::RunPassesFrontendCommon(imported, options);

                auto * matmul = imported.outputs.front().defining_op();
                ASSERT_EQ(matmul->name(), "pd_op.matmul");
                const bool fused = enabled && dynamic_matmul;
                EXPECT_EQ(pir::ValueDtype(matmul->operand_source(0)).isa<pir::Int8Type>(), fused);
                EXPECT_TRUE(pir::ValueDtype(matmul->result(0)).isa<pir::Float32Type>());
                auto * activation = matmul->operand_source(0).defining_op();
                ASSERT_NE(activation, nullptr);
                EXPECT_EQ(activation->name(), fused ? "pd_op.dynamic_quantize_linear" : "pd_op.dequantize_linear");
                if (fused) {
                    EXPECT_EQ(matmul->operand_source(3), activation->result(1));
                    EXPECT_EQ(matmul->operand_source(4), activation->result(2));
                }
                EXPECT_TRUE(HasValidSsaOrder(*imported.program->block()));
            }
        }
    }
}

TEST(OptimizerPassOptions, BindingAnExistingDynamicEncodingDoesNotAuthorizeQuantizingFloatInput) {
    SpineGraphTestBuilder builder("matrix_weight_decode");
    builder.AddInput("x", { 2, 2 }, core::dtype::kFloat32);
    builder.AddInitializer("codes", { 2, 2 }, core::dtype::kInt8);
    builder.AddInitializer("scale", {}, core::dtype::kFloat32);
    builder.AddInitializer("zero", {}, core::dtype::kInt8);
    builder.AddTensor("weight", { 2, 2 }, core::dtype::kFloat32);
    builder.AddNode("decode", "DequantizeLinear", { "codes", "scale", "zero" }, { "weight" });
    builder.AddOutput("y", { 2, 2 }, core::dtype::kFloat32);
    builder.AddNode("dot", "MatMul", { "x", "weight" }, { "y" });
    const InitializerData data{
        { "codes", Bytes<int8_t>({ 1, 2, 3, 4 }) },
        { "scale", Bytes<float>({ .25f })        },
        { "zero",  Bytes<int8_t>({ 0 })          }
    };
    auto                                     graph    = builder.Build();
    auto                                     imported = cinn::tile_compiler::SpineGraphImporter::Import(*graph, data);
    cinn::tile_compiler::FrontendPassOptions options;
    options.qdq_fusion.dynamic_matmul = true;
    cinn::tile_compiler::RunPassesFrontendCommon(imported, options);
    auto * dot = imported.outputs.front().defining_op();
    ASSERT_NE(dot, nullptr);
    ASSERT_EQ(dot->name(), "pd_op.matmul");
    EXPECT_EQ(dot->operand_source(0), imported.inputs.front());
    EXPECT_EQ(dot->operand_source(1).defining_op()->name(), "pd_op.dequantize_linear");
}

TEST(OptimizerPassOptions, FusionSwitchControlsSharedAndDefaultBinders) {
    for (const bool shared : { false, true }) {
        SpineGraphTestBuilder builder("frontend_qdq_fusion_options");
        builder.AddInput("x", { 2, 3 }, core::dtype::kInt8);
        builder.AddTensor("decoded", { 2, 3 }, core::dtype::kFloat32);
        builder.AddTensor("real", { 2, 3 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 2, 3 }, core::dtype::kInt8);
        builder.AddInitializer("scale", { 1 }, core::dtype::kFloat32);
        builder.AddInitializer("zero", { 1 }, core::dtype::kInt8);
        builder.AddNode("decode", "DequantizeLinear", { "x", "scale", "zero" }, { "decoded" });
        builder.AddNode(
            "compute", shared ? "Add" : "Sigmoid",
            shared ? std::vector<std::string>{ "decoded", "decoded" } : std::vector<std::string>{ "decoded" },
            { "real" });
        builder.AddNode("encode", "QuantizeLinear", { "real", "scale", "zero" }, { "y" });
        const InitializerData data{
            { "scale", Bytes<float>({ .125f }) },
            { "zero",  Bytes<int8_t>({ 0 })    }
        };
        auto graph = builder.Build();
        for (const bool enabled : { false, true }) {
            for (const bool default_consumer : { false, true }) {
                SCOPED_TRACE(::testing::Message() << shared << ":" << enabled << ":" << default_consumer);
                auto imported = cinn::tile_compiler::SpineGraphImporter::Import(*graph, data);
                cinn::tile_compiler::FrontendPassOptions options;
                options.qdq_fusion.enabled          = enabled;
                options.qdq_fusion.default_consumer = default_consumer;
                // Dynamic binding alone must not admit Default pointwise consumers.
                options.qdq_fusion.dynamic_matmul   = true;
                cinn::tile_compiler::RunPassesFrontendCommon(imported.program.get(), imported.outputs,
                                                             &imported.quantization_context, &imported.initializers,
                                                             &imported.inputs, options);
                const bool fused  = enabled && (shared || default_consumer);
                auto *     result = imported.outputs.front().defining_op();
                ASSERT_NE(result, nullptr);
                ASSERT_EQ(result->name(), fused ? (shared ? "pd_op.add" : "pd_op.sigmoid") : "pd_op.quantize_linear");
                EXPECT_TRUE(pir::ValueDtype(imported.outputs.front()).isa<pir::Int8Type>());
                if (fused) {
                    EXPECT_EQ(result->operand_source(0), imported.inputs.front());
                } else {
                    auto * compute = result->operand_source(0).defining_op();
                    ASSERT_NE(compute, nullptr);
                    ASSERT_EQ(compute->name(), shared ? "pd_op.add" : "pd_op.sigmoid");
                    EXPECT_EQ(compute->operand_source(0).defining_op()->name(), "pd_op.dequantize_linear");
                }
                EXPECT_TRUE(HasValidSsaOrder(*imported.program->block()));
            }
        }
    }
}

TEST(OptimizerPassOptions, DefaultPropagationDoesNotBypassDisabledCleanupBinder) {
    SpineGraphTestBuilder builder("frontend_qdq_propagation_options");
    builder.AddInput("x", { 2, 3 }, core::dtype::kInt8);
    builder.AddTensor("decoded", { 2, 3 }, core::dtype::kFloat32);
    builder.AddTensor("real", { 2, 1 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 1 }, core::dtype::kInt8);
    builder.AddInitializer("xs", { 1 }, core::dtype::kFloat32);
    builder.AddInitializer("ys", { 1 }, core::dtype::kFloat32);
    builder.AddInitializer("zero", { 1 }, core::dtype::kInt8);
    builder.AddNode("decode", "DequantizeLinear", { "x", "xs", "zero" }, { "decoded" });
    builder.AddNode("reduce", "ReduceMax", { "decoded" }, { "real" }).AddAttribute("axes", SpineDims{ 1 });
    builder.AddNode("encode", "QuantizeLinear", { "real", "ys", "zero" }, { "y" });
    const InitializerData data{
        { "xs",   Bytes<float>({ .125f }) },
        { "ys",   Bytes<float>({ .25f })  },
        { "zero", Bytes<int8_t>({ 0 })    }
    };
    auto graph = builder.Build();
    for (const bool propagate : { false, true }) {
        for (const bool fuse : { false, true }) {
            SCOPED_TRACE(::testing::Message() << propagate << ":" << fuse);
            auto imported = cinn::tile_compiler::SpineGraphImporter::Import(*graph, data);
            cinn::tile_compiler::FrontendPassOptions options;
            options.default_qdq_propagation = propagate;
            options.qdq_fusion.enabled      = fuse;
            cinn::tile_compiler::RunPassesFrontendCommon(imported, options);
            auto * result = imported.outputs.front().defining_op();
            ASSERT_NE(result, nullptr);
            EXPECT_EQ(result->name(), propagate && fuse ? "pd_op.requantize_linear" : "pd_op.quantize_linear");
            size_t maxima = 0;
            for (auto & op : *imported.program->block()) {
                if (op.name() != "pd_op.max") {
                    continue;
                }
                ++maxima;
                EXPECT_EQ(pir::ValueDtype(op.result(0)).isa<pir::Int8Type>(), propagate);
                if (propagate) {
                    EXPECT_EQ(op.operand_source(0), imported.inputs.front());
                }
            }
            EXPECT_EQ(maxima, 1u);
            EXPECT_TRUE(HasValidSsaOrder(*imported.program->block()));
        }
    }
}

TEST(OptimizerPassOptions, DeferredInferencePreservesTypesUntilShapeBinding) {
    const SpineDims       symbolic{ core::kSpineDynamicDim, 3 };
    const SpineDims       concrete{ 2, 3 };
    SpineGraphTestBuilder builder("frontend_deferred_shape_options");
    builder.AddInput("x", symbolic, core::dtype::kFloat32);
    builder.AddTensor("identity", symbolic, core::dtype::kFloat32);
    builder.AddOutput("y", symbolic, core::dtype::kFloat32);
    builder.AddNode("identity", "Identity", { "x" }, { "identity" });
    builder.AddNode("relu", "Relu", { "identity" }, { "y" });
    auto graph = builder.Build();
    for (const bool infer_shapes : { false, true }) {
        SCOPED_TRACE(infer_shapes);
        auto imported = cinn::tile_compiler::SpineGraphImporter::Import(*graph);
        auto input    = imported.inputs.front();
        auto output   = imported.outputs.front();
        // Bind the input while the result still has the imported symbolic type.
        input.set_type(
            pir::MakeTensorType(imported.program->module_op().ir_context(), pir::ValueDtype(input), concrete));
        ASSERT_EQ(pir::ValueDims(output), symbolic);
        cinn::tile_compiler::FrontendPassOptions options;
        options.infer_shapes = infer_shapes;
        cinn::tile_compiler::RunPassesFrontendCommon(imported, options);
        EXPECT_EQ(imported.outputs.front(), output);
        EXPECT_EQ(pir::ValueDims(output), infer_shapes ? concrete : symbolic);
        ASSERT_EQ(output.defining_op()->name(), "pd_op.relu");
        EXPECT_EQ(output.defining_op()->operand_source(0), input);
        EXPECT_TRUE(HasValidSsaOrder(*imported.program->block()));
        if (!infer_shapes) {
            cinn::tile_compiler::RunPassesInferShape(imported.program.get());
            EXPECT_EQ(imported.outputs.front(), output);
            EXPECT_EQ(pir::ValueDims(output), concrete);
        }
    }
}
}  // namespace spacemit::optimizer_test
