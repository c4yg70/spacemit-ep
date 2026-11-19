// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_fusion_pass.h"
#include "paddle/pir/include/pass/pass_manager.h"

namespace spacemit::optimizer_test {
namespace {
struct NormGraph {
    std::unique_ptr<framework::SpineGraph> graph;
    InitializerData                        data;
};

NormGraph NormalizationQdq(bool observed) {
    SpineGraphTestBuilder builder("norm_qdq");
    InitializerData       data;
    const SpineDims       shape{ 2, 3, 7 };
    builder.AddInput("x", shape, core::dtype::kInt8);
    builder.AddInput("gamma", { 3, 7 }, core::dtype::kFloat16);
    builder.AddTensor("real_x", shape, core::dtype::kFloat16);
    builder.AddTensor("real_y", shape, core::dtype::kFloat16);
    builder.AddTensor("inverse", { 2, 1, 1 }, core::dtype::kFloat32);
    builder.AddOutput("y", shape, core::dtype::kInt8);
    for (const auto * name : { "xs", "ys" }) {
        builder.AddInitializer(name, {}, core::dtype::kFloat16);
        data[name] = Bytes(
            std::vector<phi::dtype::float16>{ phi::dtype::float16(std::string(name) == "xs" ? .0625f : .03125f) });
    }
    for (const auto * name : { "xz", "yz" }) {
        builder.AddInitializer(name, {}, core::dtype::kInt8);
        data[name] = Bytes(std::vector<int8_t>{ int8_t(std::string(name) == "xz" ? 3 : -7) });
    }
    auto & dq = builder.AddNode("dq", "DequantizeLinear", { "x", "xs", "xz" }, { "real_x" });
    dq.SetSinceVersion(23);
    dq.AddAttribute("output_dtype", 0);
    dq.AddAttribute("block_size", 0);
    builder.AddNode("norm", "SimplifiedLayerNormalization", { "real_x", "gamma" }, { "real_y", "inverse" })
        .AddAttribute("axis", 1);
    auto & q = builder.AddNode("q", "QuantizeLinear", { "real_y", "ys", "yz" }, { "y" });
    q.SetSinceVersion(23);
    // ONNX23 defaults resolve half division from the scale dtype.
    q.AddAttribute("precision", 0);
    q.AddAttribute("output_dtype", 0);
    q.AddAttribute("saturate", 1);
    q.AddAttribute("block_size", 0);
    if (observed) {
        builder.MarkOutput("inverse");
    }
    return { builder.Build(), std::move(data) };
}
}  // namespace

TEST(OptimizerNormalizationQdq, SingleOutputFamiliesDoNotCarryAuxiliaryOutputContracts) {
    for (const auto * name : { "RMSNormalization", "InstanceNormalization", "GroupNormalization" }) {
        for (const bool quantized : { false, true }) {
            SpineGraphTestBuilder builder("single_output_norm");
            InitializerData       data;
            const SpineDims       shape{ 2, 4, 7 };
            const bool            rms = std::string(name) == "RMSNormalization";
            builder.AddInput("x", shape, quantized ? core::dtype::kInt8 : core::dtype::kFloat32);
            builder.AddInput("gamma", { rms ? 7 : 4 }, core::dtype::kFloat32);
            if (!rms) {
                builder.AddInput("beta", { 4 }, core::dtype::kFloat32);
            }
            builder.AddOutput("y", shape, quantized ? core::dtype::kInt8 : core::dtype::kFloat32);
            if (quantized) {
                builder.AddTensor("real_x", shape, core::dtype::kFloat32);
                builder.AddTensor("real_y", shape, core::dtype::kFloat32);
                builder.AddInitializer("s", {}, core::dtype::kFloat32);
                builder.AddInitializer("z", {}, core::dtype::kInt8);
                data["s"] = Bytes(std::vector<float>{ .0625f });
                data["z"] = Bytes(std::vector<int8_t>{ 3 });
                builder.AddNode("dq", "DequantizeLinear", { "x", "s", "z" }, { "real_x" });
            }
            std::vector<std::string> inputs{ quantized ? "real_x" : "x", "gamma" };
            if (!rms) {
                inputs.push_back("beta");
            }
            auto & norm = builder.AddNode("norm", name, inputs, { quantized ? "real_y" : "y" });
            if (std::string(name) == "GroupNormalization") {
                norm.SetSinceVersion(21);
                norm.AddAttribute("num_groups", 2);
            }
            if (quantized) {
                builder.AddNode("q", "QuantizeLinear", { "real_y", "s", "z" }, { "y" });
            }
            auto       graph           = builder.Build();
            auto       imported        = cinn::tile_compiler::SpineGraphImporter::Import(*graph, data);
            const auto assert_contract = [&] {
                size_t count = 0;
                for (auto & op : *imported.program->block()) {
                    if (op.name() != "pd_op.rms_norm" && op.name() != "pd_op.instance_norm" &&
                        op.name() != "pd_op.group_norm") {
                        continue;
                    }
                    ++count;
                    EXPECT_EQ(op.num_results(), 1u);
                    EXPECT_FALSE(op.HasAttribute("output_mask"));
                }
                EXPECT_EQ(count, 1u);
            };
            assert_contract();
            cinn::tile_compiler::FrontendOptimizer::Optimize(imported, DefaultTestTarget());
            assert_contract();
            if (quantized) {
                EXPECT_TRUE(pir::ValueDtype(imported.outputs[0]).isa<pir::Int8Type>());
            }
        }
    }
}

TEST(OptimizerNormalizationQdq, DefaultBindsHalfEncodingsOnlyWhenAuxiliaryResultsAreUnobserved) {
    for (const int mode : { 0, 1, 2 }) {
        const bool     observed = mode == 1, default_consumer = mode != 2;
        auto           source = NormalizationQdq(observed);
        OptimizedGraph graph(std::move(source.graph), source.data, default_consumer);
        const auto     ops = graph.Forward("pd_op.simplified_layer_norm");
        ASSERT_EQ(ops.size(), 1u);
        auto *     op    = ops.front();
        const bool fused = default_consumer && !observed;
        EXPECT_EQ(op->attribute<pir::StrAttribute>("precision").AsString(), fused ? "int8" : "float");
        if (fused) {
            EXPECT_EQ(op->attribute<pir::StrAttribute>("quantize_dtype").AsString(), "float16");
        }
        EXPECT_EQ(graph.Forward("pd_op.quantize_linear").empty(), fused);
        if (fused) {
            EXPECT_EQ(op->num_results(), 1u);
            EXPECT_EQ(op->operand_source(1), graph.imported.inputs[1]);
            EXPECT_TRUE(pir::ValueDtype(op->operand_source(2)).isa<pir::Float32Type>());
            EXPECT_EQ(graph.PreparedData(op->operand_source(2)), (std::vector<double>{ .0625 }));
        } else if (observed) {
            EXPECT_EQ(pir::ValueDims(graph.imported.outputs[1]), (SpineDims{ 2, 1, 1 }));
        }
    }
}

TEST(OptimizerNormalizationQdq, RejectsNonScalarEncodingWithoutRegisteringFoldedConstants) {
    auto             source   = NormalizationQdq(false);
    auto             imported = cinn::tile_compiler::SpineGraphImporter::Import(*source.graph, source.data);
    pir::Operation * q        = nullptr;
    for (auto & op : *imported.program->block()) {
        if (op.name() == "pd_op.quantize_linear") {
            q = &op;
        }
    }
    ASSERT_NE(q, nullptr);
    auto scale = q->operand_source(1);
    scale.set_type(pir::MakeTensorType(imported.program->module_op().ir_context(),
                                       pir::Float16Type::get(pir::IrContext::Instance()), { 1, 1 }));
    const auto       count = imported.initializers.size(), operations = imported.program->block()->size();
    pir::PassManager pm(imported.program->module_op().ir_context());
    auto             pass = pir::CreateQdqFusionPass(
        [](const pir::Operation * op, const pir::Operation *) { return op->name() == "pd_op.simplified_layer_norm"; });
    pass->SetNotOwned<std::vector<pir::Value>>(pir::kGraphOutputsAttr, &imported.outputs);
    pass->SetNotOwned<pir::QuantizationContext>(pir::kQuantizationContextAttr, &imported.quantization_context);
    pass->SetNotOwned<std::vector<pir::Value>>(pir::kQuantizationInitializersAttr, &imported.initializers);
    pm.AddPass(std::move(pass));
    pm.Run(imported.program.get());
    EXPECT_EQ(imported.initializers.size(), count);
    EXPECT_EQ(imported.program->block()->size(), operations);
    EXPECT_EQ(imported.outputs[0].defining_op(), q);
}
}  // namespace spacemit::optimizer_test
