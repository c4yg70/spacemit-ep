// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Tests for symbolic shape inference through the PIR core ShapeOptimizationPass:
// import a SpineGraph, run the pass (which dispatches via
// InferSymbolicShapeInterface -> RunInferSymbolicShape), and verify the output
// DimExprs read back from the shared ShapeAnalysisManager.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

#include "framework/spine_graph.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/group_merge/simplify_dim_expr_pass.h"
#include "paddle/cinn/ir/ir.h"
#include "paddle/fluid_meta/pir/transforms/general/attention_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/attention_precision_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/remove_redundant_transpose_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/shape_inference_pass.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/dialect/shape/transforms/shape_optimization_pass.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"
#include "paddle/pir/include/dialect/shape/utils/shape_or_data_expr.h"
#include "paddle/pir/include/pass/pass_manager.h"
#include "spine_graph_test_builder.h"
#include "spine_model_test_builder.h"

namespace onnxruntime {
namespace spacemit {
namespace {

using ::cinn::tile_compiler::SpineGraphImporter;

::pir::Operation * FindOp(::pir::Program & program, const std::string & name) {
    for (auto it = program.block()->begin(); it != program.block()->end(); ++it) {
        if (it->name() == name) {
            return &(*it);
        }
    }
    return nullptr;
}

TEST(TileCompilerSymbolicShapeTest, ReconstructedNamesPreserveSymbolIdentity) {
    // Schedule iterators must stay mutable; only the exact symbolic-shape
    // naming convention survives reconstruction from a name alone.
    for (const auto & name : { "S0", "S01", "S123456789012345678901234567890" }) {
        EXPECT_TRUE(::cinn::ir::Var(name)->is_symbolic_constant) << name;
    }
    for (const auto & name : { "", "S", "s1", "S-1", "S1x", "S1\n", "S 1", "oh", "wi", "ocb" }) {
        EXPECT_FALSE(::cinn::ir::Var(name)->is_symbolic_constant) << name;
    }
    EXPECT_FALSE(::cinn::ir::Var(std::string("S1\0", 3))->is_symbolic_constant);
}

TEST(TileCompilerSymbolicShapeTest, ConvDynamicHeight) {
    auto graph = BuildSymbolicConvHeight();
    ASSERT_NE(graph, nullptr);
    auto result = SpineGraphImporter::Import(*graph);
    ASSERT_NE(result.program, nullptr);

    auto * conv_op = FindOp(*result.program, "pd_op.conv2d");
    ASSERT_NE(conv_op, nullptr);

    ::pir::PassManager pm(result.program->module_op().ir_context());
    pm.AddPass(::pir::CreateShapeOptimizationPass());
    pm.Run(result.program.get());

    auto &     shape_analysis = ::pir::ShapeAnalysisManager::Instance().Get(result.program.get());
    auto       shape          = shape_analysis.GetShapeOrDataForValue(conv_op->result(0)).shape();
    // Retain upstream diagnostics while reading semantic shapes from analysis.
    const auto diagnostic     = conv_op->attribute("sym_shape_str").dyn_cast<::pir::StrAttribute>();
    ASSERT_TRUE(diagnostic);
    std::ostringstream expected_diagnostic;
    expected_diagnostic << shape_analysis.GetShapeOrDataForValue(conv_op->result(0));
    EXPECT_EQ(diagnostic.AsString(), expected_diagnostic.str());
    ASSERT_EQ(shape.size(), 4u);
    // N, W, C_out are static; H is symbolic (S - 2 from k=3, s=1, p=0).
    EXPECT_EQ(shape[0].dyn_cast<int64_t>(), 1);
    EXPECT_EQ(shape[2].dyn_cast<int64_t>(), 30);
    EXPECT_EQ(shape[3].dyn_cast<int64_t>(), 16);
    EXPECT_FALSE(shape[1].isa<int64_t>());
}

TEST(TileCompilerSymbolicShapeTest, UnequalSplitPreservesDetectionHeadReshape) {
    for (bool sections_operand : { false, true }) {
        SCOPED_TRACE(sections_operand);
        auto   graph  = BuildYoloV8DetectionSplit(sections_operand);
        auto   result = SpineGraphImporter::Import(*graph);
        auto * split  = FindOp(*result.program, "pd_op.split");
        ASSERT_NE(split, nullptr);
        ::pir::PassManager pm(result.program->module_op().ir_context());
        pm.AddPass(::pir::CreateShapeOptimizationPass());
        pm.Run(result.program.get());
        auto & analysis = ::pir::ShapeAnalysisManager::Instance().Get(result.program.get());
        // Never invent 144/2 for an explicit section operand whose payload is
        // unavailable to symbolic analysis. It invalidates the box reshape.
        EXPECT_EQ(analysis.GetShapeOrDataForValue(split->result(0)).shape()[1].dyn_cast<int64_t>(), 64);
        EXPECT_EQ(analysis.GetShapeOrDataForValue(split->result(1)).shape()[1].dyn_cast<int64_t>(), 80);
        const auto shape = analysis.GetShapeOrDataForValue(FindOp(*result.program, "pd_op.reshape")->result(0)).shape();
        ASSERT_EQ(shape.size(), 4U);
        EXPECT_EQ(shape[1].dyn_cast<int64_t>(), 4);
        EXPECT_EQ(shape[2].dyn_cast<int64_t>(), 16);
        EXPECT_EQ(shape[3].dyn_cast<int64_t>(), 8400);
        ::pir::PassManager simplify(result.program->module_op().ir_context());
        simplify.AddPass(::cinn::dialect::ir::CreateSimplifyDimExprPass());
        ASSERT_TRUE(simplify.Run(result.program.get()));
        const auto diagnostic = split->attribute("sym_shape_str").dyn_cast<::pir::StrAttribute>();
        ASSERT_TRUE(diagnostic);
        std::ostringstream expected_diagnostic;
        expected_diagnostic << analysis.GetShapeOrDataForValue(split->result(0));
        EXPECT_EQ(diagnostic.AsString(), expected_diagnostic.str());
        // The first-result diagnostic does not replace per-result shape data.
        EXPECT_EQ(analysis.GetShapeOrDataForValue(split->result(0)).shape()[1].dyn_cast<int64_t>(), 64);
        EXPECT_EQ(analysis.GetShapeOrDataForValue(split->result(1)).shape()[1].dyn_cast<int64_t>(), 80);
    }
}

TEST(TileCompilerSymbolicShapeTest, BinaryBroadcastSymbolic) {
    auto graph = BuildSymbolicBroadcastBatch();
    ASSERT_NE(graph, nullptr);
    auto result = SpineGraphImporter::Import(*graph);
    ASSERT_NE(result.program, nullptr);

    auto * add_op = FindOp(*result.program, "pd_op.add");
    ASSERT_NE(add_op, nullptr);

    ::pir::PassManager pm(result.program->module_op().ir_context());
    pm.AddPass(::pir::CreateShapeOptimizationPass());
    pm.Run(result.program.get());

    auto & shape_analysis = ::pir::ShapeAnalysisManager::Instance().Get(result.program.get());
    auto   shape          = shape_analysis.GetShapeOrDataForValue(add_op->result(0)).shape();
    ASSERT_EQ(shape.size(), 2u);
    EXPECT_FALSE(shape[0].isa<int64_t>());  // symbolic batch
    EXPECT_EQ(shape[1].dyn_cast<int64_t>(), 4);
}

TEST(TileCompilerSymbolicShapeTest, WhereBroadcastsConditionSymbolsAndEmptyExtents) {
    using namespace ::spacemit::core;
    SpineGraphTestBuilder builder("where_symbolic");
    builder.AddInput("condition", { kSpineDynamicDim, 1, kSpineDynamicDim }, dtype::kBool);
    builder.AddInput("x", { 2, 1 }, dtype::kFloat32);
    builder.AddInput("y", { 0 }, dtype::kFloat32);
    builder.AddOutput("out", { kSpineDynamicDim, 2, 0 }, dtype::kFloat32);
    builder.AddNode("where", "Where", { "condition", "x", "y" }, { "out" }).SetSinceVersion(16);
    auto   graph  = builder.Build();
    auto   result = SpineGraphImporter::Import(*graph);
    auto * where  = FindOp(*result.program, "pd_op.where");
    ASSERT_NE(where, nullptr);

    ::pir::PassManager pm(result.program->module_op().ir_context());
    pm.AddPass(::pir::CreateShapeOptimizationPass());
    ASSERT_TRUE(pm.Run(result.program.get()));

    auto &     analysis  = ::pir::ShapeAnalysisManager::Instance().Get(result.program.get());
    const auto condition = analysis.GetShapeOrDataForValue(where->operand_source(0)).shape();
    const auto output    = analysis.GetShapeOrDataForValue(where->result(0)).shape();
    ASSERT_EQ(condition.size(), 3u);
    ASSERT_EQ(output.size(), 3u);
    EXPECT_EQ(output[0], condition[0]);
    EXPECT_EQ(output[1].dyn_cast<int64_t>(), 2);
    EXPECT_EQ(output[2].dyn_cast<int64_t>(), 0);
}

TEST(TileCompilerSymbolicShapeTest, OnnxInputDimParamsShareCanonicalSymbolsWithoutCollision) {
    using namespace ::spacemit::core;
    std::unordered_map<std::string, std::vector<uint8_t>> init_data;
    const auto add_int64_const = [&](::spacemit::framework::SpineGraph & graph, const std::string & name,
                                     const std::vector<int64_t> & values) {
        auto proto = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        proto->set_name(name);
        proto->set_data_type(ONNX_NAMESPACE::TensorProto::INT64);
        proto->add_dims(static_cast<int64_t>(values.size()));
        std::string raw(values.size() * sizeof(int64_t), '\0');
        std::memcpy(raw.data(), values.data(), raw.size());
        std::vector<uint8_t> bytes(raw.size());
        std::memcpy(bytes.data(), raw.data(), raw.size());
        init_data.emplace(name, std::move(bytes));
        proto->set_raw_data(std::move(raw));
        graph.AddInitializerData(std::move(proto), true);
    };

    SpineGraphTestBuilder builder("onnx_dim_param_symbolic");
    builder.AddInput("x", { kSpineDynamicDim, kSpineDynamicDim, 8 }, dtype::kFloat32);
    builder.AddInput("y", { kSpineDynamicDim, 1, kSpineDynamicDim }, dtype::kFloat32);
    builder.AddInput("z", { kSpineDynamicDim, kSpineDynamicDim }, dtype::kFloat32);
    builder.AddOutput("sum", { kSpineDynamicDim, kSpineDynamicDim, 8 }, dtype::kFloat32);
    builder.AddOutput("sliced", { kSpineDynamicDim, kSpineDynamicDim, 8 }, dtype::kFloat32);
    builder.AddInitializer("starts", { 1 }, dtype::kInt64);
    builder.AddInitializer("ends", { 1 }, dtype::kInt64);
    builder.AddInitializer("axes", { 1 }, dtype::kInt64);
    builder.AddNode("add", "Add", { "x", "y" }, { "sum" }).SetSinceVersion(14);
    builder.AddNode("slice", "Slice", { "sum", "starts", "ends", "axes" }, { "sliced" }).SetSinceVersion(13);
    auto graph = builder.Build();
    add_int64_const(*graph, "starts", { 1 });
    add_int64_const(*graph, "ends", { 100 });
    add_int64_const(*graph, "axes", { 1 });

    const auto set_dim_params = [&](const char * name, const std::vector<std::variant<int64_t, std::string>> & dims) {
        auto * tensor = graph->GetSpineTensor(name);
        ASSERT_NE(tensor, nullptr);
        ONNX_NAMESPACE::TypeProto type;
        auto *                    tt = type.mutable_tensor_type();
        tt->set_elem_type(ONNX_NAMESPACE::TensorProto::FLOAT);
        auto * shape = tt->mutable_shape();
        for (const auto & d : dims) {
            auto * dim = shape->add_dim();
            if (std::holds_alternative<int64_t>(d)) {
                dim->set_dim_value(std::get<int64_t>(d));
            } else {
                dim->set_dim_param(std::get<std::string>(d));
            }
        }
        tensor->SetDeclaredType(std::move(type));
    };
    set_dim_params("x", { std::string("batch"), std::string("time"), int64_t(8) });
    set_dim_params("y", { std::string("batch"), int64_t(1), std::string("?") });
    set_dim_params("z", { std::string("?"), std::string("time") });

    auto result = SpineGraphImporter::Import(*graph, init_data);
    ASSERT_NE(result.program, nullptr);

    ::pir::PassManager pm(result.program->module_op().ir_context());
    pm.AddPass(::pir::CreateShapeOptimizationPass());
    ASSERT_TRUE(pm.Run(result.program.get()));

    auto &     analysis = ::pir::ShapeAnalysisManager::Instance().Get(result.program.get());
    const auto x_shape  = analysis.GetShapeOrDataForValue(result.inputs[0]).shape();
    const auto y_shape  = analysis.GetShapeOrDataForValue(result.inputs[1]).shape();
    const auto z_shape  = analysis.GetShapeOrDataForValue(result.inputs[2]).shape();
    const auto sum      = analysis.GetShapeOrDataForValue(result.outputs[0]).shape();
    const auto sliced   = analysis.GetShapeOrDataForValue(result.outputs[1]).shape();

    // Shared ONNX dim_params map to the same canonical CINN symbol ("S<n>").
    ASSERT_TRUE(x_shape[0].isa<std::string>());
    EXPECT_EQ(x_shape[0], y_shape[0]);
    EXPECT_EQ(x_shape[1], z_shape[1]);
    EXPECT_TRUE(::cinn::ir::Var(x_shape[0].Get<std::string>())->is_symbolic_constant);
    EXPECT_EQ(result.symbolic_dim_names.at(x_shape[0].Get<std::string>()), "batch");
    EXPECT_EQ(result.symbolic_dim_names.at(x_shape[1].Get<std::string>()), "time");

    // Anonymous "?" placeholders must never be unified across inputs.
    EXPECT_NE(y_shape[2], z_shape[0]);

    // Because x[0] == y[0] == batch, Add preserves batch directly without Broadcast.
    EXPECT_EQ(sum[0], x_shape[0]);
    EXPECT_EQ(sum[1], x_shape[1]);

    // Dynamic Slice allocates a fresh symbol that must not collide with any input symbol.
    ASSERT_TRUE(sliced[1].isa<std::string>());
    EXPECT_NE(sliced[1], x_shape[0]);
    EXPECT_NE(sliced[1], x_shape[1]);
    EXPECT_NE(sliced[1], y_shape[2]);
    EXPECT_NE(sliced[1], z_shape[0]);
}

TEST(TileCompilerSymbolicShapeTest, ShapeDerivedReshapePropagatesSymbolicData) {
    using namespace ::spacemit::core;
    std::unordered_map<std::string, std::vector<uint8_t>> init_data;
    const auto add_int64_const = [&](::spacemit::framework::SpineGraph & graph, const std::string & name,
                                     const std::vector<int64_t> & values) {
        auto proto = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        proto->set_name(name);
        proto->set_data_type(ONNX_NAMESPACE::TensorProto::INT64);
        proto->add_dims(static_cast<int64_t>(values.size()));
        std::string raw(values.size() * sizeof(int64_t), '\0');
        std::memcpy(raw.data(), values.data(), raw.size());
        std::vector<uint8_t> bytes(raw.size());
        std::memcpy(bytes.data(), raw.data(), raw.size());
        init_data.emplace(name, std::move(bytes));
        proto->set_raw_data(std::move(raw));
        graph.AddInitializerData(std::move(proto), true);
    };

    SpineGraphTestBuilder builder("shape_chain_symbolic");
    builder.AddInput("x", { kSpineDynamicDim, kSpineDynamicDim, 896 }, dtype::kFloat32);
    builder.AddTensor("sh0", { 3 }, dtype::kInt64);
    builder.AddTensor("sl0", { 2 }, dtype::kInt64);
    builder.AddTensor("tgt0", { 4 }, dtype::kInt64);
    builder.AddTensor("split", { kSpineDynamicDim, kSpineDynamicDim, 14, 64 }, dtype::kFloat32);
    builder.AddTensor("heads_first", { kSpineDynamicDim, 14, kSpineDynamicDim, 64 }, dtype::kFloat32);
    builder.AddTensor("sh1", { 4 }, dtype::kInt64);
    builder.AddTensor("g1", { 4 }, dtype::kInt64);
    builder.AddTensor("sl1", { 2 }, dtype::kInt64);
    builder.AddTensor("tgt1", { 3 }, dtype::kInt64);
    builder.AddTensor("seq_first", { kSpineDynamicDim, kSpineDynamicDim, 14, 64 }, dtype::kFloat32);
    builder.AddOutput("merged", { kSpineDynamicDim, kSpineDynamicDim, kSpineDynamicDim }, dtype::kFloat32);

    builder.AddInitializer("s0", { 1 }, dtype::kInt64);
    builder.AddInitializer("e2", { 1 }, dtype::kInt64);
    builder.AddInitializer("a0", { 1 }, dtype::kInt64);
    builder.AddInitializer("heads", { 2 }, dtype::kInt64);
    builder.AddInitializer("perm", { 4 }, dtype::kInt64);
    builder.AddInitializer("hidden", { 1 }, dtype::kInt64);

    builder.AddNode("shape0", "Shape", { "x" }, { "sh0" }).SetSinceVersion(15);
    builder.AddNode("slice0", "Slice", { "sh0", "s0", "e2", "a0" }, { "sl0" }).SetSinceVersion(13);
    auto & concat0 = builder.AddNode("concat0", "Concat", { "sl0", "heads" }, { "tgt0" });
    concat0.AddAttribute("axis", 0);
    concat0.SetSinceVersion(13);
    builder.AddNode("reshape0", "Reshape", { "x", "tgt0" }, { "split" }).SetSinceVersion(14);
    auto & tr0 = builder.AddNode("tr0", "Transpose", { "split" }, { "heads_first" });
    tr0.AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
    tr0.SetSinceVersion(13);

    // Mirror ORT TransposeOptimizer: Shape(heads_first) -> Gather([0,2,1,3]) -> Slice -> Concat([896])
    builder.AddNode("shape1", "Shape", { "heads_first" }, { "sh1" }).SetSinceVersion(15);
    auto & gather1 = builder.AddNode("gather1", "Gather", { "sh1", "perm" }, { "g1" });
    gather1.AddAttribute("axis", 0);
    gather1.SetSinceVersion(13);
    builder.AddNode("slice1", "Slice", { "g1", "s0", "e2", "a0" }, { "sl1" }).SetSinceVersion(13);
    auto & concat1 = builder.AddNode("concat1", "Concat", { "sl1", "hidden" }, { "tgt1" });
    concat1.AddAttribute("axis", 0);
    concat1.SetSinceVersion(13);
    auto & tr1 = builder.AddNode("tr1", "Transpose", { "heads_first" }, { "seq_first" });
    tr1.AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
    tr1.SetSinceVersion(13);
    builder.AddNode("reshape1", "Reshape", { "seq_first", "tgt1" }, { "merged" }).SetSinceVersion(14);

    auto graph = builder.Build();
    add_int64_const(*graph, "s0", { 0 });
    add_int64_const(*graph, "e2", { 2 });
    add_int64_const(*graph, "a0", { 0 });
    add_int64_const(*graph, "heads", { 14, 64 });
    add_int64_const(*graph, "perm", { 0, 2, 1, 3 });
    add_int64_const(*graph, "hidden", { 896 });

    auto result = SpineGraphImporter::Import(*graph, init_data);
    ASSERT_NE(result.program, nullptr);

    ::pir::PassManager pm(result.program->module_op().ir_context());
    pm.AddPass(::pir::CreateShapeOptimizationPass());
    ASSERT_TRUE(pm.Run(result.program.get()));

    auto &     analysis = ::pir::ShapeAnalysisManager::Instance().Get(result.program.get());
    const auto x_shape  = analysis.GetShapeOrDataForValue(result.inputs[0]).shape();
    const auto merged   = analysis.GetShapeOrDataForValue(result.outputs[0]).shape();

    ASSERT_EQ(merged.size(), 3u);
    EXPECT_EQ(merged[0], x_shape[0]);
    EXPECT_EQ(merged[1], x_shape[1]);
    EXPECT_EQ(merged[2].dyn_cast<int64_t>(), 896);
}

TEST(TileCompilerSymbolicShapeTest, DynamicMaskedSelfAttentionFusesAndRejectsCrossAttention) {
    using namespace ::spacemit::core;
    const auto set_f32_dim_params = [](::spacemit::framework::SpineGraph & graph, const char * name,
                                       const std::vector<std::variant<int64_t, std::string>> & dims) {
        auto * tensor = graph.GetSpineTensor(name);
        ASSERT_NE(tensor, nullptr);
        ONNX_NAMESPACE::TypeProto type;
        auto *                    tt = type.mutable_tensor_type();
        tt->set_elem_type(ONNX_NAMESPACE::TensorProto::FLOAT);
        auto * shape = tt->mutable_shape();
        for (const auto & d : dims) {
            auto * dim = shape->add_dim();
            if (std::holds_alternative<int64_t>(d)) {
                dim->set_dim_value(std::get<int64_t>(d));
            } else {
                dim->set_dim_param(std::get<std::string>(d));
            }
        }
        tensor->SetDeclaredType(std::move(type));
    };

    const auto run_case = [&](bool cross_attention, ::cinn::tile_compiler::SpineGraphImportResult * out) {
        std::unordered_map<std::string, std::vector<uint8_t>> init_data;
        SpineGraphTestBuilder builder(cross_attention ? "dyn_cross_attn" : "dyn_self_attn");
        builder.AddInput("q_in", { kSpineDynamicDim, kSpineDynamicDim, 14, 64 }, dtype::kFloat32);
        builder.AddInput("k_in", { kSpineDynamicDim, kSpineDynamicDim, 14, 64 }, dtype::kFloat32);
        builder.AddInput("v_in", { kSpineDynamicDim, kSpineDynamicDim, 14, 64 }, dtype::kFloat32);
        builder.AddInput("mask", { kSpineDynamicDim, 1, kSpineDynamicDim, kSpineDynamicDim }, dtype::kFloat32);
        builder.AddInitializer("scale", {}, dtype::kFloat32);

        builder.AddTensor("q", { kSpineDynamicDim, 14, kSpineDynamicDim, 64 }, dtype::kFloat32);
        builder.AddTensor("kt", { kSpineDynamicDim, 14, 64, kSpineDynamicDim }, dtype::kFloat32);
        builder.AddTensor("v", { kSpineDynamicDim, 14, kSpineDynamicDim, 64 }, dtype::kFloat32);
        builder.AddTensor("qk", { kSpineDynamicDim, 14, kSpineDynamicDim, kSpineDynamicDim }, dtype::kFloat32);
        builder.AddTensor("scaled", { kSpineDynamicDim, 14, kSpineDynamicDim, kSpineDynamicDim }, dtype::kFloat32);
        builder.AddTensor("masked", { kSpineDynamicDim, 14, kSpineDynamicDim, kSpineDynamicDim }, dtype::kFloat32);
        builder.AddTensor("prob", { kSpineDynamicDim, 14, kSpineDynamicDim, kSpineDynamicDim }, dtype::kFloat32);
        builder.AddOutput("out", { kSpineDynamicDim, 14, kSpineDynamicDim, 64 }, dtype::kFloat32);

        auto & tq = builder.AddNode("tq", "Transpose", { "q_in" }, { "q" });
        tq.AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
        auto & tk = builder.AddNode("tk", "Transpose", { "k_in" }, { "kt" });
        tk.AddAttribute("perm", SpineDims{ 0, 2, 3, 1 });
        auto & tv = builder.AddNode("tv", "Transpose", { "v_in" }, { "v" });
        tv.AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
        builder.AddNode("qk_mm", "MatMul", { "q", "kt" }, { "qk" }).SetSinceVersion(13);
        builder.AddNode("mul", "Mul", { "qk", "scale" }, { "scaled" }).SetSinceVersion(14);
        builder.AddNode("add", "Add", { "scaled", "mask" }, { "masked" }).SetSinceVersion(14);
        auto & sm = builder.AddNode("sm", "Softmax", { "masked" }, { "prob" });
        sm.AddAttribute("axis", 3);
        sm.SetSinceVersion(13);
        builder.AddNode("pv_mm", "MatMul", { "prob", "v" }, { "out" }).SetSinceVersion(13);

        auto graph = builder.Build();
        // Scalar f32 initializer (0.125f)
        {
            auto proto = std::make_shared<ONNX_NAMESPACE::TensorProto>();
            proto->set_name("scale");
            proto->set_data_type(ONNX_NAMESPACE::TensorProto::FLOAT);
            const float val = 0.125f;
            std::string raw(sizeof(float), '\0');
            std::memcpy(raw.data(), &val, sizeof(float));
            std::vector<uint8_t> bytes(sizeof(float));
            std::memcpy(bytes.data(), &val, sizeof(float));
            init_data.emplace("scale", std::move(bytes));
            proto->set_raw_data(std::move(raw));
            graph->AddInitializerData(std::move(proto), true);
            ONNX_NAMESPACE::TypeProto st;
            st.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto::FLOAT);
            st.mutable_tensor_type()->mutable_shape();
            graph->GetSpineTensor("scale")->SetDeclaredType(std::move(st));
        }

        set_f32_dim_params(*graph, "q_in", { std::string("batch"), std::string("time_q"), int64_t(14), int64_t(64) });
        const std::string kv_seq = cross_attention ? "time_kv" : "time_q";
        set_f32_dim_params(*graph, "k_in", { std::string("batch"), kv_seq, int64_t(14), int64_t(64) });
        set_f32_dim_params(*graph, "v_in", { std::string("batch"), kv_seq, int64_t(14), int64_t(64) });
        set_f32_dim_params(*graph, "mask",
                           { std::string("batch"), int64_t(1), std::string("mask_q"), std::string("mask_k") });

        ::cinn::tile_compiler::SpineGraphImportOptions opts;
        opts.preserve_logical_scalar = true;
        *out                         = SpineGraphImporter::Import(*graph, init_data, opts);
        ASSERT_NE(out->program, nullptr);

        ::pir::PassManager pm(out->program->module_op().ir_context());
        pm.AddPass(::pir::CreateShapeOptimizationPass());
        auto fuse = ::pir::CreateAttentionFusionPass();
        fuse->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &out->outputs);
        fuse->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr, &out->quantization_context);
        pm.AddPass(std::move(fuse));
        auto clean_tr = ::pir::CreateRemoveRedundantTransposePass();
        clean_tr->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &out->outputs);
        pm.AddPass(std::move(clean_tr));
        ASSERT_TRUE(pm.Run(out->program.get()));
    };

    // 1. Self-attention with shared dynamic batch/time fuses to 4D pd_op.attention.
    {
        ::cinn::tile_compiler::SpineGraphImportResult result;
        ASSERT_NO_FATAL_FAILURE(run_case(/*cross_attention=*/false, &result));
        auto * attn = FindOp(*result.program, "pd_op.attention");
        ASSERT_NE(attn, nullptr);
        EXPECT_EQ(attn->num_operands(), 4u);
        EXPECT_EQ(attn->attribute<::pir::Int64Attribute>("q_num_heads").data(), 14);
        EXPECT_FLOAT_EQ(attn->attribute<::pir::FloatAttribute>("qk_scale").data(), 0.125f);
        EXPECT_EQ(FindOp(*result.program, "pd_op.matmul"), nullptr);
        EXPECT_EQ(FindOp(*result.program, "pd_op.softmax"), nullptr);
        // K's [0,2,3,1] + inserted [0,1,3,2] must fold back to one [0,2,1,3] transpose.
        int transpose_count = 0;
        for (auto & op : *result.program->block()) {
            if (op.name() == "pd_op.transpose") {
                ++transpose_count;
                EXPECT_EQ(::pir::IntArrayAttr(&op, "perm"), (std::vector<int64_t>{ 0, 2, 1, 3 }));
            }
        }
        EXPECT_EQ(transpose_count, 3);
    }

    // 2. Cross-attention (Q.S != K.S) must NOT fuse.
    {
        ::cinn::tile_compiler::SpineGraphImportResult result;
        ASSERT_NO_FATAL_FAILURE(run_case(/*cross_attention=*/true, &result));
        EXPECT_EQ(FindOp(*result.program, "pd_op.attention"), nullptr);
        EXPECT_NE(FindOp(*result.program, "pd_op.softmax"), nullptr);
    }

    // 3. AttentionPrecisionPass keeps FP32 by default, and casts FP32 attention
    //    (inputs + shared mask + output) to FP16 when dense accuracy policy enables it.
    {
        ::cinn::tile_compiler::SpineGraphImportResult default_res;
        ASSERT_NO_FATAL_FAILURE(run_case(/*cross_attention=*/false, &default_res));
        {
            ::pir::PassManager pm(default_res.program->module_op().ir_context());
            auto               prec = ::pir::CreateAttentionPrecisionPass(/*cast_fp32_to_fp16=*/false);
            prec->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &default_res.outputs);
            prec->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr,
                                                          &default_res.quantization_context);
            pm.AddPass(std::move(prec));
            ASSERT_TRUE(pm.Run(default_res.program.get()));
        }
        auto * attn = FindOp(*default_res.program, "pd_op.attention");
        ASSERT_NE(attn, nullptr);
        EXPECT_TRUE(::pir::ValueDtype(attn->result(0)).isa<::pir::Float32Type>());
        EXPECT_EQ(FindOp(*default_res.program, "pd_op.cast"), nullptr);
    }
    {
        ::cinn::tile_compiler::SpineGraphImportResult fp16_res;
        ASSERT_NO_FATAL_FAILURE(run_case(/*cross_attention=*/false, &fp16_res));
        {
            ::pir::PassManager pm(fp16_res.program->module_op().ir_context());
            auto               prec = ::pir::CreateAttentionPrecisionPass(/*cast_fp32_to_fp16=*/true);
            prec->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &fp16_res.outputs);
            prec->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr,
                                                          &fp16_res.quantization_context);
            pm.AddPass(std::move(prec));
            pm.AddPass(::pir::CreateShapeOptimizationPass());
            ASSERT_TRUE(pm.Run(fp16_res.program.get()));
        }
        auto * attn = FindOp(*fp16_res.program, "pd_op.attention");
        ASSERT_NE(attn, nullptr);
        EXPECT_TRUE(::pir::ValueDtype(attn->result(0)).isa<::pir::Float16Type>());
        for (uint32_t i = 0; i < attn->num_operands(); ++i) {
            EXPECT_TRUE(::pir::ValueDtype(attn->operand_source(i)).isa<::pir::Float16Type>());
        }
        // Graph output must remain FP32 via the trailing cast.
        ASSERT_EQ(fp16_res.outputs.size(), 1u);
        EXPECT_TRUE(::pir::ValueDtype(fp16_res.outputs[0]).isa<::pir::Float32Type>());
        ASSERT_NE(fp16_res.outputs[0].defining_op(), nullptr);
        EXPECT_EQ(fp16_res.outputs[0].defining_op()->name(), "pd_op.cast");
        EXPECT_EQ(fp16_res.outputs[0].defining_op()->operand_source(0), attn->result(0));
        // 4 input casts (Q, K, V, mask) + 1 output cast = 5 casts.
        int cast_count = 0;
        for (auto & op : *fp16_res.program->block()) {
            if (op.name() == "pd_op.cast") {
                ++cast_count;
            }
        }
        EXPECT_EQ(cast_count, 5);
        // Runtime ReCompile concretization: binding concrete input shapes and
        // running ShapeInferencePass must resolve every cast and attention shape.
        auto * ctx = fp16_res.program->module_op().ir_context();
        ASSERT_EQ(fp16_res.inputs.size(), 4u);
        for (int i = 0; i < 3; ++i) {
            fp16_res.inputs[i].set_type(::pir::MakeTensorType(ctx, ::pir::Float32Type::get(ctx), { 1, 16, 14, 64 }));
        }
        fp16_res.inputs[3].set_type(::pir::MakeTensorType(ctx, ::pir::Float32Type::get(ctx), { 1, 1, 16, 16 }));
        {
            ::pir::PassManager pm(ctx);
            pm.AddPass(::pir::CreateShapeInferencePass());
            ASSERT_TRUE(pm.Run(fp16_res.program.get()));
        }
        EXPECT_EQ(::pir::ValueDims(attn->result(0)), (std::vector<int64_t>{ 1, 14, 16, 64 }));
        EXPECT_EQ(::pir::ValueDims(fp16_res.outputs[0]), (std::vector<int64_t>{ 1, 14, 16, 64 }));
    }
}

}  // namespace
}  // namespace spacemit
}  // namespace onnxruntime
