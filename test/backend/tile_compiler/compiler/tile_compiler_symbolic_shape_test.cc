// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Tests for symbolic shape inference through the PIR core ShapeOptimizationPass:
// import a SpineGraph, run the pass (which dispatches via
// InferSymbolicShapeInterface -> RunInferSymbolicShape), and verify the output
// DimExprs read back from the shared ShapeAnalysisManager.

#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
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
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/attention_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/attention_precision_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/remove_redundant_transpose_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/shape_inference_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/shape_reshape_fold_pass.h"
#include "paddle/frontend/passes_frontend_common.h"
#include "paddle/frontend/passes_infer_shape.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_dialect.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_op.h"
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
    auto result = SpineGraphImporter::ImportForAnalysis(*graph);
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
        auto   result = SpineGraphImporter::ImportForAnalysis(*graph);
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
    auto result = SpineGraphImporter::ImportForAnalysis(*graph);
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
    auto   result = SpineGraphImporter::ImportForAnalysis(*graph);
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

    auto result = SpineGraphImporter::ImportForAnalysis(*graph, init_data);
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

    auto result = SpineGraphImporter::ImportForAnalysis(*graph, init_data);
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

        *out = SpineGraphImporter::ImportForAnalysis(*graph, init_data);
        ASSERT_NE(out->program, nullptr);

        ::pir::PassManager pm(out->program->module_op().ir_context());
        pm.AddPass(::pir::CreateShapeOptimizationPass());
        auto                   fuse = ::pir::CreateAttentionFusionPass();
        ::pir::PirGraphContext fuse_graph{ out->outputs, &out->tensor_data };
        fuse_graph.Attach(*fuse);
        pm.AddPass(std::move(fuse));
        auto                   clean_tr = ::pir::CreateRemoveRedundantTransposePass();
        ::pir::PirGraphContext clean_tr_graph{ out->outputs };
        clean_tr_graph.Attach(*clean_tr);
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
            ::pir::PassManager     pm(default_res.program->module_op().ir_context());
            auto                   prec = ::pir::CreateAttentionPrecisionPass(/*cast_fp32_to_fp16=*/false);
            ::pir::PirGraphContext prec_graph{ default_res.outputs, &default_res.tensor_data };
            prec_graph.Attach(*prec);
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
            ::pir::PassManager     pm(fp16_res.program->module_op().ir_context());
            auto                   prec = ::pir::CreateAttentionPrecisionPass(/*cast_fp32_to_fp16=*/true);
            ::pir::PirGraphContext prec_graph{ fp16_res.outputs, &fp16_res.tensor_data };
            prec_graph.Attach(*prec);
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

TEST(TileCompilerSymbolicShapeTest, DynamicMaskedRoPESelfAttentionFusesAndAbsorbsKeyScale) {
    using namespace ::spacemit::core;
    const auto set_f16_dim_params = [](::spacemit::framework::SpineGraph & graph, const char * name,
                                       const std::vector<std::variant<int64_t, std::string>> & dims) {
        auto * tensor = graph.GetSpineTensor(name);
        ASSERT_NE(tensor, nullptr);
        ONNX_NAMESPACE::TypeProto type;
        auto *                    tt = type.mutable_tensor_type();
        tt->set_elem_type(ONNX_NAMESPACE::TensorProto::FLOAT16);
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
        SpineGraphTestBuilder builder(cross_attention ? "dyn_rope_cross_attn" : "dyn_rope_self_attn");
        builder.AddInput("q_in", { kSpineDynamicDim, kSpineDynamicDim, 12, 64 }, dtype::kFloat16);
        builder.AddInput("k_in", { kSpineDynamicDim, kSpineDynamicDim, 12, 64 }, dtype::kFloat16);
        builder.AddInput("v_in", { kSpineDynamicDim, kSpineDynamicDim, 12, 64 }, dtype::kFloat16);
        builder.AddInput("cos_q", { 1, 1, kSpineDynamicDim, 64 }, dtype::kFloat16);
        builder.AddInput("cos_k", { 1, kSpineDynamicDim, 1, 64 }, dtype::kFloat16);
        builder.AddInput("mask", { kSpineDynamicDim, 1, kSpineDynamicDim, kSpineDynamicDim }, dtype::kFloat16);
        builder.AddInitializer("q_scale", { 1, 1, 1, 1 }, dtype::kFloat16);
        builder.AddInitializer("k_scale", { 1, 1, 1, 1 }, dtype::kFloat16);

        builder.AddTensor("q_t", { kSpineDynamicDim, 12, kSpineDynamicDim, 64 }, dtype::kFloat16);
        builder.AddTensor("q_rope", { kSpineDynamicDim, 12, kSpineDynamicDim, 64 }, dtype::kFloat16);
        builder.AddTensor("q_scaled", { kSpineDynamicDim, 12, kSpineDynamicDim, 64 }, dtype::kFloat16);
        builder.AddTensor("k_rope", { kSpineDynamicDim, kSpineDynamicDim, 12, 64 }, dtype::kFloat16);
        builder.AddTensor("k_scaled", { kSpineDynamicDim, kSpineDynamicDim, 12, 64 }, dtype::kFloat16);
        builder.AddTensor("kt", { kSpineDynamicDim, 12, 64, kSpineDynamicDim }, dtype::kFloat16);
        builder.AddTensor("v", { kSpineDynamicDim, 12, kSpineDynamicDim, 64 }, dtype::kFloat16);
        builder.AddTensor("qk", { kSpineDynamicDim, 12, kSpineDynamicDim, kSpineDynamicDim }, dtype::kFloat16);
        builder.AddTensor("masked", { kSpineDynamicDim, 12, kSpineDynamicDim, kSpineDynamicDim }, dtype::kFloat16);
        builder.AddTensor("prob", { kSpineDynamicDim, 12, kSpineDynamicDim, kSpineDynamicDim }, dtype::kFloat16);
        builder.AddOutput("out", { kSpineDynamicDim, 12, kSpineDynamicDim, 64 }, dtype::kFloat16);

        builder.AddNode("tq", "Transpose", { "q_in" }, { "q_t" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
        builder.AddNode("q_mul_cos", "Mul", { "q_t", "cos_q" }, { "q_rope" }).SetSinceVersion(14);
        builder.AddNode("q_mul_s", "Mul", { "q_rope", "q_scale" }, { "q_scaled" }).SetSinceVersion(14);
        builder.AddNode("k_mul_cos", "Mul", { "k_in", "cos_k" }, { "k_rope" }).SetSinceVersion(14);
        builder.AddNode("k_mul_s", "Mul", { "k_rope", "k_scale" }, { "k_scaled" }).SetSinceVersion(14);
        builder.AddNode("tk", "Transpose", { "k_scaled" }, { "kt" }).AddAttribute("perm", SpineDims{ 0, 2, 3, 1 });
        builder.AddNode("tv", "Transpose", { "v_in" }, { "v" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
        builder.AddNode("qk_mm", "MatMul", { "q_scaled", "kt" }, { "qk" }).SetSinceVersion(13);
        builder.AddNode("add", "Add", { "qk", "mask" }, { "masked" }).SetSinceVersion(14);
        auto & sm = builder.AddNode("sm", "Softmax", { "masked" }, { "prob" });
        sm.AddAttribute("axis", 3);
        sm.SetSinceVersion(13);
        builder.AddNode("pv_mm", "MatMul", { "prob", "v" }, { "out" }).SetSinceVersion(13);

        auto graph = builder.Build();
        for (const char * sname : { "q_scale", "k_scale" }) {
            auto proto = std::make_shared<ONNX_NAMESPACE::TensorProto>();
            proto->set_name(sname);
            proto->set_data_type(ONNX_NAMESPACE::TensorProto::FLOAT16);
            for (int i = 0; i < 4; ++i) {
                proto->add_dims(1);
            }
            const _Float16 val  = static_cast<_Float16>(0.25f);
            uint16_t       bits = 0;
            std::memcpy(&bits, &val, sizeof(bits));
            std::string raw(sizeof(bits), '\0');
            std::memcpy(raw.data(), &bits, sizeof(bits));
            std::vector<uint8_t> bytes(sizeof(bits));
            std::memcpy(bytes.data(), &bits, sizeof(bits));
            init_data.emplace(sname, std::move(bytes));
            proto->set_raw_data(std::move(raw));
            graph->AddInitializerData(std::move(proto), true);
            set_f16_dim_params(*graph, sname, { int64_t(1), int64_t(1), int64_t(1), int64_t(1) });
        }

        set_f16_dim_params(*graph, "q_in", { std::string("batch"), std::string("seq_q"), int64_t(12), int64_t(64) });
        const std::string kv_seq = cross_attention ? "seq_kv" : "seq_q";
        set_f16_dim_params(*graph, "k_in", { std::string("batch"), kv_seq, int64_t(12), int64_t(64) });
        set_f16_dim_params(*graph, "v_in", { std::string("batch"), kv_seq, int64_t(12), int64_t(64) });
        set_f16_dim_params(*graph, "cos_q", { int64_t(1), int64_t(1), std::string("rope_seq"), int64_t(64) });
        set_f16_dim_params(*graph, "cos_k", { int64_t(1), std::string("rope_seq"), int64_t(1), int64_t(64) });
        set_f16_dim_params(*graph, "mask",
                           { std::string("mask_b"), int64_t(1), std::string("mask_s"), std::string("mask_s") });

        *out = SpineGraphImporter::ImportForAnalysis(*graph, init_data);
        ASSERT_NE(out->program, nullptr);

        ::pir::PassManager pm(out->program->module_op().ir_context());
        pm.AddPass(::pir::CreateShapeOptimizationPass());
        auto                   fuse = ::pir::CreateAttentionFusionPass();
        ::pir::PirGraphContext fuse_graph{ out->outputs, &out->tensor_data };
        fuse_graph.Attach(*fuse);
        pm.AddPass(std::move(fuse));
        auto                   clean_tr = ::pir::CreateRemoveRedundantTransposePass();
        ::pir::PirGraphContext clean_tr_graph{ out->outputs };
        clean_tr_graph.Attach(*clean_tr);
        pm.AddPass(std::move(clean_tr));
        ASSERT_TRUE(pm.Run(out->program.get()));
    };

    // 1. Self-attention with independent RoPE broadcast symbols fuses to FP16
    //    pd_op.attention, absorbs both q_scale and pre-transpose k_scale, and
    //    collapses K's transpose to [0,2,1,3].
    {
        ::cinn::tile_compiler::SpineGraphImportResult result;
        ASSERT_NO_FATAL_FAILURE(run_case(/*cross_attention=*/false, &result));
        auto * attn = FindOp(*result.program, "pd_op.attention");
        ASSERT_NE(attn, nullptr);
        EXPECT_EQ(attn->num_operands(), 4u);
        EXPECT_EQ(attn->attribute<::pir::Int64Attribute>("q_num_heads").data(), 12);
        EXPECT_FLOAT_EQ(attn->attribute<::pir::FloatAttribute>("q_scale").data(), 0.25f);
        EXPECT_FLOAT_EQ(attn->attribute<::pir::FloatAttribute>("k_scale").data(), 0.25f);
        EXPECT_EQ(FindOp(*result.program, "pd_op.matmul"), nullptr);
        EXPECT_EQ(FindOp(*result.program, "pd_op.softmax"), nullptr);
        int transpose_count = 0;
        for (auto & op : *result.program->block()) {
            if (op.name() == "pd_op.transpose") {
                ++transpose_count;
                EXPECT_EQ(::pir::IntArrayAttr(&op, "perm"), (std::vector<int64_t>{ 0, 2, 1, 3 }));
            }
        }
        EXPECT_EQ(transpose_count, 3);
    }

    // 2. Cross-attention must remain unfused even with RoPE broadcast symbols.
    {
        ::cinn::tile_compiler::SpineGraphImportResult result;
        ASSERT_NO_FATAL_FAILURE(run_case(/*cross_attention=*/true, &result));
        EXPECT_EQ(FindOp(*result.program, "pd_op.attention"), nullptr);
        EXPECT_NE(FindOp(*result.program, "pd_op.softmax"), nullptr);
    }
}

TEST(TileCompilerSymbolicShapeTest, DeepShapeDerivedReshapeFoldsViaCommonAncestorAndNormalizesDynamicDims) {
    using namespace ::spacemit::core;
    using ::cinn::tile_compiler::SpineGraphImporter;

    SpineGraphTestBuilder builder("deep_shape_reshape");
    builder.AddInput("x", { kSpineDynamicDim, kSpineDynamicDim, 128 }, dtype::kFloat16);
    std::string prev = "x";
    // Build a chain deeper than the old source-axis traversal before
    // taking Shape(prev) and Reshaping Relu(Relu(prev)).
    for (int i = 0; i < 32; ++i) {
        const std::string cur = "h_" + std::to_string(i);
        builder.AddTensor(cur, { kSpineDynamicDim, kSpineDynamicDim, 128 }, dtype::kFloat16);
        builder.AddNode("n_" + std::to_string(i), "Relu", { prev }, { cur }).SetSinceVersion(14);
        prev = cur;
    }
    builder.AddTensor("a0", { kSpineDynamicDim, kSpineDynamicDim, 128 }, dtype::kFloat16);
    builder.AddTensor("a1", { kSpineDynamicDim, kSpineDynamicDim, 128 }, dtype::kFloat16);
    builder.AddTensor("sh", { 3 }, dtype::kInt64);
    builder.AddTensor("b_s", {}, dtype::kInt64);
    builder.AddTensor("b_1d", { 1 }, dtype::kInt64);
    builder.AddTensor("tgt", { 4 }, dtype::kInt64);
    builder.AddOutput("y", { kSpineDynamicDim, kSpineDynamicDim, 4, 32 }, dtype::kFloat16);

    builder.AddInitializer("idx0", {}, dtype::kInt64);
    builder.AddInitializer("ax0", { 1 }, dtype::kInt64);
    builder.AddInitializer("m1", { 1 }, dtype::kInt64);
    builder.AddInitializer("c4", { 1 }, dtype::kInt64);
    builder.AddInitializer("c32", { 1 }, dtype::kInt64);

    builder.AddNode("r0", "Relu", { prev }, { "a0" }).SetSinceVersion(14);
    builder.AddNode("r1", "Relu", { "a0" }, { "a1" }).SetSinceVersion(14);
    builder.AddNode("shape", "Shape", { prev }, { "sh" }).SetSinceVersion(19);
    builder.AddNode("gather", "Gather", { "sh", "idx0" }, { "b_s" }).SetSinceVersion(13);
    builder.AddNode("unsq", "Unsqueeze", { "b_s", "ax0" }, { "b_1d" }).SetSinceVersion(13);
    builder.AddNode("concat", "Concat", { "b_1d", "m1", "c4", "c32" }, { "tgt" }).AddAttribute("axis", 0);
    builder.AddNode("reshape", "Reshape", { "a1", "tgt" }, { "y" }).SetSinceVersion(19);

    auto                                                  graph = builder.Build();
    std::unordered_map<std::string, std::vector<uint8_t>> init_data;
    const auto add_i64 = [&](const char * name, const std::vector<int64_t> & dims, int64_t v) {
        auto proto = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        proto->set_name(name);
        proto->set_data_type(ONNX_NAMESPACE::TensorProto::INT64);
        for (auto d : dims) {
            proto->add_dims(d);
        }
        std::string raw(sizeof(v), '\0');
        std::memcpy(raw.data(), &v, sizeof(v));
        std::vector<uint8_t> bytes(sizeof(v));
        std::memcpy(bytes.data(), &v, sizeof(v));
        init_data.emplace(name, std::move(bytes));
        proto->set_raw_data(std::move(raw));
        graph->AddInitializerData(std::move(proto), true);
    };
    add_i64("idx0", {}, 0);
    add_i64("ax0", { 1 }, 0);
    add_i64("m1", { 1 }, -1);
    add_i64("c4", { 1 }, 4);
    add_i64("c32", { 1 }, 32);

    auto imported = SpineGraphImporter::ImportForAnalysis(*graph, init_data);
    ASSERT_NE(imported.program, nullptr);
    // Dynamic dims imported from kSpineDynamicDim must normalize to PIR kDynamic (-1).
    ASSERT_FALSE(imported.inputs.empty());
    EXPECT_EQ(::pir::ValueDims(imported.inputs[0]), (std::vector<int64_t>{ -1, -1, 128 }));

    ::pir::PassManager     pm(imported.program->module_op().ir_context());
    auto                   fold = ::pir::CreateShapeReshapeFoldPass();
    ::pir::PirGraphContext fold_graph{ imported.outputs, &imported.tensor_data };
    fold_graph.Attach(*fold);
    pm.AddPass(std::move(fold));
    ASSERT_TRUE(pm.Run(imported.program.get()));

    auto * reshape = FindOp(*imported.program, "pd_op.reshape");
    ASSERT_NE(reshape, nullptr);
    EXPECT_EQ(reshape->num_operands(), 1u);
    EXPECT_EQ(::pir::IntArrayAttr(reshape, "shape"), (std::vector<int64_t>{ 0, -1, 4, 32 }));
    EXPECT_EQ(::pir::ValueDims(reshape->result(0)), (std::vector<int64_t>{ -1, -1, 4, 32 }));
}

namespace fe = ::cinn::tile_compiler;

void FoldTargets(fe::SpineGraphImportResult & graph) {
    ::pir::PassManager     manager(graph.program->module_op().ir_context());
    auto                   pass = ::pir::CreateShapeReshapeFoldPass();
    ::pir::PirGraphContext pass_graph{ graph.outputs, &graph.tensor_data };
    pass_graph.Attach(*pass);
    manager.AddPass(std::move(pass));
    ASSERT_TRUE(manager.Run(graph.program.get()));
}

// Direct PIR keeps these proofs independent of the public ONNX candidate set.
struct ShapeProgram {
    using Dims                     = std::vector<int64_t>;
    ::pir::IrContext *         ctx = ::pir::IrContext::Instance();
    fe::SpineGraphImportResult graph;
    ::pir::Builder             builder{ ctx };

    ShapeProgram() {
        ::paddle::dialect::RegisterOperatorDialect();
        graph.program = std::make_unique<::pir::Program>(ctx);
        builder.SetInsertionPointToBlockEnd(graph.program->block());
    }

    ::pir::Value Input(const Dims & dims) {
        auto x = graph.program->block()->AddArg(::pir::MakeTensorType(ctx, builder.float32_type(), dims));
        graph.inputs.push_back(x);
        return x;
    }

    ::pir::Value ShapeInitializer(const Dims & values) {
        const auto type =
            ::pir::MakeTensorType(ctx, ::pir::Int64Type::get(ctx), { static_cast<int64_t>(values.size()) });
        std::vector<uint8_t> bytes(values.size() * sizeof(int64_t));
        if (!bytes.empty()) {
            std::memcpy(bytes.data(), values.data(), bytes.size());
        }
        return graph.tensor_data.RegisterConstant(*graph.program->block(), type, std::move(bytes));
    }

    ::pir::Value Literal(int64_t value, int64_t length = 1) {
        return ::paddle::dialect::BuildAssignValue(builder, phi::Scalar(value), { length }, ::pir::Int64Type::get(ctx));
    }

    ::pir::ArrayAttribute Array(const Dims & dims) {
        std::vector<::pir::Attribute> attrs;
        for (auto d : dims) {
            attrs.push_back(builder.int64_attr(d));
        }
        return ::pir::ArrayAttribute::get(ctx, attrs);
    }

    ::pir::Value Emit(const char *                      name,
                      const std::vector<::pir::Value> & inputs,
                      const Dims &                      dims,
                      ::pir::AttributeMap               attrs = {},
                      ::pir::Type                       dtype = {}) {
        if (!dtype) {
            dtype = ::pir::Int64Type::get(ctx);
        }
        return builder
            .Build(inputs, attrs, { ::pir::MakeTensorType(ctx, dtype, dims) }, ctx->GetRegisteredOpInfo(name))
            ->result(0);
    }

    ::pir::Value SqueezeFirstAxis(::pir::Value x) {
        const ::pir::AttributeMap attrs{
            { "axis", Array({ 0 }) }
        };
        return Emit("pd_op.squeeze", { x }, { 3 }, attrs, builder.float32_type());
    }

    ::pir::Operation * Fold(::pir::Value input, ::pir::Value target, bool allow_zero = false) {
        // A stale, fully concrete declaration is not a proof of a target value.
        graph.outputs = {
            Emit("pd_op.reshape", { input, target },
             { 1 },
             { { "allowzero", builder.bool_attr(allow_zero) } },
                 builder.float32_type())
        };
        FoldTargets(graph);
        return graph.outputs.front().defining_op();
    }

    void Bind() { fe::RunPassesInferShape(graph, fe::ShapePhase::kBound); }
};

TEST(TileCompilerSymbolicShapeTest, UnrelatedSqueezeCannotAuthorizeReshapeFold) {
    for (bool squeeze_first : { false, true }) {
        SCOPED_TRACE(squeeze_first);
        ShapeProgram p;
        auto         x = p.Input({ -1, 3 });
        auto         t = p.Input({ 3 });
        ::pir::Value side;
        if (squeeze_first) {
            side = p.SqueezeFirstAxis(x);
        }
        auto h = p.Emit("pd_op.shape64", { x }, { 2 });
        auto r = p.Emit("pd_op.reshape", { t, h }, { -1, 3 }, {}, p.builder.float32_type());
        p.ShapeInitializer({ 2, 3 });
        if (!squeeze_first) {
            side = p.SqueezeFirstAxis(x);
        }
        p.graph.outputs = { r, side };

        // Prepare learns N=1 from the other output. Neither independent proof may assume it.
        fe::RunPassesFrontendCommon(p.graph, fe::DefaultFrontendOptions(0));
        auto * reshape = p.graph.outputs.front().defining_op();
        ASSERT_NE(reshape, nullptr);
        ASSERT_EQ(reshape->name(), "pd_op.reshape");
        ASSERT_EQ(reshape->num_operands(), 2u);
        EXPECT_EQ(reshape->operand_source(1), h);
        EXPECT_FALSE(reshape->HasAttribute("shape"));
    }
}

TEST(TileCompilerSymbolicShapeTest, EarlyFoldCollectsOnlyImmutableTargetData) {
    ShapeProgram p;
    auto         t      = p.Input({ 6 });
    auto         target = p.ShapeInitializer({ 2, 3 });
    p.graph.outputs     = { p.Emit("pd_op.reshape", { t, target }, { 2, 3 }, {}, p.builder.float32_type()) };
    ::pir::ShapeInputData  inputs;
    ::pir::PirGraphContext bindings{ p.graph.outputs, &p.graph.tensor_data };
    ::pir::PassManager     pm(p.ctx);
    pm.AddPass(bindings.Bind(::pir::CreateShapeReshapeFoldPass(nullptr, &inputs)));
    ASSERT_TRUE(pm.Run(p.graph.program.get()));
    auto * folded = p.graph.outputs.front().defining_op();
    ASSERT_NE(folded, nullptr);
    EXPECT_EQ(folded->num_operands(), 1u);
    EXPECT_EQ(::pir::IntArrayAttr(folded, "shape"), (ShapeProgram::Dims{ 2, 3 }));
    ASSERT_EQ(inputs.entries.size(), 1u);
    EXPECT_EQ(inputs.entries.front().arg, target);
    EXPECT_EQ(inputs.entries.front().data, (std::vector<symbol::DimExpr>{ 2, 3 }));
}

TEST(TileCompilerSymbolicShapeTest, RemovedSqueezeConstraintDoesNotFreezeRelu) {
    for (bool keep_squeeze : { false, true }) {
        SCOPED_TRACE(keep_squeeze);
        ShapeProgram p;
        auto         x  = p.Input({ -1, 3 });
        auto         t  = p.Input({ 1, 3 });
        auto         s  = p.SqueezeFirstAxis(x);
        auto         h  = p.Emit("pd_op.shape64", { s }, { 1 });
        auto         r  = p.Emit("pd_op.reshape", { t, h }, { 3 }, {}, p.builder.float32_type());
        auto         y  = p.Emit("pd_op.relu", { x }, { -1, 3 }, {}, p.builder.float32_type());
        p.graph.outputs = { r, y };
        if (keep_squeeze) {
            p.graph.outputs.push_back(s);
        }
        p.ShapeInitializer({ 3 });

        // Folding removes the only dependency on Squeeze unless it is exported.
        // The surviving Relu must be inferred again even though its operands did not change.
        fe::RunPassesFrontendCommon(p.graph, fe::DefaultFrontendOptions(0));
        auto * reshape = p.graph.outputs[0].defining_op();
        ASSERT_NE(reshape, nullptr);
        EXPECT_EQ(reshape->num_operands(), 1u);
        EXPECT_EQ(::pir::IntArrayAttr(reshape, "shape"), (ShapeProgram::Dims{ 3 }));
        EXPECT_EQ(FindOp(*p.graph.program, "pd_op.squeeze") != nullptr, keep_squeeze);
        EXPECT_EQ(::pir::ValueDims(p.graph.outputs[1]), (ShapeProgram::Dims{ keep_squeeze ? 1 : -1, 3 }));
        auto &       analysis = ::pir::ShapeAnalysisManager::Instance().Get(p.graph.program.get());
        const auto * input    = analysis.TryGetShapeOrDataForValue(x);
        ASSERT_NE(input, nullptr);
        EXPECT_EQ(input->shape()[0].isa<int64_t>(), keep_squeeze);
    }
}

TEST(TileCompilerSymbolicShapeTest, EmptyBroadcastPreservesScalarReshapeInBothOrders) {
    for (bool reverse : { false, true }) {
        ShapeProgram p;
        auto         x     = p.Input({});
        auto         shape = p.Emit("pd_op.shape64", { x }, { 0 });
        auto         unit  = p.Literal(1);
        if (reverse) {
            std::swap(shape, unit);
        }
        auto   sum     = p.Emit("pd_op.add", { shape, unit }, { 0 });
        auto * reshape = p.Fold(x, sum);
        ASSERT_EQ(reshape->num_operands(), 1u);
        ASSERT_TRUE(reshape->HasAttribute("shape"));
        EXPECT_TRUE(::pir::IntArrayAttr(reshape, "shape").empty());
        p.Bind();
        EXPECT_TRUE(::pir::ValueDims(p.graph.outputs[0]).empty());
        EXPECT_EQ(::pir::ValueDims(sum), (ShapeProgram::Dims{ 0 }));
    }
}

TEST(TileCompilerSymbolicShapeTest, NegativeGatherIndexRequiresAnExistingAxis) {
    for (int64_t index : { -1, -3 }) {
        ShapeProgram p;
        auto         shape  = p.Emit("pd_op.shape64", { p.Input({ 2, 3 }) }, { 2 });
        auto         target = p.Emit("pd_op.gather",
                                     {
                                 shape, p.Literal(index)
        },
                                     { 1 }, { { "axis", p.builder.int64_attr(-1) } });
        auto *       op     = p.Fold(p.Input({ 3 }), target);
        if (index == -1) {
            ASSERT_EQ(op->num_operands(), 1u);
            EXPECT_EQ(::pir::IntArrayAttr(op, "shape"), (ShapeProgram::Dims{ 3 }));
            p.Bind();
            EXPECT_EQ(::pir::ValueDims(op->result(0)), (ShapeProgram::Dims{ 3 }));
        } else {
            EXPECT_EQ(op->num_operands(), 2u);
            EXPECT_THROW(p.Bind(), std::invalid_argument);
        }
    }
}

TEST(TileCompilerSymbolicShapeTest, LiteralZeroAndInferredExtentAreIncompatible) {
    for (bool literal : { false, true }) {
        ShapeProgram p;
        auto         target = p.Emit("pd_op.concat",
                                     {
                                 p.Literal(0), p.Literal(-1)
        },
                                     { 2 }, { { "axis", p.builder.int64_attr(0) } });
        auto *       op     = p.Fold(p.Input({ 2, 3 }), target, literal);
        if (literal) {
            EXPECT_EQ(op->num_operands(), 2u);
            EXPECT_THROW(p.Bind(), std::invalid_argument);
        } else {
            EXPECT_EQ(::pir::IntArrayAttr(op, "shape"), (ShapeProgram::Dims{ 0, -1 }));
            p.Bind();
            EXPECT_EQ(::pir::ValueDims(op->result(0)), (ShapeProgram::Dims{ 2, 3 }));
        }
    }
}

TEST(TileCompilerSymbolicShapeTest, AnalysisBudgetDoesNotTruncateIntermediateOrRelaxFinalRank) {
    for (int64_t n : { 16, 17, 64, 65 }) {
        SCOPED_TRACE(n);
        ShapeProgram p;
        auto         last = p.Emit("pd_op.slice",
                                   {
                               p.Literal(1, n)
        },
                                   { 1 },
                                   { { "axes", p.Array({ 0 }) },
                                     { "starts", p.Array({ n - 1 }) },
                                     { "ends", p.Array({ n }) },
                                     { "strides", p.Array({ 1 }) } });
        auto *       op   = p.Fold(p.Input({ 1 }), last);
        if (n <= 64) {
            EXPECT_EQ(op->num_operands(), 1u);
            EXPECT_EQ(::pir::IntArrayAttr(op, "shape"), (ShapeProgram::Dims{ 1 }));
            p.Bind();
        } else {
            EXPECT_EQ(op->num_operands(), 2u);
            EXPECT_THROW(p.Bind(), std::invalid_argument);
        }
    }
    ShapeProgram p;
    auto *       excessive = p.Fold(p.Input({ 1 }), p.Literal(1, ::common::DDim::kMaxRank + 1));
    EXPECT_EQ(excessive->num_operands(), 2u);
    EXPECT_THROW(p.Bind(), std::invalid_argument);
}

TEST(TileCompilerSymbolicShapeTest, InvalidArithmeticCannotAuthorizeABoundReshape) {
    struct Case {
        const char * op;
        int64_t      lhs, rhs;
    };

    for (const auto & test : {
             Case{ "pd_op.add",      INT64_MAX, 1  },
             Case{ "pd_op.subtract", INT64_MIN, 1  },
             Case{ "pd_op.multiply", INT64_MAX, 2  },
             Case{ "pd_op.divide",   INT64_MIN, -1 },
             Case{ "pd_op.divide",   1,         0  }
    }) {
        SCOPED_TRACE(test.op);
        ShapeProgram p;
        auto         target  = p.Emit(test.op, { p.Literal(test.lhs), p.Literal(test.rhs) }, { 1 });
        auto *       reshape = p.Fold(p.Input({ 1 }), target);
        EXPECT_EQ(reshape->num_operands(), 2u);
        fe::RunPassesInferShape(p.graph, fe::ShapePhase::kPrepare);
        EXPECT_EQ(::pir::ValueDims(reshape->result(0)), (ShapeProgram::Dims{ -1 }));
        EXPECT_THROW(p.Bind(), std::invalid_argument);
    }
}

TEST(TileCompilerSymbolicShapeTest, NarrowingCastMustPreserveEveryTrackedInteger) {
    for (int64_t value : { int64_t{ 1 }, INT64_C(4294967297) }) {
        ShapeProgram p;
        const auto   dtype     = ::paddle::dialect::DataTypeAttribute::get(p.ctx, phi::DataType::INT32);
        auto         converted = p.Emit("pd_op.cast",
                                        {
                                    p.Literal(value)
        },
                                        { 1 }, { { "dtype", dtype } }, p.builder.int32_type());
        auto *       reshape   = p.Fold(p.Input({ 1 }), converted);
        if (value == 1) {
            EXPECT_EQ(::pir::IntArrayAttr(reshape, "shape"), (ShapeProgram::Dims{ 1 }));
            p.Bind();
        } else {
            EXPECT_EQ(reshape->num_operands(), 2u);
            EXPECT_THROW(p.Bind(), std::invalid_argument);
        }
    }
}

TEST(TileCompilerSymbolicShapeTest, NestedReshapeMustProveTheZeroBranch) {
    using namespace ::spacemit::core;
    for (bool shared : { false, true }) {
        SpineGraphTestBuilder builder("nested_dynamic_zero");
        builder.AddInput("x", { -1, 0 }, dtype::kFloat32);
        builder.AddInput("other", { -1, 0 }, dtype::kFloat32);
        builder.AddTensor("target", { 2 }, dtype::kInt64);
        builder.AddTensor("inner", { -1, 0 }, dtype::kFloat32);
        builder.AddTensor("outer_shape", { 2 }, dtype::kInt64);
        builder.AddOutput("y", { -1, 0 }, dtype::kFloat32);
        builder.AddNode("shape", "Shape", { "other" }, { "target" });
        builder.AddNode("inner", "Reshape", { "x", "target" }, { "inner" });
        builder.AddNode("outer_shape", "Shape", { "inner" }, { "outer_shape" });
        builder.AddNode("outer", "Reshape", { "other", "outer_shape" }, { "y" });
        auto source = builder.Build();
        for (const auto * name : { "x", "other" }) {
            ONNX_NAMESPACE::TypeProto type;
            type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto::FLOAT);
            auto * dims = type.mutable_tensor_type()->mutable_shape();
            dims->add_dim()->set_dim_param(shared ? "N" : name);
            dims->add_dim()->set_dim_value(0);
            source->GetSpineTensor(name)->SetDeclaredType(std::move(type));
        }
        auto graph = SpineGraphImporter::Import(*source);
        FoldTargets(graph);
        auto * outer = graph.outputs.front().defining_op();
        EXPECT_EQ(outer->num_operands(), shared ? 1u : 2u);
        if (shared) {
            EXPECT_EQ(::pir::IntArrayAttr(outer, "shape"), (SpineDims{ 0, 0 }));
        }
        for (int64_t n : { 3, 0, 3 }) {
            const int64_t x = shared ? n : 3;
            for (size_t i = 0; i < 2; ++i) {
                auto v = graph.inputs[i];
                v.set_type(::pir::MakeTensorType(outer->ir_context(), ::pir::ValueDtype(v), { i == 0 ? x : n, 0 }));
            }
            fe::RunPassesInferShape(graph, fe::ShapePhase::kBound);
            EXPECT_EQ(::pir::ValueDims(outer->result(0)), (SpineDims{ x, 0 }));
        }
    }
}

TEST(TileCompilerSymbolicShapeTest, NestedYieldCommitsEveryTypeAndIntegerValue) {
    ShapeProgram p;
    p.ctx->GetOrRegisterDialect<::pir::ControlFlowDialect>();
    const auto i64   = ::pir::Int64Type::get(p.ctx);
    const auto stale = ::pir::MakeTensorType(p.ctx, i64, { 7 });
    auto       init  = p.builder.Build<::paddle::dialect::ModuleInitOp>(std::vector<::pir::Type>{ stale, stale });
    p.builder.SetInsertionPointToBlockEnd(init.body());
    auto constant = ::paddle::dialect::BuildAssignValue(p.builder, phi::Scalar(int64_t{ 1 }), { 2, 3 }, i64);
    auto shape    = p.Emit("pd_op.shape64", { constant }, { 7 });
    auto scalar   = ::paddle::dialect::BuildAssignValue(p.builder, phi::Scalar(int64_t{ 7 }), {}, i64);
    p.builder.Build<::pir::YieldOp>(std::vector<::pir::Value>{ shape, scalar });
    p.builder.SetInsertionPointToBlockEnd(p.graph.program->block());
    auto result = p.Emit("pd_op.reshape", { p.Input({ 6 }), init.result(0) }, { 6 }, {}, p.builder.float32_type());
    const auto & analysis = ::pir::ShapeAnalysisManager::Instance().Get(p.graph.program.get());
    EXPECT_EQ(analysis.TryGetShapeOrDataForValue(result), nullptr);
    EXPECT_EQ(analysis.TryGetShapeOrDataForValue({}), nullptr);
    p.Bind();
    EXPECT_EQ(::pir::ValueDims(result), (ShapeProgram::Dims{ 2, 3 }));
    EXPECT_EQ(::pir::ValueDims(init.result(0)), (ShapeProgram::Dims{ 2 }));
    EXPECT_TRUE(::pir::ValueDims(init.result(1)).empty());
    const auto * literal = analysis.TryGetShapeOrDataForValue(init.result(1));
    ASSERT_TRUE(literal && literal->data());
    EXPECT_EQ(literal->data()->at(0).Get<int64_t>(), 7);
}

TEST(TileCompilerSymbolicShapeTest, ConvRebindsSamePaddingFromOriginalPolicy) {
    for (bool lower : { false, true }) {
        ShapeProgram        p;
        auto                x      = p.Input({ 1, -1, 2 });
        auto                weight = p.Input({ 3, 2, 3 });
        auto                packed = p.Input({ 1, 1, 8, 8 });
        ::pir::AttributeMap attrs{
            { "strides",           p.Array({ 2 })                                          },
            { "dilations",         p.Array({ 1 })                                          },
            { "data_format",       p.builder.str_attr("NWC")                               },
            { "paddings",          p.Array({ 0, 0 })                                       },
            { "padding_algorithm", p.builder.str_attr(lower ? "SAME_LOWER" : "SAME_UPPER") }
        };
        auto semantic = p.Emit("pd_op.conv1d", { x, weight }, { 1, 19, 3 }, attrs, p.builder.float32_type());
        attrs["logical_weight_shape"] = p.Array({ 3, 2, 3 });
        attrs["kernel_size"]          = p.Array({ 3 });
        attrs["output_channels"]      = p.builder.int64_attr(3);
        attrs["group"]                = p.builder.int64_attr(1);
        auto algorithm =
            p.Emit("pd_op.conv1d_im2col_mmt4d", { x, packed }, { 1, 19, 3 }, attrs, p.builder.float32_type());
        ASSERT_TRUE(algorithm.defining_op()->dyn_cast<::paddle::dialect::InferMetaInterface>());
        fe::RunPassesInferShape(p.graph, fe::ShapePhase::kPrepare);
        EXPECT_EQ(::pir::ValueDims(semantic), (ShapeProgram::Dims{ 1, -1, 3 }));
        for (int64_t n : { 4, 5, 4 }) {
            x.set_type(::pir::MakeTensorType(p.ctx, p.builder.float32_type(), { 1, n, 2 }));
            p.Bind();
            const ShapeProgram::Dims pads = n == 5 ? ShapeProgram::Dims{ 1, 1 } :
                                            lower  ? ShapeProgram::Dims{ 1, 0 } :
                                                     ShapeProgram::Dims{ 0, 1 };
            EXPECT_EQ(::pir::IntArrayAttr(semantic.defining_op(), "pads"), pads);
            for (auto value : { semantic, algorithm }) {
                EXPECT_EQ(::pir::IntArrayAttr(value.defining_op(), "paddings"), pads);
                EXPECT_EQ(::pir::ValueDims(value), (ShapeProgram::Dims{ 1, (n + 1) / 2, 3 }));
            }
        }
        // A true disagreement between two live inferences is different from
        // a stale declaration. Do not silently choose a channel count.
        algorithm.defining_op()->set_attribute("output_channels", p.builder.int64_attr(4));
        EXPECT_THROW(p.Bind(), std::invalid_argument);
    }
}

TEST(TileCompilerSymbolicShapeTest, DeepResidualUnprovenReshapeAvoidsExponentialDimExpr) {
    // Mirror 24-layer Transformer residual blocks where an external mask input
    // carries distinct symbolic dims (`unk__*`), causing Reshape([Shape(x)[0], -1, H])
    // to leave axis 0 unproven (`!PreservesDimension`). Without minting a fresh symbol
    // for the inferred `-1` axis, `Div(Mul(Broadcast(...)), S_new)` doubles in tree
    // size at every residual Add (`O(2^L)`).
    ShapeProgram p;
    auto         x      = p.Input({ -1, -1, 768 });
    auto         mask   = p.Input({ -1, -1, 768 });
    auto         idx0   = p.Literal(0);
    auto         minus1 = p.Literal(-1);
    auto         hidden = p.Literal(768);
    auto         cur    = x;
    for (int layer = 0; layer < 24; ++layer) {
        auto sh     = p.Emit("pd_op.shape64", { cur }, { 3 });
        auto b0     = p.Emit("pd_op.gather",
                             {
                             sh, idx0
        },
                             { 1 }, { { "axis", p.builder.int64_attr(0) } });
        auto target = p.Emit("pd_op.concat",
                             {
                                 b0, minus1, hidden
        },
                             { 3 }, { { "axis", p.builder.int64_attr(0) } });
        auto masked = p.Emit("pd_op.add", { cur, mask }, { -1, -1, 768 }, {}, p.builder.float32_type());
        auto reshaped =
            p.Emit("pd_op.reshape",
                   {
                       masked, target
        },
                   { -1, -1, 768 }, { { "allowzero", p.builder.bool_attr(false) } }, p.builder.float32_type());
        cur = p.Emit("pd_op.add", { cur, reshaped }, { -1, -1, 768 }, {}, p.builder.float32_type());
    }
    p.graph.outputs = { cur };

    FoldTargets(p.graph);
    fe::RunPassesInferShape(p.graph, fe::ShapePhase::kPrepare);
    EXPECT_EQ(::pir::ValueDims(cur), (ShapeProgram::Dims{ -1, -1, 768 }));

    x.set_type(::pir::MakeTensorType(p.ctx, p.builder.float32_type(), { 2, 16, 768 }));
    mask.set_type(::pir::MakeTensorType(p.ctx, p.builder.float32_type(), { 2, 16, 768 }));
    p.Bind();
    EXPECT_EQ(::pir::ValueDims(cur), (ShapeProgram::Dims{ 2, 16, 768 }));
}

}  // namespace
}  // namespace spacemit
}  // namespace onnxruntime
