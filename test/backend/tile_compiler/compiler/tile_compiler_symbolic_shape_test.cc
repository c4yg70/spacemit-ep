// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Tests for symbolic shape inference through the PIR core ShapeOptimizationPass:
// import a SpineGraph, run the pass (which dispatches via
// InferSymbolicShapeInterface -> RunInferSymbolicShape), and verify the output
// DimExprs read back from the shared ShapeAnalysisManager.

#include <gtest/gtest.h>

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "framework/spine_graph.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/group_merge/simplify_dim_expr_pass.h"
#include "paddle/cinn/ir/ir.h"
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

}  // namespace
}  // namespace spacemit
}  // namespace onnxruntime
