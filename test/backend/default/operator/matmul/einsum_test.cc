// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "operator_test_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infer_symbolic_shape.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/fluid_meta/pir/transforms/general/einsum_legalize_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/pir/include/pass/pass_manager.h"

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {

void LegalizeEinsums(cinn::tile_compiler::SpineGraphImportResult & imported) {
    pir::PassManager       manager(imported.program->module_op().ir_context());
    auto                   pass = pir::CreateEinsumLegalizePass();
    ::pir::PirGraphContext pass_graph{ imported.outputs };
    pass_graph.Attach(*pass);
    manager.AddPass(std::move(pass));
    ASSERT_TRUE(manager.Run(imported.program.get()));
}

TEST(OperatorEinsumContraction, KeepsChannelMajorPositionsContiguous) {
    using namespace core::dtype;
    const Dims   image{ 2, 2, 1, 3 }, text{ 2, 2, 2 }, scores{ 2, 2, 1, 3 };
    GraphBuilder builder("text_scores");
    builder.AddInput("image", image, kFloat32);
    builder.AddInput("text", text, kFloat32);
    builder.AddOutput("y", scores, kFloat32);
    auto & node = builder.AddNode("scores", "Einsum", { "image", "text" }, { "y" });
    node.SetSinceVersion(12);
    const std::string equation = "pcxy, ptc -> ptxy";
    node.AddAttribute("equation", equation);

    auto graph = builder.Build();
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
    auto   imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    auto * block    = imported.program->block();
    ASSERT_EQ(block->size(), 1u);
    auto & einsum = *block->begin();
    ASSERT_EQ(einsum.name(), "pd_op.einsum");
    ASSERT_EQ(einsum.num_operands(), 2u);
    EXPECT_EQ(einsum.operand_source(0), imported.inputs[0]);
    EXPECT_EQ(einsum.operand_source(1), imported.inputs[1]);
    EXPECT_EQ(einsum.attribute<pir::StrAttribute>("equation").AsString(), equation);
    ASSERT_EQ(einsum.num_results(), 1u);
    EXPECT_EQ(einsum.result(0), imported.outputs.at(0));
    EXPECT_EQ(pir::ValueDims(imported.outputs.at(0)), scores);
    EXPECT_TRUE(pir::ValueDtype(imported.outputs.at(0)).isa<pir::Float32Type>());
    const auto * source = pir::SourceOf(einsum);
    ASSERT_NE(source, nullptr);
    EXPECT_FALSE(einsum.HasAttribute("source_name"));
    LegalizeEinsums(imported);
    // Text times the contiguous image matrix produces scores in output order.
    int matmuls = 0;
    for (auto & op : *block) {
        EXPECT_NE(op.name(), "pd_op.einsum");
        EXPECT_NE(op.name(), "pd_op.transpose");
        if (op.name() == "pd_op.matmul") {
            EXPECT_EQ(pir::SourceOf(op), source);
        }
        matmuls += op.name() == "pd_op.matmul";
    }
    EXPECT_EQ(matmuls, 1);
    EXPECT_EQ(imported.outputs.at(0), block->back().result(0));
    const TensorMap inputs{
        { "image", MakeTensor(kFloat32, image, { 1, 2, 3, 4, 5, 6, 2, 4, 3, 6, 1, 7 }) },
        { "text",  MakeTensor(kFloat32, text,  { 1, -1, 2, 1, 1, 2, -1, 0 })           },
    };
    const auto outputs = RunGraph(std::move(graph), inputs, {});
    ExpectTensorNear(outputs.at("y"), kFloat32, scores, { -3, -3, -3, 6, 9, 12, 14, 6, 17, -2, -4, -3 }, 0);
}

TEST(OperatorEinsumContraction, ContractsEachGroupWithItsOwnTextFeatures) {
    using namespace core::dtype;
    const Dims   image{ 1, 2, 2, 2, 2 }, text{ 1, 2, 2, 2 }, scores{ 1, 2, 2, 2, 2 };
    GraphBuilder builder("grouped_text_scores");
    builder.AddInput("image", image, kFloat16);
    builder.AddInput("text", text, kFloat16);
    builder.AddOutput("y", scores, kFloat16);
    auto & node = builder.AddNode("scores", "Einsum", { "image", "text" }, { "y" });
    node.SetSinceVersion(12);
    node.AddAttribute("equation", std::string("pgcxy,ptgc->pgxyt"));

    auto graph = builder.Build();
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
    const TensorMap inputs{
        { "image", MakeTensor(kFloat16, image, { 1, 2, 3, 8, 4, 5, 6, 1, 2, 4, 3, 5, 6, 1, 7, 3 }) },
        { "text",  MakeTensor(kFloat16, text,  { 1, -1, 1, 2, 2, 1, -1, 0 })                       },
    };
    const auto outputs = RunGraph(std::move(graph), inputs, {});
    ExpectTensorNear(outputs.at("y"), kFloat16, scores, { -3, 6, -3, 9, -3, 12, 7, 17, 14, -2, 6, -4, 17, -3, 11, -5 },
                     0);
}

TEST(OperatorEinsumContraction, RestoresOutputAxesAfterBroadcastedBatchAndJointReduction) {
    using namespace core::dtype;
    const Dims   left{ 2, 1, 2, 2 }, right{ 1, 2, 2, 2 }, output{ 2, 1, 2 };
    GraphBuilder builder("permuted_scores");
    builder.AddInput("a", left, kFloat32);
    builder.AddInput("b", right, kFloat32);
    builder.AddOutput("y", output, kFloat32);
    auto & node = builder.AddNode("dot", "Einsum", { "a", "b" }, { "y" });
    node.SetSinceVersion(12);
    node.AddAttribute("equation", std::string("bikl,blkj->jib"));

    auto graph = builder.Build();
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
    const TensorMap inputs{
        { "a", MakeTensor(kFloat32, left,  { 1, 2, 3, 4, -1, 3, 0, 2 }) },
        { "b", MakeTensor(kFloat32, right, { 1, 4, 2, 5, 3, 6, 9, 7 })  },
    };
    const auto outputs = RunGraph(std::move(graph), inputs, {});
    ExpectTensorNear(outputs.at("y"), kFloat32, output, { 49, 26, 59, 28 }, 0);
}

TEST(OperatorEinsumContraction, LowersOuterProductWithUnitContractionExtent) {
    using namespace core::dtype;
    GraphBuilder builder("outer_product");
    builder.AddInput("x", { 2 }, kFloat32);
    builder.AddInput("z", { 3 }, kFloat32);
    builder.AddOutput("y", { 2, 3 }, kFloat32);
    auto & node = builder.AddNode("outer", "Einsum", { "x", "z" }, { "y" });
    node.SetSinceVersion(12);
    node.AddAttribute("equation", std::string("i,j->ij"));
    auto graph = builder.Build();
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
    const TensorMap inputs{
        { "x", MakeTensor(kFloat32, { 2 }, { -2, 3 })    },
        { "z", MakeTensor(kFloat32, { 3 }, { 1, -4, 5 }) }
    };
    const auto outputs = RunGraph(std::move(graph), inputs, {});
    ExpectTensorNear(outputs.at("y"), kFloat32, { 2, 3 }, { -2, 8, -10, 3, -12, 15 }, 0);
}

TEST(OperatorEinsumContraction, KeepsAllInputsOfAnUnmatchedEquation) {
    using namespace core::dtype;
    GraphBuilder builder("three_operand_einsum");
    builder.AddInput("x", { 2 }, kFloat32);
    builder.AddInput("y", { 3, 5 }, kFloat32);
    builder.AddInput("z", { 4 }, kFloat32);
    builder.AddOutput("out", { 3, 4, 2, 5 }, kFloat32);
    auto & node = builder.AddNode("outer", "Einsum", { "x", "y", "z" }, { "out" });
    node.SetSinceVersion(12);
    node.AddAttribute("equation", std::string("i,...j,k->...kij"));
    auto graph = builder.Build();
    EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(node, *graph));
    auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    LegalizeEinsums(imported);
    auto * block = imported.program->block();
    ASSERT_EQ(block->size(), 1u);
    auto & einsum = *block->begin();
    ASSERT_EQ(einsum.name(), "pd_op.einsum");
    EXPECT_EQ(einsum.attribute<pir::StrAttribute>("equation").AsString(), "i,...j,k->...kij");
    ASSERT_EQ(einsum.num_operands(), 3u);
    for (size_t i = 0; i < 3; ++i) {
        EXPECT_EQ(einsum.operand_source(i), imported.inputs[i]);
    }
    EXPECT_EQ(einsum.result(0), imported.outputs.at(0));
    EXPECT_EQ(pir::ValueDims(einsum.result(0)), (Dims{ 3, 4, 2, 5 }));
    pir::InferSymbolicShapeContext symbols;
    ASSERT_TRUE(paddle::dialect::RunInferSymbolicShape(&einsum, &symbols));
    EXPECT_EQ(symbols.GetShapeOrDataForValue(imported.outputs[0]).shape(),
              (std::vector<symbol::DimExpr>{ 3, 4, 2, 5 }));
}

TEST(OperatorEinsumContraction, InfersBatchAndFreeAxesBeforeLegalization) {
    using namespace core::dtype;
    GraphBuilder builder("symbolic_scores");
    builder.AddInput("image", { -1, 3, -1, 2 }, kFloat32);
    builder.AddInput("text", { 1, -1, 3 }, kFloat32);
    builder.AddOutput("scores", { -1, -1, -1, -1 }, kFloat32);
    auto & node = builder.AddNode("scores", "Einsum", { "image", "text" }, { "scores" });
    node.SetSinceVersion(12);
    node.AddAttribute("equation", std::string("bchw,bkc->bkhw"));
    const auto graph    = builder.Build();
    auto       imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    auto &     op       = imported.program->block()->front();
    const auto types    = paddle::dialect::InferMetaForOp(op.name(), op.operands_source(), op.attributes());
    ASSERT_EQ(types.size(), 1u);
    const auto dims = ::common::vectorize(types[0].cast<pir::DenseTensorType>().dims());
    ASSERT_EQ(dims.size(), 4u);
    EXPECT_LT(dims[0], 0);
    EXPECT_LT(dims[1], 0);
    EXPECT_LT(dims[2], 0);
    EXPECT_EQ(dims[3], 2);
    pir::InferSymbolicShapeContext symbols;
    ASSERT_TRUE(paddle::dialect::RunInferSymbolicShape(&op, &symbols));
    const auto image = symbols.GetShapeOrDataForValue(imported.inputs[0]).shape();
    const auto text  = symbols.GetShapeOrDataForValue(imported.inputs[1]).shape();
    EXPECT_EQ(symbols.GetShapeOrDataForValue(imported.outputs[0]).shape(),
              (std::vector<symbol::DimExpr>{ image[0], text[1], image[2], image[3] }));
}
}  // namespace
}  // namespace spacemit::test
