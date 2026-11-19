// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/frontend/passes_infer_shape.h"

namespace spacemit::optimizer_test {
TEST(OptimizerReductionImport, ReadsSidecarAxesAndPreservesLogicalScalarShape) {
    for (const std::string kind : { "ReduceMean", "ReduceMax", "ReduceSum" }) {
        SCOPED_TRACE(kind);
        SpineGraphTestBuilder builder("reduce_import");
        builder.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        builder.AddInitializer("axes", { 2 }, core::dtype::kInt64);
        builder.AddOutput("y", {}, core::dtype::kFloat32);
        auto & node = builder.AddNode("reduce", kind, { "x", "axes" }, { "y" });
        node.SetSinceVersion(kind == "ReduceSum" ? 13 : 18);
        node.AddAttribute("keepdims", 0);
        auto                                         graph = builder.Build();
        cinn::tile_compiler::SpineGraphImportOptions options;
        options.preserve_logical_scalar = true;
        const InitializerData data{
            { "axes", Bytes<int64_t>({ -1, 0 }) }
        };
        auto   imported = cinn::tile_compiler::SpineGraphImporter::Import(*graph, data, options);
        auto * op       = imported.outputs.at(0).defining_op();
        ASSERT_NE(op, nullptr);
        EXPECT_EQ(op->num_operands(), 1u);
        EXPECT_EQ(pir::IntArrayAttr(op, "axis"), (SpineDims{ 0, 1 }));
        cinn::tile_compiler::RunPassesInferShape(imported.program.get());
        EXPECT_TRUE(pir::ValueDims(imported.outputs.at(0)).empty());
    }
}

TEST(OptimizerReductionImport, GenericBuildersPreserveTheirConstantAxesOperand) {
    SpineGraphTestBuilder source("reduce_builder_axes");
    source.AddInput("x", { 2, 3, 4 }, core::dtype::kFloat32);
    source.AddOutput("y", { 2, 3, 4 }, core::dtype::kFloat32);
    source.AddNode("identity", "Identity", { "x" }, { "y" });
    auto         graph    = source.Build();
    auto         imported = cinn::tile_compiler::SpineGraphImporter::Import(*graph, {});
    pir::Builder builder(imported.program->module_op().ir_context());
    builder.SetInsertionPointToBlockEnd(imported.program->block());
    const auto input = imported.inputs.front();
    for (const bool keep : { false, true }) {
        const SpineDims expected = keep ? SpineDims{ 2, 1, 4 } : SpineDims{ 2, 4 };
        const auto sum     = builder.Build<paddle::dialect::SumOp>(input, SpineDims{ 1 }, phi::DataType::FLOAT32, keep);
        const auto mean    = builder.Build<paddle::dialect::MeanOp>(input, SpineDims{ 1 }, keep);
        const auto maximum = builder.Build<paddle::dialect::MaxOp>(input, SpineDims{ 1 }, keep);
        const auto wide    = builder.Build<paddle::dialect::SumOp>(input, SpineDims{ 1 }, phi::DataType::FLOAT64, keep);
        const auto arg =
            builder.Build<paddle::dialect::ArgmaxOp>(input, int64_t{ 1 }, keep, false, phi::DataType::INT32);
        EXPECT_TRUE(wide.result(0).type().cast<pir::DenseTensorType>().dtype().isa<pir::Float64Type>());
        EXPECT_TRUE(arg.result(0).type().cast<pir::DenseTensorType>().dtype().isa<pir::Int32Type>());
        for (auto result : { sum.result(0), mean.result(0), maximum.result(0) }) {
            EXPECT_EQ(pir::ValueDims(result), expected);
        }
        cinn::tile_compiler::RunPassesInferShape(imported.program.get());
        EXPECT_TRUE(wide.result(0).type().cast<pir::DenseTensorType>().dtype().isa<pir::Float64Type>());
        EXPECT_TRUE(arg.result(0).type().cast<pir::DenseTensorType>().dtype().isa<pir::Int32Type>());
        EXPECT_EQ(pir::ValueDims(wide.result(0)), expected);
        EXPECT_EQ(pir::ValueDims(arg.result(0)), expected);
        for (auto result : { sum.result(0), mean.result(0), maximum.result(0) }) {
            EXPECT_EQ(pir::ValueDims(result), expected);
        }
    }
}

TEST(OptimizerReductionImport, EmptyAxesNoopKeepsAllInputDimensions) {
    for (const std::string kind : { "ReduceMean", "ReduceMax", "ReduceSum" }) {
        SpineGraphTestBuilder builder("reduce_empty_noop");
        builder.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        builder.AddInitializer("axes", { 0 }, core::dtype::kInt64);
        builder.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
        auto & node = builder.AddNode("reduce", kind, { "x", "axes" }, { "y" });
        node.AddAttribute("noop_with_empty_axes", 1);
        node.AddAttribute("keepdims", 0);
        auto graph    = builder.Build();
        auto imported = cinn::tile_compiler::SpineGraphImporter::Import(*graph, {
                                                                                    { "axes", {} }
        });
        cinn::tile_compiler::RunPassesInferShape(imported.program.get());
        EXPECT_EQ(imported.outputs[0].defining_op()->name(), "pd_op.copy");
        EXPECT_EQ(pir::ValueDims(imported.outputs[0]), (SpineDims{ 2, 3 }));
    }
}

TEST(OptimizerArgReduce, MaterializesOnnxDefaultsAndReadsAxisAsScalar) {
    for (const std::string kind : { "ArgMax", "ArgMin" }) {
        SpineGraphTestBuilder builder("arg_defaults");
        builder.AddInput("x", { 2, 3 }, core::dtype::kFloat16);
        builder.AddOutput("y", { 1, 3 }, core::dtype::kInt64);
        builder.AddNode("arg", kind, { "x" }, { "y" });
        auto graph    = builder.Build();
        auto imported = cinn::tile_compiler::SpineGraphImporter::Import(*graph, {});
        cinn::tile_compiler::RunPassesInferShape(imported.program.get());
        auto * op = imported.outputs.at(0).defining_op();
        ASSERT_NE(op, nullptr);
        EXPECT_EQ(pir::IntAttr(op, "axis", -1), 0);
        const auto keepdims = op->attribute("keepdims").dyn_cast<pir::BoolAttribute>();
        const auto last     = op->attribute("select_last_index").dyn_cast<pir::BoolAttribute>();
        ASSERT_TRUE(keepdims);
        ASSERT_TRUE(last);
        EXPECT_TRUE(keepdims.data());
        EXPECT_FALSE(last.data());
        EXPECT_EQ(pir::ValueDims(imported.outputs.at(0)), (SpineDims{ 1, 3 }));
    }
}

TEST(OptimizerDynamicQuantize, InfersThreeResultsWithScalarEncoding) {
    SpineGraphTestBuilder builder("dynamic_quantize_schema");
    builder.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 3 }, core::dtype::kUInt8);
    builder.AddOutput("scale", {}, core::dtype::kFloat32);
    builder.AddOutput("zp", {}, core::dtype::kUInt8);
    builder.AddNode("q", "DynamicQuantizeLinear", { "x" }, { "y", "scale", "zp" });
    auto                                         graph = builder.Build();
    cinn::tile_compiler::SpineGraphImportOptions options;
    options.preserve_logical_scalar = true;
    auto imported                   = cinn::tile_compiler::SpineGraphImporter::Import(*graph, {}, options);
    cinn::tile_compiler::RunPassesInferShape(imported.program.get());
    ASSERT_EQ(imported.outputs.size(), 3u);
    auto * op = imported.outputs[0].defining_op();
    ASSERT_EQ(op->num_results(), 3u);
    EXPECT_EQ(pir::ValueDims(imported.outputs[0]), (SpineDims{ 2, 3 }));
    EXPECT_TRUE(pir::ValueDims(imported.outputs[1]).empty());
    EXPECT_TRUE(pir::ValueDims(imported.outputs[2]).empty());
    EXPECT_TRUE(imported.outputs[1].type().cast<pir::DenseTensorType>().dtype().isa<pir::Float32Type>());
    EXPECT_TRUE(imported.outputs[2].type().cast<pir::DenseTensorType>().dtype().isa<pir::UInt8Type>());
}
}  // namespace spacemit::optimizer_test
