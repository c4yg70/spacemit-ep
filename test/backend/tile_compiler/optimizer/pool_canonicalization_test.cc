// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"
#include "paddle/frontend/passes_infer_shape.h"

namespace spacemit::optimizer_test {
TEST(OptimizerPoolImport, ClassifiesSourceSemanticsBeforeOptimizingDynamicShapes) {
    struct PoolCase {
        const char * source;
        const char * imported;
        SpineDims    input;
        SpineDims    output;
        bool         global;
    };

    const std::vector<PoolCase> cases{
        { "AveragePool",       "pd_op.pool1d_avg",        { -1, -1, -1 },         { -1, -1, -1 },         false },
        { "MaxPool",           "pd_op.pool1d_max",        { -1, -1, -1 },         { -1, -1, -1 },         false },
        { "AveragePool",       "pd_op.pool3d_avg",        { -1, -1, -1, -1, -1 }, { -1, -1, -1, -1, -1 }, false },
        { "MaxPool",           "pd_op.pool3d_max",        { -1, -1, -1, -1, -1 }, { -1, -1, -1, -1, -1 }, false },
        { "AveragePool",       "pd_op.pool2d_avg",        { -1, -1, -1, 16 },     { -1, -1, -1, 16 },     false },
        { "MaxPool",           "pd_op.pool2d_max",        { -1, -1, -1, 16 },     { -1, -1, -1, 16 },     false },
        { "GlobalAveragePool", "pd_op.poolnd_global_avg", { -1, -1, -1, -1, 16 }, { -1, 1, 1, 1, 16 },    true  },
        { "GlobalMaxPool",     "pd_op.poolnd_global_max", { -1, -1, 16 },         { -1, 1, 16 },          true  },
    };
    for (const auto & test : cases) {
        SCOPED_TRACE(test.source);
        SpineGraphTestBuilder builder("optimizer_pool_import");
        builder.AddInput("x", test.input, core::dtype::kFloat32);
        builder.AddOutput("y", test.output, core::dtype::kFloat32);
        auto & pool = builder.AddNode("pool", test.source, { "x" }, { "y" });
        if (!test.global) {
            const auto rank = test.input.size() - 2;
            pool.AddAttribute("kernel_shape", std::vector<int>(rank, 3));
            pool.AddAttribute("strides", std::vector<int>(rank, 2));
            pool.AddAttribute("pads", std::vector<int>(2 * rank, 1));
        }
        const auto                                   graph = builder.Build();
        cinn::tile_compiler::SpineGraphImportOptions options;
        options.activation_layout = cinn::tile_compiler::ActivationLayout::kChannelsLast;
        auto   imported           = cinn::tile_compiler::SpineGraphImporter::Import(*graph, {}, options);
        auto * op                 = imported.outputs.at(0).defining_op();
        ASSERT_NE(op, nullptr);
        // Rank and ONNX kind are known even when all spatial extents are not.
        // Scheduling and immutable pad preparation still belong to Stage2.
        EXPECT_EQ(op->name(), test.imported);
        EXPECT_FALSE(op->HasAttribute("pool_type"));
        EXPECT_FALSE(op->HasAttribute("global_pooling"));
        EXPECT_FALSE(op->HasAttribute("mb"));
        EXPECT_FALSE(op->HasAttribute("nb"));
        if (!test.global) {
            EXPECT_EQ(pir::IntArrayAttr(op, "kernel_size"), SpineDims(test.input.size() - 2, 3));
            EXPECT_EQ(pir::IntArrayAttr(op, "paddings"), SpineDims(2 * (test.input.size() - 2), 1));
            EXPECT_FALSE(op->HasAttribute("kernel_shape"));
            EXPECT_FALSE(op->HasAttribute("pads"));
            if (std::string(test.source) == "AveragePool") {
                EXPECT_EQ(pir::IntAttr(op, "count_include_pad", -1), 0);
            }
        }
        EXPECT_EQ(op->num_operands(), test.global ? 5u : 6u);
        for (uint32_t slot = 1; slot < op->num_operands(); ++slot) {
            EXPECT_FALSE(op->operand_source(slot));
        }
        cinn::tile_compiler::RunPassesFrontendCommon(imported);
        EXPECT_EQ(imported.outputs.at(0).defining_op()->name(), test.imported);
        cinn::hlir::framework::RunPassesTargetSpecialization(imported, DefaultTestTarget());
        op = imported.outputs.at(0).defining_op();
        ASSERT_NE(op, nullptr);
        EXPECT_EQ(op->name(), test.imported);
        // The window MaxPool kernel fixes NB32; the other F32 cases use one vector.
        const auto expected_nb = std::string(test.source) == "MaxPool" && !test.global && test.input.size() == 4 ?
                                     32 :
                                     DefaultTestCapabilities().VlenBits() / 32;
        EXPECT_EQ(pir::IntAttr(op, "nb"), expected_nb);
        EXPECT_EQ(pir::ValueDims(op->result(0)), test.output);
    }
}

TEST(OptimizerPoolImport, NormalizesSymmetricLocalPadsBeforeShapeInference) {
    for (const int rank : { 1, 3 }) {
        SpineDims shape(rank + 2, 7);
        shape.front() = 1;
        shape.back()  = 37;
        SpineGraphTestBuilder source("optimizer_pool_symmetric_pad");
        source.AddInput("x", shape, core::dtype::kFloat32);
        source.AddOutput("y", shape, core::dtype::kFloat32);
        auto & node = source.AddNode("pool", "AveragePool", { "x" }, { "y" });
        node.AddAttribute("kernel_shape", std::vector<int>(rank, 3));
        node.AddAttribute("pads", std::vector<int>(rank * 2, 1));
        auto                                         graph = source.Build();
        cinn::tile_compiler::SpineGraphImportOptions options;
        options.activation_layout = cinn::tile_compiler::ActivationLayout::kChannelsLast;
        auto         imported     = cinn::tile_compiler::SpineGraphImporter::Import(*graph, {}, options);
        pir::Builder builder(imported.program->module_op().ir_context());
        builder.SetInsertionPointToBlockEnd(imported.program->block());
        const auto      input = imported.inputs.front();
        const SpineDims kernel(rank, 3), strides(rank, 1), symmetric(rank, 1);
        for (const bool average : { true, false }) {
            SCOPED_TRACE(std::to_string(rank) + (average ? "avg" : "max"));
            pir::Operation * op = nullptr;
            if (rank == 1 && average) {
                op = builder
                         .Build<paddle::dialect::Pool1DAvgOp>(input, pir::Value{}, shape, 8, 16, kernel, strides,
                                                              symmetric, "NWC", strides, 0, 0)
                         .operation();
            } else if (rank == 1) {
                op = builder
                         .Build<paddle::dialect::Pool1DMaxOp>(input, pir::Value{}, shape, 8, 16, kernel, strides,
                                                              symmetric, "NWC", strides, 0)
                         .operation();
            } else if (average) {
                op = builder
                         .Build<paddle::dialect::Pool3DAvgOp>(input, pir::Value{}, shape, 8, 16, kernel, strides,
                                                              symmetric, "NDHWC", strides, 0, 0)
                         .operation();
            } else {
                op = builder
                         .Build<paddle::dialect::Pool3DMaxOp>(input, pir::Value{}, shape, 8, 16, kernel, strides,
                                                              symmetric, "NDHWC", strides, 0)
                         .operation();
            }
            // Builders must establish the fixed begin/end schema before any
            // symbolic inference or runtime consumer indexes the trailing pads.
            ASSERT_EQ(pir::IntArrayAttr(op, "paddings"), SpineDims(rank * 2, 1));
        }
        cinn::tile_compiler::RunPassesInferShape(imported.program.get());
        for (auto & op : *imported.program->block()) {
            if (op.name().find("pd_op.pool") == 0) {
                EXPECT_EQ(pir::ValueDims(op.result(0)), shape);
            }
        }
    }
}

TEST(OptimizerPoolImport, RefreshesLocalNdShapesAfterSpecialization) {
    for (const int rank : { 1, 3 }) {
        SCOPED_TRACE(rank);
        SpineDims             symbolic(rank + 2, -1);
        SpineGraphTestBuilder builder("optimizer_pool_nd_refresh");
        builder.AddInput("x", symbolic, core::dtype::kFloat32);
        builder.AddOutput("y", symbolic, core::dtype::kFloat32);
        auto & pool = builder.AddNode("pool", "AveragePool", { "x" }, { "y" });
        pool.AddAttribute("kernel_shape", std::vector<int>(rank, 3));
        pool.AddAttribute("strides", std::vector<int>(rank, 2));
        pool.AddAttribute("auto_pad", "SAME_LOWER");
        OptimizedGraph optimized(builder.Build());
        const auto     name = "pd_op.pool" + std::to_string(rank) + "d_avg";
        const auto     ops  = optimized.Forward(name);
        ASSERT_EQ(ops.size(), 1u);
        auto * op = ops.front();
        EXPECT_FALSE(op->operand_source(1));
        auto       input = optimized.imported.inputs.front();
        const auto type  = input.type().cast<pir::DenseTensorType>();
        for (const int64_t extent : { 8, 11, 8 }) {
            SpineDims shape(rank + 2, extent), expected(rank + 2, (extent + 1) / 2);
            shape.front() = expected.front() = 2;
            shape.back() = expected.back() = 37;
            input.set_type(pir::DenseTensorType::get(op->ir_context(), type.dtype(), ::common::make_ddim(shape),
                                                     type.data_layout(), type.lod(), type.offset()));
            cinn::tile_compiler::RunPassesInferShape(optimized.imported.program.get());
            EXPECT_EQ(pir::ValueDims(op->result(0)), expected);
            EXPECT_EQ(optimized.imported.outputs.front(), op->result(0));
            EXPECT_EQ(op->attribute<pir::StrAttribute>("padding_algorithm").AsString(), "SAME_LOWER");
        }
    }
}

TEST(OptimizerPoolQuantization, LocalAverageAbsorbsIndependentEncodingAndMaximumPreservesCodes) {
    for (const int rank : { 1, 3 }) {
        for (const bool average : { true, false }) {
            SCOPED_TRACE(std::to_string(rank) + (average ? "avg" : "max"));
            SpineDims input(rank + 2, 7), output(rank + 2, 4);
            input.front() = output.front() = 1;
            input.back() = output.back() = 37;
            SpineGraphTestBuilder builder("optimizer_pool_nd_qdq");
            builder.AddInput("x", input, core::dtype::kInt8);
            builder.AddTensor("decoded", input, core::dtype::kFloat32);
            builder.AddTensor("pooled", output, core::dtype::kFloat32);
            builder.AddOutput("y", output, core::dtype::kInt8);
            for (const auto * scale : { "xs", "ys" }) {
                builder.AddInitializer(scale, { 1 }, core::dtype::kFloat32);
            }
            for (const auto * zp : { "xz", "yz" }) {
                builder.AddInitializer(zp, { 1 }, core::dtype::kInt8);
            }
            builder.AddNode("decode", "DequantizeLinear", { "x", "xs", "xz" }, { "decoded" });
            auto & pool = builder.AddNode("pool", average ? "AveragePool" : "MaxPool", { "decoded" }, { "pooled" });
            pool.AddAttribute("kernel_shape", std::vector<int>(rank, 3));
            pool.AddAttribute("strides", std::vector<int>(rank, 2));
            pool.AddAttribute("pads", std::vector<int>(rank * 2, 1));
            builder.AddNode("encode", "QuantizeLinear", { "pooled", "ys", "yz" }, { "y" });
            OptimizedGraph optimized(builder.Build(), {
                                                          { "xs", Bytes<float>({ .25f }) },
                                                          { "xz", Bytes<int8_t>({ 3 })   },
                                                          { "ys", Bytes<float>({ .5f })  },
                                                          { "yz", Bytes<int8_t>({ -7 })  }
            });
            const auto     ops = optimized.Forward("pd_op.pool" + std::to_string(rank) + (average ? "d_avg" : "d_max"));
            ASSERT_EQ(ops.size(), 1u);
            auto * op = ops.front();
            ASSERT_EQ(op->num_operands(), 6u);
            EXPECT_EQ(op->operand_source(0), optimized.imported.inputs.front());
            EXPECT_TRUE(pir::ValueDtype(op->result(0)).isa<pir::Int8Type>());
            const std::vector<double> encodings =
                average ? std::vector<double>{ .25, 3, .5, -7 } : std::vector<double>{ .25, 3, .25, 3 };
            for (size_t slot = 2; slot < 6; ++slot) {
                EXPECT_TRUE(OptimizedGraph::OwnedByInit(op->operand_source(slot)));
                EXPECT_EQ(optimized.PreparedData(op->operand_source(slot)),
                          (std::vector<double>{ encodings[slot - 2] }));
            }
            if (average) {
                EXPECT_EQ(optimized.imported.outputs.front(), op->result(0));
                EXPECT_TRUE(optimized.Forward("pd_op.quantize_linear").empty());
                EXPECT_TRUE(optimized.Forward("pd_op.dequantize_linear").empty());
            } else {
                EXPECT_NE(optimized.imported.outputs.front(), op->result(0));
                EXPECT_TRUE(!optimized.Forward("pd_op.requantize_linear").empty() ||
                            !optimized.Forward("pd_op.quantize_linear").empty());
            }
            optimized.ExpectInitIndependentOfInputs();
        }
    }
}

TEST(OptimizerPoolCanonicalization, IdentityCannotHideMissingIntegerEncoding) {
    SpineGraphTestBuilder builder("optimizer_invalid_integer_identity_pool");
    const SpineDims       shape{ 1, 7, 7, 16 };
    builder.AddInput("x", shape, core::dtype::kInt8);
    builder.AddOutput("y", shape, core::dtype::kInt8);
    auto & pool = builder.AddNode("pool", "AveragePool", { "x" }, { "y" });
    pool.AddAttribute("precision", "int8");
    pool.AddAttribute("kernel_shape", std::vector<int>{ 1, 1 });
    pool.AddAttribute("strides", std::vector<int>{ 1, 1 });
    pool.AddAttribute("pads", std::vector<int>{ 0, 0, 0, 0 });
    EXPECT_THROW(OptimizedGraph(builder.Build()), std::exception);
}

TEST(OptimizerPoolCanonicalization, QuantizedIdentityRetainsChangedOutputEncoding) {
    SpineGraphTestBuilder builder("optimizer_identity_pool_requantize");
    const SpineDims       shape{ core::kSpineDynamicDim, 5, 7, 3 };
    builder.AddInput("x", shape, core::dtype::kInt8);
    builder.AddInitializer("xs", { 1 }, core::dtype::kFloat32);
    builder.AddInitializer("xz", { 1 }, core::dtype::kInt8);
    builder.AddInitializer("ys", { 1 }, core::dtype::kFloat32);
    builder.AddInitializer("yz", { 1 }, core::dtype::kInt8);
    builder.AddTensor("decoded", shape, core::dtype::kFloat32);
    builder.AddTensor("pooled", shape, core::dtype::kFloat32);
    builder.AddOutput("y", shape, core::dtype::kInt8);
    builder.AddNode("decode", "DequantizeLinear", { "x", "xs", "xz" }, { "decoded" });
    auto & pool = builder.AddNode("identity_pool", "AveragePool", { "decoded" }, { "pooled" });
    pool.AddAttribute("kernel_shape", std::vector<int>{ 1, 1 });
    pool.AddAttribute("strides", std::vector<int>{ 1, 1 });
    pool.AddAttribute("pads", std::vector<int>{ 0, 0, 0, 0 });
    builder.AddNode("encode", "QuantizeLinear", { "pooled", "ys", "yz" }, { "y" });
    OptimizedGraph optimized(builder.Build(), {
                                                  { "xs", Bytes<float>({ .25f }) },
                                                  { "xz", Bytes<int8_t>({ 3 })   },
                                                  { "ys", Bytes<float>({ .5f })  },
                                                  { "yz", Bytes<int8_t>({ -7 })  }
    });
    const auto     requantize = optimized.Forward("pd_op.requantize_linear");
    ASSERT_EQ(requantize.size(), 1u);
    const auto * op = requantize[0];
    ASSERT_EQ(op->num_operands(), 5u);
    EXPECT_EQ(op->operand_source(0), optimized.imported.inputs[0]);
    EXPECT_EQ(optimized.imported.outputs[0], op->result(0));
    EXPECT_TRUE(pir::ValueDtype(op->result(0)).isa<pir::Int8Type>());
    EXPECT_EQ(pir::ValueDims(op->result(0)), pir::ValueDims(op->operand_source(0)));
    const std::vector<double> encoding{ .25, 3, .5, -7 };
    for (size_t slot = 1; slot < 5; ++slot) {
        EXPECT_TRUE(OptimizedGraph::OwnedByInit(op->operand_source(slot)));
        EXPECT_EQ(optimized.PreparedData(op->operand_source(slot)), (std::vector<double>{ encoding[slot - 1] }));
    }
    EXPECT_TRUE(optimized.Forward("pd_op.pool2d").empty());
    EXPECT_TRUE(optimized.Forward("pd_op.pool2d_avg").empty());
    EXPECT_TRUE(optimized.Forward("pd_op.dequantize_linear").empty());
    EXPECT_TRUE(optimized.Forward("pd_op.quantize_linear").empty());
    optimized.ExpectInitIndependentOfInputs();
}

TEST(OptimizerPoolCanonicalization, EqualOutputShapeDoesNotMakeWindowPoolingIdentity) {
    for (const auto * source_name : { "AveragePool", "MaxPool" }) {
        SCOPED_TRACE(source_name);
        SpineGraphTestBuilder builder("optimizer_nonidentity_pool");
        const SpineDims       shape{ 2, 5, 7, 3 };
        builder.AddInput("x", shape, core::dtype::kFloat32);
        builder.AddOutput("y", shape, core::dtype::kFloat32);
        auto & pool = builder.AddNode("window_pool", source_name, { "x" }, { "y" });
        pool.AddAttribute("kernel_shape", std::vector<int>{ 3, 3 });
        pool.AddAttribute("strides", std::vector<int>{ 1, 1 });
        pool.AddAttribute("pads", std::vector<int>{ 1, 1, 1, 1 });
        OptimizedGraph    optimized(builder.Build());
        const std::string algorithm =
            std::string(source_name) == "AveragePool" ? "pd_op.pool2d_avg" : "pd_op.pool2d_max";
        const auto pools = optimized.Forward(algorithm);
        ASSERT_EQ(pools.size(), 1u);
        EXPECT_EQ(pools[0]->operand_source(0), optimized.imported.inputs[0]);
        EXPECT_EQ(optimized.imported.outputs[0], pools[0]->result(0));
        EXPECT_EQ(pir::ValueDims(pools[0]->result(0)), shape);
        EXPECT_NE(optimized.imported.outputs[0], optimized.imported.inputs[0]);
    }
}
}  // namespace spacemit::optimizer_test
