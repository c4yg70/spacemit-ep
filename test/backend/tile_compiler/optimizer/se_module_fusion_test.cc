// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "common/se_module_test_graph.h"
#include "optimizer_test_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/se_module_fusion_pass.h"
#include "paddle/pir/include/pass/pass_manager.h"

namespace spacemit::optimizer_test {
TEST(OptimizerSEModule, RecoversReluOnlyFromAnExactlyNonnegativeInt8Encoding) {
    for (bool default_consumer : { false, true }) {
        for (int8_t zero : { int8_t(-128), int8_t(0) }) {
            test::QuantizedSEGraph source(true, false, false, false, true);
            source.data.at("reluz") = Bytes<int8_t>({ zero });
            OptimizedGraph optimized(std::move(source.graph), source.data, default_consumer);
            const auto     ses = optimized.Forward("pd_op.se_module");
            ASSERT_EQ(ses.size(), zero == -128 ? 1u : 0u);
            if (!ses.empty()) {
                EXPECT_EQ(ses.front()->attribute("activation0").dyn_cast<pir::StrAttribute>().AsString(), "relu");
            }
        }
    }
}

TEST(OptimizerSEModule, PromotesQuantizedInteriorAndPreparesHalfParametersForBothConsumers) {
    for (bool default_consumer : { false, true }) {
        for (bool mean : { false, true }) {
            for (bool swish : { false, true }) {
                test::QuantizedSEGraph source(mean, swish, false, true);
                OptimizedGraph         optimized(std::move(source.graph), source.data, default_consumer);
                const auto             ops = optimized.Forward("pd_op.se_module");
                ASSERT_EQ(ops.size(), 1u);
                auto * se = ops.front();
                EXPECT_EQ(se->attribute("precision").dyn_cast<pir::StrAttribute>().AsString(), "int8");
                EXPECT_EQ(se->attribute("activation0").dyn_cast<pir::StrAttribute>().AsString(),
                          swish ? "swish" : "relu");
                EXPECT_TRUE(pir::ValueDtype(se->operand_source(0)).isa<pir::Int8Type>());
                EXPECT_TRUE(pir::ValueDtype(se->result(0)).isa<pir::Int8Type>());
                for (size_t slot : { 1, 2, 3, 4 }) {
                    EXPECT_TRUE(pir::ValueDtype(se->operand_source(slot)).isa<pir::Float16Type>());
                    EXPECT_TRUE(OptimizedGraph::OwnedByInit(se->operand_source(slot)));
                }
                EXPECT_TRUE(optimized.Forward("pd_op.mean").empty());
                EXPECT_TRUE(optimized.Forward("pd_op.quantize_linear").empty());
                EXPECT_TRUE(optimized.Forward("pd_op.dequantize_linear").empty());
                optimized.ExpectInitIndependentOfInputs();
            }
        }
    }
}

TEST(OptimizerSEModule, RejectedEncodingsDoNotMutateGraphOrRegisterFoldedConstants) {
    for (const std::string variant : { "unknown_weight", "mismatched_gate", "observable_multiply", "invalid_scale" }) {
        SCOPED_TRACE(variant);
        test::QuantizedSEGraph                       source;
        cinn::tile_compiler::SpineGraphImportOptions options;
        options.activation_layout = cinn::tile_compiler::ActivationLayout::kChannelsLast;
        auto   imported      = cinn::tile_compiler::SpineGraphImporter::Import(*source.graph, source.data, options);
        auto & constants     = imported.quantization_context;
        pir::Operation * mul = nullptr;
        for (auto & op : *imported.program->block()) {
            if (op.name() == "pd_op.multiply") {
                mul = &op;
            }
        }
        ASSERT_NE(mul, nullptr);
        auto * q = mul->result(0).use_begin()->owner();
        if (variant == "unknown_weight") {
            for (auto & op : *imported.program->block()) {
                if (op.name() == "pd_op.conv2d") {
                    constants.data.erase(op.operand_source(1).defining_op()->operand_source(0));
                    break;
                }
            }
        } else if (variant == "mismatched_gate") {
            mul->operand_source(0).defining_op()->operand(1).set_source(q->operand_source(1));
        } else if (variant == "observable_multiply") {
            imported.outputs.push_back(mul->result(0));
        } else {
            constants.data.at(q->operand_source(1)) = Bytes<float>({ -1 });
        }
        std::ostringstream before;
        imported.program->Print(before);
        const auto       data         = constants.data;
        const auto       members      = constants.initializers;
        const auto       initializers = imported.initializers;
        const auto       outputs      = imported.outputs;
        pir::PassManager pm(imported.program->module_op().ir_context());
        auto             pass = pir::CreateSEModuleFusionPass();
        pass->SetNotOwned(pir::kGraphOutputsAttr, &imported.outputs);
        pass->SetNotOwned(pir::kQuantizationContextAttr, &constants);
        pass->SetNotOwned(pir::kQuantizationInitializersAttr, &imported.initializers);
        pm.AddPass(std::move(pass));
        if (variant == "invalid_scale") {
            EXPECT_THROW(pm.Run(imported.program.get()), std::invalid_argument);
        } else {
            EXPECT_NO_THROW(pm.Run(imported.program.get()));
        }
        std::ostringstream after;
        imported.program->Print(after);
        EXPECT_EQ(before.str(), after.str());
        EXPECT_EQ(constants.data, data);
        EXPECT_EQ(constants.initializers, members);
        EXPECT_EQ(imported.initializers, initializers);
        EXPECT_EQ(imported.outputs, outputs);
    }
}

TEST(OptimizerSEModule, SharedInternalOutputKeepsItsOriginalQuantizedProducerChain) {
    test::QuantizedSEGraph source(true, false, true);
    OptimizedGraph         optimized(std::move(source.graph), source.data, true);
    ASSERT_EQ(optimized.Forward("pd_op.se_module").size(), 1u);
    ASSERT_EQ(optimized.imported.outputs.size(), 2u);
    EXPECT_TRUE(pir::ValueDtype(optimized.imported.outputs[1]).isa<pir::Float32Type>());
    EXPECT_NE(optimized.imported.outputs[1].defining_op(), optimized.Forward("pd_op.se_module").front());
    EXPECT_FALSE(optimized.Forward("pd_op.mean").empty());
}

TEST(OptimizerSEModule, RepeatedCommonPipelineDoesNotRefoldPreparedParameters) {
    test::QuantizedSEGraph                       source;
    cinn::tile_compiler::SpineGraphImportOptions options;
    options.activation_layout = cinn::tile_compiler::ActivationLayout::kChannelsLast;
    auto imported             = cinn::tile_compiler::SpineGraphImporter::Import(*source.graph, source.data, options);
    cinn::tile_compiler::RunPassesFrontendCommon(imported);
    auto * se = imported.outputs.at(0).defining_op();
    ASSERT_NE(se, nullptr);
    ASSERT_EQ(se->name(), "pd_op.se_module");
    ASSERT_EQ(se->attribute<pir::StrAttribute>("precision").AsString(), "int8");
    // The common binder has folded both FC weights to half precision;
    // later target preparation owns the final bias representation.
    for (size_t slot : { 1, 3 }) {
        ASSERT_TRUE(pir::ValueDtype(se->operand_source(slot)).isa<pir::Float16Type>());
    }
    for (size_t slot : { 1, 2, 3, 4 }) {
        ASSERT_FALSE(imported.quantization_context.Read(se->operand_source(slot)).empty());
    }
    const auto         initializers = imported.initializers;
    const auto         data         = imported.quantization_context.data;
    const auto         outputs      = imported.outputs;
    std::ostringstream before;
    imported.program->Print(before);
    cinn::tile_compiler::RunPassesFrontendCommon(imported);
    std::ostringstream after;
    imported.program->Print(after);
    EXPECT_EQ(before.str(), after.str());
    EXPECT_EQ(imported.initializers, initializers);
    EXPECT_EQ(imported.quantization_context.data, data);
    EXPECT_EQ(imported.outputs, outputs);
}
}  // namespace spacemit::optimizer_test
