#include "paddle/frontend/passes_infer_shape.h"
// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infer_symbolic_shape.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"

namespace spacemit::optimizer_test {
TEST(OptimizerLogSoftmax, LegacySchemaBecomesSingleAxisBetweenExplicitViews) {
    for (const SpineDims shape : {
             SpineDims{ 2,  3,  7  },
             SpineDims{ -1, -1, -1 },
             SpineDims{ 0,  3,  7  }
    }) {
        SpineGraphTestBuilder builder("legacy_log_softmax_views");
        builder.AddInput("x", shape, core::dtype::kFloat32);
        builder.AddOutput("y", shape, core::dtype::kFloat32);
        auto & node = builder.AddNode("legacy", "LogSoftmax", { "x" }, { "y" });
        node.SetSinceVersion(11);
        auto                          graph    = builder.Build();
        auto                          imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, {});
        std::vector<pir::Operation *> ops;
        for (auto & op : *imported.program->block()) {
            ops.push_back(&op);
        }
        const bool dynamic = shape[0] < 0;
        ASSERT_EQ(ops.size(), dynamic ? 4u : 3u);
        EXPECT_EQ(ops[0]->name(), "pd_op.reshape");
        EXPECT_EQ(pir::IntArrayAttr(ops[0], "shape"), (SpineDims{ 0, -1 }));
        EXPECT_EQ(ops[1]->name(), "pd_op.log_softmax");
        EXPECT_EQ(ops[1]->attribute<pir::Int32Attribute>("axis").data(), -1);
        EXPECT_FALSE(ops[1]->HasAttribute("flatten_suffix"));
        auto * restore = ops.back();
        EXPECT_EQ(restore->name(), "pd_op.reshape");
        EXPECT_EQ(imported.outputs[0], restore->result(0));
        if (dynamic) {
            EXPECT_EQ(ops[2]->name(), "pd_op.shape64");
            EXPECT_EQ(ops[2]->operand_source(0), imported.inputs[0]);
            EXPECT_EQ(restore->operand_source(1), ops[2]->result(0));
            EXPECT_FALSE(restore->HasAttribute("shape"));
        } else {
            EXPECT_EQ(restore->num_operands(), 1u);
            EXPECT_EQ(pir::IntArrayAttr(restore, "shape"), shape);
            EXPECT_EQ(pir::ValueDims(ops[0]->result(0)), (SpineDims{ shape[0], 21 }));
        }
        pir::InferSymbolicShapeContext symbolic;
        symbolic.SetSymbolForValueByStaticShape(imported.inputs[0]);
        for (auto * op : ops) {
            EXPECT_TRUE(paddle::dialect::RunInferSymbolicShape(op, &symbolic));
        }
        EXPECT_EQ(symbolic.GetShapeOrDataForValue(imported.outputs[0]).shape(),
                  symbolic.GetShapeOrDataForValue(imported.inputs[0]).shape());
        if (dynamic) {
            // All unknown dimensions are source extents, never reshape inference slots.
            for (const SpineDims live : {
                     SpineDims{ 2, 3, 7 },
                     SpineDims{ 3, 2, 5 }
            }) {
                imported.inputs[0].set_type(pir::MakeTensorType(
                    pir::IrContext::Instance(), pir::Float32Type::get(pir::IrContext::Instance()), live));
                cinn::tile_compiler::RunPassesInferShape(imported.program.get());
                EXPECT_EQ(pir::ValueDims(imported.outputs[0]), live);
            }
        }
    }
}

TEST(OptimizerLogSoftmax, ModernSchemaRetainsOneAxisWithoutViews) {
    SpineGraphTestBuilder builder("modern_log_softmax_axis");
    builder.AddInput("x", { 2, 3, 7 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 3, 7 }, core::dtype::kFloat32);
    builder.AddNode("modern", "LogSoftmax", { "x" }, { "y" }).SetSinceVersion(13);
    auto graph    = builder.Build();
    auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, {});
    ASSERT_EQ(imported.program->block()->size(), 1u);
    auto * op = imported.outputs[0].defining_op();
    EXPECT_EQ(op->name(), "pd_op.log_softmax");
    EXPECT_EQ(op->attribute<pir::Int32Attribute>("axis").data(), 2);
    EXPECT_FALSE(op->HasAttribute("flatten_suffix"));
}

TEST(OptimizerLogSoftmax, LegacyLastAxisOmitsRedundantIdentityViews) {
    for (const char * op_type : { "Softmax", "LogSoftmax" }) {
        for (const SpineDims shape : {
                 SpineDims{ 12, 197, 197 },
                 SpineDims{ -1, -1,  -1  }
        }) {
            SpineGraphTestBuilder builder("legacy_last_axis_softmax");
            builder.AddInput("x", shape, core::dtype::kFloat32);
            builder.AddOutput("y", shape, core::dtype::kFloat32);
            auto & node = builder.AddNode("legacy_last", op_type, { "x" }, { "y" });
            node.SetSinceVersion(11);
            node.AddAttribute("axis", 2);
            auto graph    = builder.Build();
            auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, {});
            ASSERT_EQ(imported.program->block()->size(), 1u)
                << "legacy " << op_type << " already on the last axis must not emit identity reshapes";
            auto * op = imported.outputs[0].defining_op();
            EXPECT_EQ(op->name(), std::string(op_type) == "Softmax" ? "pd_op.softmax" : "pd_op.log_softmax");
            EXPECT_EQ(op->attribute<pir::Int32Attribute>("axis").data(), 2);
            EXPECT_FALSE(op->HasAttribute("flatten_suffix"));
        }
    }
}
}  // namespace spacemit::optimizer_test
