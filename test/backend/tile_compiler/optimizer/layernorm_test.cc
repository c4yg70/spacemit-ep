// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"

namespace spacemit::optimizer_test {

TEST(FrontendLayerNorm, ImportPreservesSuffixGeometryWithoutSyntheticViews) {
    SpineGraphTestBuilder builder("layernorm_suffix_import");
    builder.AddInput("x", { 2, 32, 67 }, core::dtype::kFloat32);
    builder.AddInput("gamma", { 32, 67 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 32, 67 }, core::dtype::kFloat32);
    builder.AddNode("normalize", "LayerNormalization", { "x", "gamma" }, { "y" }).AddAttribute("axis", 1);
    auto graph    = builder.Build();
    auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    ASSERT_EQ(imported.program->block()->size(), 1u);
    auto & op = imported.program->block()->front();
    ASSERT_EQ(op.name(), "pd_op.layer_norm");
    EXPECT_EQ(pir::IntAttr(&op, "axis", -1), 1);
    EXPECT_EQ(pir::ValueDims(op.operand_source(0)), (SpineDims{ 2, 32, 67 }));
    EXPECT_EQ(op.operand_source(0), imported.inputs[0]);
    EXPECT_EQ(op.num_operands(), 7u);
    EXPECT_EQ(op.num_results(), 1u);
    EXPECT_EQ(imported.outputs[0], op.result(0));
}

TEST(FrontendLayerNorm, SymbolicSuffixKeepsItsOriginalRank) {
    SpineGraphTestBuilder builder("layernorm_symbolic_suffix");
    builder.AddInput("x", { -1, -1, -1, 67 }, core::dtype::kFloat32);
    builder.AddInput("gamma", { -1, 67 }, core::dtype::kFloat32);
    builder.AddOutput("y", { -1, -1, -1, 67 }, core::dtype::kFloat32);
    builder.AddNode("normalize", "LayerNormalization", { "x", "gamma" }, { "y" }).AddAttribute("axis", 2);
    auto graph    = builder.Build();
    auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    cinn::tile_compiler::RunPassesFrontendCommon(imported);
    ASSERT_EQ(imported.program->block()->size(), 1u);
    EXPECT_EQ(pir::ValueDims(imported.outputs[0]), (SpineDims{ -1, -1, -1, 67 }));
    EXPECT_EQ(pir::ValueDims(imported.outputs[0].defining_op()->operand_source(1)), (SpineDims{ -1, 67 }));
    imported.inputs[1].set_type(pir::MakeTensorType(imported.program->module_op().ir_context(),
                                                    pir::Float32Type::get(imported.program->module_op().ir_context()),
                                                    { 0, 67 }));
    EXPECT_THROW(cinn::tile_compiler::RunPassesFrontendCommon(imported), std::invalid_argument);
}

TEST(FrontendLayerNormQdq, SuffixBindingPreservesClosedPerTensorOutputEncoding) {
    for (int mode : { 0, 1, 2 }) {
        SCOPED_TRACE(mode);
        const bool            shared = mode == 1, per_axis = mode == 2;
        SpineGraphTestBuilder builder("layernorm_suffix_qdq");
        InitializerData       data;
        builder.AddInput("x", { 2, 3, 5 }, core::dtype::kInt8);
        builder.AddInitializer("gamma", { 3, 5 }, core::dtype::kFloat32);
        builder.AddInitializer("beta", { 3, 5 }, core::dtype::kFloat32);
        data["gamma"] = Bytes(std::vector<float>(15, 1));
        data["beta"]  = Bytes(std::vector<float>(15, .125f));
        for (const auto * name : { "xs", "ys" }) {
            builder.AddInitializer(name, per_axis ? SpineDims{ 5 } : SpineDims{}, core::dtype::kFloat32);
            data[name] = Bytes(std::vector<float>(per_axis ? 5 : 1, std::string(name) == "xs" ? .0625f : .03125f));
        }
        for (const auto * name : { "xz", "yz" }) {
            builder.AddInitializer(name, per_axis ? SpineDims{ 5 } : SpineDims{}, core::dtype::kInt8);
            data[name] = Bytes(std::vector<int8_t>(per_axis ? 5 : 1, std::string(name) == "xz" ? 3 : -7));
        }
        builder.AddTensor("decoded", { 2, 3, 5 }, core::dtype::kFloat32);
        builder.AddTensor("normalized", { 2, 3, 5 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 2, 3, 5 }, core::dtype::kInt8);
        builder.AddNode("dq", "DequantizeLinear", { "x", "xs", "xz" }, { "decoded" }).AddAttribute("axis", 2);
        builder.AddNode("normalize", "LayerNormalization", { "decoded", "gamma", "beta" }, { "normalized" })
            .AddAttribute("axis", 1);
        builder.AddNode("q", "QuantizeLinear", { "normalized", "ys", "yz" }, { "y" }).AddAttribute("axis", 2);
        if (shared) {
            builder.MarkOutput("normalized");
        }
        OptimizedGraph optimized(builder.Build(), data);
        const auto     ops = optimized.Forward("pd_op.layer_norm");
        ASSERT_EQ(ops.size(), 1u);
        auto * op = ops.front();
        EXPECT_EQ(pir::IntAttr(op, "axis"), 1);
        EXPECT_EQ(pir::ValueDims(op->operand_source(0)), (SpineDims{ 2, 3, 5 }));
        if (mode == 0) {
            EXPECT_EQ(op->attribute<pir::StrAttribute>("precision").AsString(), "int8");
            EXPECT_EQ(op->operand_source(0), optimized.imported.inputs[0]);
            EXPECT_EQ(optimized.imported.outputs[0], op->result(0));
            EXPECT_EQ(optimized.PreparedData(op->operand_source(5)), (std::vector<double>{ .03125 }));
            EXPECT_EQ(optimized.PreparedData(op->operand_source(6)), (std::vector<double>{ -7 }));
            EXPECT_TRUE(optimized.Forward("pd_op.quantize_linear").empty());
        } else {
            EXPECT_EQ(op->attribute<pir::StrAttribute>("precision").AsString(), "float");
            EXPECT_EQ(optimized.Forward("pd_op.quantize_linear").size(), 1u);
        }
    }
}

TEST(FrontendLayerNormFusion, PreservesSuffixAndMovedSingleAxisWithPivotOrdering) {
    for (int mode : { 0, 1, 2 }) {
        SCOPED_TRACE(mode);
        const bool      single_axis = mode != 0, pivot = mode == 2;
        const SpineDims shape{ 2, 3, 5 }, axes         = single_axis ? SpineDims{ 1 } : SpineDims{ 1, 2 };
        const SpineDims working = pivot ? SpineDims{ 5, 3, 2 } : shape;
        const SpineDims affine  = single_axis ? SpineDims{ 1, 3, 1 } : SpineDims{ 3, 5 };
        auto            reduced = working;
        for (auto axis : axes) {
            reduced[axis] = 1;
        }
        auto first_reduced = shape;
        for (auto axis : axes) {
            first_reduced[axis] = 1;
        }
        SpineGraphTestBuilder builder("layernorm_fusion_suffix_contract");
        builder.AddInput("x", shape, core::dtype::kFloat32);
        builder.AddInput("gamma_input", affine, core::dtype::kFloat32);
        builder.AddInput("beta_input", affine, core::dtype::kFloat32);
        builder.AddOutput("y", working, core::dtype::kFloat32);
        builder.AddInitializer("two", {}, core::dtype::kFloat32);
        builder.AddInitializer("epsilon", {}, core::dtype::kFloat32);
        for (const auto * name : { "centered" }) {
            builder.AddTensor(name, shape, core::dtype::kFloat32);
        }
        for (const auto * name : { "square", "normalized", "scaled" }) {
            builder.AddTensor(name, working, core::dtype::kFloat32);
        }
        for (const auto * name : { "variance", "stabilized", "root" }) {
            builder.AddTensor(name, reduced, core::dtype::kFloat32);
        }
        builder.AddTensor("mean", first_reduced, core::dtype::kFloat32);
        builder.AddTensor("gamma", affine, core::dtype::kFloat32);
        builder.AddTensor("beta", affine, core::dtype::kFloat32);
        const auto mean = [&](const char * name, const char * input, const char * output) {
            auto & op = builder.AddNode(name, "ReduceMean", { input }, { output });
            op.AddAttribute("axes", axes);
            op.AddAttribute("keepdims", 1);
        };
        mean("mean", "x", "mean");
        builder.AddNode("subtract", "Sub", { "x", "mean" }, { "centered" });
        std::string centered = "centered";
        if (pivot) {
            builder.AddTensor("pivot", working, core::dtype::kFloat32);
            builder.AddNode("pivot", "Transpose", { "centered" }, { "pivot" })
                .AddAttribute("perm", SpineDims{ 2, 1, 0 });
            centered = "pivot";
        }
        builder.AddNode("square", "Pow", { centered, "two" }, { "square" });
        mean("variance", "square", "variance");
        builder.AddNode("epsilon", "Add", { "variance", "epsilon" }, { "stabilized" });
        builder.AddNode("sqrt", "Sqrt", { "stabilized" }, { "root" });
        builder.AddNode("divide", "Div", { centered, "root" }, { "normalized" });
        // Runtime affine producers intentionally appear after the first mean.
        builder.AddNode("gamma", "Relu", { "gamma_input" }, { "gamma" });
        builder.AddNode("multiply", "Mul", { "normalized", "gamma" }, { "scaled" });
        builder.AddNode("beta", "Relu", { "beta_input" }, { "beta" });
        builder.AddNode("shift", "Add", { "scaled", "beta" }, { "y" });
        auto graph    = builder.Build();
        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(
            *graph, {
                        { "two",     Bytes<float>({ 2 })     },
                        { "epsilon", Bytes<float>({ 1e-5f }) }
        });
        cinn::tile_compiler::RunPassesFrontendCommon(imported);
        std::vector<pir::Operation *> seen, norms;
        for (auto & op : *imported.program->block()) {
            EXPECT_NE(op.name(), "pd_op.mean");
            if (op.name() == "pd_op.layer_norm") {
                norms.push_back(&op);
            }
            for (auto value : op.operands_source()) {
                if (value && value.defining_op()) {
                    EXPECT_NE(std::find(seen.begin(), seen.end(), value.defining_op()), seen.end());
                }
            }
            seen.push_back(&op);
        }
        ASSERT_EQ(norms.size(), 1u);
        auto * norm = norms.front();
        EXPECT_EQ(pir::IntAttr(norm, "axis"), single_axis ? -1 : 1);
        EXPECT_EQ(pir::ValueDims(norm->operand_source(0)), single_axis ? (SpineDims{ 2, 5, 3 }) : shape);
        EXPECT_EQ(pir::ValueDims(imported.outputs[0]), working);
        if (single_axis) {
            auto * restore = imported.outputs[0].defining_op();
            ASSERT_EQ(restore->name(), "pd_op.transpose");
            EXPECT_EQ(restore->operand_source(0), norm->result(0));
            EXPECT_EQ(pir::IntArrayAttr(restore, "perm"), pivot ? (SpineDims{ 1, 2, 0 }) : (SpineDims{ 0, 2, 1 }));
        } else {
            EXPECT_EQ(imported.outputs[0], norm->result(0));
        }
    }
}

}  // namespace spacemit::optimizer_test
