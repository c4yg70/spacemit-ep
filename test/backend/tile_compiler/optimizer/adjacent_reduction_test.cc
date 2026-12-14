// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"

namespace spacemit::optimizer_test {
TEST(OptimizerAdjacentReduction, RemapsAxesOnlyForUnobservedDirectSameKindAndModePairs) {
    enum class Fence { None, GraphOutput, ExtraConsumer, DifferentKind, DifferentKeepdim, Qdq };
    for (const std::string kind : { "ReduceMean", "ReduceMax", "ReduceSum" }) {
        for (const auto fence : { Fence::None, Fence::GraphOutput, Fence::ExtraConsumer, Fence::DifferentKind,
                                  Fence::DifferentKeepdim, Fence::Qdq }) {
            // Sum preserves its intermediate rounding/overflow boundary.
            if (kind == "ReduceSum" && fence != Fence::None) {
                continue;
            }
            SCOPED_TRACE(kind + " fence=" + std::to_string(int(fence)));
            const bool            fused = fence == Fence::None && kind != "ReduceSum";
            const bool            keep  = fence == Fence::DifferentKeepdim;
            SpineGraphTestBuilder builder("adjacent_reduce");
            builder.AddInput("x", { 2, 3, 4, 5 }, core::dtype::kFloat32);
            builder.AddTensor("mid", { 2, 3, 4 }, core::dtype::kFloat32);
            const SpineDims final_shape = keep ? SpineDims{ 2, 3, 1 } : SpineDims{ 2, 3 };
            builder.AddOutput("y", final_shape, core::dtype::kFloat32);
            auto & first = builder.AddNode("first", kind, { "x" }, { "mid" });
            first.AddAttribute("axes", SpineDims{ 3 });
            first.AddAttribute("keepdims", 0);
            InitializerData data;
            std::string     second_input = "mid";
            if (fence == Fence::Qdq) {
                builder.AddInitializer("scale", { 1 }, core::dtype::kFloat32);
                builder.AddInitializer("zero", { 1 }, core::dtype::kInt8);
                data.emplace("scale", Bytes<float>({ 0.125f }));
                data.emplace("zero", Bytes<int8_t>({ 3 }));
                builder.AddTensor("quantized", { 2, 3, 4 }, core::dtype::kInt8);
                builder.AddTensor("decoded", { 2, 3, 4 }, core::dtype::kFloat32);
                builder.AddNode("q", "QuantizeLinear", { "mid", "scale", "zero" }, { "quantized" });
                builder.AddNode("dq", "DequantizeLinear", { "quantized", "scale", "zero" }, { "decoded" });
                second_input = "decoded";
            }
            const auto second_kind =
                fence == Fence::DifferentKind ? (kind == "ReduceMean" ? "ReduceMax" : "ReduceMean") : kind;
            auto & second = builder.AddNode("second", second_kind, { second_input }, { "y" });
            second.AddAttribute("axes", SpineDims{ 2 });
            second.AddAttribute("keepdims", int(keep));
            if (fence == Fence::GraphOutput) {
                builder.MarkOutput("mid");
            }
            if (fence == Fence::ExtraConsumer) {
                builder.AddOutput("other", { 2, 3, 4 }, core::dtype::kFloat32);
                builder.AddNode("side_observer", "Relu", { "mid" }, { "other" });
            }
            auto graph    = builder.Build();
            auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
            cinn::tile_compiler::RunPassesFrontendCommon(imported);
            size_t count = 0;
            for (const auto & op : *imported.program->block()) {
                count += op.name() == "pd_op.mean" || op.name() == "pd_op.max" || op.name() == "pd_op.sum";
            }
            EXPECT_EQ(count, fused ? 1u : 2u);
            auto * final = imported.outputs[0].defining_op();
            ASSERT_NE(final, nullptr);
            EXPECT_EQ(pir::IntArrayAttr(final, "axis"), (fused ? SpineDims{ 2, 3 } : SpineDims{ 2 }));
            EXPECT_EQ(pir::ValueDims(imported.outputs[0]), final_shape);
        }
    }
}

TEST(OptimizerAdjacentReduction, KeepsIndividuallyLegalTileCompilerMeansWhenUnionHasGaps) {
    SpineGraphTestBuilder builder("adjacent_reduce_nonconsecutive");
    builder.AddInput("x", { 2, 3, 4, 5 }, core::dtype::kFloat32);
    builder.AddTensor("mid", { 1, 3, 4, 5 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 1, 3, 1, 5 }, core::dtype::kFloat32);
    auto & first = builder.AddNode("first", "ReduceMean", { "x" }, { "mid" });
    first.AddAttribute("axes", SpineDims{ 0 });
    auto & second = builder.AddNode("second", "ReduceMean", { "mid" }, { "y" });
    second.AddAttribute("axes", SpineDims{ 2 });
    auto graph    = builder.Build();
    auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, {});
    cinn::tile_compiler::RunPassesFrontendCommon(imported);
    size_t count = 0;
    for (const auto & op : *imported.program->block()) {
        count += op.name() == "pd_op.mean";
    }
    EXPECT_EQ(count, 2u);
    EXPECT_EQ(pir::IntArrayAttr(imported.outputs[0].defining_op(), "axis"), (SpineDims{ 2 }));
}
}  // namespace spacemit::optimizer_test
