// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_propagate_pass.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/pass/pass_manager.h"
#include <sstream>
#include <unordered_set>

namespace spacemit::optimizer_test {
namespace {
std::vector<pir::Operation *> FindOps(const cinn::tile_compiler::SpineGraphImportResult & imported,
                                      const std::string &                                 name) {
    std::vector<pir::Operation *> result;
    for (auto & op : *imported.program->block()) {
        if (op.name() == name) {
            result.push_back(&op);
        }
    }
    return result;
}

struct ClipGraph {
    SpineGraphTestBuilder builder{ "optimizer_clip_propagation" };
    InitializerData       data;

    ClipGraph(bool symbolic = false, bool decoded = false, bool runtime_bound = false) {
        const SpineDims shape{ symbolic ? core::kSpineDynamicDim : 2, 3 };
        builder.AddInput("x", shape, decoded ? core::dtype::kInt8 : core::dtype::kFloat32);
        if (decoded) {
            builder.AddInitializer("input_scale", { 1 }, core::dtype::kFloat32);
            builder.AddInitializer("input_zero", { 1 }, core::dtype::kInt8);
            data["input_scale"] = Bytes<float>({ .25f });
            data["input_zero"]  = Bytes<int8_t>({ -2 });
            builder.AddTensor("decoded", shape, core::dtype::kFloat32);
            builder.AddNode("decode", "DequantizeLinear", { "x", "input_scale", "input_zero" }, { "decoded" });
        }
        if (runtime_bound) {
            builder.AddInput("minimum", {}, core::dtype::kFloat32);
        }
        builder.AddInitializer("scale", { 1 }, core::dtype::kFloat32);
        builder.AddInitializer("zero", { 1 }, core::dtype::kInt8);
        data["scale"] = Bytes<float>({ .1f });
        data["zero"]  = Bytes<int8_t>({ 5 });
        builder.AddTensor("clipped", shape, core::dtype::kFloat32);
        builder.AddOutput("y", shape, core::dtype::kInt8);
        std::vector<std::string> inputs{ decoded ? "decoded" : "x" };
        if (runtime_bound) {
            inputs.push_back("minimum");
        }
        auto & clip = builder.AddNode("clip", "Clip", inputs, { "clipped" });
        clip.AddAttribute("min", -.25f);
        clip.AddAttribute("max", 1.25f);
        builder.AddNode("encode", "QuantizeLinear", { "clipped", "scale", "zero" }, { "y" });
    }
};

void Propagate(cinn::tile_compiler::SpineGraphImportResult & imported) {
    pir::PassManager pm(imported.program->module_op().ir_context());
    auto             pass = pir::CreateQdqPropagatePass();
    pass->SetNotOwned<pir::QuantizationContext>(pir::kQuantizationContextAttr, &imported.quantization_context);
    pass->SetNotOwned<std::vector<pir::Value>>(pir::kGraphOutputsAttr, &imported.outputs);
    pm.AddPass(std::move(pass));
    ASSERT_TRUE(pm.Run(imported.program.get()));
}

std::string Snapshot(const cinn::tile_compiler::SpineGraphImportResult & imported) {
    std::ostringstream text;
    imported.program->Print(text);
    return text.str();
}

void ExpectTopologicalOrder(const cinn::tile_compiler::SpineGraphImportResult & imported) {
    std::unordered_set<pir::Operation *> seen;
    for (auto & op : *imported.program->block()) {
        for (auto value : op.operands_source()) {
            if (value && value.defining_op() && value.defining_op()->GetParent() == imported.program->block()) {
                EXPECT_EQ(seen.count(value.defining_op()), 1u) << op.name();
            }
        }
        seen.insert(&op);
    }
}

cinn::tile_compiler::SpineGraphImportResult Import(const framework::SpineGraph & graph, const InitializerData & data) {
    cinn::tile_compiler::SpineGraphImportOptions options;
    options.activation_layout = cinn::tile_compiler::ActivationLayout::kChannelsLast;
    return cinn::tile_compiler::SpineGraphImporter::Import(graph, data, options);
}
}  // namespace

TEST(OptimizerQdqPropagate, ClipPropagationDoesNotDependOnAConvProducer) {
    ClipGraph source;
    auto      graph    = source.builder.Build();
    auto      imported = Import(*graph, source.data);
    cinn::tile_compiler::RunPassesFrontendCommon(imported);
    const auto clips = FindOps(imported, "pd_op.clip");
    ASSERT_EQ(clips.size(), 1u);
    EXPECT_TRUE(pir::ValueDtype(clips.front()->result(0)).isa<pir::Int8Type>());
    EXPECT_EQ(imported.outputs[0], clips.front()->result(0));
    const auto encodes = FindOps(imported, "pd_op.quantize_linear");
    ASSERT_EQ(encodes.size(), 1u);
    EXPECT_EQ(encodes.front()->operand_source(0), imported.inputs[0]);
    EXPECT_EQ(clips.front()->operand_source(0), encodes.front()->result(0));
    EXPECT_TRUE(FindOps(imported, "pd_op.dequantize_linear").empty());
}

TEST(OptimizerQdqPropagate, PropagationExposesEncodingWithoutBindingComputeAndIsIdempotent) {
    for (bool symbolic : { false, true }) {
        SCOPED_TRACE(symbolic);
        ClipGraph  source(symbolic);
        auto       graph    = source.builder.Build();
        auto       imported = Import(*graph, source.data);
        const auto output   = imported.outputs[0];
        Propagate(imported);
        auto clips = FindOps(imported, "pd_op.clip");
        ASSERT_EQ(clips.size(), 1u);
        auto * clip = clips.front();
        EXPECT_TRUE(pir::ValueDtype(clip->result(0)).isa<pir::Float32Type>());
        EXPECT_EQ(clip->attribute<pir::FloatAttribute>("min").data(), -.25f);
        EXPECT_EQ(clip->attribute<pir::FloatAttribute>("max").data(), 1.25f);
        const auto decodes = FindOps(imported, "pd_op.dequantize_linear");
        ASSERT_EQ(decodes.size(), 1u);
        auto * dq = decodes.front();
        auto * q  = dq->operand_source(0).defining_op();
        ASSERT_EQ(q->name(), "pd_op.quantize_linear");
        EXPECT_EQ(q->operand_source(0), imported.inputs[0]);
        EXPECT_EQ(clip->operand_source(0), dq->result(0));
        EXPECT_EQ(imported.outputs[0], output);
        EXPECT_EQ(output.defining_op()->operand_source(0), clip->result(0));
        EXPECT_EQ(q->operand_source(1), output.defining_op()->operand_source(1));
        EXPECT_EQ(dq->operand_source(2), output.defining_op()->operand_source(2));
        ExpectTopologicalOrder(imported);
        const auto once = Snapshot(imported);
        Propagate(imported);
        EXPECT_EQ(Snapshot(imported), once);
    }
}

TEST(OptimizerQdqPropagate, FloatObserversAndLateEncodingDefinitionsRemainValid) {
    ClipGraph source;
    source.builder.MarkOutput("clipped");
    source.builder.AddOutput("observed", { 2, 3 }, core::dtype::kFloat32);
    source.builder.AddNode("observe", "Relu", { "clipped" }, { "observed" });
    auto         graph    = source.builder.Build();
    auto         imported = Import(*graph, source.data);
    const auto   original = imported.outputs[1];
    auto *       output_q = imported.outputs[0].defining_op();
    // Valid SSA permits encoding constants to be defined after the float Clip.
    // The propagated clone must be inserted at Q, after both definitions.
    pir::Builder builder(imported.program->module_op().ir_context());
    builder.set_insertion_point(output_q);
    for (int i : { 1, 2 }) {
        const auto parameter                      = output_q->operand_source(i);
        const auto value                          = builder.Build<paddle::dialect::CopyOp>(parameter).result(0);
        imported.quantization_context.data[value] = imported.quantization_context.data.at(parameter);
        imported.quantization_context.initializers.insert(value);
        output_q->operand(i).set_source(value);
    }
    Propagate(imported);
    ASSERT_EQ(FindOps(imported, "pd_op.clip").size(), 2u);
    EXPECT_EQ(imported.outputs[1], original);
    EXPECT_EQ(imported.outputs[2].defining_op()->operand_source(0), original);
    EXPECT_EQ(original.defining_op()->operand_source(0), imported.inputs[0]);
    EXPECT_NE(output_q->operand_source(0), original);
    ExpectTopologicalOrder(imported);
    const auto once = Snapshot(imported);
    Propagate(imported);
    EXPECT_EQ(Snapshot(imported), once);
}

TEST(OptimizerQdqPropagate, ExistingEncodingsAndUnprovableBoundsRemainExplicit) {
    for (const std::string mode : { "input_encoding", "dynamic_bound", "roundtrip_overflow" }) {
        SCOPED_TRACE(mode);
        ClipGraph source(false, mode == "input_encoding", mode == "dynamic_bound");
        if (mode == "roundtrip_overflow") {
            source.data["scale"] = Bytes<float>({ std::numeric_limits<float>::max() });
        }
        auto       graph    = source.builder.Build();
        auto       imported = Import(*graph, source.data);
        const auto before   = Snapshot(imported);
        Propagate(imported);
        EXPECT_EQ(Snapshot(imported), before);
    }
}
}  // namespace spacemit::optimizer_test
