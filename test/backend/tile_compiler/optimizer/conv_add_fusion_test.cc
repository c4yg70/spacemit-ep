// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_conv_add_fusion_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_op_specialization_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/buffer_alias_analysis.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_fusion_pass.h"
#include "paddle/pir/include/pass/pass_manager.h"

namespace spacemit::optimizer_test {
namespace {
struct ResidualGraph {
    std::unique_ptr<framework::SpineGraph> graph;
    InitializerData                        data;
};

enum class ResidualUse { Normal, View, Duplicate };

ResidualGraph MakeResidualGraph(bool        reverse         = false,
                                bool        export_residual = false,
                                ResidualUse use             = ResidualUse::Normal,
                                int64_t     kernel          = 1,
                                bool        dynamic_batch   = false) {
    SpineGraphTestBuilder b("optimizer_conv_add");
    InitializerData       data;
    const int64_t         batch = dynamic_batch ? core::kSpineDynamicDim : 1;
    const SpineDims       x{ batch, 3, 5, 3 }, y{ batch, 3, 5, 5 };
    b.AddInput("x", x, core::dtype::kInt8);
    b.AddInput("residual_real", y, core::dtype::kFloat32);
    b.AddInitializer("w", { 5, 3, kernel, kernel }, core::dtype::kInt8);
    b.AddInitializer("bias", { 5 }, core::dtype::kFloat32);
    data["w"]           = Bytes(std::vector<int8_t>(15 * kernel * kernel, 1));
    data["bias"]        = Bytes(std::vector<float>(5, .0625f));
    const auto encoding = [&](const std::string & name, float scale, int8_t zero) {
        b.AddInitializer(name + "s", {}, core::dtype::kFloat32);
        b.AddInitializer(name + "z", {}, core::dtype::kInt8);
        data[name + "s"] = Bytes<float>({ scale });
        data[name + "z"] = Bytes<int8_t>({ zero });
    };
    encoding("x", .125f, 3);
    encoding("w", .5f, 0);
    encoding("c", .5f, -3);
    encoding("r", .125f, 7);
    encoding("y", .125f, -8);
    b.AddTensor("xdq", x, core::dtype::kFloat32);
    b.AddTensor("wdq", { 5, 3, kernel, kernel }, core::dtype::kFloat32);
    for (const auto * name : { "conv_real", "conv_decoded", "residual_decoded", "sum" }) {
        b.AddTensor(name, y, core::dtype::kFloat32);
    }
    b.AddTensor("conv_q", y, core::dtype::kInt8);
    b.AddTensor("residual_q", y, core::dtype::kInt8);
    b.AddOutput("y", y, core::dtype::kInt8);
    if (use == ResidualUse::View) {
        b.AddInitializer("view_shape", { 3 }, core::dtype::kInt64);
        data["view_shape"] = Bytes<int64_t>({ 1, 15, 5 });
        b.AddTensor("residual_view", { 1, 15, 5 }, core::dtype::kInt8);
        b.AddOutput("observed", { 1, 15, 5 }, core::dtype::kFloat32);
    } else if (use == ResidualUse::Duplicate) {
        b.AddTensor("duplicate_q", y, core::dtype::kInt8);
        b.AddOutput("observed", y, core::dtype::kFloat32);
    }
    b.AddNode("decode_x", "DequantizeLinear", { "x", "xs", "xz" }, { "xdq" });
    b.AddNode("decode_w", "DequantizeLinear", { "w", "ws", "wz" }, { "wdq" });
    auto & conv     = b.AddNode("conv", "Conv", { "xdq", "wdq", "bias" }, { "conv_real" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("kernel_shape", std::vector<int64_t>{ kernel, kernel });
    conv.AddAttribute("pads", std::vector<int64_t>(4, kernel / 2));
    b.AddNode("encode_conv", "QuantizeLinear", { "conv_real", "cs", "cz" }, { "conv_q" });
    b.AddNode("decode_conv", "DequantizeLinear", { "conv_q", "cs", "cz" }, { "conv_decoded" });
    b.AddNode("encode_residual", "QuantizeLinear", { "residual_real", "rs", "rz" }, { "residual_q" });
    b.AddNode("decode_residual", "DequantizeLinear", { "residual_q", "rs", "rz" }, { "residual_decoded" });
    b.AddNode("add", "Add",
              reverse ? std::vector<std::string>{ "residual_decoded", "conv_decoded" } :
                        std::vector<std::string>{ "conv_decoded", "residual_decoded" },
              { "sum" });
    b.AddNode("encode_output", "QuantizeLinear", { "sum", "ys", "yz" }, { "y" });
    if (use == ResidualUse::Duplicate) {
        b.AddNode("duplicate", "QuantizeLinear", { "residual_real", "rs", "rz" }, { "duplicate_q" });
    }
    if (use == ResidualUse::View) {
        b.AddNode("view", "Reshape", { "residual_q", "view_shape" }, { "residual_view" });
        b.AddNode("observe", "Cast", { "residual_view" }, { "observed" }).AddAttribute("to", 1);
    } else if (use == ResidualUse::Duplicate) {
        b.AddNode("observe", "Cast", { "duplicate_q" }, { "observed" }).AddAttribute("to", 1);
    }
    if (export_residual) {
        b.MarkOutput("residual_q");
    }
    return { b.Build(), std::move(data) };
}

cinn::tile_compiler::SpineGraphImportResult OptimizeResidual(ResidualGraph & source,
                                                             bool            native,
                                                             bool            disable_hp = false) {
    auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*source.graph, source.data);
    if (native) {
        cinn::tile_compiler::FrontendOptimizer::Optimize(imported, DefaultTestTarget(), disable_hp);
    } else {
        cinn::tile_compiler::RunPassesFrontendCommon(imported);
        cinn::hlir::framework::TargetSpecializationOptions specialization_options;
        specialization_options.disable_float16_epilogue = disable_hp;
        cinn::hlir::framework::RunPassesTargetSpecialization(imported, DefaultTestTarget(), specialization_options);
    }
    return imported;
}

std::vector<pir::Operation *> Find(cinn::tile_compiler::SpineGraphImportResult & graph, const std::string & name) {
    std::vector<pir::Operation *> result;
    for (auto & op : *graph.program->block()) {
        if (op.name() == name) {
            result.push_back(&op);
        }
    }
    return result;
}

pir::Value Output(const cinn::tile_compiler::SpineGraphImportResult & graph, const std::string & name) {
    const auto found = std::find(graph.output_names.begin(), graph.output_names.end(), name);
    return graph.outputs.at(found - graph.output_names.begin());
}

bool Before(pir::Operation * first, pir::Operation * second) {
    if (!first || !second || first->GetParent() != second->GetParent()) {
        return false;
    }
    bool seen_first = false;
    for (auto & op : *first->GetParent()) {
        if (&op == second) {
            return seen_first;
        }
        if (&op == first) {
            seen_first = true;
        }
    }
    return false;
}

void RunResidualPass(cinn::tile_compiler::SpineGraphImportResult & graph, std::unique_ptr<pir::Pass> pass) {
    ::pir::PirGraphContext pass_graph{ graph.outputs, &graph.tensor_data, &graph.inputs };
    pass_graph.Attach(*pass);
    pir::PassManager pm(graph.program->module_op().ir_context());
    pm.AddPass(std::move(pass));
    ASSERT_TRUE(pm.Run(graph.program.get()));
}

// These alias tests exercise one scheduled-IR pass. Import a real source graph
// and run the actual QDQ/specialization passes, stopping before destructive
// fusion. Independent source nodes have no guaranteed insertion order.
cinn::tile_compiler::SpineGraphImportResult PrepareResidual(ResidualGraph & source) {
    auto graph = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*source.graph, source.data);
    cinn::tile_compiler::RunPassesFrontendCommon(graph);
    RunResidualPass(graph, pir::CreateExtendedQdqFusionPass({ pir::QdqBinding::ExtendedPointwise }));
    RunResidualPass(graph,
                    cinn::dialect::ir::CreateOpSpecializationPass(
                        DefaultTestTarget(), false, cinn::hlir::framework::DefaultSpecializationOptions().algorithms));
    return graph;
}
}  // namespace

TEST(OptimizerPassOptions, DynamicOnlyPassDoesNotRunOrdinaryBinder) {
    auto       source   = MakeResidualGraph();
    auto       graph    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*source.graph, source.data);
    const auto original = graph.outputs.front();
    ASSERT_EQ(original.defining_op()->name(), "pd_op.quantize_linear");
    RunResidualPass(graph, pir::CreateExtendedQdqFusionPass({}, /*dynamic_matmul=*/true));
    ASSERT_EQ(graph.outputs.front(), original);
    // The same candidate must be legal for the ordinary pass.
    RunResidualPass(graph, pir::CreateQdqFusionPass());
    EXPECT_EQ(graph.outputs.front().defining_op()->name(), "pd_op.add");
    EXPECT_TRUE(HasValidSsaOrder(*graph.program->block()));
}

TEST(OptimizerConvAddFusion, QuantizedPointwiseConvPreservesBothEncodings) {
    for (bool reverse : { false, true }) {
        SCOPED_TRACE(reverse);
        auto       source   = MakeResidualGraph(reverse);
        auto       imported = OptimizeResidual(source, true);
        const auto fused    = Find(imported, "pd_op.conv2d_im2col_mmt4d_with_binary");
        ASSERT_EQ(fused.size(), 1u);
        auto * op = fused.front();
        EXPECT_EQ(op->num_operands(), 14u);
        EXPECT_EQ(op->attribute<pir::StrAttribute>("binary_type").AsString(), "add");
        EXPECT_EQ(op->operand_source(9).defining_op()->name(), "pd_op.quantize_linear");
        EXPECT_EQ(imported.outputs.front(), op->result(0));
        EXPECT_TRUE(Find(imported, "pd_op.add").empty());
        EXPECT_TRUE(Find(imported, "pd_op.conv2d_im2col_mmt4d").empty());
        const bool narrow = DefaultTestCapabilities().VlenBits() == 256;
        EXPECT_EQ(pir::IntAttr(op, "nb"), narrow ? 16 : 32);
        EXPECT_EQ(pir::IntAttr(op, "kb"), narrow ? 8 : 16);
        EXPECT_EQ(pir::IntAttr(op, "epilogue"), 224);
    }
}

TEST(OptimizerConvAddFusion, TileCompilerKeepsAnExecutableUnfusedGraph) {
    auto source   = MakeResidualGraph();
    auto imported = OptimizeResidual(source, false);
    EXPECT_TRUE(Find(imported, "pd_op.conv2d_im2col_mmt4d_with_binary").empty());
    EXPECT_EQ(Find(imported, "pd_op.conv2d_im2col_mmt4d").size(), 1u);
    EXPECT_EQ(Find(imported, "pd_op.add").size(), 1u);
}

TEST(OptimizerConvAddFusion, TargetOptionsControlConvAddFusionAfterSharedFrontend) {
    auto source = MakeResidualGraph();
    for (const bool enable_fusion : { false, true }) {
        SCOPED_TRACE(enable_fusion);
        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*source.graph, source.data);
        cinn::tile_compiler::FrontendPassOptions frontend_options;
        frontend_options.qdq.bindings = { pir::QdqBinding::ExtendedPointwise };
        cinn::tile_compiler::RunPassesFrontendCommon(imported, frontend_options);
        cinn::hlir::framework::TargetSpecializationOptions target_options;
        target_options.enable_conv_add_fusion = enable_fusion;
        cinn::hlir::framework::RunPassesTargetSpecialization(imported, DefaultTestTarget(), target_options);
        auto * output = imported.outputs.front().defining_op();
        ASSERT_NE(output, nullptr);
        EXPECT_EQ(output->name(), enable_fusion ? "pd_op.conv2d_im2col_mmt4d_with_binary" : "pd_op.add");
        EXPECT_EQ(Find(imported, "pd_op.conv2d_im2col_mmt4d").size(), enable_fusion ? 0u : 1u);
        EXPECT_EQ(Find(imported, "pd_op.module_init").size(), 1u);
        EXPECT_TRUE(HasValidSsaOrder(*imported.program->block()));
    }
}

TEST(OptimizerConvAddFusion, ExportedResidualFusesWithoutMutatingResidual) {
    auto       source   = MakeResidualGraph(false, true);
    auto       imported = OptimizeResidual(source, true);
    const auto fused    = Find(imported, "pd_op.conv2d_im2col_mmt4d_with_binary");
    ASSERT_EQ(fused.size(), 1u);
    EXPECT_TRUE(Find(imported, "pd_op.add").empty());
    EXPECT_EQ(Output(imported, "y"), fused.front()->result(0));
    EXPECT_EQ(Output(imported, "residual_q"), fused.front()->operand_source(9));
    EXPECT_TRUE(HasValidSsaOrder(*imported.program->block()));
}

TEST(OptimizerConvAddFusion, PureSsaAllowsFusionAcrossSiblingBranches) {
    SpineGraphTestBuilder b("conv_add_feature_versions");
    InitializerData       data;
    const SpineDims       shape{ 1, 2, 3, 3 };
    b.AddInput("feature_real", shape, core::dtype::kFloat32);
    b.AddInput("z", shape, core::dtype::kInt8);
    b.AddInput("residual_real", shape, core::dtype::kFloat32);
    b.AddInitializer("w", { 3, 3, 1, 1 }, core::dtype::kInt8);
    b.AddInitializer("bias", { 3 }, core::dtype::kFloat32);
    data["w"]           = Bytes(std::vector<int8_t>(9, 1));
    data["bias"]        = Bytes(std::vector<float>(3, .0625f));
    const auto encoding = [&](const std::string & name, float scale, int8_t zero) {
        b.AddInitializer(name + "s", {}, core::dtype::kFloat32);
        b.AddInitializer(name + "z", {}, core::dtype::kInt8);
        data[name + "s"] = Bytes<float>({ scale });
        data[name + "z"] = Bytes<int8_t>({ zero });
    };
    encoding("x", .125f, 3);
    encoding("w", .5f, 0);
    encoding("c", .5f, -3);
    encoding("r", .125f, 7);
    encoding("y", .125f, -8);
    for (const auto * name : { "feature_q", "residual_q", "main_q", "early_q" }) {
        b.AddTensor(name, shape, core::dtype::kInt8);
    }
    for (const auto * name : { "feature_dq", "z_dq", "residual_dq", "main_real", "main_dq", "early_real", "early_dq",
                               "early_sum", "sum" }) {
        b.AddTensor(name, shape, core::dtype::kFloat32);
    }
    b.AddTensor("weight", { 3, 3, 1, 1 }, core::dtype::kFloat32);
    b.AddOutput("early_out", shape, core::dtype::kInt8);
    b.AddOutput("y", shape, core::dtype::kInt8);
    b.AddNode("feature_encode", "QuantizeLinear", { "feature_real", "xs", "xz" }, { "feature_q" });
    b.AddNode("feature_decode", "DequantizeLinear", { "feature_q", "xs", "xz" }, { "feature_dq" });
    b.AddNode("z_decode", "DequantizeLinear", { "z", "xs", "xz" }, { "z_dq" });
    b.AddNode("weight_decode", "DequantizeLinear", { "w", "ws", "wz" }, { "weight" });
    auto & main     = b.AddNode("main", "Conv", { "feature_dq", "weight", "bias" }, { "main_real" });
    main.OpDomain() = framework::kMSInternalNHWCDomain;
    b.AddNode("main_encode", "QuantizeLinear", { "main_real", "cs", "cz" }, { "main_q" });
    b.AddNode("main_decode", "DequantizeLinear", { "main_q", "cs", "cz" }, { "main_dq" });
    auto & early     = b.AddNode("early", "Conv", { "z_dq", "weight", "bias" }, { "early_real" });
    early.OpDomain() = framework::kMSInternalNHWCDomain;
    b.AddNode("early_encode", "QuantizeLinear", { "early_real", "cs", "cz" }, { "early_q" });
    b.AddNode("early_decode", "DequantizeLinear", { "early_q", "cs", "cz" }, { "early_dq" });
    b.AddNode("early_add", "Add", { "early_dq", "feature_dq" }, { "early_sum" });
    b.AddNode("early_output", "QuantizeLinear", { "early_sum", "ys", "yz" }, { "early_out" });
    b.AddNode("residual_encode", "QuantizeLinear", { "residual_real", "rs", "rz" }, { "residual_q" });
    b.AddNode("residual_decode", "DequantizeLinear", { "residual_q", "rs", "rz" }, { "residual_dq" });
    b.AddNode("main_add", "Add", { "main_dq", "residual_dq" }, { "sum" });
    b.AddNode("output", "QuantizeLinear", { "sum", "ys", "yz" }, { "y" });
    ResidualGraph source{ b.Build(), std::move(data) };
    auto          imported  = PrepareResidual(source);
    auto *        early_add = Output(imported, "early_out").defining_op();
    auto *        main_add  = Output(imported, "y").defining_op();
    ASSERT_EQ(early_add->name(), "pd_op.add");
    ASSERT_EQ(main_add->name(), "pd_op.add");
    auto * main_conv = main_add->operand_source(0).defining_op();
    ASSERT_EQ(main_conv->name(), "pd_op.conv2d_im2col_mmt4d");
    ASSERT_EQ(early_add->operand_source(1), main_conv->operand_source(0));
    early_add->MoveTo(imported.program->block(), *main_add);
    ASSERT_TRUE(Before(main_conv, early_add));
    ASSERT_TRUE(Before(early_add, main_add));
    ASSERT_TRUE(HasValidSsaOrder(*imported.program->block()));
    RunResidualPass(imported, cinn::dialect::ir::CreateConvAddFusionPass(DefaultTestTarget()));
    const auto fused = Find(imported, "pd_op.conv2d_im2col_mmt4d_with_binary");
    ASSERT_EQ(fused.size(), 2u);
    EXPECT_TRUE(Find(imported, "pd_op.add").empty());
    EXPECT_TRUE(Find(imported, "pd_op.conv2d_im2col_mmt4d").empty());
    EXPECT_EQ(Output(imported, "early_out").defining_op()->name(), "pd_op.conv2d_im2col_mmt4d_with_binary");
    EXPECT_EQ(Output(imported, "y").defining_op()->name(), "pd_op.conv2d_im2col_mmt4d_with_binary");
    EXPECT_EQ(Output(imported, "early_out").defining_op()->operand_source(9),
              Output(imported, "y").defining_op()->operand_source(0));
    EXPECT_TRUE(HasValidSsaOrder(*imported.program->block()));
}

TEST(OptimizerConvAddFusion, DisabledHpKeepsOrdinaryResidualFusion) {
    auto       source   = MakeResidualGraph();
    auto       imported = OptimizeResidual(source, true, true);
    const auto fused    = Find(imported, "pd_op.conv2d_im2col_mmt4d_with_binary");
    ASSERT_EQ(fused.size(), 1u);
    EXPECT_EQ(pir::IntAttr(fused.front(), "mb"), DefaultTestCapabilities().VlenBits() == 256 ? 8 : 16);
    EXPECT_EQ(pir::IntAttr(fused.front(), "epilogue"), 140);
}

TEST(OptimizerConvAddFusion, UnsafeFinalAddScaleRejectsHp) {
    auto source       = MakeResidualGraph();
    // The Conv requantization scale is safe at 1/8. The final Add encoding lowers it to 1/512.
    source.data["ys"] = Bytes<float>({ 32.f });
    auto   imported   = OptimizeResidual(source, true);
    auto * output     = Output(imported, "y").defining_op();
    ASSERT_NE(output, nullptr);
    ASSERT_EQ(output->name(), "pd_op.conv2d_im2col_mmt4d_with_binary");
    EXPECT_EQ(pir::IntAttr(output, "epilogue"), 140);
}

TEST(OptimizerConvAddFusion, SafeScaleAllowsHpThrough256InputChannels) {
    using cinn::hlir::framework::DecideConvAddTile;
    const auto caps     = DefaultTestCapabilities();
    const auto at_limit = DecideConvAddTile(caps, 256, true, false);
    ASSERT_TRUE(at_limit);
    EXPECT_TRUE(at_limit->hp_epilogue);

    const auto above_limit = DecideConvAddTile(caps, 257, true, false);
    ASSERT_TRUE(above_limit);
    EXPECT_FALSE(above_limit->hp_epilogue);
}

TEST(OptimizerConvAddFusion, LateViewReaderStillAllowsOutOfPlaceFusion) {
    auto   source   = MakeResidualGraph(false, false, ResidualUse::View);
    auto   imported = PrepareResidual(source);
    auto * add      = Output(imported, "y").defining_op();
    auto * observer = Output(imported, "observed").defining_op();
    ASSERT_EQ(add->name(), "pd_op.add");
    ASSERT_EQ(observer->name(), "pd_op.cast");
    const auto residual = add->operand_source(1);
    ASSERT_EQ(pir::ExactViewRoot(observer->operand_source(0)), residual);
    observer->MoveTo(imported.program->block(), imported.program->block()->end());
    ASSERT_TRUE(Before(add, observer));
    ASSERT_TRUE(HasValidSsaOrder(*imported.program->block()));
    RunResidualPass(imported, cinn::dialect::ir::CreateConvAddFusionPass(DefaultTestTarget()));
    const auto fused = Find(imported, "pd_op.conv2d_im2col_mmt4d_with_binary");
    ASSERT_EQ(fused.size(), 1u);
    EXPECT_EQ(Output(imported, "y"), fused.front()->result(0));
    EXPECT_EQ(fused.front()->operand_source(9), residual);
    EXPECT_EQ(pir::ExactViewRoot(observer->operand_source(0)), residual);
    EXPECT_TRUE(HasValidSsaOrder(*imported.program->block()));
}

TEST(OptimizerConvAddFusion, UnsupportedGeometryAndUnknownShapesStayUnfused) {
    for (bool dynamic : { false, true }) {
        auto source   = MakeResidualGraph(false, false, ResidualUse::Normal, dynamic ? 1 : 3, dynamic);
        auto imported = OptimizeResidual(source, true);
        EXPECT_TRUE(Find(imported, "pd_op.conv2d_im2col_mmt4d_with_binary").empty());
        EXPECT_EQ(Find(imported, "pd_op.add").size(), 1u);
    }
}

TEST(OptimizerConvAddFusion, CseDeduplicatesSharedResidualProducer) {
    auto       source   = MakeResidualGraph(false, false, ResidualUse::Duplicate);
    auto       imported = OptimizeResidual(source, true);
    const auto fused    = Find(imported, "pd_op.conv2d_im2col_mmt4d_with_binary");
    ASSERT_EQ(fused.size(), 1u);
    auto * observer = Output(imported, "observed").defining_op();
    ASSERT_EQ(observer->name(), "pd_op.cast");
    EXPECT_EQ(fused.front()->operand_source(9), observer->operand_source(0));
    EXPECT_EQ(Output(imported, "y"), fused.front()->result(0));
}

TEST(OptimizerConvAddFusion, SelfResidualGraphInputFusesSafely) {
    SpineGraphTestBuilder b("conv_add_self_residual");
    InitializerData       data;
    const SpineDims       shape{ 1, 3, 5, 4 };
    b.AddInput("x", shape, core::dtype::kInt8);
    b.AddInitializer("w", { 4, 4, 1, 1 }, core::dtype::kInt8);
    b.AddInitializer("bias", { 4 }, core::dtype::kFloat32);
    data["w"]           = Bytes(std::vector<int8_t>(16, 1));
    data["bias"]        = Bytes(std::vector<float>(4, .0625f));
    const auto encoding = [&](const std::string & name, float scale, int8_t zero) {
        b.AddInitializer(name + "s", {}, core::dtype::kFloat32);
        b.AddInitializer(name + "z", {}, core::dtype::kInt8);
        data[name + "s"] = Bytes<float>({ scale });
        data[name + "z"] = Bytes<int8_t>({ zero });
    };
    encoding("x", .125f, 3);
    encoding("w", .5f, 0);
    encoding("c", .5f, -3);
    encoding("y", .125f, -8);
    b.AddTensor("xdq", shape, core::dtype::kFloat32);
    b.AddTensor("wdq", { 4, 4, 1, 1 }, core::dtype::kFloat32);
    b.AddTensor("conv_real", shape, core::dtype::kFloat32);
    b.AddTensor("conv_q", shape, core::dtype::kInt8);
    b.AddTensor("conv_dq", shape, core::dtype::kFloat32);
    b.AddTensor("sum", shape, core::dtype::kFloat32);
    b.AddOutput("y", shape, core::dtype::kInt8);
    b.AddNode("decode_x", "DequantizeLinear", { "x", "xs", "xz" }, { "xdq" });
    b.AddNode("decode_w", "DequantizeLinear", { "w", "ws", "wz" }, { "wdq" });
    auto & conv     = b.AddNode("conv", "Conv", { "xdq", "wdq", "bias" }, { "conv_real" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    b.AddNode("encode_conv", "QuantizeLinear", { "conv_real", "cs", "cz" }, { "conv_q" });
    b.AddNode("decode_conv", "DequantizeLinear", { "conv_q", "cs", "cz" }, { "conv_dq" });
    b.AddNode("add", "Add", { "conv_dq", "xdq" }, { "sum" });
    b.AddNode("encode_output", "QuantizeLinear", { "sum", "ys", "yz" }, { "y" });
    ResidualGraph source{ b.Build(), std::move(data) };
    auto          imported = OptimizeResidual(source, true);
    const auto    fused    = Find(imported, "pd_op.conv2d_im2col_mmt4d_with_binary");
    ASSERT_EQ(fused.size(), 1u);
    EXPECT_EQ(fused.front()->operand_source(0), imported.inputs.front());
    EXPECT_EQ(fused.front()->operand_source(9), imported.inputs.front());
    EXPECT_EQ(Output(imported, "y"), fused.front()->result(0));
    EXPECT_TRUE(HasValidSsaOrder(*imported.program->block()));
}
}  // namespace spacemit::optimizer_test
