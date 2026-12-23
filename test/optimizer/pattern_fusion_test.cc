// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <cfenv>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "common/se_module_test_graph.h"
#include "core/pointwise_ops.h"
#include "optimizer_test_utils.h"
#include "paddle/cinn/backends/kernel_abi.h"
#include "paddle/common/pointwise_quantization.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/transforms/general/concat_slice_elimination_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/yolo_decode_fusion_pass.h"

namespace spacemit::optimizer_test {
namespace {

struct YoloDecodeGraph {
    std::unique_ptr<framework::SpineGraph>      graph;
    cinn::tile_compiler::SpineGraphImportResult imported;
    pir::Value                                  divisor;

    YoloDecodeGraph(DLDataType dtype, SpineDims div_shape, bool const_div, bool expose_prob = false) {
        SpineGraphTestBuilder b("yolo_decode");
        InitializerData       data;
        b.AddInput("raw", { 1, 19, 7 }, dtype);
        b.AddInput("lo", { 1, 2, 7 }, dtype);
        b.AddInput("ro", { 1, 2, 7 }, dtype);
        b.AddInput("scale", { 1, 7 }, dtype);
        const auto fp_bytes = [&](const std::vector<float> & vals) {
            if (dtype == core::dtype::kFloat16) {
                std::vector<phi::dtype::float16> halfs;
                for (float v : vals) {
                    halfs.emplace_back(v);
                }
                return Bytes(halfs);
            }
            return Bytes(vals);
        };
        if (const_div) {
            b.AddInitializer("divisor", div_shape, dtype);
            data["divisor"] = fp_bytes({ 2.f });
        } else {
            b.AddInput("divisor", div_shape, dtype);
        }
        b.AddInitializer("proj_w", { 1, 4, 1, 1 }, dtype);
        data["proj_w"] = fp_bytes({ 0.f, 1.f, 2.f, 3.f });
        AddI64Init(b, data, "sec", { 16, 3 });
        AddI64Init(b, data, "s1", { 1, 4, 4, 7 });
        AddI64Init(b, data, "s2", { 1, 4, 7 });
        AddI64Init(b, data, "ax", { 1 });
        AddI64Init(b, data, "i0", { 0 });
        AddI64Init(b, data, "i2", { 2 });
        AddI64Init(b, data, "i4", { 4 });
        const auto add = [&](const std::string & nm, const std::string & op, const SpineDims & sh,
                             std::vector<std::string> in) -> framework::SpineNode & {
            b.AddTensor(nm, sh, dtype);
            return b.AddNode(nm, op, std::move(in), { nm });
        };
        b.AddTensor("bins", { 1, 16, 7 }, dtype);
        b.AddTensor("cls", { 1, 3, 7 }, dtype);
        b.AddNode("split", "Split", { "raw", "sec" }, { "bins", "cls" }).AddAttribute("axis", 1);
        add("scores", "Sigmoid", { 1, 3, 7 }, { "cls" });
        add("dist", "Reshape", { 1, 4, 4, 7 }, { "bins", "s1" });
        add("prob", "Softmax", { 1, 4, 4, 7 }, { "dist" }).AddAttribute("axis", 2);
        add("tr0", "Transpose", { 1, 4, 7, 4 }, { "prob" }).AddAttribute("perm", SpineDims{ 0, 1, 3, 2 });
        auto & c     = add("proj", "Conv", { 1, 4, 7, 1 }, { "tr0", "proj_w" });
        c.OpDomain() = framework::kMSInternalNHWCDomain;
        c.AddAttribute("kernel_shape", SpineDims{ 1, 1 });
        c.AddAttribute("strides", SpineDims{ 1, 1 });
        c.AddAttribute("pads", SpineDims{ 0, 0, 0, 0 });
        add("tr1", "Transpose", { 1, 1, 4, 7 }, { "proj" }).AddAttribute("perm", SpineDims{ 0, 3, 1, 2 });
        add("d2", "Reshape", { 1, 4, 7 }, { "tr1", "s2" });
        add("f0", "Slice", { 1, 2, 7 }, { "d2", "i0", "i2", "ax" });
        add("f1", "Slice", { 1, 2, 7 }, { "d2", "i2", "i4", "ax" });
        add("l", "Sub", { 1, 2, 7 }, { "lo", "f0" });
        add("r", "Add", { 1, 2, 7 }, { "ro", "f1" });
        add("w", "Sub", { 1, 2, 7 }, { "r", "l" });
        add("sum", "Add", { 1, 2, 7 }, { "l", "r" });
        add("ctr", "Div", { 1, 2, 7 }, { "sum", "divisor" });
        add("box", "Concat", { 1, 4, 7 }, { "ctr", "w" }).AddAttribute("axis", 1);
        add("sc", "Mul", { 1, 4, 7 }, { "box", "scale" });
        add("dec", "Concat", { 1, 7, 7 }, { "sc", "scores" }).AddAttribute("axis", 1);
        b.MarkOutput("dec");
        add("obs", "Neg", div_shape, { "divisor" });
        b.MarkOutput("obs");
        if (expose_prob) {
            b.MarkOutput("prob");
        }
        graph    = b.Build();
        imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        if (!const_div) {
            const auto & names = imported.input_names;
            divisor            = imported.inputs.at(std::find(names.begin(), names.end(), "divisor") - names.begin());
        }
    }

    std::string Snapshot() const {
        std::ostringstream text;
        imported.program->Print(text);
        return text.str();
    }
};

}  // namespace

TEST(OptimizerPatternFusion, ActivationEpilogueFusionAndOrderedBounds) {
    // 1. Terminal Conv+Relu fuses into conv2d epilogue; exported preactivation blocks fusion.
    for (bool expose : { false, true }) {
        SpineGraphTestBuilder b("conv_relu");
        b.AddInput("x", { 1, 3, 5, 4 }, core::dtype::kFloat32);
        b.AddInitializer("w", { 6, 4, 1, 1 }, core::dtype::kFloat32);
        b.AddTensor("conv", { 1, 3, 5, 6 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 3, 5, 6 }, core::dtype::kFloat32);
        b.AddNode("conv", "Conv", { "x", "w" }, { "conv" });
        b.AddNode("relu", "Relu", { "conv" }, { "y" });
        if (expose) {
            b.MarkOutput("conv");
        }
        OptimizedGraph opt(b.Build(), {
                                          { "w", Bytes(std::vector<float>(24, .25f)) }
        });
        const auto     convs = opt.Forward("pd_op.conv2d_im2col_mmt4d");
        ASSERT_EQ(convs.size(), 1u);
        auto * conv = convs.front();
        EXPECT_EQ(opt.Forward("pd_op.relu").size(), expose ? 1u : 0u);
        if (!expose) {
            EXPECT_NE(pir::IntAttr(conv, "epilogue") & paddle::dialect::SpineEpilogue::kRelu, 0);
            EXPECT_EQ(paddle::dialect::ReadAssignValueSplat(OptimizedGraph::PreparedSource(conv->operand_source(3)))
                          ->to<double>(),
                      0.0);
        } else {
            EXPECT_FALSE(conv->operand_source(3));
        }
    }

    // 2. Relu after negative Clip composes bounds to [0, 0]; QuantizeClipBound is host-rounding-mode invariant.
    {
        SpineGraphTestBuilder b("ordered_clamps");
        b.AddInput("x", { 1, 3, 5, 4 }, core::dtype::kFloat32);
        b.AddInitializer("w", { 6, 4, 1, 1 }, core::dtype::kFloat32);
        b.AddTensor("conv", { 1, 3, 5, 6 }, core::dtype::kFloat32);
        b.AddTensor("cl", { 1, 3, 5, 6 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 3, 5, 6 }, core::dtype::kFloat32);
        b.AddNode("conv", "Conv", { "x", "w" }, { "conv" });
        auto & clip = b.AddNode("clip", "Clip", { "conv" }, { "cl" });
        clip.AddAttribute("min", -4.f);
        clip.AddAttribute("max", -2.f);
        b.AddNode("relu", "Relu", { "cl" }, { "y" });
        OptimizedGraph opt(b.Build(), {
                                          { "w", Bytes(std::vector<float>(24, .25f)) }
        });
        auto *         conv = opt.imported.outputs[0].defining_op();
        ASSERT_EQ(conv->name(), "pd_op.conv2d_im2col_mmt4d");
        for (size_t slot : { 3u, 4u }) {
            EXPECT_EQ(paddle::dialect::ReadAssignValueSplat(OptimizedGraph::PreparedSource(conv->operand_source(slot)))
                          ->to<double>(),
                      0.0);
        }
    }
    const int      saved_round = std::fegetround();
    volatile float bound = 1.5f, scale = 3.f;
    for (int r : { FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO }) {
        ASSERT_EQ(std::fesetround(r), 0);
        EXPECT_EQ(::common::pointwise_quantization::QuantizeClipBound(bound, scale, 3), 3.f);
    }
    EXPECT_EQ(std::fesetround(saved_round), 0);
}

TEST(OptimizerPatternFusion, PointwiseSwishGluSliceToSplitAndCapabilityTables) {
    namespace q = ::common::pointwise_quantization;
    EXPECT_TRUE(q::TileCompilerUnaryKind("pd_op.hard_swish"));
    EXPECT_FALSE(q::TileCompilerUnaryKind("pd_op.leaky_relu"));
    EXPECT_TRUE(q::DefaultUnaryKind("pd_op.leaky_relu"));
    EXPECT_TRUE(q::DefaultBinaryKind("pd_op.prelu"));
    EXPECT_FALSE(q::TileCompilerBinaryKind("pd_op.prelu"));
    EXPECT_EQ(cinn::backends::SpeUnaryOpEnum("pd_op.gelu_tanh"), "spe_unary_op::GeluTanh");
    EXPECT_EQ(cinn::backends::SpeBinaryOpEnum("pd_op.swiglu"), "spe_binary_op::Swiglu");
    EXPECT_EQ(core::FindPointwise("pd_op.gelu_tanh"), nullptr);

    // 1. Sigmoid(x) * x fuses to swish, retaining sigmoid only when observed.
    for (bool observe : { false, true }) {
        SpineGraphTestBuilder b("swish_fusion");
        b.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        b.AddTensor("sig", { 2, 3 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
        b.AddNode("sig", "Sigmoid", { "x" }, { "sig" });
        b.AddNode("mul", "Mul", { "x", "sig" }, { "y" });
        if (observe) {
            b.MarkOutput("sig");
        }
        OptimizedGraph opt(b.Build());
        EXPECT_EQ(opt.Forward("pd_op.swish").size(), 1u);
        EXPECT_EQ(opt.Forward("pd_op.sigmoid").size(), observe ? 1u : 0u);
    }

    // 2. Reversed dynamic Slices + Gelu/Swish + Mul fold into Split + GeGLU/SwiGLU; non-unit Swish rejects.
    for (bool is_geglu : { true, false }) {
        SpineGraphTestBuilder b(is_geglu ? "slice_geglu" : "slice_swiglu");
        InitializerData       data;
        b.AddInput("x", { -1, -1, 32 }, core::dtype::kFloat16);
        b.AddTensor("gate", { -1, -1, 16 }, core::dtype::kFloat16);
        b.AddTensor("act", { -1, -1, 16 }, core::dtype::kFloat16);
        b.AddTensor("a_out", { -1, -1, 16 }, core::dtype::kFloat16);
        b.AddOutput("y", { -1, -1, 16 }, core::dtype::kFloat16);
        AddI64Init(b, data, "s0", { 16 });
        AddI64Init(b, data, "e0", { 32 });
        AddI64Init(b, data, "s1", { 0 });
        AddI64Init(b, data, "e1", { 16 });
        AddI64Init(b, data, "ax", { 2 });
        AddI64Init(b, data, "sp", { 1 });
        b.AddNode("sl0", "Slice", { "x", "s0", "e0", "ax", "sp" }, { "gate" });
        b.AddNode("sl1", "Slice", { "x", "s1", "e1", "ax", "sp" }, { "act" });
        if (is_geglu) {
            b.AddNode("gelu", "Gelu", { "act" }, { "a_out" }).AddAttribute("approximate", std::string("tanh"));
        } else {
            b.AddTensor("sig", { -1, -1, 16 }, core::dtype::kFloat16);
            b.AddNode("sig", "Sigmoid", { "act" }, { "sig" });
            b.AddNode("sw", "Mul", { "act", "sig" }, { "a_out" });
        }
        b.AddNode("mul", "Mul", { "gate", "a_out" }, { "y" });
        OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
        EXPECT_TRUE(opt.Forward("pd_op.slice").empty());
        const auto splits = opt.Forward("pd_op.split");
        const auto glus   = opt.Forward(is_geglu ? "pd_op.geglu" : "pd_op.swiglu");
        ASSERT_EQ(splits.size(), 1u);
        ASSERT_EQ(glus.size(), 1u);
        auto * split = splits.front();
        auto * glu   = glus.front();
        EXPECT_EQ(glu->operand_source(0), split->result(0));
        EXPECT_EQ(glu->operand_source(1), split->result(1));
    }
    {
        SpineGraphTestBuilder b("non_unit_swish");
        b.AddInput("x", { 2, 8 }, core::dtype::kFloat32);
        b.AddInput("g", { 2, 8 }, core::dtype::kFloat32);
        b.AddTensor("sw", { 2, 8 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 8 }, core::dtype::kFloat32);
        b.AddNode("sw", "Swish", { "x" }, { "sw" }).AddAttribute("alpha", 1.702f);
        b.AddNode("mul", "Mul", { "sw", "g" }, { "y" });
        OptimizedGraph opt(b.Build(), {}, /*default_consumer=*/true);
        EXPECT_TRUE(opt.Forward("pd_op.swiglu").empty());
    }
}

TEST(OptimizerPatternFusion, SeModuleAndYoloDecodeFusionWithIdempotency) {
    // 1. Quantized SE promotes to int8 pd_op.se_module with init-owned FP16 parameters and is idempotent.
    for (bool swish : { false, true }) {
        test::QuantizedSEGraph src(/*mean=*/true, swish, /*observed=*/false, /*asymmetric_weight=*/true);
        OptimizedGraph         opt(std::move(src.graph), src.data, /*default_consumer=*/true);
        const auto             ses = opt.Forward("pd_op.se_module");
        ASSERT_EQ(ses.size(), 1u);
        auto * se = ses.front();
        EXPECT_EQ(se->attribute<pir::StrAttribute>("precision").AsString(), "int8");
        EXPECT_EQ(se->attribute<pir::StrAttribute>("activation0").AsString(), swish ? "swish" : "relu");
        for (size_t slot : { 1, 2, 3, 4 }) {
            EXPECT_TRUE(OptimizedGraph::OwnedByInit(se->operand_source(slot)));
        }
    }
    for (int8_t zero : { int8_t(-128), int8_t(0) }) {
        test::QuantizedSEGraph src(true, false, false, false, /*encoded_relu=*/true);
        src.data.at("reluz") = Bytes<int8_t>({ zero });
        OptimizedGraph opt(std::move(src.graph), src.data, /*default_consumer=*/true);
        EXPECT_EQ(opt.Forward("pd_op.se_module").size(), zero == -128 ? 1u : 0u);
    }
    {
        test::QuantizedSEGraph src;
        auto                   ir = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*src.graph, src.data);
        cinn::tile_compiler::RunPassesFrontendCommon(ir);
        std::ostringstream before, after;
        ir.program->Print(before);
        const auto snap = SnapshotConstants(ir.tensor_data);
        cinn::tile_compiler::RunPassesFrontendCommon(ir);
        ir.program->Print(after);
        EXPECT_EQ(before.str(), after.str());
        EXPECT_EQ(SnapshotConstants(ir.tensor_data), snap);
    }

    // 2. YoloDecode fuses scalar initializer and live scalar view idempotently; rejects broadcast/escaping intermediates.
    {
        YoloDecodeGraph g(core::dtype::kFloat16, {}, /*const_div=*/true);
        cinn::tile_compiler::FrontendOptimizer::Optimize(g.imported, DefaultTestTarget());
        ASSERT_EQ(FindOps(*g.imported.program, "pd_op.yolo_decode").size(), 1u);
    }
    {
        YoloDecodeGraph g(core::dtype::kFloat32, {}, /*const_div=*/false);
        RunPirPass(g.imported, pir::CreateYoloDecodeFusionPass());
        const auto fused_ops = FindOps(*g.imported.program, "pd_op.yolo_decode");
        const auto neg_ops   = FindOps(*g.imported.program, "pd_op.neg");
        ASSERT_EQ(fused_ops.size(), 1u);
        ASSERT_EQ(neg_ops.size(), 1u);
        auto * fused = fused_ops.front();
        EXPECT_EQ(fused->operand_source(4).defining_op()->name(), "pd_op.reshape");
        EXPECT_EQ(neg_ops.front()->operand_source(0), g.divisor);
        const auto once = g.Snapshot();
        RunPirPass(g.imported, pir::CreateYoloDecodeFusionPass());
        EXPECT_EQ(g.Snapshot(), once);
    }
    for (bool escaping : { false, true }) {
        YoloDecodeGraph g(core::dtype::kFloat32, escaping ? SpineDims{} : SpineDims{ 7 }, false, escaping);
        const auto      before = g.Snapshot();
        RunPirPass(g.imported, pir::CreateYoloDecodeFusionPass());
        EXPECT_TRUE(FindOps(*g.imported.program, "pd_op.yolo_decode").empty());
        EXPECT_EQ(g.Snapshot(), before);
    }
}

TEST(OptimizerPatternFusion, AttentionCastMovementSafetyAndSsaDominance) {
    namespace fe = cinn::tile_compiler;

    // 1. Cast must not cross matrix transposes (including squeezed trailing unit dim).
    {
        const SpineDims       heads{ 2, 2, 32, 64 };
        SpineGraphTestBuilder b("matrix_tr_cast");
        b.AddInput("x", { 2, 2, 64, 32, 1 }, core::dtype::kFloat32);
        b.AddInput("k", heads, core::dtype::kFloat32);
        b.AddInput("v", heads, core::dtype::kFloat32);
        b.AddTensor("t", { 2, 2, 32, 64, 1 }, core::dtype::kFloat32);
        b.AddTensor("q", heads, core::dtype::kFloat32);
        b.AddTensor("ctx", heads, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 2, 64, 32 }, core::dtype::kFloat32);
        b.AddNode("t", "Transpose", { "x" }, { "t" }).AddAttribute("perm", SpineDims{ 0, 1, 3, 2, 4 });
        b.AddNode("q", "Squeeze", { "t" }, { "q" }).AddAttribute("axes", SpineDims{ 4 });
        b.AddNode("attn", "Attention", { "q", "k", "v" }, { "ctx" }).AddAttribute("q_num_heads", 2);
        b.AddNode("y", "Transpose", { "ctx" }, { "y" }).AddAttribute("perm", SpineDims{ 0, 1, 3, 2 });
        auto graph = b.Build();
        auto g     = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        fe::RunPassesFrontendCommon(g, fe::DefaultFrontendOptions(1));
        EXPECT_TRUE(HasValidSsaOrder(*g.program->block()));
        for (auto * tr : FindOps(*g.program, "pd_op.transpose")) {
            EXPECT_TRUE(pir::ValueDtype(tr->result(0)).isa<pir::Float32Type>());
        }
        EXPECT_EQ(g.outputs[0].defining_op()->operand_source(0).defining_op()->name(), "pd_op.cast");
    }

    // 2. Shared Q/K/V source across an earlier transpose preserves SSA dominance when moving Cast before Transpose.
    {
        const SpineDims       shape{ 1, 2, 2, 3 };
        SpineGraphTestBuilder b("shared_src_before_tr");
        b.AddInput("x", shape, core::dtype::kFloat32);
        b.AddTensor("v", shape, core::dtype::kFloat32);
        b.AddOutput("y", shape, core::dtype::kFloat32);
        b.AddNode("tr", "Transpose", { "x" }, { "v" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
        b.AddNode("attn", "Attention", { "x", "x", "v" }, { "y" }).AddAttribute("q_num_heads", 2);
        auto graph = b.Build();
        auto g     = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        fe::RunPassesFrontendCommon(g, fe::DefaultFrontendOptions(1));
        EXPECT_TRUE(HasValidSsaOrder(*g.program->block()));
        auto * attn = g.outputs[0].defining_op()->operand_source(0).defining_op();
        ASSERT_EQ(attn->name(), "pd_op.attention");
        EXPECT_EQ(attn->operand_source(0), attn->operand_source(1));
        EXPECT_TRUE(pir::ValueDtype(attn->operand_source(2).defining_op()->operand_source(0)).isa<pir::Float16Type>());
    }
}

TEST(OptimizerPatternFusion, SharedWeightBatchMergeAndConcatSliceElimination) {
    // 1. Siamese Conv+Relu+Conv merges to batch=2 across Default & TileCompiler; single-side escape inserts slice.
    for (bool default_consumer : { false, true }) {
        SpineGraphTestBuilder b("siamese_conv");
        InitializerData       data;
        b.AddInput("l", { 1, 8, 8, 32 }, core::dtype::kFloat32);
        b.AddInput("r", { 1, 8, 8, 32 }, core::dtype::kFloat32);
        b.AddInitializer("w1", { 32, 32, 3, 3 }, core::dtype::kFloat32);
        b.AddInitializer("w2", { 32, 32, 3, 3 }, core::dtype::kFloat32);
        data["w1"] = Bytes(std::vector<float>(32 * 32 * 9, 0.05f));
        data["w2"] = Bytes(std::vector<float>(32 * 32 * 9, 0.05f));
        for (const std::string p : { "l", "r" }) {
            b.AddTensor(p + "1", { 1, 8, 8, 32 }, core::dtype::kFloat32);
            b.AddTensor(p + "r", { 1, 8, 8, 32 }, core::dtype::kFloat32);
            b.AddOutput(p + "2", { 1, 8, 8, 32 }, core::dtype::kFloat32);
            b.AddNode(p + "c1", "Conv", { p, "w1" }, { p + "1" }).AddAttribute("pads", SpineDims{ 1, 1, 1, 1 });
            b.AddNode(p + "rl", "Relu", { p + "1" }, { p + "r" });
            b.AddNode(p + "c2", "Conv", { p + "r", "w2" }, { p + "2" }).AddAttribute("pads", SpineDims{ 1, 1, 1, 1 });
        }
        b.MarkOutput("lr");
        OptimizedGraph opt(b.Build(), data, default_consumer);
        EXPECT_TRUE(HasValidSsaOrder(*opt.imported.program->block()));
        size_t convs = 0;
        for (auto & op : *opt.imported.program->block()) {
            if (op.name().rfind("pd_op.conv2d", 0) == 0) {
                ++convs;
                EXPECT_EQ(pir::ValueDims(op.result(0))[0], 2);
            }
        }
        EXPECT_EQ(convs, 2u);
        EXPECT_EQ(opt.Forward("pd_op.slice").size(), 1u);
    }

    // 2. Inverse Concat(Split(X)) cancels; mismatched-scale real-output INT8 Conv stays unmerged and INT8.
    {
        auto * ctx = pir::IrContext::Instance();
        paddle::dialect::RegisterOperatorDialect();
        cinn::tile_compiler::SpineGraphImportResult ir;
        ir.program = std::make_unique<pir::Program>(ctx);
        auto x     = ir.program->block()->AddArg(pir::MakeTensorType(ctx, pir::Float32Type::get(ctx), { 2, 4, 8, 8 }));
        const auto half_t = pir::MakeTensorType(ctx, pir::Float32Type::get(ctx), { 1, 4, 8, 8 });
        auto *     sp     = pir::Operation::Create(
            {
                x
        },
            { { "axis", pir::Int64Attribute::get(ctx, 0) },
                      { "split", pir::ArrayAttribute::get(
                             ctx, { pir::Int64Attribute::get(ctx, 1), pir::Int64Attribute::get(ctx, 1) }) } },
            { half_t, half_t }, ctx->GetRegisteredOpInfo("pd_op.split"));
        auto * cat = pir::Operation::Create(
            {
                sp->result(0), sp->result(1)
        },
            { { "axis", pir::Int64Attribute::get(ctx, 0) } },
            { pir::MakeTensorType(ctx, pir::Float32Type::get(ctx), { 2, 4, 8, 8 }) },
            ctx->GetRegisteredOpInfo("pd_op.concat"));
        ir.program->block()->push_back(sp);
        ir.program->block()->push_back(cat);
        ir.outputs = { cat->result(0) };
        RunPirPass(ir, pir::CreateConcatSliceEliminationPass());
        EXPECT_EQ(ir.outputs[0], x);
    }
    {
        SpineGraphTestBuilder b("siamese_qdq_mismatch");
        InitializerData       data;
        b.AddInput("l", { 1, 4, 4, 64 }, core::dtype::kInt8);
        b.AddInput("r", { 1, 4, 4, 64 }, core::dtype::kInt8);
        b.AddInitializer("w", { 64, 64, 3, 3 }, core::dtype::kInt8);
        data["w"] = Bytes(std::vector<int8_t>(64 * 64 * 9, 1));
        AddEncoding(b, data, "w", 0.01f, 0);
        AddEncoding(b, data, "al", 0.05f, 0);
        AddEncoding(b, data, "ar", 0.09f, 0);
        for (const auto & [p, enc] : std::vector<std::pair<std::string, std::string>>{
                 { "l", "al" },
                 { "r", "ar" }
        }) {
            b.AddTensor(p + "d", { 1, 4, 4, 64 }, core::dtype::kFloat32);
            b.AddTensor(p + "w", { 64, 64, 3, 3 }, core::dtype::kFloat32);
            b.AddOutput(p + "o", { 1, 4, 4, 64 }, core::dtype::kFloat32);
            b.AddNode(p + "dq", "DequantizeLinear", { p, enc + "_scale", enc + "_zero" }, { p + "d" });
            b.AddNode(p + "wd", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { p + "w" });
            b.AddNode(p + "c", "Conv", { p + "d", p + "w" }, { p + "o" }).AddAttribute("pads", SpineDims{ 1, 1, 1, 1 });
        }
        OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
        for (auto & op : *opt.imported.program->block()) {
            if (op.name().rfind("pd_op.conv2d", 0) == 0) {
                EXPECT_EQ(pir::ValueDims(op.result(0))[0], 1);
                EXPECT_EQ(op.attribute<pir::StrAttribute>("precision").AsString(), "int8");
            }
        }
        EXPECT_TRUE(opt.Forward("pd_op.concat").empty());
    }
}

}  // namespace spacemit::optimizer_test
