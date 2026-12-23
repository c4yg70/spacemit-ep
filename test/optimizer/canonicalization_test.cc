// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <string>
#include <tuple>
#include <vector>

#include "optimizer_test_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infer_symbolic_shape.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/transforms/general/common_subexpression_elimination_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/remove_redundant_transpose_pass.h"
#include "paddle/frontend/passes_infer_shape.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace spacemit::optimizer_test {

TEST(OptimizerCanonicalization, PoolImportSpecializationAndIdentityRules) {
    struct PoolCase {
        const char *src, *pd;
        SpineDims   in, out;
        bool        global;
    };

    for (const auto & tc : std::vector<PoolCase>{
             { "AveragePool",       "pd_op.pool1d_avg",        { -1, -1, -1 },         { -1, -1, -1 },      false },
             { "MaxPool",           "pd_op.pool2d_max",        { -1, -1, -1, 16 },     { -1, -1, -1, 16 },  false },
             { "GlobalAveragePool", "pd_op.poolnd_global_avg", { -1, -1, -1, -1, 16 }, { -1, 1, 1, 1, 16 }, true  },
    }) {
        SpineGraphTestBuilder b("pool_import");
        b.AddInput("x", tc.in, core::dtype::kFloat32);
        b.AddOutput("y", tc.out, core::dtype::kFloat32);
        auto & pool = b.AddNode("pool", tc.src, { "x" }, { "y" });
        if (!tc.global) {
            const auto rank = tc.in.size() - 2;
            pool.AddAttribute("kernel_shape", std::vector<int>(rank, 3));
            pool.AddAttribute("strides", std::vector<int>(rank, 2));
            pool.AddAttribute("pads", std::vector<int>(2 * rank, 1));
        }
        OptimizedGraph opt(b.Build());
        auto *         op = opt.imported.outputs[0].defining_op();
        ASSERT_EQ(op->name(), tc.pd);
        const int64_t expected_nb =
            std::string(tc.src) == "MaxPool" && tc.in.size() == 4 ? 32 : DefaultTestCapabilities().VlenBits() / 32;
        EXPECT_EQ(pir::IntAttr(op, "nb"), expected_nb);
    }

    // Quantized 1x1 identity AvgPool collapses to requantize_linear; 3x3 same-shape stays pool2d_avg; unencoded i8 throws.
    {
        SpineGraphTestBuilder b("id_pool_req");
        InitializerData       data;
        const SpineDims       sh{ core::kSpineDynamicDim, 5, 7, 3 };
        b.AddInput("x", sh, core::dtype::kInt8);
        AddEncoding(b, data, "x", .25f, 3);
        AddEncoding(b, data, "y", .5f, -7);
        b.AddTensor("dx", sh, core::dtype::kFloat32);
        b.AddTensor("p", sh, core::dtype::kFloat32);
        b.AddOutput("y", sh, core::dtype::kInt8);
        b.AddNode("dq", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "dx" });
        auto & pool = b.AddNode("pool", "AveragePool", { "dx" }, { "p" });
        pool.AddAttribute("kernel_shape", std::vector<int>{ 1, 1 });
        pool.AddAttribute("strides", std::vector<int>{ 1, 1 });
        pool.AddAttribute("pads", std::vector<int>{ 0, 0, 0, 0 });
        b.AddNode("q", "QuantizeLinear", { "p", "y_scale", "y_zero" }, { "y" });
        OptimizedGraph opt(b.Build(), data);
        EXPECT_EQ(opt.Forward("pd_op.requantize_linear").size(), 1u);
        EXPECT_TRUE(opt.Forward("pd_op.pool2d_avg").empty());
    }
    for (const auto * source_name : { "AveragePool", "MaxPool" }) {
        SCOPED_TRACE(source_name);
        SpineGraphTestBuilder b("non_identity_3x3_pool");
        const SpineDims       sh{ 2, 5, 7, 3 };
        b.AddInput("x", sh, core::dtype::kFloat32);
        b.AddOutput("y", sh, core::dtype::kFloat32);
        auto & pool = b.AddNode("window_pool", source_name, { "x" }, { "y" });
        pool.AddAttribute("kernel_shape", std::vector<int>{ 3, 3 });
        pool.AddAttribute("strides", std::vector<int>{ 1, 1 });
        pool.AddAttribute("pads", std::vector<int>{ 1, 1, 1, 1 });
        OptimizedGraph    opt(b.Build());
        const std::string algo = std::string(source_name) == "AveragePool" ? "pd_op.pool2d_avg" : "pd_op.pool2d_max";
        ASSERT_EQ(opt.Forward(algo).size(), 1u);
        EXPECT_NE(opt.imported.outputs[0], opt.imported.inputs[0]);
    }
    {
        SpineGraphTestBuilder b("bad_i8_pool");
        b.AddInput("x", { 1, 7, 7, 16 }, core::dtype::kInt8);
        b.AddOutput("y", { 1, 7, 7, 16 }, core::dtype::kInt8);
        auto & pool = b.AddNode("pool", "AveragePool", { "x" }, { "y" });
        pool.AddAttribute("precision", "int8");
        pool.AddAttribute("kernel_shape", std::vector<int>{ 1, 1 });
        EXPECT_THROW(OptimizedGraph(b.Build()), std::exception);
    }
}

TEST(OptimizerCanonicalization, ResizeSemanticRankAndQdqNearestBoundary) {
    for (int rank : { 1, 2, 3 }) {
        for (const std::string mode : { "nearest", "linear" }) {
            SpineDims in(rank + 2, 3), out(rank + 2, 6);
            in.front() = out.front() = 2;
            in.back() = out.back() = 35;
            SpineGraphTestBuilder b("resize_qdq");
            b.AddInput("x", in, core::dtype::kInt8);
            b.AddTensor("dx", in, core::dtype::kFloat32);
            b.AddTensor("r", out, core::dtype::kFloat32);
            b.AddOutput("y", out, core::dtype::kInt8);
            b.AddInitializer("scales", { rank + 2 }, core::dtype::kFloat32);
            std::vector<float> scales(rank + 2, 2.f);
            scales.front() = scales.back() = 1.f;
            InitializerData data{
                { "scales", Bytes(scales) }
            };
            AddEncoding(b, data, "e", .125f, 3, {});
            b.AddNode("dq", "DequantizeLinear", { "x", "e_scale", "e_zero" }, { "dx" });
            auto & node     = b.AddNode("resize", "Resize", { "dx", "", "scales" }, { "r" });
            node.OpDomain() = framework::kMSInternalNHWCDomain;
            node.AddAttribute("mode", mode);
            b.AddNode("q", "QuantizeLinear", { "r", "e_scale", "e_zero" }, { "y" });
            OptimizedGraph opt(b.Build(), data);
            const auto     ops = opt.Forward("pd_op.resize" + std::to_string(rank) + "d");
            ASSERT_EQ(ops.size(), 1u);
            auto *     op      = ops.front();
            const bool nearest = mode == "nearest";
            EXPECT_EQ(op->attribute<pir::StrAttribute>("data_format").AsString(), rank == 1 ? "NWC" :
                                                                                  rank == 2 ? "NHWC" :
                                                                                              "NDHWC");
            EXPECT_EQ(pir::ValueDtype(op->result(0)).isa<pir::Int8Type>(), nearest);
            EXPECT_EQ(opt.Forward("pd_op.quantize_linear").empty(), nearest);
        }
    }
}

TEST(OptimizerLayerNorm, SuffixGeometryQdqBindingAndPatternFusion) {
    // 1. Symbolic suffix preserves rank and rejects zero suffix dim.
    {
        SpineGraphTestBuilder b("ln_suffix");
        b.AddInput("x", { -1, -1, -1, 67 }, core::dtype::kFloat32);
        b.AddInput("gamma", { -1, 67 }, core::dtype::kFloat32);
        b.AddOutput("y", { -1, -1, -1, 67 }, core::dtype::kFloat32);
        b.AddNode("ln", "LayerNormalization", { "x", "gamma" }, { "y" }).AddAttribute("axis", 2);
        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        cinn::tile_compiler::RunPassesFrontendCommon(ir);
        EXPECT_EQ(pir::IntAttr(&ir.program->block()->front(), "axis", -1), 2);
        EXPECT_EQ(pir::ValueDims(ir.outputs[0]), (SpineDims{ -1, -1, -1, 67 }));
        ir.inputs[1].set_type(pir::MakeTensorType(ir.program->module_op().ir_context(),
                                                  pir::Float32Type::get(ir.program->module_op().ir_context()),
                                                  { 0, 67 }));
        EXPECT_THROW(cinn::tile_compiler::RunPassesFrontendCommon(ir), std::invalid_argument);
    }

    // 2. Suffix QDQ LayerNorm binds per-tensor INT8 unless output is observed; unfused ReduceMean pattern fuses.
    for (bool shared : { false, true }) {
        SpineGraphTestBuilder b("ln_qdq");
        InitializerData       data;
        b.AddInput("x", { 2, 3, 5 }, core::dtype::kInt8);
        b.AddInitializer("g", { 3, 5 }, core::dtype::kFloat32);
        b.AddInitializer("bt", { 3, 5 }, core::dtype::kFloat32);
        data["g"]  = Bytes(std::vector<float>(15, 1.f));
        data["bt"] = Bytes(std::vector<float>(15, .125f));
        AddEncoding(b, data, "x", .0625f, 3, {});
        AddEncoding(b, data, "y", .03125f, -7, {});
        b.AddTensor("dx", { 2, 3, 5 }, core::dtype::kFloat32);
        b.AddTensor("n", { 2, 3, 5 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 3, 5 }, core::dtype::kInt8);
        b.AddNode("dq", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "dx" });
        b.AddNode("ln", "LayerNormalization", { "dx", "g", "bt" }, { "n" }).AddAttribute("axis", 1);
        b.AddNode("q", "QuantizeLinear", { "n", "y_scale", "y_zero" }, { "y" });
        if (shared) {
            b.MarkOutput("n");
        }
        OptimizedGraph opt(b.Build(), data);
        const auto     lns = opt.Forward("pd_op.layer_norm");
        ASSERT_EQ(lns.size(), 1u);
        EXPECT_EQ(lns.front()->attribute<pir::StrAttribute>("precision").AsString(), shared ? "float" : "int8");
    }
    for (bool single_axis : { false, true }) {
        const SpineDims       sh{ 2, 3, 5 }, axes = single_axis ? SpineDims{ 1 } : SpineDims{ 1, 2 };
        const SpineDims       aff = single_axis ? SpineDims{ 1, 3, 1 } : SpineDims{ 3, 5 };
        const SpineDims       red = single_axis ? SpineDims{ 2, 1, 5 } : SpineDims{ 2, 1, 1 };
        SpineGraphTestBuilder b("ln_fusion");
        b.AddInput("x", sh, core::dtype::kFloat32);
        b.AddInput("g", aff, core::dtype::kFloat32);
        b.AddInput("bt", aff, core::dtype::kFloat32);
        b.AddOutput("y", sh, core::dtype::kFloat32);
        b.AddInitializer("two", {}, core::dtype::kFloat32);
        b.AddInitializer("eps", {}, core::dtype::kFloat32);
        for (const auto * n : { "cen", "sq", "norm", "sc" }) {
            b.AddTensor(n, sh, core::dtype::kFloat32);
        }
        for (const auto * n : { "mean", "var", "st", "rt" }) {
            b.AddTensor(n, red, core::dtype::kFloat32);
        }
        auto add_mean = [&](const char * nm, const char * in, const char * out) {
            auto & m = b.AddNode(nm, "ReduceMean", { in }, { out });
            m.AddAttribute("axes", axes);
            m.AddAttribute("keepdims", 1);
        };
        add_mean("m1", "x", "mean");
        b.AddNode("sub", "Sub", { "x", "mean" }, { "cen" });
        b.AddNode("pow", "Pow", { "cen", "two" }, { "sq" });
        add_mean("m2", "sq", "var");
        b.AddNode("ae", "Add", { "var", "eps" }, { "st" });
        b.AddNode("sqt", "Sqrt", { "st" }, { "rt" });
        b.AddNode("div", "Div", { "cen", "rt" }, { "norm" });
        b.AddNode("mul", "Mul", { "norm", "g" }, { "sc" });
        b.AddNode("add", "Add", { "sc", "bt" }, { "y" });
        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(
            *graph, {
                        { "two", Bytes<float>({ 2.f })   },
                        { "eps", Bytes<float>({ 1e-5f }) }
        });
        cinn::tile_compiler::RunPassesFrontendCommon(ir);
        ASSERT_EQ(FindOps(*ir.program, "pd_op.layer_norm").size(), 1u);
        EXPECT_EQ(pir::IntAttr(FindOps(*ir.program, "pd_op.layer_norm").front(), "axis"), single_axis ? -1 : 1);
    }
}

TEST(OptimizerCanonicalization, NormalizationLogSoftmaxAndReductionImport) {
    // 1. SimplifiedLayerNorm binds half QDQ only when auxiliary output is unobserved.
    for (bool observed : { false, true }) {
        SpineGraphTestBuilder b("sln_qdq");
        InitializerData       data;
        b.AddInput("x", { 2, 3, 7 }, core::dtype::kInt8);
        b.AddInput("gamma", { 3, 7 }, core::dtype::kFloat16);
        b.AddTensor("rx", { 2, 3, 7 }, core::dtype::kFloat16);
        b.AddTensor("ry", { 2, 3, 7 }, core::dtype::kFloat16);
        b.AddTensor("inv", { 2, 1, 1 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 3, 7 }, core::dtype::kInt8);
        for (const auto * n : { "xs", "ys" }) {
            b.AddInitializer(n, {}, core::dtype::kFloat16);
            data[n] = Bytes<phi::dtype::float16>({ phi::dtype::float16(std::string(n) == "xs" ? .0625f : .03125f) });
        }
        for (const auto * n : { "xz", "yz" }) {
            b.AddInitializer(n, {}, core::dtype::kInt8);
            data[n] = Bytes<int8_t>({ int8_t(std::string(n) == "xz" ? 3 : -7) });
        }
        b.AddNode("dq", "DequantizeLinear", { "x", "xs", "xz" }, { "rx" }).SetSinceVersion(23);
        b.AddNode("norm", "SimplifiedLayerNormalization", { "rx", "gamma" }, { "ry", "inv" }).AddAttribute("axis", 1);
        b.AddNode("q", "QuantizeLinear", { "ry", "ys", "yz" }, { "y" }).SetSinceVersion(23);
        if (observed) {
            b.MarkOutput("inv");
        }
        OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
        const auto     slns = opt.Forward("pd_op.simplified_layer_norm");
        ASSERT_EQ(slns.size(), 1u);
        EXPECT_EQ(slns.front()->attribute<pir::StrAttribute>("precision").AsString(), observed ? "float" : "int8");
    }

    // 2. Legacy LogSoftmax non-last axis emits flatten/restore views; modern and last-axis omit views.
    for (const auto & [opset, axis, expected_ops] : {
             std::tuple{ 11, 1, 4u },
             std::tuple{ 11, 2, 1u },
             std::tuple{ 13, 2, 1u }
    }) {
        SpineGraphTestBuilder b("log_softmax");
        b.AddInput("x", { -1, -1, -1 }, core::dtype::kFloat32);
        b.AddOutput("y", { -1, -1, -1 }, core::dtype::kFloat32);
        auto & node = b.AddNode("ls", "LogSoftmax", { "x" }, { "y" });
        node.SetSinceVersion(opset);
        node.AddAttribute("axis", axis);
        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        EXPECT_EQ(ir.program->block()->size(), expected_ops);
        pir::InferSymbolicShapeContext sym;
        sym.SetSymbolForValueByStaticShape(ir.inputs[0]);
        for (auto & op : *ir.program->block()) {
            EXPECT_TRUE(paddle::dialect::RunInferSymbolicShape(&op, &sym));
        }
        EXPECT_EQ(sym.GetShapeOrDataForValue(ir.outputs[0]).shape(), sym.GetShapeOrDataForValue(ir.inputs[0]).shape());
    }

    // 3. Adjacent reductions fuse only consecutive unobserved Mean/Max (not Sum or non-consecutive gap).
    for (const auto & [kind, gap, expect_fused] : {
             std::tuple{ "ReduceMean", false, true  },
             std::tuple{ "ReduceSum",  false, false },
             std::tuple{ "ReduceMean", true,  false }
    }) {
        SpineGraphTestBuilder b("adj_reduce");
        b.AddInput("x", { 2, 3, 4, 5 }, core::dtype::kFloat32);
        b.AddTensor("mid", gap ? SpineDims{ 1, 3, 4, 5 } : SpineDims{ 2, 3, 4 }, core::dtype::kFloat32);
        b.AddOutput("y", gap ? SpineDims{ 1, 3, 1, 5 } : SpineDims{ 2, 3 }, core::dtype::kFloat32);
        auto & r1 = b.AddNode("r1", kind, { "x" }, { "mid" });
        r1.AddAttribute("axes", SpineDims{ gap ? 0 : 3 });
        r1.AddAttribute("keepdims", int(gap));
        auto & r2 = b.AddNode("r2", kind, { "mid" }, { "y" });
        r2.AddAttribute("axes", SpineDims{ 2 });
        r2.AddAttribute("keepdims", int(gap));
        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        cinn::tile_compiler::RunPassesFrontendCommon(ir);
        EXPECT_EQ(FindOps(*ir.program, std::string(kind) == "ReduceMean" ? "pd_op.mean" : "pd_op.sum").size(),
                  expect_fused ? 1u : 2u);
    }
}

TEST(OptimizerCanonicalization, TransposeCseAndConstantPreparationHoisting) {
    // 1. Transpose canonicalization composes mixed Int32/Int64 perm widths to identity.
    {
        paddle::dialect::RegisterOperatorDialect();
        auto *       ctx = pir::IrContext::Instance();
        pir::Program prog(ctx);
        pir::Builder builder(ctx, prog.block());
        const auto   in = prog.block()->AddArg(pir::MakeTensorType(ctx, pir::Float32Type::get(ctx), { 2, 3, 5 }));
        const auto   t1 = builder.Build<paddle::dialect::TransposeOp>(in, std::vector<int64_t>{ 1, 2, 0 });
        const auto   t2 = builder.Build<paddle::dialect::TransposeOp>(t1.result(0), std::vector<int64_t>{ 2, 0, 1 });
        t2->set_attribute(
            "perm", pir::ArrayAttribute::get(ctx, { pir::Int64Attribute::get(ctx, 2), pir::Int64Attribute::get(ctx, 0),
                                                    pir::Int64Attribute::get(ctx, 1) }));
        std::vector<pir::Value> outputs{ t2.result(0) };
        pir::PassManager        pm(ctx);
        auto                    pass = pir::CreateRemoveRedundantTransposePass();
        ::pir::PirGraphContext  pg{ outputs };
        pg.Attach(*pass);
        pm.AddPass(std::move(pass));
        ASSERT_TRUE(pm.Run(&prog));
        EXPECT_EQ(outputs[0], in);
        EXPECT_TRUE(prog.block()->empty());
    }

    // 2. CSE deduplicates multi-result ops regardless of AttributeMap insertion order while keeping distinct payloads.
    {
        paddle::dialect::RegisterOperatorDialect();
        auto *       ctx = pir::IrContext::Instance();
        pir::Program prog(ctx);
        pir::Builder builder(ctx, prog.block());
        auto *       blk = prog.block();
        const auto   f32 = pir::Float32Type::get(ctx);
        const auto   i8  = pir::Int8Type::get(ctx);
        const auto   w   = blk->AddArg(pir::MakeTensorType(ctx, i8, { 1, 1, 4, 16 }));
        const auto   bi  = blk->AddArg(pir::MakeTensorType(ctx, f32, { 4 }));
        const auto   is  = blk->AddArg(pir::MakeTensorType(ctx, f32, {}));
        const auto   ws  = blk->AddArg(pir::MakeTensorType(ctx, f32, { 4 }));
        const auto   os  = blk->AddArg(pir::MakeTensorType(ctx, f32, {}));
        const auto   iz  = blk->AddArg(pir::MakeTensorType(ctx, i8, {}));
        const auto   oz  = blk->AddArg(pir::MakeTensorType(ctx, i8, {}));
        const auto   canon =
            builder.Build<paddle::dialect::ColSumColScaleHpOp>(w, bi, is, ws, os, iz, oz, 4, "nc_kc_nb_kb");
        pir::AttributeMap rev;
        rev.reserve(17);
        rev.emplace("weight_format", canon->attribute("weight_format"));
        rev.emplace("channels", canon->attribute("channels"));
        auto * dup = pir::Operation::Create(canon->operands_source(), rev,
                                            { canon.result(0).type(), canon.result(1).type() }, canon->info());
        blk->push_back(dup);
        const auto a1  = paddle::dialect::BuildAssignValue(builder, phi::Scalar(1.0f), { 2, 3 }, f32);
        const auto a2  = paddle::dialect::BuildAssignValue(builder, phi::Scalar(2.0f), { 2, 3 }, f32);
        const auto obs = builder.Build<pir::CombineOp>(
            std::vector<pir::Value>{ canon.result(0), canon.result(1), dup->result(0), dup->result(1), a1, a2 });
        pir::PassManager pm(ctx);
        pm.AddPass(pir::CreateCommonSubexpressionEliminationPass());
        ASSERT_TRUE(pm.Run(&prog));
        EXPECT_EQ(obs->operand_source(2), canon.result(0));
        EXPECT_EQ(obs->operand_source(3), canon.result(1));
        EXPECT_NE(obs->operand_source(4), obs->operand_source(5));
    }

    // 3. Constant preparation folds broadcast constants, hoists UInt8 DQ to module_init, keeps runtime Mul in Forward.
    {
        SpineGraphTestBuilder b("const_prep");
        b.AddInput("x", { 3, 2 }, core::dtype::kFloat32);
        b.AddInitializer("a", { 2, 1 }, core::dtype::kFloat32);
        b.AddInitializer("b", { 1, 3 }, core::dtype::kFloat32);
        b.AddInitializer("wu", { 3, 2 }, core::dtype::kUInt8);
        b.AddInitializer("ws", { 1 }, core::dtype::kFloat32);
        b.AddInitializer("wz", { 1 }, core::dtype::kUInt8);
        b.AddTensor("sum", { 2, 3 }, core::dtype::kFloat32);
        b.AddTensor("tr", { 3, 2 }, core::dtype::kFloat32);
        b.AddTensor("wf", { 3, 2 }, core::dtype::kFloat32);
        b.AddOutput("y0", { 3, 2 }, core::dtype::kFloat32);
        b.AddOutput("y1", { 3, 2 }, core::dtype::kFloat32);
        b.AddNode("add", "Add", { "a", "b" }, { "sum" });
        b.AddNode("tr", "Transpose", { "sum" }, { "tr" }).AddAttribute("perm", SpineDims{ 1, 0 });
        b.AddNode("dq", "DequantizeLinear", { "wu", "ws", "wz" }, { "wf" });
        b.AddNode("m0", "Mul", { "x", "tr" }, { "y0" });
        b.AddNode("m1", "Mul", { "x", "wf" }, { "y1" });
        OptimizedGraph opt(b.Build(), {
                                          { "a",  Bytes<float>({ -2, 3 })                          },
                                          { "b",  Bytes<float>({ -1, 1, 2 })                       },
                                          { "wu", Bytes<uint8_t>({ 130, 126, 128, 132, 120, 140 }) },
                                          { "ws", Bytes<float>({ 0.5f })                           },
                                          { "wz", Bytes<uint8_t>({ 128 })                          }
        });
        EXPECT_TRUE(opt.Forward("pd_op.add").empty());
        EXPECT_TRUE(opt.Forward("pd_op.dequantize_linear").empty());
        EXPECT_EQ(opt.Prepared("pd_op.dequantize_linear").size(), 1u);
        EXPECT_EQ(opt.Forward("pd_op.multiply").size(), 2u);
        opt.ExpectInitIndependentOfInputs();
    }
}

}  // namespace spacemit::optimizer_test
