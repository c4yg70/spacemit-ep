// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "optimizer_test_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/transforms/general/concat_slice_elimination_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/shared_weight_batch_merge_pass.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"
#include "paddle/pir/include/pass/pass_manager.h"

namespace spacemit::optimizer_test {
namespace {

std::vector<pir::Operation *> FindOps(const pir::Program & program, const std::string & name) {
    std::vector<pir::Operation *> found;
    for (auto & op : *program.block()) {
        if (op.name() == name) {
            found.push_back(&op);
        }
    }
    return found;
}

struct BatchMergeIrFixture {
    cinn::tile_compiler::SpineGraphImportResult imported;
    pir::IrContext *                            ctx = pir::IrContext::Instance();

    BatchMergeIrFixture() {
        paddle::dialect::RegisterOperatorDialect();
        imported.program = std::make_unique<pir::Program>(ctx);
    }

    pir::Type MakeType(const SpineDims & dims, bool fp16 = false) const {
        return pir::MakeTensorType(
            ctx, fp16 ? pir::Type(pir::Float16Type::get(ctx)) : pir::Type(pir::Float32Type::get(ctx)), dims);
    }

    pir::ArrayAttribute IntArray(const SpineDims & vals) const {
        std::vector<pir::Attribute> items;
        items.reserve(vals.size());
        for (auto v : vals) {
            items.push_back(pir::Int64Attribute::get(ctx, v));
        }
        return pir::ArrayAttribute::get(ctx, items);
    }

    pir::Value AddInput(const SpineDims & dims, bool fp16 = false) {
        auto v = imported.program->block()->AddArg(MakeType(dims, fp16));
        imported.inputs.push_back(v);
        return v;
    }

    pir::Value AddWeight(const SpineDims & dims, float seed_val = 0.25f) {
        int64_t count = 1;
        for (auto d : dims) {
            count *= d;
        }
        std::vector<float> vals(static_cast<size_t>(count));
        for (int64_t i = 0; i < count; ++i) {
            vals[static_cast<size_t>(i)] = seed_val + static_cast<float>(i % 7) * 0.01f;
        }
        return imported.tensor_data.RegisterF32(imported.program->block(), dims, vals);
    }

    pir::Operation * Append(const std::string &             name,
                            const std::vector<pir::Value> & operands,
                            const std::vector<pir::Type> &  result_types,
                            const pir::AttributeMap &       attrs = {}) {
        auto * op = pir::Operation::Create(operands, attrs, result_types, ctx->GetRegisteredOpInfo(name));
        imported.program->block()->push_back(op);
        return op;
    }

    pir::Value Conv2dNHWC(pir::Value x, pir::Value w, const SpineDims & out_dims, const SpineDims & pads = { 0, 0 }) {
        pir::AttributeMap attrs{
            { "strides", IntArray({ 1, 1 }) },
            { "paddings", IntArray(pads) },
            { "dilations", IntArray({ 1, 1 }) },
            { "groups", pir::Int64Attribute::get(ctx, 1) },
            { "data_format", pir::StrAttribute::get(ctx, "NHWC") },
            { "padding_algorithm", pir::StrAttribute::get(ctx, "NOTSET") },
        };
        return Append("pd_op.conv2d", { x, w }, { MakeType(out_dims) }, attrs)->result(0);
    }

    void RunBatchMerge(pir::SharedWeightBatchMergeOptions opts = {}) {
        pir::PassManager       pm(ctx);
        auto                   pass = pir::CreateSharedWeightBatchMergePass(opts);
        ::pir::PirGraphContext pass_graph{ imported.outputs, &imported.tensor_data };
        pass_graph.Attach(*pass);
        pm.AddPass(std::move(pass));
        pm.Run(imported.program.get());
    }

    void RunConcatSlice() {
        pir::PassManager       pm(ctx);
        auto                   pass = pir::CreateConcatSliceEliminationPass();
        ::pir::PirGraphContext pass_graph{ imported.outputs };
        pass_graph.Attach(*pass);
        pm.AddPass(std::move(pass));
        pm.Run(imported.program.get());
    }
};

}  // namespace

TEST(OptimizerConcatSliceElimination, EliminatesInverseSplitConcatAndConcatSplit) {
    // 1. Concat(Split(X, axis=0), axis=0) -> X (positive/negative axis, both "split" and "sections" attrs).
    for (const auto & [axis, size_attr] : std::vector<std::pair<int64_t, const char *>>{
             { 0,  "split"    },
             { -4, "sections" }
    }) {
        BatchMergeIrFixture f;
        auto                x = f.AddInput({ 2, 4, 8, 8 });
        auto *              split =
            f.Append("pd_op.split",
                     {
                         x
        },
                     { f.MakeType({ 1, 4, 8, 8 }), f.MakeType({ 1, 4, 8, 8 }) },
                     { { "axis", pir::Int64Attribute::get(f.ctx, axis) }, { size_attr, f.IntArray({ 1, 1 }) } });
        auto * concat      = f.Append("pd_op.concat",
                                      {
                                     split->result(0), split->result(1)
        },
                                      { f.MakeType({ 2, 4, 8, 8 }) }, { { "axis", pir::Int64Attribute::get(f.ctx, 0) } });
        f.imported.outputs = { concat->result(0) };

        f.RunConcatSlice();

        EXPECT_TRUE(HasValidSsaOrder(*f.imported.program->block()));
        EXPECT_EQ(f.imported.outputs[0], x);
        EXPECT_TRUE(FindOps(*f.imported.program, "pd_op.concat").empty());
    }

    // 2. Cascaded Split(Concat(Split(Concat(A, B)))) -> (A, B).
    {
        BatchMergeIrFixture f;
        auto                a  = f.AddInput({ 1, 4, 8, 8 });
        auto                b  = f.AddInput({ 1, 4, 8, 8 });
        auto *              c1 = f.Append("pd_op.concat",
                                          {
                                 a, b
        },
                                          { f.MakeType({ 2, 4, 8, 8 }) }, { { "axis", pir::Int64Attribute::get(f.ctx, 0) } });
        auto *              s1 = f.Append("pd_op.split",
                                          {
                                 c1->result(0)
        },
                                          { f.MakeType({ 1, 4, 8, 8 }), f.MakeType({ 1, 4, 8, 8 }) },
                                          { { "axis", pir::Int64Attribute::get(f.ctx, 0) }, { "split", f.IntArray({ 1, 1 }) } });
        auto *              c2 = f.Append("pd_op.concat",
                                          {
                                 s1->result(0), s1->result(1)
        },
                                          { f.MakeType({ 2, 4, 8, 8 }) }, { { "axis", pir::Int64Attribute::get(f.ctx, 0) } });
        auto *              s2 = f.Append("pd_op.split",
                                          {
                                 c2->result(0)
        },
                                          { f.MakeType({ 1, 4, 8, 8 }), f.MakeType({ 1, 4, 8, 8 }) },
                                          { { "axis", pir::Int64Attribute::get(f.ctx, 0) }, { "split", f.IntArray({ 1, 1 }) } });
        f.imported.outputs     = { s2->result(0), s2->result(1) };

        f.RunConcatSlice();

        EXPECT_TRUE(HasValidSsaOrder(*f.imported.program->block()));
        EXPECT_EQ(f.imported.outputs[0], a);
        EXPECT_EQ(f.imported.outputs[1], b);
        EXPECT_TRUE(FindOps(*f.imported.program, "pd_op.split").empty());
    }

    // 3. Negative cases: reversed order or mismatched axis must not be rewritten.
    for (const std::string kind : { "reversed_order", "mismatched_axis" }) {
        SCOPED_TRACE(kind);
        BatchMergeIrFixture           f;
        auto                          x           = f.AddInput({ 2, 4, 8, 8 });
        auto *                        split       = f.Append("pd_op.split",
                                                             {
                                    x
        },
                                                             { f.MakeType({ 1, 4, 8, 8 }), f.MakeType({ 1, 4, 8, 8 }) },
                                                             { { "axis", pir::Int64Attribute::get(f.ctx, 0) }, { "split", f.IntArray({ 1, 1 }) } });
        const std::vector<pir::Value> operands    = kind == "reversed_order" ?
                                                        std::vector<pir::Value>{ split->result(1), split->result(0) } :
                                                        std::vector<pir::Value>{ split->result(0), split->result(1) };
        const int64_t                 concat_axis = kind == "mismatched_axis" ? 1 : 0;
        const SpineDims out_shape = kind == "mismatched_axis" ? SpineDims{ 1, 8, 8, 8 } : SpineDims{ 2, 4, 8, 8 };
        auto *          concat    = f.Append("pd_op.concat", operands,
                                             {
                                     f.MakeType(out_shape)
        },
                                             { { "axis", pir::Int64Attribute::get(f.ctx, concat_axis) } });
        f.imported.outputs        = { concat->result(0) };

        f.RunConcatSlice();

        EXPECT_EQ(f.imported.outputs[0], concat->result(0));
        EXPECT_EQ(FindOps(*f.imported.program, "pd_op.concat").size(), 1u);
    }
}

TEST(OptimizerSharedWeightBatchMerge, MergesSiamesePConvChainForBothDefaultAndTileCompiler) {
    // Build a FasterNet-style Siamese dual branch via SpineGraphTestBuilder so
    // both Default (FrontendOptimizer) and TileCompiler (FrontendCommon +
    // TargetSpecialization) execute the real importer + full frontend pipeline.
    auto make_siamese_graph = [](InitializerData * data) {
        SpineGraphTestBuilder b("siamese_pconv");
        b.AddInput("left", { 1, 8, 8, 32 }, core::dtype::kFloat32);
        b.AddInput("right", { 1, 8, 8, 32 }, core::dtype::kFloat32);
        b.AddInitializer("w1", { 32, 32, 3, 3 }, core::dtype::kFloat32);
        b.AddInitializer("w_pconv", { 16, 16, 3, 3 }, core::dtype::kFloat32);
        b.AddInitializer("w2", { 32, 32, 1, 1 }, core::dtype::kFloat32);
        b.AddInitializer("split_c", { 2 }, core::dtype::kInt64);
        data->emplace("w1", Bytes(std::vector<float>(32 * 32 * 9, 0.05f)));
        data->emplace("w_pconv", Bytes(std::vector<float>(16 * 16 * 9, 0.05f)));
        data->emplace("w2", Bytes(std::vector<float>(32 * 32, 0.05f)));
        data->emplace("split_c", Bytes<int64_t>({ 16, 16 }));

        auto add_branch = [&](const std::string & pfx, const std::string & in_name) {
            b.AddTensor(pfx + "_c1", { 1, 8, 8, 32 }, core::dtype::kFloat32);
            b.AddTensor(pfx + "_r1", { 1, 8, 8, 32 }, core::dtype::kFloat32);
            b.AddTensor(pfx + "_s0", { 1, 8, 8, 16 }, core::dtype::kFloat32);
            b.AddTensor(pfx + "_s1", { 1, 8, 8, 16 }, core::dtype::kFloat32);
            b.AddTensor(pfx + "_pc", { 1, 8, 8, 16 }, core::dtype::kFloat32);
            b.AddTensor(pfx + "_cat", { 1, 8, 8, 32 }, core::dtype::kFloat32);
            b.AddTensor(pfx + "_c2", { 1, 8, 8, 32 }, core::dtype::kFloat32);
            b.AddOutput(pfx + "_out", { 1, 8, 8, 32 }, core::dtype::kFloat32);

            auto & c1 = b.AddNode(pfx + "_conv1", "Conv", { in_name, "w1" }, { pfx + "_c1" });
            c1.AddAttribute("strides", SpineDims{ 1, 1 });
            c1.AddAttribute("pads", SpineDims{ 1, 1, 1, 1 });
            c1.AddAttribute("dilations", SpineDims{ 1, 1 });
            c1.AddAttribute("group", 1);

            b.AddNode(pfx + "_relu1", "Relu", { pfx + "_c1" }, { pfx + "_r1" });

            auto & sp = b.AddNode(pfx + "_split", "Split", { pfx + "_r1", "split_c" }, { pfx + "_s0", pfx + "_s1" });
            sp.AddAttribute("axis", 3);

            auto & pc = b.AddNode(pfx + "_pconv", "Conv", { pfx + "_s0", "w_pconv" }, { pfx + "_pc" });
            pc.AddAttribute("strides", SpineDims{ 1, 1 });
            pc.AddAttribute("pads", SpineDims{ 1, 1, 1, 1 });
            pc.AddAttribute("dilations", SpineDims{ 1, 1 });
            pc.AddAttribute("group", 1);

            auto & cat = b.AddNode(pfx + "_concat", "Concat", { pfx + "_pc", pfx + "_s1" }, { pfx + "_cat" });
            cat.AddAttribute("axis", 3);

            auto & c2 = b.AddNode(pfx + "_conv2", "Conv", { pfx + "_cat", "w2" }, { pfx + "_c2" });
            c2.AddAttribute("strides", SpineDims{ 1, 1 });
            c2.AddAttribute("pads", SpineDims{ 0, 0, 0, 0 });
            c2.AddAttribute("dilations", SpineDims{ 1, 1 });
            c2.AddAttribute("group", 1);

            b.AddNode(pfx + "_add", "Add", { pfx + "_c2", pfx + "_r1" }, { pfx + "_out" });
        };

        add_branch("l", "left");
        add_branch("r", "right");
        return b.Build();
    };

    // Default consumer path: shared frontend + Default target specialization.
    {
        InitializerData data;
        OptimizedGraph  opt(make_siamese_graph(&data), data, /*default_consumer=*/true);
        EXPECT_TRUE(HasValidSsaOrder(*opt.imported.program->block()));
        size_t total_convs = 0;
        for (auto & op : *opt.imported.program->block()) {
            if (op.name().rfind("pd_op.conv2d", 0) == 0) {
                ++total_convs;
                EXPECT_EQ(pir::ValueDims(op.result(0))[0], 2);
            }
        }
        EXPECT_EQ(total_convs, 3u);
        ASSERT_EQ(opt.imported.outputs.size(), 2u);
        EXPECT_EQ(pir::ValueDims(opt.imported.outputs[0]), (SpineDims{ 1, 8, 8, 32 }));
        EXPECT_EQ(pir::ValueDims(opt.imported.outputs[1]), (SpineDims{ 1, 8, 8, 32 }));
    }

    // TileCompiler path: shared frontend + target specialization succeed cleanly.
    {
        InitializerData data;
        OptimizedGraph  opt(make_siamese_graph(&data), data, /*default_consumer=*/false);
        EXPECT_TRUE(HasValidSsaOrder(*opt.imported.program->block()));
        size_t total_convs = 0;
        for (auto & op : *opt.imported.program->block()) {
            if (op.name().rfind("pd_op.conv2d", 0) == 0) {
                ++total_convs;
                EXPECT_EQ(pir::ValueDims(op.result(0))[0], 2);
            }
        }
        EXPECT_EQ(total_convs, 3u);
        ASSERT_EQ(opt.imported.outputs.size(), 2u);
        EXPECT_EQ(pir::ValueDims(opt.imported.outputs[0]), (SpineDims{ 1, 8, 8, 32 }));
        EXPECT_EQ(pir::ValueDims(opt.imported.outputs[1]), (SpineDims{ 1, 8, 8, 32 }));
    }
}

TEST(OptimizerSharedWeightBatchMerge, PreservesSingleSideBranchEscapeWithSlice) {
    BatchMergeIrFixture f;
    auto                left  = f.AddInput({ 1, 8, 8, 32 });
    auto                right = f.AddInput({ 1, 8, 8, 32 });
    auto                w1    = f.AddWeight({ 32, 32, 3, 3 }, 0.1f);
    auto                w2    = f.AddWeight({ 32, 32, 3, 3 }, 0.2f);

    auto l1            = f.Conv2dNHWC(left, w1, { 1, 8, 8, 32 }, { 1, 1 });
    auto r1            = f.Conv2dNHWC(right, w1, { 1, 8, 8, 32 }, { 1, 1 });
    // Left intermediate feeds an extra side head while both branches continue through w2.
    auto left_side     = f.Append("pd_op.relu", { l1 }, { f.MakeType({ 1, 8, 8, 32 }) })->result(0);
    auto l2            = f.Conv2dNHWC(l1, w2, { 1, 8, 8, 32 }, { 1, 1 });
    auto r2            = f.Conv2dNHWC(r1, w2, { 1, 8, 8, 32 }, { 1, 1 });
    f.imported.outputs = { left_side, l2, r2 };

    f.RunBatchMerge();

    EXPECT_TRUE(HasValidSsaOrder(*f.imported.program->block()));
    const auto convs = FindOps(*f.imported.program, "pd_op.conv2d");
    ASSERT_EQ(convs.size(), 2u) << "single-side escape must not stop downstream batch merging";
    for (auto * conv : convs) {
        EXPECT_EQ(pir::ValueDims(conv->result(0))[0], 2);
    }
    const auto slices = FindOps(*f.imported.program, "pd_op.slice");
    ASSERT_EQ(slices.size(), 1u);
    EXPECT_EQ(pir::IntArrayAttr(slices[0], "axes"), (SpineDims{ 0 }));
    EXPECT_EQ(pir::IntArrayAttr(slices[0], "starts"), (SpineDims{ 0 }));
    EXPECT_EQ(pir::IntArrayAttr(slices[0], "ends"), (SpineDims{ 1 }));
    EXPECT_EQ(left_side.defining_op()->operand_source(0), slices[0]->result(0));
}

TEST(OptimizerSharedWeightBatchMerge, CancelsOuterSplitAndConcatThroughFrontendPipeline) {
    BatchMergeIrFixture f;
    auto                packed = f.AddInput({ 2, 8, 8, 32 });
    auto                w1     = f.AddWeight({ 32, 32, 3, 3 }, 0.1f);
    auto                w2     = f.AddWeight({ 32, 32, 3, 3 }, 0.2f);
    auto *              sp     = f.Append("pd_op.split",
                                          {
                             packed
    },
                                          { f.MakeType({ 1, 8, 8, 32 }), f.MakeType({ 1, 8, 8, 32 }) },
                                          { { "axis", pir::Int64Attribute::get(f.ctx, 0) }, { "split", f.IntArray({ 1, 1 }) } });
    auto                l1     = f.Conv2dNHWC(sp->result(0), w1, { 1, 8, 8, 32 }, { 1, 1 });
    auto                r1     = f.Conv2dNHWC(sp->result(1), w1, { 1, 8, 8, 32 }, { 1, 1 });
    auto                l2     = f.Conv2dNHWC(l1, w2, { 1, 8, 8, 32 }, { 1, 1 });
    auto                r2     = f.Conv2dNHWC(r1, w2, { 1, 8, 8, 32 }, { 1, 1 });
    auto                merged = f.Append("pd_op.concat",
                                          {
                               l2, r2
    },
                                          { f.MakeType({ 2, 8, 8, 32 }) }, { { "axis", pir::Int64Attribute::get(f.ctx, 0) } })
                      ->result(0);
    f.imported.outputs = { merged };

    cinn::tile_compiler::RunPassesFrontendCommon(f.imported);

    EXPECT_TRUE(HasValidSsaOrder(*f.imported.program->block()));
    const auto convs = FindOps(*f.imported.program, "pd_op.conv2d");
    ASSERT_EQ(convs.size(), 2u);
    EXPECT_TRUE(FindOps(*f.imported.program, "pd_op.concat").empty());
    EXPECT_TRUE(FindOps(*f.imported.program, "pd_op.split").empty());
    EXPECT_EQ(convs[0]->operand_source(0), packed);
    // The merged operators were created after the regular post-structure walk.
    const auto & analysis = pir::ShapeAnalysisManager::Instance().Get(f.imported.program.get());
    for (auto * conv : convs) {
        const auto * fact = analysis.TryGetShapeOrDataForValue(conv->result(0));
        ASSERT_NE(fact, nullptr);
        EXPECT_EQ(fact->shape(), (std::vector<symbol::DimExpr>{ 2, 8, 8, 32 }));
    }
}

TEST(OptimizerSharedWeightBatchMerge, RejectsInvalidNonProfitableCyclicAndCseBranches) {
    // 1. Different weights must not merge.
    {
        BatchMergeIrFixture f;
        auto                left  = f.AddInput({ 1, 8, 8, 32 });
        auto                right = f.AddInput({ 1, 8, 8, 32 });
        auto                w1    = f.AddWeight({ 32, 32, 3, 3 }, 0.1f);
        auto                w2    = f.AddWeight({ 32, 32, 3, 3 }, 0.9f);
        auto                l1    = f.Conv2dNHWC(left, w1, { 1, 8, 8, 32 }, { 1, 1 });
        auto                r1    = f.Conv2dNHWC(right, w2, { 1, 8, 8, 32 }, { 1, 1 });
        f.imported.outputs        = { l1, r1 };
        f.RunBatchMerge();
        EXPECT_EQ(FindOps(*f.imported.program, "pd_op.conv2d").size(), 2u);
    }

    // 2. Cyclic cross-branch dependency (second conv depends on first conv) must be rejected.
    {
        BatchMergeIrFixture f;
        auto                x  = f.AddInput({ 1, 8, 8, 32 });
        auto                w  = f.AddWeight({ 32, 32, 3, 3 }, 0.1f);
        auto                c1 = f.Conv2dNHWC(x, w, { 1, 8, 8, 32 }, { 1, 1 });
        auto                r  = f.Append("pd_op.relu", { c1 }, { f.MakeType({ 1, 8, 8, 32 }) })->result(0);
        auto                c2 = f.Conv2dNHWC(r, w, { 1, 8, 8, 32 }, { 1, 1 });
        f.imported.outputs     = { c2 };
        f.RunBatchMerge();
        EXPECT_EQ(FindOps(*f.imported.program, "pd_op.conv2d").size(), 2u);
    }

    // 3. Identical inputs (CSE candidates, not dual branches) must not be concatenated.
    {
        BatchMergeIrFixture f;
        auto                x  = f.AddInput({ 1, 8, 8, 32 });
        auto                w  = f.AddWeight({ 32, 32, 3, 3 }, 0.1f);
        auto                c1 = f.Conv2dNHWC(x, w, { 1, 8, 8, 32 }, { 1, 1 });
        auto                c2 = f.Conv2dNHWC(x, w, { 1, 8, 8, 32 }, { 1, 1 });
        f.imported.outputs     = { c1, c2 };
        f.RunBatchMerge();
        EXPECT_EQ(FindOps(*f.imported.program, "pd_op.conv2d").size(), 2u);
        EXPECT_TRUE(FindOps(*f.imported.program, "pd_op.concat").empty());
    }

    // 4. Tiny weights below boundary copy cost must be skipped by profitability guard.
    {
        BatchMergeIrFixture f;
        auto                left  = f.AddInput({ 1, 32, 32, 8 });
        auto                right = f.AddInput({ 1, 32, 32, 8 });
        auto                w     = f.AddWeight({ 8, 8, 1, 1 }, 0.1f);  // 256 B << boundary
        auto                l1    = f.Conv2dNHWC(left, w, { 1, 32, 32, 8 }, { 0, 0 });
        auto                r1    = f.Conv2dNHWC(right, w, { 1, 32, 32, 8 }, { 0, 0 });
        f.imported.outputs        = { l1, r1 };
        f.RunBatchMerge();
        EXPECT_EQ(FindOps(*f.imported.program, "pd_op.conv2d").size(), 2u);
    }

    // 5. Batch-moving Transpose (perm[0] != 0) stops merging at the boundary.
    {
        BatchMergeIrFixture f;
        auto                left  = f.AddInput({ 1, 8, 8, 32 });
        auto                right = f.AddInput({ 1, 8, 8, 32 });
        auto                w     = f.AddWeight({ 32, 32, 3, 3 }, 0.1f);
        auto                l1    = f.Conv2dNHWC(left, w, { 1, 8, 8, 32 }, { 1, 1 });
        auto                r1    = f.Conv2dNHWC(right, w, { 1, 8, 8, 32 }, { 1, 1 });
        auto                lt    = f.Append("pd_op.transpose",
                                             {
                               l1
        },
                                             { f.MakeType({ 8, 1, 8, 32 }) }, { { "perm", f.IntArray({ 1, 0, 2, 3 }) } })
                      ->result(0);
        auto rt = f.Append("pd_op.transpose",
                           {
                               r1
        },
                           { f.MakeType({ 8, 1, 8, 32 }) }, { { "perm", f.IntArray({ 1, 0, 2, 3 }) } })
                      ->result(0);
        f.imported.outputs = { lt, rt };
        f.RunBatchMerge();
        EXPECT_TRUE(HasValidSsaOrder(*f.imported.program->block()));
        EXPECT_EQ(FindOps(*f.imported.program, "pd_op.conv2d").size(), 1u);
        EXPECT_EQ(FindOps(*f.imported.program, "pd_op.transpose").size(), 2u);
    }
}

TEST(OptimizerSharedWeightBatchMerge, MergesMatchingQdqSiameseChainAndPreservesMismatchedInt8Fusion) {
    // 1. Matching QDQ scales across two branches (including an unfused
    // DQ -> Gelu -> Q interior): both Default and TileCompiler bind INT8
    // convs first, then merge the entire Q -> Conv(i8) -> DQ -> Gelu -> Q ->
    // Conv(i8) chain into one batch=2 region without breaking at DQ/Q.
    auto make_qdq_chain = [](InitializerData * data) {
        SpineGraphTestBuilder b("siamese_qdq_chain");
        b.AddInput("left", { 1, 4, 4, 64 }, core::dtype::kFloat32);
        b.AddInput("right", { 1, 4, 4, 64 }, core::dtype::kFloat32);

        b.AddInitializer("w1", { 64, 64, 3, 3 }, core::dtype::kInt8);
        b.AddInitializer("w2", { 64, 64, 3, 3 }, core::dtype::kInt8);
        b.AddInitializer("ws", { 1 }, core::dtype::kFloat32);
        b.AddInitializer("wz", { 1 }, core::dtype::kInt8);
        b.AddInitializer("as", { 1 }, core::dtype::kFloat32);
        b.AddInitializer("az", { 1 }, core::dtype::kInt8);
        data->emplace("w1", Bytes(std::vector<int8_t>(64 * 64 * 9, 1)));
        data->emplace("w2", Bytes(std::vector<int8_t>(64 * 64 * 9, 2)));
        data->emplace("ws", Bytes<float>({ 0.01f }));
        data->emplace("wz", Bytes<int8_t>({ 0 }));
        data->emplace("as", Bytes<float>({ 0.05f }));
        data->emplace("az", Bytes<int8_t>({ 0 }));

        auto add_branch = [&](const std::string & pfx, const std::string & in_name) {
            b.AddTensor(pfx + "_q0", { 1, 4, 4, 64 }, core::dtype::kInt8);
            b.AddTensor(pfx + "_dq0", { 1, 4, 4, 64 }, core::dtype::kFloat32);
            b.AddTensor(pfx + "_w1_dq", { 64, 64, 3, 3 }, core::dtype::kFloat32);
            b.AddTensor(pfx + "_c1", { 1, 4, 4, 64 }, core::dtype::kFloat32);
            b.AddTensor(pfx + "_q1", { 1, 4, 4, 64 }, core::dtype::kInt8);
            b.AddTensor(pfx + "_dq1", { 1, 4, 4, 64 }, core::dtype::kFloat32);
            b.AddTensor(pfx + "_gelu", { 1, 4, 4, 64 }, core::dtype::kFloat32);
            b.AddTensor(pfx + "_q2", { 1, 4, 4, 64 }, core::dtype::kInt8);
            b.AddTensor(pfx + "_dq2", { 1, 4, 4, 64 }, core::dtype::kFloat32);
            b.AddTensor(pfx + "_w2_dq", { 64, 64, 3, 3 }, core::dtype::kFloat32);
            b.AddTensor(pfx + "_c2", { 1, 4, 4, 64 }, core::dtype::kFloat32);
            b.AddOutput(pfx + "_out", { 1, 4, 4, 64 }, core::dtype::kInt8);

            b.AddNode(pfx + "_q0_op", "QuantizeLinear", { in_name, "as", "az" }, { pfx + "_q0" });
            b.AddNode(pfx + "_dq0_op", "DequantizeLinear", { pfx + "_q0", "as", "az" }, { pfx + "_dq0" });
            b.AddNode(pfx + "_w1_dq_op", "DequantizeLinear", { "w1", "ws", "wz" }, { pfx + "_w1_dq" });
            auto & c1 = b.AddNode(pfx + "_conv1", "Conv", { pfx + "_dq0", pfx + "_w1_dq" }, { pfx + "_c1" });
            c1.AddAttribute("strides", SpineDims{ 1, 1 });
            c1.AddAttribute("pads", SpineDims{ 1, 1, 1, 1 });
            c1.AddAttribute("dilations", SpineDims{ 1, 1 });
            c1.AddAttribute("group", 1);
            b.AddNode(pfx + "_q1_op", "QuantizeLinear", { pfx + "_c1", "as", "az" }, { pfx + "_q1" });
            b.AddNode(pfx + "_dq1_op", "DequantizeLinear", { pfx + "_q1", "as", "az" }, { pfx + "_dq1" });
            b.AddNode(pfx + "_gelu_op", "Gelu", { pfx + "_dq1" }, { pfx + "_gelu" });
            b.AddNode(pfx + "_q2_op", "QuantizeLinear", { pfx + "_gelu", "as", "az" }, { pfx + "_q2" });
            b.AddNode(pfx + "_dq2_op", "DequantizeLinear", { pfx + "_q2", "as", "az" }, { pfx + "_dq2" });
            b.AddNode(pfx + "_w2_dq_op", "DequantizeLinear", { "w2", "ws", "wz" }, { pfx + "_w2_dq" });
            auto & c2 = b.AddNode(pfx + "_conv2", "Conv", { pfx + "_dq2", pfx + "_w2_dq" }, { pfx + "_c2" });
            c2.AddAttribute("strides", SpineDims{ 1, 1 });
            c2.AddAttribute("pads", SpineDims{ 1, 1, 1, 1 });
            c2.AddAttribute("dilations", SpineDims{ 1, 1 });
            c2.AddAttribute("group", 1);
            b.AddNode(pfx + "_q3_op", "QuantizeLinear", { pfx + "_c2", "as", "az" }, { pfx + "_out" });
        };

        add_branch("l", "left");
        add_branch("r", "right");
        return b.Build();
    };

    for (bool default_consumer : { false, true }) {
        SCOPED_TRACE(default_consumer ? "default" : "tile_compiler");
        InitializerData data;
        OptimizedGraph  opt(make_qdq_chain(&data), data, default_consumer);
        EXPECT_TRUE(HasValidSsaOrder(*opt.imported.program->block()));

        size_t total_convs = 0;
        for (auto & op : *opt.imported.program->block()) {
            if (op.name().rfind("pd_op.conv2d", 0) == 0) {
                ++total_convs;
                EXPECT_EQ(pir::ValueDims(op.result(0))[0], 2);
                const auto prec = op.attribute("precision").dyn_cast<pir::StrAttribute>();
                ASSERT_TRUE(prec) << op.name();
                EXPECT_EQ(prec.AsString(), "int8");
            }
        }
        EXPECT_EQ(total_convs, 2u);
        const auto gelus = FindOps(*opt.imported.program, "pd_op.gelu");
        ASSERT_EQ(gelus.size(), 1u) << "matching DQ -> Gelu -> Q must merge without splitting the region";
        EXPECT_EQ(pir::ValueDims(gelus[0]->result(0))[0], 2);
        const auto concats = FindOps(*opt.imported.program, "pd_op.concat");
        ASSERT_EQ(concats.size(), 1u);
        EXPECT_TRUE(pir::ValueDtype(concats[0]->result(0)).isa<pir::Int8Type>())
            << "entry fringe QuantizeLinear(f32->i8) should stay outside so entry Concat runs on narrow int8";
        ASSERT_EQ(opt.imported.outputs.size(), 2u);
        EXPECT_NE(opt.imported.outputs[0], opt.imported.outputs[1]);
        auto unwrap_port_copy = [](pir::Value v) {
            while (v && v.defining_op() && v.defining_op()->name() == "pd_op.copy" &&
                   v.defining_op()->num_operands() == 1) {
                v = v.defining_op()->operand_source(0);
            }
            return v;
        };
        const pir::Value out0  = unwrap_port_copy(opt.imported.outputs[0]);
        const pir::Value out1  = unwrap_port_copy(opt.imported.outputs[1]);
        auto *           split = out0.defining_op();
        ASSERT_NE(split, nullptr);
        ASSERT_EQ(split->name(), "pd_op.split");
        ASSERT_EQ(split, out1.defining_op());
        ASSERT_EQ(split->num_results(), 2u);
        ASSERT_EQ(concats[0]->num_operands(), 2u);
        ASSERT_EQ(opt.imported.inputs.size(), 2u);
        ASSERT_EQ(opt.imported.input_names, (std::vector<std::string>{ "left", "right" }));
        ASSERT_EQ(opt.imported.output_names, (std::vector<std::string>{ "l_out", "r_out" }));
        // Either branch can be scheduled first. Each split slot must route
        // back to the graph port that supplied the same concat slot.
        for (uint32_t slot = 0; slot < 2; ++slot) {
            auto * quantize = concats[0]->operand_source(slot).defining_op();
            ASSERT_NE(quantize, nullptr);
            ASSERT_EQ(quantize->name(), "pd_op.quantize_linear");
            const auto input = unwrap_port_copy(quantize->operand_source(0));
            const auto port  = input == opt.imported.inputs[0] ? 0 : 1;
            EXPECT_EQ(input, opt.imported.inputs[port]);
            EXPECT_EQ(split->result(slot), port == 0 ? out0 : out1);
        }
        ASSERT_NE(split->operand_source(0).defining_op(), nullptr);
        EXPECT_EQ(split->operand_source(0).defining_op()->name().rfind("pd_op.conv2d", 0), 0u);
        EXPECT_EQ(pir::ValueDims(opt.imported.outputs[0]), (SpineDims{ 1, 4, 4, 64 }));
        EXPECT_EQ(pir::ValueDims(opt.imported.outputs[1]), (SpineDims{ 1, 4, 4, 64 }));
        EXPECT_TRUE(pir::ValueDtype(opt.imported.outputs[0]).isa<pir::Int8Type>());
        EXPECT_TRUE(pir::ValueDtype(opt.imported.outputs[1]).isa<pir::Int8Type>());
    }

    // 2. Mismatched activation scales on Default round-2 real-output INT8 Conv:
    // running batch merge after all QDQ rounds ensures both branches stay INT8
    // (never demoted to float by a premature axis-0 Concat) and stay unmerged.
    {
        SpineGraphTestBuilder b("siamese_qdq_mismatched_scale");
        InitializerData       data;
        b.AddInput("left", { 1, 4, 4, 64 }, core::dtype::kInt8);
        b.AddInput("right", { 1, 4, 4, 64 }, core::dtype::kInt8);
        b.AddInitializer("w1", { 64, 64, 3, 3 }, core::dtype::kInt8);
        b.AddInitializer("ws", { 1 }, core::dtype::kFloat32);
        b.AddInitializer("wz", { 1 }, core::dtype::kInt8);
        b.AddInitializer("as_l", { 1 }, core::dtype::kFloat32);
        b.AddInitializer("as_r", { 1 }, core::dtype::kFloat32);
        b.AddInitializer("az", { 1 }, core::dtype::kInt8);
        data.emplace("w1", Bytes(std::vector<int8_t>(64 * 64 * 9, 1)));
        data.emplace("ws", Bytes<float>({ 0.01f }));
        data.emplace("wz", Bytes<int8_t>({ 0 }));
        data.emplace("as_l", Bytes<float>({ 0.05f }));
        data.emplace("as_r", Bytes<float>({ 0.09f }));
        data.emplace("az", Bytes<int8_t>({ 0 }));

        auto add_real_out_branch = [&](const std::string & pfx, const std::string & in_name, const std::string & s) {
            b.AddTensor(pfx + "_dq", { 1, 4, 4, 64 }, core::dtype::kFloat32);
            b.AddTensor(pfx + "_w_dq", { 64, 64, 3, 3 }, core::dtype::kFloat32);
            b.AddOutput(pfx + "_out", { 1, 4, 4, 64 }, core::dtype::kFloat32);
            b.AddNode(pfx + "_dq_op", "DequantizeLinear", { in_name, s, "az" }, { pfx + "_dq" });
            b.AddNode(pfx + "_wdq_op", "DequantizeLinear", { "w1", "ws", "wz" }, { pfx + "_w_dq" });
            auto & c = b.AddNode(pfx + "_conv", "Conv", { pfx + "_dq", pfx + "_w_dq" }, { pfx + "_out" });
            c.AddAttribute("strides", SpineDims{ 1, 1 });
            c.AddAttribute("pads", SpineDims{ 1, 1, 1, 1 });
            c.AddAttribute("dilations", SpineDims{ 1, 1 });
            c.AddAttribute("group", 1);
        };
        add_real_out_branch("l", "left", "as_l");
        add_real_out_branch("r", "right", "as_r");

        OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
        EXPECT_TRUE(HasValidSsaOrder(*opt.imported.program->block()));
        size_t total_convs = 0;
        for (auto & op : *opt.imported.program->block()) {
            if (op.name().rfind("pd_op.conv2d", 0) == 0) {
                ++total_convs;
                EXPECT_EQ(pir::ValueDims(op.result(0))[0], 1);
                const auto prec = op.attribute("precision").dyn_cast<pir::StrAttribute>();
                ASSERT_TRUE(prec) << "mismatched-scale branch must retain INT8 fusion, not demote to float";
                EXPECT_EQ(prec.AsString(), "int8");
            }
        }
        EXPECT_EQ(total_convs, 2u);
        EXPECT_TRUE(FindOps(*opt.imported.program, "pd_op.concat").empty())
            << "mismatched scales must not be packed via an axis-0 Concat";
        EXPECT_TRUE(FindOps(*opt.imported.program, "pd_op.split").empty());
        EXPECT_TRUE(FindOps(*opt.imported.program, "pd_op.slice").empty());
    }
}

}  // namespace spacemit::optimizer_test
