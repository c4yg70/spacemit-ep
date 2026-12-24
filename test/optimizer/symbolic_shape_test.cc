// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <cstdint>
#include <string>
#include <variant>
#include <vector>

#include "optimizer_test_utils.h"
#include "paddle/cinn/hlir/dialect/operator/ir/cinn_op.h"
#include "paddle/cinn/hlir/dialect/operator/ir/op_dialect.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/group_merge/simplify_dim_expr_pass.h"
#include "paddle/cinn/ir/ir.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infer_rule.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/attention_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/attention_precision_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/remove_redundant_transpose_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/shape_inference_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/shape_reshape_fold_pass.h"
#include "paddle/frontend/passes_infer_shape.h"
#include "paddle/pir/include/dialect/shape/transforms/shape_optimization_pass.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"

namespace spacemit::optimizer_test {
namespace {

namespace fe = ::cinn::tile_compiler;

void SetDimParams(framework::SpineGraph &                                 graph,
                  const char *                                            name,
                  const std::vector<std::variant<int64_t, std::string>> & dims) {
    auto * tensor = graph.GetSpineTensor(name);
    ASSERT_NE(tensor, nullptr);
    ONNX_NAMESPACE::TypeProto type;
    auto *                    tt = type.mutable_tensor_type();
    tt->set_elem_type(ONNX_NAMESPACE::TensorProto::FLOAT);
    auto * shape = tt->mutable_shape();
    for (const auto & d : dims) {
        auto * dim = shape->add_dim();
        std::holds_alternative<int64_t>(d) ? dim->set_dim_value(std::get<int64_t>(d)) :
                                             dim->set_dim_param(std::get<std::string>(d));
    }
    tensor->SetDeclaredType(std::move(type));
}

struct ShapeProgram {
    using Dims                     = std::vector<int64_t>;
    pir::IrContext *           ctx = pir::IrContext::Instance();
    fe::SpineGraphImportResult graph;
    pir::Builder               builder{ ctx };

    ShapeProgram() {
        paddle::dialect::RegisterOperatorDialect();
        graph.program = std::make_unique<pir::Program>(ctx);
        builder.SetInsertionPointToBlockEnd(graph.program->block());
    }

    pir::Value Input(const Dims & dims) {
        auto x = graph.program->block()->AddArg(pir::MakeTensorType(ctx, builder.float32_type(), dims));
        graph.inputs.push_back(x);
        return x;
    }

    pir::Value Literal(int64_t v) {
        return paddle::dialect::BuildAssignValue(builder, phi::Scalar(v), { 1 }, pir::Int64Type::get(ctx));
    }

    pir::ArrayAttribute Array(const Dims & dims) {
        std::vector<pir::Attribute> attrs;
        for (auto d : dims) {
            attrs.push_back(builder.int64_attr(d));
        }
        return pir::ArrayAttribute::get(ctx, attrs);
    }

    pir::Value Emit(const char *                    name,
                    const std::vector<pir::Value> & in,
                    const Dims &                    dims,
                    pir::AttributeMap               attrs = {},
                    pir::Type                       dtype = {}) {
        if (!dtype) {
            dtype = pir::Int64Type::get(ctx);
        }
        return builder.Build(in, attrs, { pir::MakeTensorType(ctx, dtype, dims) }, ctx->GetRegisteredOpInfo(name))
            ->result(0);
    }

    pir::Operation * Fold(pir::Value in, pir::Value target, bool allow_zero = false) {
        graph.outputs = {
            Emit("pd_op.reshape", { in, target },
             { 1 },
             { { "allowzero", builder.bool_attr(allow_zero) } },
                 builder.float32_type())
        };
        RunPirPass(graph, pir::CreateShapeReshapeFoldPass());
        return graph.outputs.front().defining_op();
    }

    void Bind() { fe::RunPassesInferShape(graph, fe::ShapePhase::kBound); }
};

}  // namespace

TEST(OptimizerInferRule, EveryGeneratedOpHasAnExplicitRule) {
    namespace pd = paddle::dialect;
#define PD_OP_NAME(Op) pd::Op::name(),
    const char * names[] = { SPACEMIT_PD_OP_LIST(PD_OP_NAME) };
#undef PD_OP_NAME
    for (const auto * name : names) {
        SCOPED_TRACE(name);
        // A generated op with one input and no attributes must still have
        // its own entry instead of silently inheriting the fallback.
        EXPECT_EQ(pd::GetPdOpSchema(name).name, name);
        const auto * rule = pd::FindOpInferRule(name);
        ASSERT_NE(rule, nullptr);
        if (rule->build_policy != pd::BuildPolicy::kGeneric) {
            EXPECT_NE(rule->meta, nullptr);
        }
    }
    EXPECT_EQ(pd::FindOpInferRule("pd_op.unknown"), nullptr);
}

TEST(OptimizerInferRule, HandwrittenPoolsHaveBothInferenceCallbacks) {
    namespace pd = paddle::dialect;
    for (const auto * name : { pd::Pool1DAvgOp::name(), pd::Pool1DMaxOp::name(), pd::Pool2DAvgOp::name(),
                               pd::Pool2DMaxOp::name(), pd::Pool3DAvgOp::name(), pd::Pool3DMaxOp::name(),
                               pd::PoolNdGlobalAvgOp::name(), pd::PoolNdGlobalMaxOp::name() }) {
        SCOPED_TRACE(name);
        const auto * rule = pd::FindOpInferRule(name);
        ASSERT_NE(rule, nullptr);
        EXPECT_NE(rule->meta, nullptr);
        EXPECT_NE(rule->symbolic, nullptr);
    }

    ShapeProgram      p;
    const auto        x = p.Input({ 1, 2, 4, 6, 8 });
    pir::AttributeMap attrs{
        { "kernel_size", p.Array({ 2, 2, 2 }) },
        { "strides", p.Array({ 2, 2, 2 }) },
        { "paddings", p.Array({ 0, 0, 0, 0, 0, 0 }) },
        { "dilations", p.Array({ 1, 1, 1 }) },
        { "data_format", pir::StrAttribute::get(p.ctx, "NCDHW") }
    };
    const auto types = pd::Pool3DMaxOp::InferMeta({ x }, &attrs);
    ASSERT_EQ(types.size(), 1U);
    EXPECT_EQ(common::vectorize(types.front().cast<pir::DenseTensorType>().dims()),
              (ShapeProgram::Dims{ 1, 2, 2, 3, 4 }));
}

TEST(OptimizerInferRule, BuildPolicyIsIndependentOfTheInferenceFamily) {
    namespace pd = paddle::dialect;
    ShapeProgram p;
    const auto   x     = p.Input({ 2, 1 });
    const auto   y     = p.Input({ 1, 3 });
    const auto   add   = p.builder.Build<pd::AddOp>(x, y);
    const auto   mod   = p.builder.Build<pd::ModOp>(x, y);
    const auto   equal = p.builder.Build<pd::EqualOp>(x, y);

    // Inspect the builder's result before a shape pass can refine it.
    EXPECT_EQ(pir::ValueDims(add.out()), (ShapeProgram::Dims{ 2, 3 }));
    EXPECT_EQ(pir::ValueDims(mod.out()), (ShapeProgram::Dims{ 2, 1 }));
    EXPECT_EQ(pir::ValueDims(equal.out()), (ShapeProgram::Dims{ 2, 1 }));
    pir::InferSymbolicShapeContext sym;
    for (auto * op : { add.operation(), mod.operation(), equal.operation() }) {
        SCOPED_TRACE(op->name());
        const auto types = pd::InferMetaForOp(op->name(), op->operands_source(), op->attributes());
        ASSERT_EQ(types.size(), 1U);
        const auto type = types.front().cast<pir::DenseTensorType>();
        EXPECT_EQ(common::vectorize(type.dims()), (ShapeProgram::Dims{ 2, 3 }));
        EXPECT_EQ(type.dtype().isa<pir::BoolType>(), op == equal.operation());
        ASSERT_TRUE(pd::RunInferSymbolicShape(op, &sym));
        EXPECT_EQ(sym.GetShapeOrDataForValue(op->result(0)).shape(), (std::vector<symbol::DimExpr>{ 2, 3 }));
    }
    const pir::Type declared = pir::MakeTensorType(p.ctx, p.builder.float32_type(), { -1, 3 });
    EXPECT_EQ(p.builder.Build<pd::AddOp>(x, y, declared).out().type(), declared);
    EXPECT_TRUE(pd::InferMetaForOp("pd_op.add", { x }, {}).empty());
    EXPECT_EQ(p.builder.Build<pd::AddOp>(x).out().type(), x.type());

    const auto quant = p.builder.Build<pd::DynamicQuantizeLinearOp>(x);
    ASSERT_EQ(quant.num_results(), 3U);
    EXPECT_TRUE(pir::ValueDtype(quant.out()).isa<pir::UInt8Type>());
    EXPECT_TRUE(pir::ValueDims(quant.result(1)).empty());
    EXPECT_TRUE(pir::ValueDims(quant.result(2)).empty());
}

TEST(OptimizerInferRule, BuildResolvesViewsAndKeepsSplitAsOneVector) {
    namespace pd = paddle::dialect;
    ShapeProgram p;
    const auto   x    = p.Input({ 2, 3 });
    const auto   view = p.builder.Build<pd::ReshapeOp>(x, ShapeProgram::Dims{ 3, -1 });
    EXPECT_EQ(pir::ValueDims(view.out()), (ShapeProgram::Dims{ 3, 2 }));
    const auto split = p.builder.Build<pd::SplitOp>(x, ShapeProgram::Dims{ 1, 2 }, phi::Scalar(1));
    ASSERT_EQ(split.num_results(), 1U);
    ASSERT_TRUE(split.out().type().isa<pir::VectorType>());
    EXPECT_EQ(split.out().type().cast<pir::VectorType>().size(), 2U);
    EXPECT_EQ(p.builder.Build<pd::ExpandOp>(x, p.Literal(2)).out().type(), x.type());
}

TEST(OptimizerInferRule, SplitKeepsOneVectorEvenWhenMetaCanInferBothResults) {
    namespace pd = paddle::dialect;
    ShapeProgram           p;
    // The typed builder materializes sections as an operand, which makes
    // InferMeta return an empty list and masks a mistaken MetaFirst policy.
    pir::OperationArgument args(p.ctx, pd::SplitOp::name());
    args.AddInput(p.Input({ 2, 3 }));
    args.AddAttribute("sections", p.Array({ 1, 2 }));
    args.AddAttribute("axis", p.builder.int64_attr(1));
    ASSERT_EQ(pd::InferMetaForOp(pd::SplitOp::name(), args.inputs, args.attributes).size(), 2U);
    pd::AddPdOutputTypes(args);
    ASSERT_EQ(args.output_types.size(), 1U);
    ASSERT_TRUE(args.output_types.front().isa<pir::VectorType>());
    EXPECT_EQ(args.output_types.front().cast<pir::VectorType>().size(), 2U);
}

TEST(OptimizerOpSchema, PreservesInputCountsAndAttributeDefaults) {
    namespace pd = paddle::dialect;
    EXPECT_EQ(pd::GetPdRegularInputCount("pd_op.full"), 0U);
    EXPECT_EQ(pd::GetPdRegularInputCount("pd_op.concat"), 1U);
    EXPECT_EQ(pd::GetPdRegularInputCount("pd_op.lstm_recurrence"), 5U);
    EXPECT_TRUE(pd::GetPdAttributeSpecs("pd_op.lstm_recurrence").empty());
    EXPECT_EQ(pd::GetPdRegularInputCount("pd_op.add"), 8U);
    for (const auto * name : { "", "pd_op.ad", "pd_op.add_tail", "pd_op.expand", "cinn_op.arange" }) {
        SCOPED_TRACE(name);
        EXPECT_EQ(pd::GetPdRegularInputCount(name), 1U);
        EXPECT_TRUE(pd::GetPdAttributeSpecs(name).empty());
    }
    EXPECT_TRUE(cinn::dialect::GetCinnAttributeSpecs("pd_op.arange").empty());
    for (const auto * name : { "cinn_op.arange", "cinn_op.gather", "cinn_op.isclose", "cinn_op.uniform_random" }) {
        SCOPED_TRACE(name);
        const auto & schema = cinn::dialect::GetCinnOpSchema(name);
        EXPECT_EQ(schema.name, name);
        EXPECT_EQ(schema.regular_input_count, 1U);
    }
    const auto pd_attrs   = pd::GetPdAttributeSpecs("pd_op.arange");
    const auto cinn_attrs = cinn::dialect::GetCinnAttributeSpecs("cinn_op.arange");
    ASSERT_EQ(pd_attrs.size(), 4U);
    ASSERT_EQ(cinn_attrs.size(), 4U);
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_STREQ(pd_attrs[i].name, cinn_attrs[i].name);
        EXPECT_EQ(pd_attrs[i].kind, cinn_attrs[i].kind);
        EXPECT_EQ(pd_attrs[i].materialize_as_input, i < 3);
        EXPECT_FALSE(cinn_attrs[i].materialize_as_input);
    }
}

TEST(OptimizerOpSchema, BuildPreservesMutableInputsAndDialectSpecificAttributes) {
    namespace pd = paddle::dialect;
    ShapeProgram p;
    const auto   x       = p.Input({ 2, 3 });
    const auto   reshape = p.builder.Build<pd::ReshapeOp>(x, ShapeProgram::Dims{ 3, 2 });
    ASSERT_EQ(reshape.num_operands(), 2U);
    EXPECT_FALSE(reshape->HasAttribute("shape"));
    // Supplying an existing shape operand must advance past the mutable slot.
    const auto with_roles = p.builder.Build<pd::ReshapeOp>(
        x, reshape.operand_source(1),
        ShapeProgram::Dims{ static_cast<int64_t>(pd::AxisRole::kBatch), static_cast<int64_t>(pd::AxisRole::kChannel) });
    ASSERT_EQ(with_roles.num_operands(), 2U);
    EXPECT_EQ(with_roles.operand_source(1), reshape.operand_source(1));
    const auto roles = pd::GetReshapeResultRoles(with_roles.operation());
    ASSERT_TRUE(roles);
    EXPECT_EQ(*roles, (std::vector<pd::AxisRole>{ pd::AxisRole::kBatch, pd::AxisRole::kChannel }));

    const auto pad = p.builder.Build<pd::PadOp>(x, ShapeProgram::Dims{ 1, 0, 0, 1 }, phi::Scalar(2.f));
    EXPECT_EQ(pad.num_operands(), 1U);
    EXPECT_TRUE(pad->attribute("pad_value").isa<pd::ScalarAttribute>());
    p.ctx->GetOrRegisterDialect<cinn::dialect::OperatorDialect>();
    const auto cinn_view = p.builder.Build<cinn::dialect::ReshapeOp>(x, ShapeProgram::Dims{ 3, 2 });
    EXPECT_EQ(cinn_view.num_operands(), 1U);
    EXPECT_TRUE(cinn_view->HasAttribute("shape"));
    EXPECT_EQ(pir::ValueDims(cinn_view.result(0)), pir::ValueDims(reshape.out()));
}

TEST(OptimizerInferRule, DistinguishesMissingRulesFromInvalidOperands) {
    namespace pd = paddle::dialect;
    ShapeProgram                   p;
    const auto                     x = p.Input({ 2, 3 });
    pir::InferSymbolicShapeContext sym;
    const auto                     full = p.Emit("pd_op.full", {}, { 4 });
    EXPECT_TRUE(pd::InferMetaForOp("pd_op.full", {}, {}).empty());
    ASSERT_TRUE(pd::RunInferSymbolicShape(full.defining_op(), &sym));
    EXPECT_EQ(sym.GetShapeOrDataForValue(full).shape(), (std::vector<symbol::DimExpr>{ 4 }));

    const auto unsupported = p.Emit("pd_op.gather_nd", { x, p.Literal(0) }, { 3 });
    EXPECT_TRUE(pd::InferMetaForOp("pd_op.gather_nd", { x }, {}).empty());
    EXPECT_FALSE(pd::RunInferSymbolicShape(unsupported.defining_op(), &sym));
    EXPECT_FALSE(sym.HasShapeOrDataForValue(unsupported));
    EXPECT_TRUE(pd::InferMetaForOp("pd_op.unknown", {}, {}).empty());

    // LayerNorm must still validate its parameters even though its shape follows X.
    const auto invalid = p.Emit("pd_op.layer_norm", { x }, { 2, 3 }, {}, p.builder.float32_type());
    EXPECT_THROW(pd::InferMetaForOp("pd_op.layer_norm", { x }, {}), std::invalid_argument);
    EXPECT_THROW(pd::RunInferSymbolicShape(invalid.defining_op(), &sym), std::invalid_argument);
}

TEST(OptimizerInferRule, IntegerViewsPreserveDataSeparatelyFromShape) {
    ShapeProgram                   p;
    const auto                     literal  = p.Literal(7);
    const auto                     assigned = p.Emit("pd_op.assign", { literal }, { 1 });
    const auto                     cast     = p.Emit("pd_op.cast", { assigned }, { 1 }, {}, pir::Int32Type::get(p.ctx));
    const auto                     unary    = p.Emit("pd_op.bitwise_not", { literal }, { 1 });
    pir::InferSymbolicShapeContext sym;
    for (const auto & value : { literal, assigned, cast, unary }) {
        ASSERT_TRUE(paddle::dialect::RunInferSymbolicShape(value.defining_op(), &sym));
        const auto & fact = sym.GetShapeOrDataForValue(value);
        EXPECT_EQ(fact.shape(), (std::vector<symbol::DimExpr>{ 1 }));
        if (value == unary) {
            EXPECT_FALSE(fact.data());
        } else {
            ASSERT_TRUE(fact.data());
            EXPECT_EQ(*fact.data(), (std::vector<symbol::DimExpr>{ 7 }));
        }
    }
}

TEST(OptimizerSymbolicShape, SymbolIdentityAndOnnxDimParamCanonicalization) {
    for (const auto & name : { "S0", "S01", "S123456789012345678901234567890" }) {
        EXPECT_TRUE(cinn::ir::Var(name)->is_symbolic_constant) << name;
    }
    for (const auto & name : { "", "S", "s1", "S-1", "S1x", "S1\n", "oh", "wi", "ocb" }) {
        EXPECT_FALSE(cinn::ir::Var(name)->is_symbolic_constant) << name;
    }
    EXPECT_FALSE(cinn::ir::Var(std::string("S1\0", 3))->is_symbolic_constant);

    constexpr auto        dyn = core::kSpineDynamicDim;
    SpineGraphTestBuilder b("dim_param_canon");
    InitializerData       data;
    b.AddInput("x", { dyn, dyn, 8 }, core::dtype::kFloat32);
    b.AddInput("y", { dyn, 1, dyn }, core::dtype::kFloat32);
    b.AddInput("z", { dyn, dyn }, core::dtype::kFloat32);
    b.AddOutput("sum", { dyn, dyn, 8 }, core::dtype::kFloat32);
    b.AddOutput("sliced", { dyn, dyn, 8 }, core::dtype::kFloat32);
    AddI64Init(b, data, "s", { 1 });
    AddI64Init(b, data, "e", { 100 });
    AddI64Init(b, data, "a", { 1 });
    b.AddNode("add", "Add", { "x", "y" }, { "sum" }).SetSinceVersion(14);
    b.AddNode("slice", "Slice", { "sum", "s", "e", "a" }, { "sliced" }).SetSinceVersion(13);
    auto graph = b.Build();
    SetDimParams(*graph, "x", { std::string("batch"), std::string("time"), int64_t(8) });
    SetDimParams(*graph, "y", { std::string("batch"), int64_t(1), std::string("?") });
    SetDimParams(*graph, "z", { std::string("?"), std::string("time") });

    auto ir = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
    RunPirPass(ir, pir::CreateShapeOptimizationPass());
    auto &     an = pir::ShapeAnalysisManager::Instance().Get(ir.program.get());
    const auto xs = an.GetShapeOrDataForValue(ir.inputs[0]).shape();
    const auto ys = an.GetShapeOrDataForValue(ir.inputs[1]).shape();
    const auto zs = an.GetShapeOrDataForValue(ir.inputs[2]).shape();
    EXPECT_EQ(xs[0], ys[0]);
    EXPECT_EQ(xs[1], zs[1]);
    EXPECT_NE(ys[2], zs[0]);
    EXPECT_EQ(an.GetShapeOrDataForValue(ir.outputs[0]).shape()[0], xs[0]);
    EXPECT_NE(an.GetShapeOrDataForValue(ir.outputs[1]).shape()[1], xs[1]);
}

TEST(OptimizerSymbolicShape, ConvDynamicSpatialAndSamePaddingRebind) {
    {
        SpineGraphTestBuilder b("symbolic_conv_h");
        b.AddInput("x", { 1, core::kSpineDynamicDim, 32, 3 }, core::dtype::kFloat32);
        b.AddInitializer("w", { 16, 3, 3, 3 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, core::kSpineDynamicDim, 30, 16 }, core::dtype::kFloat32);
        auto & c = b.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        c.AddAttribute("kernel_shape", SpineDims{ 3, 3 });
        c.AddAttribute("strides", SpineDims{ 1, 1 });
        c.AddAttribute("pads", SpineDims{ 0, 0, 0, 0 });
        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        RunPirPass(ir, pir::CreateShapeOptimizationPass());
        const auto convs = FindOps(*ir.program, "pd_op.conv2d");
        ASSERT_EQ(convs.size(), 1u);
        auto & an = pir::ShapeAnalysisManager::Instance().Get(ir.program.get());
        auto   sh = an.GetShapeOrDataForValue(convs.front()->result(0)).shape();
        ASSERT_EQ(sh.size(), 4u);
        EXPECT_EQ(sh[0].dyn_cast<int64_t>(), 1);
        EXPECT_FALSE(sh[1].isa<int64_t>());
        EXPECT_EQ(sh[2].dyn_cast<int64_t>(), 30);
        EXPECT_EQ(sh[3].dyn_cast<int64_t>(), 16);
    }

    for (bool lower : { false, true }) {
        ShapeProgram      p;
        auto              x = p.Input({ 1, -1, 2 }), w = p.Input({ 3, 2, 3 }), packed = p.Input({ 1, 1, 8, 8 });
        pir::AttributeMap attrs{
            { "strides",           p.Array({ 2 })                                          },
            { "dilations",         p.Array({ 1 })                                          },
            { "data_format",       p.builder.str_attr("NWC")                               },
            { "paddings",          p.Array({ 0, 0 })                                       },
            { "padding_algorithm", p.builder.str_attr(lower ? "SAME_LOWER" : "SAME_UPPER") }
        };
        auto sem                      = p.Emit("pd_op.conv1d", { x, w }, { 1, 19, 3 }, attrs, p.builder.float32_type());
        attrs["logical_weight_shape"] = p.Array({ 3, 2, 3 });
        attrs["kernel_size"]          = p.Array({ 3 });
        attrs["output_channels"]      = p.builder.int64_attr(3);
        attrs["group"]                = p.builder.int64_attr(1);
        auto alg = p.Emit("pd_op.conv1d_im2col_mmt4d", { x, packed }, { 1, 19, 3 }, attrs, p.builder.float32_type());
        for (int64_t n : { 4, 5, 4 }) {
            x.set_type(pir::MakeTensorType(p.ctx, p.builder.float32_type(), { 1, n, 2 }));
            p.Bind();
            const ShapeProgram::Dims pads = n == 5 ? ShapeProgram::Dims{ 1, 1 } :
                                            lower  ? ShapeProgram::Dims{ 1, 0 } :
                                                     ShapeProgram::Dims{ 0, 1 };
            EXPECT_EQ(pir::IntArrayAttr(sem.defining_op(), "paddings"), pads);
            EXPECT_EQ(pir::IntArrayAttr(sem.defining_op(), "pads"), pads);
            EXPECT_EQ(pir::ValueDims(alg), (ShapeProgram::Dims{ 1, (n + 1) / 2, 3 }));
        }
        alg.defining_op()->set_attribute("output_channels", p.builder.int64_attr(4));
        EXPECT_THROW(p.Bind(), std::invalid_argument);
    }
}

TEST(OptimizerSymbolicShape, UnequalSplitPreservesYoloHeadReshape) {
    for (bool sections_operand : { false, true }) {
        SpineGraphTestBuilder b("yolo_split");
        b.AddInput("x", { 1, 144, 8400 }, core::dtype::kFloat16);
        b.AddTensor("boxes", { 1, 64, 8400 }, core::dtype::kFloat16);
        b.AddOutput("classes", { 1, 80, 8400 }, core::dtype::kFloat16);
        std::vector<std::string> in{ "x" };
        if (sections_operand) {
            b.AddInitializer("sections", { 2 }, core::dtype::kInt64);
            in.push_back("sections");
        }
        auto & sp = b.AddNode("split", "Split", in, { "boxes", "classes" });
        sp.AddAttribute("axis", 1);
        if (!sections_operand) {
            sp.AddAttribute("split", SpineDims{ 64, 80 });
        }
        b.AddOutput("dist", { 1, 4, 16, 8400 }, core::dtype::kFloat16);
        b.AddNode("reshape", "Reshape", { "boxes" }, { "dist" }).AddAttribute("shape", SpineDims{ 1, 4, 16, 8400 });
        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        RunPirPass(ir, pir::CreateShapeOptimizationPass());
        RunPirPass(ir, cinn::dialect::ir::CreateSimplifyDimExprPass());
        const auto splits   = FindOps(*ir.program, "pd_op.split");
        const auto reshapes = FindOps(*ir.program, "pd_op.reshape");
        ASSERT_EQ(splits.size(), 1u);
        ASSERT_EQ(reshapes.size(), 1u);
        auto * split = splits.front();
        auto & an    = pir::ShapeAnalysisManager::Instance().Get(ir.program.get());
        EXPECT_EQ(an.GetShapeOrDataForValue(split->result(0)).shape()[1].dyn_cast<int64_t>(), 64);
        EXPECT_EQ(an.GetShapeOrDataForValue(split->result(1)).shape()[1].dyn_cast<int64_t>(), 80);
        const auto sh = an.GetShapeOrDataForValue(reshapes.front()->result(0)).shape();
        EXPECT_EQ(sh[1].dyn_cast<int64_t>(), 4);
        EXPECT_EQ(sh[2].dyn_cast<int64_t>(), 16);
        EXPECT_EQ(sh[3].dyn_cast<int64_t>(), 8400);
    }
}

TEST(OptimizerSymbolicShape, BroadcastWhereMatmulConcatPoolAndResizeShapes) {
    constexpr auto        dyn = core::kSpineDynamicDim;
    SpineGraphTestBuilder b("symbolic_ops");
    InitializerData       data;
    b.AddInput("a", { dyn, dyn, 8 }, core::dtype::kFloat32);
    b.AddInput("bias", { 8 }, core::dtype::kFloat32);
    b.AddInput("w", { 8, 16 }, core::dtype::kFloat32);
    b.AddInput("cond", { dyn, 1, dyn }, core::dtype::kBool);
    b.AddInput("wx", { 2, 1 }, core::dtype::kFloat32);
    b.AddInput("wy", { 0 }, core::dtype::kFloat32);
    b.AddInput("img", { dyn, dyn, 16, 8 }, core::dtype::kFloat32);
    b.AddInput("img_s", { 1, 4, 4, 8 }, core::dtype::kFloat32);
    b.AddInitializer("rscales", { 4 }, core::dtype::kFloat32);
    data["rscales"] = Bytes<float>({ 1.f, 2.f, 2.f, 1.f });
    b.AddTensor("ab", { dyn, dyn, 8 }, core::dtype::kFloat32);
    b.AddTensor("mm", { dyn, dyn, 16 }, core::dtype::kFloat32);
    b.AddOutput("cat", { dyn, dyn, 24 }, core::dtype::kFloat32);
    b.AddOutput("wh", { dyn, 2, 0 }, core::dtype::kFloat32);
    b.AddOutput("pooled", { dyn, dyn, 8, 8 }, core::dtype::kFloat32);
    b.AddOutput("resized", { 1, 8, 8, 8 }, core::dtype::kFloat32);
    b.AddNode("add", "Add", { "a", "bias" }, { "ab" });
    b.AddNode("mm", "MatMul", { "ab", "w" }, { "mm" });
    b.AddNode("cat", "Concat", { "mm", "ab" }, { "cat" }).AddAttribute("axis", 2);
    b.AddNode("wh", "Where", { "cond", "wx", "wy" }, { "wh" }).SetSinceVersion(16);
    auto & pool = b.AddNode("pool", "AveragePool", { "img" }, { "pooled" });
    pool.AddAttribute("kernel_shape", SpineDims{ 3, 3 });
    pool.AddAttribute("strides", SpineDims{ 2, 2 });
    pool.AddAttribute("auto_pad", std::string("SAME_UPPER"));
    auto & rsz     = b.AddNode("rsz", "Resize", { "img_s", "", "rscales" }, { "resized" });
    rsz.OpDomain() = framework::kMSInternalNHWCDomain;
    rsz.AddAttribute("mode", std::string("nearest"));

    auto graph = b.Build();
    auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
    RunPirPass(ir, pir::CreateShapeOptimizationPass());
    auto &     an = pir::ShapeAnalysisManager::Instance().Get(ir.program.get());
    const auto as = an.GetShapeOrDataForValue(ir.inputs[0]).shape();
    const auto cs = an.GetShapeOrDataForValue(ir.outputs[0]).shape();
    const auto ws = an.GetShapeOrDataForValue(ir.outputs[1]).shape();
    const auto ps = an.GetShapeOrDataForValue(ir.outputs[2]).shape();
    const auto rs = an.GetShapeOrDataForValue(ir.outputs[3]).shape();
    EXPECT_EQ(cs[0], as[0]);
    EXPECT_EQ(cs[2].dyn_cast<int64_t>(), 24);
    EXPECT_EQ(ws[0], an.GetShapeOrDataForValue(ir.inputs[3]).shape()[0]);
    EXPECT_EQ(ws[1].dyn_cast<int64_t>(), 2);
    EXPECT_EQ(ws[2].dyn_cast<int64_t>(), 0);
    EXPECT_FALSE(ps[1].isa<int64_t>());
    EXPECT_EQ(ps[2].dyn_cast<int64_t>(), 8);
    EXPECT_EQ(rs[1].dyn_cast<int64_t>(), 8);
}

TEST(OptimizerSymbolicShape, ReshapeFoldGuardsAndAntiExponentialResidual) {
    // 1. Soundness guards: allowzero=true with [0, -1] and int64 overflow refuse to fold and throw on kBound.
    {
        ShapeProgram p;
        auto         tgt = p.Emit("pd_op.concat",
                                  {
                              p.Literal(0), p.Literal(-1)
        },
                                  { 2 }, { { "axis", p.builder.int64_attr(0) } });
        EXPECT_EQ(p.Fold(p.Input({ 2, 3 }), tgt, /*allow_zero=*/true)->num_operands(), 2u);
        EXPECT_THROW(p.Bind(), std::invalid_argument);
    }
    {
        ShapeProgram p;
        auto         tgt = p.Emit("pd_op.add", { p.Literal(INT64_MAX), p.Literal(1) }, { 1 });
        EXPECT_EQ(p.Fold(p.Input({ 1 }), tgt)->num_operands(), 2u);
        EXPECT_THROW(p.Bind(), std::invalid_argument);
    }

    // 2. 24-layer residual unproven-Reshape avoids exponential DimExpr blowup and binds concretely.
    {
        ShapeProgram p;
        auto         x = p.Input({ -1, -1, 768 }), mask = p.Input({ -1, -1, 768 });
        auto         i0 = p.Literal(0), m1 = p.Literal(-1), h = p.Literal(768);
        auto         cur = x;
        for (int i = 0; i < 24; ++i) {
            auto sh     = p.Emit("pd_op.shape64", { cur }, { 3 });
            auto b0     = p.Emit("pd_op.gather",
                                 {
                                 sh, i0
            },
                                 { 1 }, { { "axis", p.builder.int64_attr(0) } });
            auto tgt    = p.Emit("pd_op.concat",
                                 {
                                  b0, m1, h
            },
                                 { 3 }, { { "axis", p.builder.int64_attr(0) } });
            auto masked = p.Emit("pd_op.add", { cur, mask }, { -1, -1, 768 }, {}, p.builder.float32_type());
            auto resh =
                p.Emit("pd_op.reshape",
                       {
                           masked, tgt
            },
                       { -1, -1, 768 }, { { "allowzero", p.builder.bool_attr(false) } }, p.builder.float32_type());
            cur = p.Emit("pd_op.add", { cur, resh }, { -1, -1, 768 }, {}, p.builder.float32_type());
        }
        p.graph.outputs = { cur };
        RunPirPass(p.graph, pir::CreateShapeReshapeFoldPass());
        fe::RunPassesInferShape(p.graph, fe::ShapePhase::kPrepare);
        x.set_type(pir::MakeTensorType(p.ctx, p.builder.float32_type(), { 2, 16, 768 }));
        mask.set_type(pir::MakeTensorType(p.ctx, p.builder.float32_type(), { 2, 16, 768 }));
        p.Bind();
        EXPECT_EQ(pir::ValueDims(cur), (ShapeProgram::Dims{ 2, 16, 768 }));
    }
}

TEST(OptimizerSymbolicShape, DynamicAttentionAndLayerNormShapePropagation) {
    constexpr auto dyn = core::kSpineDynamicDim;
    for (bool cross : { false, true }) {
        SpineGraphTestBuilder b("dyn_attn_ln");
        InitializerData       data;
        b.AddInput("q_in", { dyn, dyn, 14, 64 }, core::dtype::kFloat32);
        b.AddInput("k_in", { dyn, dyn, 14, 64 }, core::dtype::kFloat32);
        b.AddInput("v_in", { dyn, dyn, 14, 64 }, core::dtype::kFloat32);
        b.AddInput("mask", { dyn, 1, dyn, dyn }, core::dtype::kFloat32);
        b.AddInput("gamma", { 64 }, core::dtype::kFloat32);
        b.AddInitializer("scale", {}, core::dtype::kFloat32);
        data["scale"] = Bytes<float>({ 0.125f });
        b.AddTensor("q", { dyn, 14, dyn, 64 }, core::dtype::kFloat32);
        b.AddTensor("kt", { dyn, 14, 64, dyn }, core::dtype::kFloat32);
        b.AddTensor("v", { dyn, 14, dyn, 64 }, core::dtype::kFloat32);
        for (const auto * n : { "qk", "sc", "mk", "pr" }) {
            b.AddTensor(n, { dyn, 14, dyn, dyn }, core::dtype::kFloat32);
        }
        b.AddTensor("ctx", { dyn, 14, dyn, 64 }, core::dtype::kFloat32);
        b.AddOutput("out", { dyn, 14, dyn, 64 }, core::dtype::kFloat32);
        b.AddNode("tq", "Transpose", { "q_in" }, { "q" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
        b.AddNode("tk", "Transpose", { "k_in" }, { "kt" }).AddAttribute("perm", SpineDims{ 0, 2, 3, 1 });
        b.AddNode("tv", "Transpose", { "v_in" }, { "v" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
        b.AddNode("qk_mm", "MatMul", { "q", "kt" }, { "qk" }).SetSinceVersion(13);
        b.AddNode("mul", "Mul", { "qk", "scale" }, { "sc" }).SetSinceVersion(14);
        b.AddNode("add", "Add", { "sc", "mask" }, { "mk" }).SetSinceVersion(14);
        auto & sm = b.AddNode("sm", "Softmax", { "mk" }, { "pr" });
        sm.AddAttribute("axis", 3);
        sm.SetSinceVersion(13);
        b.AddNode("pv_mm", "MatMul", { "pr", "v" }, { "ctx" }).SetSinceVersion(13);
        b.AddNode("ln", "LayerNormalization", { "ctx", "gamma" }, { "out" }).AddAttribute("axis", -1);

        auto              graph  = b.Build();
        const std::string kv_seq = cross ? "time_kv" : "time_q";
        SetDimParams(*graph, "q_in", { std::string("batch"), std::string("time_q"), int64_t(14), int64_t(64) });
        SetDimParams(*graph, "k_in", { std::string("batch"), kv_seq, int64_t(14), int64_t(64) });
        SetDimParams(*graph, "v_in", { std::string("batch"), kv_seq, int64_t(14), int64_t(64) });
        SetDimParams(*graph, "mask",
                     { std::string("batch"), int64_t(1), std::string("mask_q"), std::string("mask_k") });

        auto ir = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateShapeOptimizationPass());
        RunPirPass(ir, pir::CreateAttentionFusionPass());
        RunPirPass(ir, pir::CreateRemoveRedundantTransposePass());
        if (cross) {
            EXPECT_TRUE(FindOps(*ir.program, "pd_op.attention").empty());
            continue;
        }
        ASSERT_EQ(FindOps(*ir.program, "pd_op.attention").size(), 1u);
        RunPirPass(ir, pir::CreateAttentionPrecisionPass(/*cast_fp32_to_fp16=*/true));
        RunPirPass(ir, pir::CreateShapeOptimizationPass());
        auto * attn = FindOps(*ir.program, "pd_op.attention").front();
        EXPECT_TRUE(pir::ValueDtype(attn->result(0)).isa<pir::Float16Type>());
        auto * ctx = ir.program->module_op().ir_context();
        for (int i = 0; i < 3; ++i) {
            ir.inputs[i].set_type(pir::MakeTensorType(ctx, pir::Float32Type::get(ctx), { 1, 16, 14, 64 }));
        }
        ir.inputs[3].set_type(pir::MakeTensorType(ctx, pir::Float32Type::get(ctx), { 1, 1, 16, 16 }));
        RunPirPass(ir, pir::CreateShapeInferencePass());
        EXPECT_EQ(pir::ValueDims(attn->result(0)), (SpineDims{ 1, 14, 16, 64 }));
        EXPECT_EQ(pir::ValueDims(ir.outputs[0]), (SpineDims{ 1, 14, 16, 64 }));
    }
}

}  // namespace spacemit::optimizer_test
