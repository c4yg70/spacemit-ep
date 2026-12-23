// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "core/core.h"
#include "optimizer_test_utils.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/axis_role_analysis.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_group_cluster_pass.h"
#include "paddle/cinn/hlir/framework/spine_bufferization.h"
#include "paddle/fluid_meta/pir/transforms/general/shape_inference_pass.h"
#include "paddle/frontend/passes_infer_shape.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"

namespace spacemit::optimizer_test {
TEST(OptimizerPassOptions, AttentionCastDoesNotCrossMatrixTransposes) {
    namespace fe     = cinn::tile_compiler;
    const auto check = [](const SpineDims & input, const SpineDims & perm, const SpineDims & axes) {
        // Use the same head layout for all cases, including a trailing unit axis and
        // a complex permutation whose single-axis decomposition touches the last axis.
        const SpineDims       heads{ 2, 2, 32, 64 };
        const auto            f32 = core::dtype::kFloat32;
        SpineGraphTestBuilder b("matrix_transpose");
        b.AddInput("x", input, f32);
        b.AddInput("k", heads, f32);
        b.AddInput("v", heads, f32);
        SpineDims transposed;
        for (auto axis : perm) {
            transposed.push_back(input[axis]);
        }
        b.AddTensor("t", transposed, f32);
        b.AddNode("t", "Transpose", { "x" }, { "t" }).AddAttribute("perm", perm);
        if (!axes.empty()) {
            b.AddTensor("q", heads, f32);
            b.AddNode("q", "Squeeze", { "t" }, { "q" }).AddAttribute("axes", axes);
        }
        b.AddTensor("ctx", heads, f32);
        b.AddNode("attention", "Attention", { axes.empty() ? "t" : "q", "k", "v" }, { "ctx" })
            .AddAttribute("q_num_heads", 2);
        b.AddOutput("y", { 2, 2, 64, 32 }, f32);
        b.AddNode("y", "Transpose", { "ctx" }, { "y" }).AddAttribute("perm", SpineDims{ 0, 1, 3, 2 });
        auto graph = b.Build();
        auto g     = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        fe::RunPassesFrontendCommon(g, fe::DefaultFrontendOptions(1));
        EXPECT_TRUE(HasValidSsaOrder(*g.program->block()));
        int count = 0;
        for (auto & op : *g.program->block()) {
            if (op.name() == "pd_op.transpose") {
                ++count;
                EXPECT_TRUE(pir::ValueDtype(op.result(0)).isa<pir::Float32Type>());
            }
        }
        EXPECT_EQ(count, 2);
        auto * out = g.outputs.at(0).defining_op();
        ASSERT_TRUE(out && out->name() == "pd_op.transpose");
        auto * cast = out->operand_source(0).defining_op();
        ASSERT_TRUE(cast && cast->name() == "pd_op.cast");
        EXPECT_TRUE(pir::ValueDtype(cast->operand_source(0)).isa<pir::Float16Type>());
    };
    check({ 2, 2, 64, 32 }, { 0, 1, 3, 2 }, {});
    check({ 2, 2, 64, 32, 1 }, { 0, 1, 3, 2, 4 }, { 4 });
    check({ 2, 32, 2, 1, 64 }, { 0, 3, 2, 1, 4 }, { 1 });
}

TEST(OptimizerPassOptions, AttentionCastMovementPreservesMasksAndOutputBindings) {
    namespace fe     = cinn::tile_compiler;
    const auto check = [](const fe::FrontendPassOptions & options, bool move, bool observe) {
        SpineGraphTestBuilder b("attention_layout");
        const auto            f32 = core::dtype::kFloat32;
        const SpineDims       heads{ 1, 2, 7, 3 };
        b.AddInput("x", { 7, 2, 3 }, f32);
        b.AddTensor("shared", { 2, 7, 3 }, f32);
        b.AddNode("shared", "Transpose", { "x" }, { "shared" }).AddAttribute("perm", SpineDims{ 1, 0, 2 });
        b.AddTensor("qk", heads, f32);
        b.AddNode("qk", "Unsqueeze", { "shared" }, { "qk" }).AddAttribute("axes", SpineDims{ 0 });
        b.AddInput("v", { 7, 2, 1, 3 }, f32);
        b.AddTensor("vt", { 2, 7, 1, 3 }, f32);
        b.AddNode("vt", "Transpose", { "v" }, { "vt" }).AddAttribute("perm", SpineDims{ 1, 0, 2, 3 });
        b.AddTensor("value", heads, f32);
        b.AddNode("value", "Reshape", { "vt" }, { "value" }).AddAttribute("shape", heads);
        b.AddInput("bias", { 7, 2, 7 }, f32);
        b.AddTensor("mask", { 2, 7, 7 }, f32);
        b.AddNode("mask", "Transpose", { "bias" }, { "mask" }).AddAttribute("perm", SpineDims{ 1, 0, 2 });
        if (observe) {
            b.AddOutput("context", heads, f32);
        } else {
            b.AddTensor("context", heads, f32);
        }
        b.AddNode("attn", "Attention", { "qk", "qk", "value", "mask" }, { "context" }).AddAttribute("q_num_heads", 2);
        b.AddTensor("squeezed", { 2, 7, 3 }, f32);
        b.AddNode("squeezed", "Squeeze", { "context" }, { "squeezed" }).AddAttribute("axes", SpineDims{ 0 });
        b.AddOutput("y", { 7, 2, 3 }, f32);
        b.AddNode("y", "Transpose", { "squeezed" }, { "y" }).AddAttribute("perm", SpineDims{ 1, 0, 2 });
        auto graph = b.Build();
        auto g     = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        fe::RunPassesFrontendCommon(g, options);
        EXPECT_TRUE(HasValidSsaOrder(*g.program->block()));
        size_t casts = 0, transposes = 0, half_transposes = 0;
        for (auto & op : *g.program->block()) {
            if (op.name() == "pd_op.cast") {
                ++casts;
            }
            if (op.name() == "pd_op.transpose") {
                ++transposes;
                if (pir::ValueDtype(op.result(0)).isa<pir::Float16Type>()) {
                    ++half_transposes;
                }
            }
            if (op.name() == "pd_op.attention") {
                EXPECT_EQ(op.operand_source(0), op.operand_source(1));
                if (options.fp32_attention_to_fp16) {
                    auto * mask = op.operand_source(3).defining_op();
                    ASSERT_TRUE(mask && mask->name() == "pd_op.cast");
                    auto * v = op.operand_source(2).defining_op();
                    ASSERT_TRUE(v);
                    EXPECT_EQ(v->name(), move ? "pd_op.reshape" : "pd_op.cast");
                }
            }
        }
        EXPECT_EQ(transposes, 4u);
        EXPECT_EQ(half_transposes, move ? (observe ? 1u : 2u) : 0u);
        EXPECT_EQ(casts, options.fp32_attention_to_fp16 ? 4u : 0u);
        ASSERT_EQ(g.outputs.size(), observe ? 2u : 1u);
        for (auto out : g.outputs) {
            EXPECT_TRUE(pir::ValueDtype(out).isa<pir::Float32Type>());
        }
        EXPECT_EQ(pir::ValueDims(g.outputs.back()), (SpineDims{ 7, 2, 3 }));
        EXPECT_EQ(g.outputs.back().defining_op()->name(), move && !observe ? "pd_op.cast" : "pd_op.transpose");
    };
    check(fe::DefaultFrontendOptions(1), true, false);
    check(fe::DefaultFrontendOptions(1), true, true);
    check(fe::TileFrontendOptions(1), false, false);
    check(fe::DefaultFrontendOptions(0), false, false);
}

TEST(OptimizerPassOptions, AttentionCastBeforeTransposeDominatesItsUse) {
    namespace fe = cinn::tile_compiler;
    const SpineDims       shape{ 1, 2, 2, 3 };
    SpineGraphTestBuilder b("shared_source_before_transpose");
    b.AddInput("x", shape, core::dtype::kFloat32);
    b.AddTensor("v", shape, core::dtype::kFloat32);
    b.AddNode("permute", "Transpose", { "x" }, { "v" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
    b.AddOutput("y", shape, core::dtype::kFloat32);
    b.AddNode("attention", "Attention", { "x", "x", "v" }, { "y" }).AddAttribute("q_num_heads", 2);
    auto graph = b.Build();
    auto g     = fe::SpineGraphImporter::ImportForAnalysis(*graph);
    fe::RunPassesFrontendCommon(g, fe::DefaultFrontendOptions(1));
    // Q and K can share the cast inserted just before Attention. V needs its input
    // before the earlier transpose, even though all three inputs originate at x.
    EXPECT_TRUE(HasValidSsaOrder(*g.program->block()));
    auto * restore = g.outputs.at(0).defining_op();
    ASSERT_TRUE(restore && restore->name() == "pd_op.cast");
    auto * attention = restore->operand_source(0).defining_op();
    ASSERT_TRUE(attention && attention->name() == "pd_op.attention");
    EXPECT_EQ(attention->operand_source(0), attention->operand_source(1));
    auto * v = attention->operand_source(2).defining_op();
    ASSERT_TRUE(v && v->name() == "pd_op.transpose");
    EXPECT_TRUE(pir::ValueDtype(v->operand_source(0)).isa<pir::Float16Type>());
}

TEST(OptimizerPassOptions, InitializerOrderAndReadDomains) {
    pir::TensorDataContext data;
    auto *                 ctx = pir::IrContext::Instance();
    pir::Program           program(ctx);
    auto &                 block = *program.block();
    const auto             type  = [&](pir::Type dtype, const std::vector<int64_t> & dims) {
        return pir::DenseTensorType::get(ctx, dtype, ::common::make_ddim(dims));
    };
    const auto scalar = type(pir::Int64Type::get(ctx), {});
    const auto v      = data.RegisterConstant(block, scalar, Bytes<int64_t>({ 9007199254740993LL }), "index");
    const auto empty  = data.RegisterConstant(block, type(pir::UInt8Type::get(ctx), { 2, 0, 3 }), {});
    EXPECT_EQ(data.Initializers(), (std::vector<pir::Value>{ v, empty }));
    EXPECT_EQ(data.SourceName(v), "index");
    EXPECT_TRUE(data.SourceName(empty).empty());
    ASSERT_TRUE(data.ReadAsDouble(empty).has_value());
    EXPECT_TRUE(data.ReadAsDouble(empty)->empty());
    std::vector<int64_t> integers;
    ASSERT_TRUE(data.ReadInt64(v, &integers));
    EXPECT_EQ(integers, (std::vector<int64_t>{ 9007199254740993LL }));
    EXPECT_THROW(data.RegisterConstant(block, scalar, { 1 }), std::invalid_argument);
    EXPECT_EQ(block.args().size(), 2U);
    EXPECT_EQ(data.Initializers().size(), 2U);
    auto input = block.AddArg(scalar);
    EXPECT_FALSE(data.ReadAsDouble(input));
    {
        auto outer = data.ScopeRuntimeData();
        outer.BindInt64(input, { 5 });
        EXPECT_THROW(
            {
                auto inner = data.ScopeRuntimeData();
                inner.BindInt64(input, { 8 });
                EXPECT_TRUE(inner.ReadInt64(input, &integers, 1));
                EXPECT_EQ(integers.front(), 8);
                throw std::runtime_error("abort inference");
            },
            std::runtime_error);
        ASSERT_TRUE(outer.ReadInt64(input, &integers, 1));
        EXPECT_EQ(integers.front(), 5);
        EXPECT_FALSE(data.IsInitializer(input));
        EXPECT_FALSE(data.Find(input));
    }
    EXPECT_FALSE(data.HasRuntimeData(input));
}

TEST(OptimizerPassOptions, OwnedSlicesOutliveTheirWritersAndDistinguishEmptyFromMissing) {
    pir::TensorDataContext data;
    auto *                 ctx = pir::IrContext::Instance();
    pir::Program           program(ctx);
    auto                   type = pir::DenseTensorType::get(ctx, pir::UInt8Type::get(ctx), common::make_ddim({ 4 }));
    pir::TensorDataContext::ConstantWriter writer(4);
    auto *                                 address = writer.data();
    std::memset(address, 9, 4);
    const auto arg = data.RegisterBuffer(*program.block(), type, std::move(writer).Finish());
    ASSERT_TRUE(data.Find(arg));
    EXPECT_EQ(data.Find(arg)->data(), address);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(address) % SPINE_CACHE_LINE, 0u);
    const auto saved = std::get<pir::TensorDataContext::OwnedSlice>(*data.LookupBuffer(arg));
    data.ReleasePayloads();
    EXPECT_FALSE(data.Find(arg));
    EXPECT_TRUE(data.IsInitializer(arg));
    EXPECT_EQ(saved.View()[3], 9);
    auto       empty = pir::DenseTensorType::get(ctx, pir::UInt8Type::get(ctx), common::make_ddim({ 0 }));
    const auto zero  = data.RegisterBuffer(*program.block(), empty, pir::TensorDataContext::ConstantWriter(0).Finish());
    ASSERT_TRUE(data.Find(zero));
    EXPECT_TRUE(data.Find(zero)->empty());
}

TEST(OptimizerPassOptions, ImportUsesGraphInitializersOnce) {
    SpineGraphTestBuilder builder("graph_payloads");
    builder.AddInput("x", { 2 }, core::dtype::kFloat32);
    builder.AddInput("bias", { 2 }, core::dtype::kFloat32);
    builder.AddInitializer("weight", { 2 }, core::dtype::kFloat32);
    builder.AddTensor("a", { 2 }, core::dtype::kFloat32);
    builder.AddOutput("out", { 2 }, core::dtype::kFloat32);
    builder.AddNode("add", "Add", { "x", "weight" }, { "a" });
    builder.AddNode("sub", "Sub", { "a", "weight" }, { "out" });
    auto graph = builder.Build();
    EXPECT_THROW(cinn::tile_compiler::SpineGraphImporter::Import(*graph), std::invalid_argument);
    for (auto name : { "bias", "weight" }) {
        auto proto = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        proto->set_name(name);
        proto->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
        proto->add_dims(2);
        proto->add_float_data(1.f);
        proto->add_float_data(2.f);
        graph->AddInitializerData(proto, proto->name() == "weight");
    }
    auto result = cinn::tile_compiler::SpineGraphImporter::Import(*graph);
    ASSERT_EQ(result.input_names, (std::vector<std::string>{ "x", "bias" }));
    EXPECT_FALSE(result.tensor_data.IsInitializer(result.inputs[1]));
    ASSERT_EQ(result.tensor_data.Initializers().size(), 1U);
    auto w = result.tensor_data.Initializers().front();
    EXPECT_EQ(result.tensor_data.SourceName(w), "weight");
    EXPECT_EQ(result.program->block()->front().operand_source(1), w);
    EXPECT_EQ(result.program->block()->back().operand_source(1), w);
    // Import must share the graph's immutable storage and keep it alive independently.
    ASSERT_TRUE(result.tensor_data.Find(w));
    EXPECT_EQ(result.tensor_data.Find(w)->data(),
              reinterpret_cast<const uint8_t *>(graph->GetInitializer("weight")->RawData().data()));
    graph->ReleaseCompileTimeInitializerData();
    EXPECT_EQ(result.tensor_data.Read(w), (std::vector<double>{ 1., 2. }));
}

TEST(OptimizerPassOptions, PrepareDefersUnknownRankUntilConcreteBinding) {
    namespace fe = cinn::tile_compiler;
    SpineGraphTestBuilder     builder("unranked_relu");
    ONNX_NAMESPACE::TypeProto type;
    type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    builder.AddInput("x", type);
    builder.AddOutput("y", type);
    builder.AddNode("relu", "Relu", { "x" }, { "y" });
    auto source = builder.Build();
    auto graph  = fe::SpineGraphImporter::Import(*source);
    auto output = graph.outputs[0];
    fe::RunPassesInferShape(graph, fe::ShapePhase::kPrepare);
    EXPECT_EQ(pir::AsTensorType(output).dims().size(), -1);
    EXPECT_ANY_THROW(fe::RunPassesInferShape(graph, fe::ShapePhase::kBound));
    auto * ctx = graph.program->module_op().ir_context();
    graph.inputs[0].set_type(pir::MakeTensorType(ctx, pir::Float32Type::get(ctx), { 2, 3 }));
    fe::RunPassesInferShape(graph, fe::ShapePhase::kBound);
    EXPECT_EQ(graph.outputs[0], output);
    EXPECT_EQ(pir::ValueDims(output), (SpineDims{ 2, 3 }));
}

TEST(OptimizerPassOptions, DeferredUnknownRankIsNotAnEmptyVector) {
    namespace fe = cinn::tile_compiler;
    SpineGraphTestBuilder     builder("unranked_reshape");
    ONNX_NAMESPACE::TypeProto type;
    type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    builder.AddInput("x", type);
    builder.AddInput("b", { 2 }, core::dtype::kFloat32);
    builder.AddInitializer("dims", { 1 }, core::dtype::kInt64);
    builder.AddInitializer("w", { 1 }, core::dtype::kFloat32);
    builder.AddTensor("flat", { -1 }, core::dtype::kFloat32);
    builder.AddOutput("out", type);
    builder.AddOutput("positive", type);
    builder.AddNode("reshape", "Reshape", { "x", "dims" }, { "flat" }).SetSinceVersion(14);
    builder.AddNode("add", "Add", { "flat", "b" }, { "out" });
    builder.AddNode("relu", "Relu", { "w" }, { "positive" });
    auto source = builder.Build();
    auto graph  = fe::SpineGraphImporter::ImportForAnalysis(
        *source, {
                     { "dims", Bytes<int64_t>({ 0 }) },
                     { "w",    Bytes<float>({ 3.f }) }
    });
    fe::RunPassesFrontendCommon(graph, fe::TileFrontendOptions(0));
    ASSERT_NE(graph.outputs[1].defining_op(), nullptr);
    auto * ctx = graph.program->module_op().ir_context();
    graph.inputs[0].set_type(pir::MakeTensorType(ctx, pir::Float32Type::get(ctx), { 2, 1 }));
    fe::RunPassesInferShape(graph, fe::ShapePhase::kBound);
    // The actual input must first reshape to [2]. Folding it as a no-op
    // would instead let Add broadcast [2,1] with [2] to [2,2].
    EXPECT_EQ(pir::ValueDims(graph.outputs[0]), (SpineDims{ 2 }));
    EXPECT_EQ(pir::ValueDims(graph.outputs[1]), (SpineDims{ 1 }));
}

TEST(OptimizerPassOptions, ImportPreservesScalarViewSemantics) {
    SpineGraphTestBuilder builder("scalar_views");
    builder.AddInput("one", { 1 }, core::dtype::kBool);
    builder.AddOutput("flag", {}, core::dtype::kBool);
    builder.AddOutput("shape", { 0 }, core::dtype::kInt64);
    builder.AddOutput("vector", { 1 }, core::dtype::kBool);
    builder.AddOutput("matrix", { 1, 1 }, core::dtype::kBool);
    builder.AddNode("drop", "Squeeze", { "one" }, { "flag" }).AddAttribute("axes", SpineDims{ 0 });
    builder.AddNode("rank", "Shape", { "flag" }, { "shape" });
    builder.AddNode("restore", "Unsqueeze", { "flag" }, { "vector" }).AddAttribute("axes", SpineDims{ 0 });
    builder.AddNode("flatten", "Flatten", { "flag" }, { "matrix" }).AddAttribute("axis", 0);
    auto graph    = builder.Build();
    auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    ASSERT_EQ(imported.outputs.size(), 4U);
    EXPECT_EQ(imported.outputs[0].defining_op()->name(), "pd_op.squeeze");
    EXPECT_EQ(imported.outputs[2].defining_op()->name(), "pd_op.unsqueeze");
    EXPECT_EQ(imported.outputs[3].defining_op()->name(), "pd_op.unsqueeze");
    EXPECT_TRUE(pir::ValueDims(imported.outputs[0]).empty());
    EXPECT_TRUE(pir::ValueDtype(imported.outputs[0]).isa<pir::BoolType>());
    cinn::tile_compiler::RunPassesInferShape(imported.program.get());
    EXPECT_TRUE(pir::ValueDims(imported.outputs[0]).empty());
    EXPECT_EQ(pir::ValueDims(imported.outputs[1]), (SpineDims{ 0 }));
    EXPECT_EQ(pir::ValueDims(imported.outputs[2]), (SpineDims{ 1 }));
    EXPECT_EQ(pir::ValueDims(imported.outputs[3]), (SpineDims{ 1, 1 }));

    graph->GetSpineNode(0)->Attributes().at("axes").set_ints(0, 1);
    EXPECT_ANY_THROW(cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph));
}

TEST(OptimizerPassOptions, ImportSeparatesBoolScalarStorageFromByteVector) {
    SpineGraphTestBuilder builder("scalar_storage");
    builder.AddInput("flag", {}, core::dtype::kBool);
    builder.AddInput("byte", { 1 }, core::dtype::kUInt8);
    builder.AddTensor("condition", { 1 }, core::dtype::kBool);
    builder.AddOutput("result", { 1 }, core::dtype::kBool);
    builder.AddNode("mask", "Cast", { "byte" }, { "condition" })
        .AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_BOOL));
    builder.AddNode("select", "And", { "condition", "flag" }, { "result" });
    auto graph    = builder.Build();
    auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    ASSERT_EQ(imported.input_names, (std::vector<std::string>{ "flag", "byte" }));
    const auto flag = imported.inputs.at(0);
    const auto byte = imported.inputs.at(1);
    EXPECT_TRUE(pir::ValueDtype(flag).isa<pir::BoolType>());
    EXPECT_TRUE(pir::ValueDtype(byte).isa<pir::UInt8Type>());
    EXPECT_EQ(cinn::tile_compiler::PirTypeToDType(pir::ValueDtype(flag)), core::dtype::kBool);
    EXPECT_EQ(cinn::tile_compiler::PirTypeToDType(pir::ValueDtype(byte)), core::dtype::kUInt8);
    cinn::tile_compiler::RunPassesFrontendCommon(imported);
    auto target = DefaultTestTarget();
    cinn::hlir::framework::RunPassesTargetSpecialization(imported, target);
    auto roles = cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
    cinn::dialect::ir::RunGroupCluster(imported.program.get(), imported.outputs, target, 1, roles);
    const auto plan = cinn::hlir::framework::RunSpineBufferization(
        *imported.program, imported.inputs, imported.constant_bindings.sources, imported.outputs, roles);
    const auto & scalar = plan.View(plan.ViewId(flag));
    EXPECT_TRUE(scalar.shape.empty());
    EXPECT_TRUE(scalar.strides_elements.empty());
    EXPECT_EQ(scalar.SpanBytes(), 1);
    ASSERT_EQ(scalar.tensor->shape.size(), 1U);
    EXPECT_EQ(scalar.tensor->shape[0].as_int64(), 1);
    EXPECT_EQ(plan.View(plan.ViewId(byte)).shape, (SpineDims{ 1 }));
}

TEST(OptimizerPassOptions, ImportGatherDistinguishesScalarAndUnitVectorIndices) {
    SpineGraphTestBuilder builder("gather_indices");
    builder.AddInput("x", { 2, 3 }, core::dtype::kBool);
    builder.AddInput("scalar", {}, core::dtype::kInt64);
    builder.AddInput("vector", { 1 }, core::dtype::kInt64);
    builder.AddOutput("a", { 3 }, core::dtype::kBool);
    builder.AddOutput("b", { 1, 3 }, core::dtype::kBool);
    builder.AddNode("select", "Gather", { "x", "scalar" }, { "a" });
    builder.AddNode("keep", "Gather", { "x", "vector" }, { "b" });
    auto graph    = builder.Build();
    auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    cinn::tile_compiler::RunPassesInferShape(imported.program.get());
    for (size_t i = 0; i < 2; ++i) {
        const auto result = imported.outputs.at(i);
        auto *     gather = result.defining_op();
        ASSERT_EQ(gather->name(), "pd_op.gather");
        EXPECT_EQ(gather->attribute<pir::BoolAttribute>("index_is_scalar").data(), i == 0);
        EXPECT_EQ(gather->operand_source(1), imported.inputs.at(i + 1));
        EXPECT_EQ(pir::ValueDims(result), i == 0 ? SpineDims{ 3 } : (SpineDims{ 1, 3 }));
    }
}

TEST(OptimizerPassOptions, ImportRejectsConflictingCastTargetAtSourceNode) {
    SpineGraphTestBuilder builder("cast_conflict");
    builder.AddInput("x", { 3 }, core::dtype::kInt32);
    builder.AddOutput("byte", { 3 }, core::dtype::kUInt8);
    builder.AddNode("cast_mask", "Cast", { "x" }, { "byte" })
        .AddAttribute("to", ONNX_NAMESPACE::TensorProto_DataType_BOOL);
    auto graph = builder.Build();
    try {
        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        FAIL() << "a BOOL target cannot override a UINT8 result";
    } catch (const std::invalid_argument & error) {
        EXPECT_NE(std::string(error.what()).find("cast_mask"), std::string::npos);
    }
}

TEST(OptimizerPassOptions, ImportPrefersTransformedDomainThenExplicitLayoutThenChannelsLast) {
    for (const bool conv : { false, true }) {
        for (const int mode : { 0, 1, 2 }) {
            SCOPED_TRACE(::testing::Message() << "conv=" << conv << ", mode=" << mode);
            SpineGraphTestBuilder builder("spatial_layout");
            const SpineDims       shape = mode == 1 ? SpineDims{ 1, 3, 4, 5 } : SpineDims{ 1, 4, 5, 3 };
            builder.AddInput("x", shape, core::dtype::kFloat32);
            builder.AddOutput("y", shape, core::dtype::kFloat32);
            std::vector<std::string> inputs{ "x" };
            if (conv) {
                builder.AddInput("w", { 3, 3, 1, 1 }, core::dtype::kFloat32);
                inputs.emplace_back("w");
            }
            auto & node = builder.AddNode("spatial", conv ? "Conv" : "MaxPool", inputs, { "y" });
            node.AddAttribute("kernel_shape", SpineDims{ 1, 1 });
            if (mode != 0) {
                node.AddAttribute("data_format", std::string("NCHW"));
            }
            if (mode == 2) {
                node.OpDomain() = framework::kMSInternalNHWCDomain;
            }
            auto   graph    = builder.Build();
            auto   imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
            auto * op       = imported.outputs.at(0).defining_op();
            EXPECT_EQ(op->attribute<pir::StrAttribute>("data_format").AsString(), mode == 1 ? "NCHW" : "NHWC");
        }
    }
}

TEST(OptimizerPassOptions, DynamicMatmulCanBeEnabledWithoutDefaultConsumer) {
    SpineGraphTestBuilder builder("frontend_dynamic_matmul_options");
    builder.AddInput("a", { 2, 3 }, core::dtype::kFloat32);
    builder.AddInitializer("b", { 3, 2 }, core::dtype::kInt8);
    builder.AddInitializer("scale", { 1 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 2 }, core::dtype::kFloat32);
    auto & node     = builder.AddNode("dynamic_matmul", "DynamicQuantizeMatMul", { "a", "b", "scale" }, { "y" });
    node.OpDomain() = "com.microsoft";
    node.SetSinceVersion(1);
    const InitializerData data{
        { "b",     Bytes<int8_t>({ 2, -1, 3, 4, 5, -6 }) },
        { "scale", Bytes<float>({ .125f })               }
    };
    auto graph = builder.Build();
    for (const bool enabled : { false, true }) {
        for (const bool real_matmul : { false, true }) {
            for (const bool dynamic_matmul : { false, true }) {
                SCOPED_TRACE(::testing::Message() << enabled << ":" << real_matmul << ":" << dynamic_matmul);
                auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
                cinn::tile_compiler::FrontendPassOptions options;
                options.qdq.fuse = enabled;
                if (real_matmul) {
                    options.qdq.bindings.insert(pir::QdqBinding::RealMatmul);
                }
                options.qdq.dynamic_matmul = dynamic_matmul;
                cinn::tile_compiler::RunPassesFrontendCommon(imported, options);

                auto * matmul = imported.outputs.front().defining_op();
                ASSERT_EQ(matmul->name(), "pd_op.matmul");
                const bool fused = enabled && dynamic_matmul;
                EXPECT_EQ(pir::ValueDtype(matmul->operand_source(0)).isa<pir::Int8Type>(), fused);
                EXPECT_TRUE(pir::ValueDtype(matmul->result(0)).isa<pir::Float32Type>());
                auto * activation = matmul->operand_source(0).defining_op();
                ASSERT_NE(activation, nullptr);
                EXPECT_EQ(activation->name(), fused ? "pd_op.dynamic_quantize_linear" : "pd_op.dequantize_linear");
                if (fused) {
                    EXPECT_EQ(matmul->operand_source(3), activation->result(1));
                    EXPECT_EQ(matmul->operand_source(4), activation->result(2));
                }
                EXPECT_TRUE(HasValidSsaOrder(*imported.program->block()));
            }
        }
    }
}

TEST(OptimizerPassOptions, BindingAnExistingDynamicEncodingDoesNotAuthorizeQuantizingFloatInput) {
    SpineGraphTestBuilder builder("matrix_weight_decode");
    builder.AddInput("x", { 2, 2 }, core::dtype::kFloat32);
    builder.AddInitializer("codes", { 2, 2 }, core::dtype::kInt8);
    builder.AddInitializer("scale", {}, core::dtype::kFloat32);
    builder.AddInitializer("zero", {}, core::dtype::kInt8);
    builder.AddTensor("weight", { 2, 2 }, core::dtype::kFloat32);
    builder.AddNode("decode", "DequantizeLinear", { "codes", "scale", "zero" }, { "weight" });
    builder.AddOutput("y", { 2, 2 }, core::dtype::kFloat32);
    builder.AddNode("dot", "MatMul", { "x", "weight" }, { "y" });
    const InitializerData data{
        { "codes", Bytes<int8_t>({ 1, 2, 3, 4 }) },
        { "scale", Bytes<float>({ .25f })        },
        { "zero",  Bytes<int8_t>({ 0 })          }
    };
    auto graph = builder.Build();
    for (const bool dynamic : { false, true }) {
        for (const auto & bindings :
             { std::set<pir::QdqBinding>{}, { pir::QdqBinding::RuntimeMatmul }, { pir::QdqBinding::RealMatmul } }) {
            SCOPED_TRACE(::testing::Message() << dynamic << ":" << ::testing::PrintToString(bindings));
            auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
            cinn::tile_compiler::FrontendPassOptions options;
            options.qdq.dynamic_matmul = dynamic;
            options.qdq.bindings       = bindings;
            cinn::tile_compiler::RunPassesFrontendCommon(imported, options);
            auto * dot = imported.outputs.front().defining_op();
            ASSERT_NE(dot, nullptr);
            ASSERT_EQ(dot->name(), "pd_op.matmul");
            if (dynamic && bindings.count(pir::QdqBinding::RealMatmul)) {
                auto * quantizer = dot->operand_source(0).defining_op();
                ASSERT_NE(quantizer, nullptr);
                EXPECT_EQ(quantizer->name(), "pd_op.dynamic_quantize_linear");
                EXPECT_EQ(dot->operand_source(3), quantizer->result(1));
                EXPECT_EQ(dot->operand_source(4), quantizer->result(2));
            } else {
                EXPECT_EQ(dot->operand_source(0), imported.inputs.front());
                EXPECT_EQ(dot->operand_source(1).defining_op()->name(), "pd_op.dequantize_linear");
            }
        }
    }
}

TEST(OptimizerPassOptions, ScaledIntegerLegalizationIsIndependentOfOrdinaryFusion) {
    using namespace core::dtype;
    SpineGraphTestBuilder builder("integer_matmul_policy");
    builder.AddInput("x", { 2, 3 }, kFloat32);
    builder.AddTensor("q", { 2, 3 }, kUInt8);
    builder.AddTensor("xs", {}, kFloat32);
    builder.AddTensor("xz", {}, kUInt8);
    builder.AddInitializer("w", { 3, 2 }, kInt8);
    builder.AddInitializer("ws", { 2 }, kFloat32);
    builder.AddTensor("acc", { 2, 2 }, kInt32);
    builder.AddTensor("real", { 2, 2 }, kFloat32);
    builder.AddTensor("scale", { 2 }, kFloat32);
    builder.AddOutput("y", { 2, 2 }, kFloat32);
    builder.AddNode("encode", "DynamicQuantizeLinear", { "x" }, { "q", "xs", "xz" });
    builder.AddNode("dot", "MatMulInteger", { "q", "w", "xz" }, { "acc" });
    builder.AddNode("cast", "Cast", { "acc" }, { "real" }).AddAttribute("to", 1);
    builder.AddNode("scale", "Mul", { "xs", "ws" }, { "scale" });
    builder.AddNode("rescale", "Mul", { "real", "scale" }, { "y" });
    const InitializerData data{
        { "w",  Bytes<int8_t>({ 2, -1, 3, 4, 5, -6 }) },
        { "ws", Bytes<float>({ .125f, .25f })         }
    };
    auto graph = builder.Build();
    for (const bool dynamic : { false, true }) {
        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        cinn::tile_compiler::FrontendPassOptions options;
        options.qdq.fuse           = false;
        options.qdq.dynamic_matmul = dynamic;
        options.qdq.bindings       = { pir::QdqBinding::RuntimeMatmul };
        cinn::tile_compiler::RunPassesFrontendCommon(imported, options);
        auto * result = imported.outputs.front().defining_op();
        ASSERT_NE(result, nullptr);
        ASSERT_EQ(result->name(), dynamic ? "pd_op.matmul" : "pd_op.multiply");
        if (dynamic) {
            auto * quantizer = result->operand_source(0).defining_op();
            ASSERT_NE(quantizer, nullptr);
            ASSERT_EQ(quantizer->name(), "pd_op.dynamic_quantize_linear");
            EXPECT_EQ(result->operand_source(3), quantizer->result(1));
            EXPECT_EQ(result->operand_source(4), quantizer->result(2));
        }
        EXPECT_TRUE(HasValidSsaOrder(*imported.program->block()));
    }
}

TEST(OptimizerPassOptions, SingleBindingKeepsOtherOutputsExplicitAcrossRepeatedRuns) {
    using namespace core::dtype;
    SpineGraphTestBuilder builder("independent_tail_bindings");
    builder.AddInput("x", { 2, 3 }, kInt8);
    builder.AddInitializer("s", {}, kFloat32);
    builder.AddInitializer("z", {}, kInt8);
    builder.AddTensor("decoded", { 2, 3 }, kFloat32);
    builder.AddTensor("mean", { 2, 1 }, kFloat32);
    builder.AddTensor("sigmoid", { 2, 3 }, kFloat32);
    builder.AddOutput("a", { 2, 1 }, kInt8);
    builder.AddOutput("b", { 2, 3 }, kInt8);
    builder.AddNode("decode", "DequantizeLinear", { "x", "s", "z" }, { "decoded" });
    builder.AddNode("mean", "ReduceMean", { "decoded" }, { "mean" }).AddAttribute("axes", SpineDims{ 1 });
    builder.AddNode("sigmoid", "Sigmoid", { "decoded" }, { "sigmoid" });
    builder.AddNode("qa", "QuantizeLinear", { "mean", "s", "z" }, { "a" });
    builder.AddNode("qb", "QuantizeLinear", { "sigmoid", "s", "z" }, { "b" });
    const InitializerData data{
        { "s", Bytes<float>({ .125f }) },
        { "z", Bytes<int8_t>({ -3 })   }
    };
    auto graph = builder.Build();
    for (const auto binding : { pir::QdqBinding::Reduction, pir::QdqBinding::ExtendedPointwise }) {
        SCOPED_TRACE(static_cast<int>(binding));
        auto imported        = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        auto options         = cinn::tile_compiler::TileFrontendOptions(0);
        options.qdq.bindings = { binding };
        cinn::tile_compiler::RunPassesFrontendCommon(imported, options);
        const bool reduction = binding == pir::QdqBinding::Reduction;
        const auto outputs   = imported.outputs;
        ASSERT_EQ(outputs.size(), 2u);
        EXPECT_EQ(outputs[0].defining_op()->name(), reduction ? "pd_op.mean" : "pd_op.quantize_linear");
        EXPECT_EQ(outputs[1].defining_op()->name(), reduction ? "pd_op.quantize_linear" : "pd_op.sigmoid");
        auto * fused = outputs[reduction ? 0 : 1].defining_op();
        ASSERT_EQ(fused->num_operands(), 5u);
        EXPECT_EQ(fused->operand_source(0), imported.inputs[0]);
        EXPECT_EQ(fused->operand_source(1), fused->operand_source(3));
        EXPECT_EQ(fused->operand_source(2), fused->operand_source(4));
        const auto         initializers = imported.tensor_data.Initializers();
        std::ostringstream before, after;
        imported.program->Print(before);
        cinn::tile_compiler::RunPassesFrontendCommon(imported, options);
        imported.program->Print(after);
        EXPECT_EQ(before.str(), after.str());
        EXPECT_EQ(imported.tensor_data.Initializers(), initializers);
        EXPECT_EQ(imported.outputs, outputs);
        EXPECT_TRUE(HasValidSsaOrder(*imported.program->block()));
    }
}

TEST(OptimizerPassOptions, FusionSwitchControlsSharedAndDefaultBinders) {
    for (const bool shared : { false, true }) {
        SpineGraphTestBuilder builder("frontend_qdq_fusion_options");
        builder.AddInput("x", { 2, 3 }, core::dtype::kInt8);
        builder.AddTensor("decoded", { 2, 3 }, core::dtype::kFloat32);
        builder.AddTensor("real", { 2, 3 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 2, 3 }, core::dtype::kInt8);
        builder.AddInitializer("scale", { 1 }, core::dtype::kFloat32);
        builder.AddInitializer("zero", { 1 }, core::dtype::kInt8);
        builder.AddNode("decode", "DequantizeLinear", { "x", "scale", "zero" }, { "decoded" });
        builder.AddNode(
            "compute", shared ? "Add" : "Sigmoid",
            shared ? std::vector<std::string>{ "decoded", "decoded" } : std::vector<std::string>{ "decoded" },
            { "real" });
        builder.AddNode("encode", "QuantizeLinear", { "real", "scale", "zero" }, { "y" });
        const InitializerData data{
            { "scale", Bytes<float>({ .125f }) },
            { "zero",  Bytes<int8_t>({ 0 })    }
        };
        auto graph = builder.Build();
        for (const bool enabled : { false, true }) {
            for (const bool pointwise : { false, true }) {
                SCOPED_TRACE(::testing::Message() << shared << ":" << enabled << ":" << pointwise);
                auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
                cinn::tile_compiler::FrontendPassOptions options;
                options.qdq.fuse = enabled;
                if (pointwise) {
                    options.qdq.bindings.insert(pir::QdqBinding::ExtendedPointwise);
                }
                // Dynamic binding alone must not admit Default pointwise consumers.
                options.qdq.dynamic_matmul = true;
                cinn::tile_compiler::RunPassesFrontendCommon(imported, options);
                const bool fused  = enabled && (shared || pointwise);
                auto *     result = imported.outputs.front().defining_op();
                ASSERT_NE(result, nullptr);
                ASSERT_EQ(result->name(), fused ? (shared ? "pd_op.add" : "pd_op.sigmoid") : "pd_op.quantize_linear");
                EXPECT_TRUE(pir::ValueDtype(imported.outputs.front()).isa<pir::Int8Type>());
                if (fused) {
                    EXPECT_EQ(result->operand_source(0), imported.inputs.front());
                } else {
                    auto * compute = result->operand_source(0).defining_op();
                    ASSERT_NE(compute, nullptr);
                    ASSERT_EQ(compute->name(), shared ? "pd_op.add" : "pd_op.sigmoid");
                    EXPECT_EQ(compute->operand_source(0).defining_op()->name(), "pd_op.dequantize_linear");
                }
                EXPECT_TRUE(HasValidSsaOrder(*imported.program->block()));
            }
        }
    }
}

TEST(OptimizerPassOptions, DefaultPropagationDoesNotBypassDisabledCleanupBinder) {
    SpineGraphTestBuilder builder("frontend_qdq_propagation_options");
    builder.AddInput("x", { 2, 3 }, core::dtype::kInt8);
    builder.AddTensor("decoded", { 2, 3 }, core::dtype::kFloat32);
    builder.AddTensor("real", { 2, 1 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 1 }, core::dtype::kInt8);
    builder.AddInitializer("xs", { 1 }, core::dtype::kFloat32);
    builder.AddInitializer("ys", { 1 }, core::dtype::kFloat32);
    builder.AddInitializer("zero", { 1 }, core::dtype::kInt8);
    builder.AddNode("decode", "DequantizeLinear", { "x", "xs", "zero" }, { "decoded" });
    builder.AddNode("reduce", "ReduceMax", { "decoded" }, { "real" }).AddAttribute("axes", SpineDims{ 1 });
    builder.AddNode("encode", "QuantizeLinear", { "real", "ys", "zero" }, { "y" });
    const InitializerData data{
        { "xs",   Bytes<float>({ .125f }) },
        { "ys",   Bytes<float>({ .25f })  },
        { "zero", Bytes<int8_t>({ 0 })    }
    };
    auto graph = builder.Build();
    for (const bool propagate : { false, true }) {
        for (const bool fuse : { false, true }) {
            SCOPED_TRACE(::testing::Message() << propagate << ":" << fuse);
            auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
            cinn::tile_compiler::FrontendPassOptions options;
            options.qdq.transport_max = propagate;
            options.qdq.fuse          = fuse;
            cinn::tile_compiler::RunPassesFrontendCommon(imported, options);
            auto * result = imported.outputs.front().defining_op();
            ASSERT_NE(result, nullptr);
            EXPECT_EQ(result->name(), propagate && fuse ? "pd_op.requantize_linear" : "pd_op.quantize_linear");
            size_t maxima = 0;
            for (auto & op : *imported.program->block()) {
                if (op.name() != "pd_op.max") {
                    continue;
                }
                ++maxima;
                EXPECT_EQ(pir::ValueDtype(op.result(0)).isa<pir::Int8Type>(), propagate);
                if (propagate) {
                    EXPECT_EQ(op.operand_source(0), imported.inputs.front());
                }
            }
            EXPECT_EQ(maxima, 1u);
            EXPECT_TRUE(HasValidSsaOrder(*imported.program->block()));
        }
    }
}

TEST(OptimizerPassOptions, DeferredInferencePreservesTypesUntilShapeBinding) {
    const SpineDims       symbolic{ core::kSpineDynamicDim, 3 };
    const SpineDims       pir_symbolic{ ::pir::ShapedTypeInterface::kDynamic, 3 };
    const SpineDims       concrete{ 2, 3 };
    SpineGraphTestBuilder builder("frontend_deferred_shape_options");
    builder.AddInput("x", symbolic, core::dtype::kFloat32);
    builder.AddTensor("identity", symbolic, core::dtype::kFloat32);
    builder.AddOutput("y", symbolic, core::dtype::kFloat32);
    builder.AddNode("identity", "Identity", { "x" }, { "identity" });
    builder.AddNode("relu", "Relu", { "identity" }, { "y" });
    auto graph = builder.Build();
    for (const bool infer_shapes : { false, true }) {
        SCOPED_TRACE(infer_shapes);
        auto imported = cinn::tile_compiler::SpineGraphImporter::Import(*graph);
        auto input    = imported.inputs.front();
        auto output   = imported.outputs.front();
        // Bind the input while the result still has the imported symbolic type.
        input.set_type(
            pir::MakeTensorType(imported.program->module_op().ir_context(), pir::ValueDtype(input), concrete));
        ASSERT_EQ(pir::ValueDims(output), pir_symbolic);
        cinn::tile_compiler::FrontendPassOptions options;
        if (!infer_shapes) {
            options.inference = cinn::tile_compiler::FrontendPassOptions::Inference::kDeferred;
        }
        cinn::tile_compiler::RunPassesFrontendCommon(imported, options);
        EXPECT_EQ(imported.outputs.front(), output);
        EXPECT_EQ(pir::ValueDims(output), infer_shapes ? concrete : pir_symbolic);
        ASSERT_EQ(output.defining_op()->name(), "pd_op.relu");
        EXPECT_EQ(output.defining_op()->operand_source(0), input);
        EXPECT_TRUE(HasValidSsaOrder(*imported.program->block()));
        if (!infer_shapes) {
            cinn::tile_compiler::RunPassesInferShape(imported.program.get());
            EXPECT_EQ(imported.outputs.front(), output);
            EXPECT_EQ(pir::ValueDims(output), concrete);
        }
    }
}

TEST(OptimizerPassOptions, FailedPrepareKeepsPublishedFacts) {
    namespace fe = cinn::tile_compiler;
    SpineGraphTestBuilder builder("prepare_retry");
    builder.AddInput("x", { 6 }, core::dtype::kFloat32);
    builder.AddInput("shape", { 2 }, core::dtype::kInt64);
    builder.AddOutput("result", { -1, -1 }, core::dtype::kFloat32);
    builder.AddNode("reshape", "Reshape", { "x", "shape" }, { "result" });
    auto       graph    = builder.Build();
    auto       imported = fe::SpineGraphImporter::Import(*graph);
    // Supply the constant after import to keep the target as an SSA operand.
    const auto target   = imported.tensor_data.RegisterConstant(
        *imported.program->block(), pir::AsTensorType(imported.inputs[1]), Bytes<int64_t>({ 2, 3 }));
    const auto result = imported.outputs.front();
    result.defining_op()->operand(1).set_source(target);
    fe::RunPassesInferShape(imported, fe::ShapePhase::kPrepare);
    auto & analysis = pir::ShapeAnalysisManager::Instance().Get(imported.program.get());
    imported.tensor_data.ReplaceConstant(target, Bytes<int64_t>({ 4, 2 }));
    // Reproduce the seed collected by the early fold before the failing prepare.
    pir::ShapeInputData inputs;
    auto                seeded = analysis.NewInferenceContext(*imported.program->block());
    pir::SeedShapeData(*imported.program->block(), *seeded, &imported.tensor_data, nullptr, &inputs);
    ASSERT_EQ(inputs.entries.size(), 1u);
    ASSERT_EQ(inputs.entries.front().data, (std::vector<symbol::DimExpr>{ 4, 2 }));
    EXPECT_THROW(fe::RunPassesInferShape(imported, inputs), std::invalid_argument);

    // A failed walk must not replace the last complete facts with its new target.
    const auto * old_target = analysis.TryGetShapeOrDataForValue(target);
    const auto * old_result = analysis.TryGetShapeOrDataForValue(result);
    ASSERT_NE(old_target, nullptr);
    ASSERT_NE(old_result, nullptr);
    ASSERT_TRUE(old_target->data());
    EXPECT_EQ(*old_target->data(), (std::vector<symbol::DimExpr>{ 2, 3 }));
    EXPECT_EQ(old_result->shape(), *old_target->data());
    imported.tensor_data.ReplaceConstant(target, Bytes<int64_t>({ 3, 2 }));
    fe::RunPassesInferShape(imported, fe::ShapePhase::kPrepare);
    EXPECT_EQ(pir::ValueDims(result), (SpineDims{ 3, 2 }));
}

TEST(OptimizerPassOptions, PrepareInputsAreLocalToOneFrontendRun) {
    pir::TensorDataContext data;
    auto *                 ctx = pir::IrContext::Instance();
    pir::Program           program(ctx);
    auto &                 block = *program.block();
    const auto             type  = [&](pir::Type dtype, const SpineDims & dims) {
        return pir::DenseTensorType::get(ctx, dtype, common::make_ddim(dims));
    };
    const auto    i64     = pir::Int64Type::get(ctx);
    const auto    scalar  = data.RegisterConstant(block, type(pir::Int32Type::get(ctx), {}), Bytes<int32_t>({ -1 }));
    const auto    empty   = data.RegisterConstant(block, type(i64, { 0 }), {});
    const int64_t large   = 9007199254740993LL;
    const auto    vector  = data.RegisterConstant(block, type(i64, { 64 }), Bytes<int64_t>(SpineDims(64, large)));
    const auto    over    = data.RegisterConstant(block, type(i64, { 65 }), Bytes<int64_t>(SpineDims(65, 1)));
    const auto    missing = block.AddArg(type(i64, { 1 }));
    data.DeclareInitializer(missing);
    const auto real    = data.RegisterF32(&block, {}, { 2.f });
    const auto input   = block.AddArg(type(i64, { 1 }));
    auto       runtime = data.ScopeRuntimeData();
    runtime.BindInt64(input, { 7 });

    auto &              analysis = pir::ShapeAnalysisManager::Instance().Get(&program);
    pir::ShapeInputData inputs;
    auto                first = analysis.NewInferenceContext(block);
    pir::SeedShapeData(block, *first, &data, nullptr, &inputs);
    // Only decoded inputs can cross the walk boundary, even with an open runtime scope.
    auto second = analysis.NewInferenceContext(block);
    ASSERT_TRUE(inputs.TryApply(block, *second, data));
    ASSERT_EQ(inputs.entries.size(), 3u);
    for (auto value : { scalar, empty, vector }) {
        const auto & entry = second->GetShapeOrDataForValue(value);
        ASSERT_TRUE(entry.data());
        EXPECT_EQ(entry, first->GetShapeOrDataForValue(value));
    }
    EXPECT_TRUE(second->GetShapeOrDataForValue(empty).data()->empty());
    EXPECT_EQ(second->GetShapeOrDataForValue(vector).data()->at(63).Get<int64_t>(), large);
    for (auto value : { over, missing, real, input }) {
        EXPECT_FALSE(second->GetShapeOrDataForValue(value).data());
    }

    // A new block argument invalidates the entire batch before writing the first entry.
    const auto added   = data.RegisterConstant(block, type(i64, { 1 }), Bytes<int64_t>({ 9 }));
    auto       changed = analysis.NewInferenceContext(block);
    EXPECT_FALSE(inputs.TryApply(block, *changed, data));
    EXPECT_FALSE(changed->GetShapeOrDataForValue(scalar).data());
    pir::SeedShapeData(block, *changed, &data, nullptr, &inputs);
    ASSERT_TRUE(changed->GetShapeOrDataForValue(added).data());
    EXPECT_EQ(changed->GetShapeOrDataForValue(added).data()->front().Get<int64_t>(), 9);

    data.ReplaceConstant(added, Bytes<int64_t>({ 12 }));
    data.ReleasePayload(vector);
    auto                next = analysis.NewInferenceContext(block);
    pir::ShapeInputData next_inputs;
    pir::SeedShapeData(block, *next, &data, nullptr, &next_inputs);
    ASSERT_TRUE(next->GetShapeOrDataForValue(added).data());
    EXPECT_EQ(next->GetShapeOrDataForValue(added).data()->front().Get<int64_t>(), 12);
    EXPECT_FALSE(next->GetShapeOrDataForValue(vector).data());
}

TEST(OptimizerPassOptions, PostStructureSeesNewBlockArguments) {
    namespace fe = cinn::tile_compiler;
    SpineGraphTestBuilder builder("post_structure_inputs");
    builder.AddInput("x", { 2 }, core::dtype::kFloat32);
    builder.AddInitializer("a", { 2 }, core::dtype::kFloat32);
    builder.AddInitializer("b", { 2 }, core::dtype::kFloat32);
    builder.AddTensor("sum", { 2 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2 }, core::dtype::kFloat32);
    builder.AddNode("fold", "Add", { "a", "b" }, { "sum" });
    builder.AddNode("live", "Add", { "x", "sum" }, { "y" });
    auto                  graph = builder.Build();
    const InitializerData data{
        { "a", Bytes<float>({ 1, 2 }) },
        { "b", Bytes<float>({ 3, 4 }) }
    };
    auto imported = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
    fe::RunPassesFrontendCommon(imported, fe::DefaultFrontendOptions(0));
    auto * live = imported.outputs.front().defining_op();
    ASSERT_NE(live, nullptr);
    ASSERT_EQ(live->name(), "pd_op.add");
    const auto folded = live->operand_source(1);
    ASSERT_TRUE(imported.tensor_data.IsInitializer(folded));
    EXPECT_EQ(imported.tensor_data.Read(folded), (std::vector<double>{ 4, 6 }));
    const auto & analysis = pir::ShapeAnalysisManager::Instance().Get(imported.program.get());
    const auto * fact     = analysis.TryGetShapeOrDataForValue(folded);
    ASSERT_NE(fact, nullptr);
    EXPECT_EQ(fact->shape(), (std::vector<symbol::DimExpr>{ 2 }));
}

TEST(OptimizerPassOptions, TensorDataContextUnifiesInitializersAndScopedRuntimeShapeValues) {
    SpineGraphTestBuilder builder("unified_tensor_data_context_dynamic_reshape");
    builder.AddInput("x", { 2, 12 }, core::dtype::kFloat32);
    builder.AddInput("runtime_shape", { 3 }, core::dtype::kInt64);
    builder.AddInitializer("const_suffix", { 1 }, core::dtype::kInt64);
    builder.AddTensor("r0", { -1, -1, -1 }, core::dtype::kFloat32);
    builder.AddTensor("shape_x", { 3 }, core::dtype::kInt64);
    builder.AddTensor("dim0", { 1 }, core::dtype::kInt64);
    builder.AddTensor("cat_shape", { 2 }, core::dtype::kInt64);
    builder.AddOutput("y", { -1, -1 }, core::dtype::kFloat32);

    builder.AddNode("reshape_runtime", "Reshape", { "x", "runtime_shape" }, { "r0" });
    builder.AddNode("shape_of_r0", "Shape", { "r0" }, { "shape_x" });
    builder.AddInitializer("idx0", { 1 }, core::dtype::kInt64);
    builder.AddNode("gather_d0", "Gather", { "shape_x", "idx0" }, { "dim0" }).AddAttribute("axis", 0);
    builder.AddNode("concat_shape", "Concat", { "dim0", "const_suffix" }, { "cat_shape" }).AddAttribute("axis", 0);
    builder.AddNode("reshape_mixed", "Reshape", { "r0", "cat_shape" }, { "y" });

    const InitializerData data{
        { "const_suffix", Bytes<int64_t>({ -1 }) },
        { "idx0",         Bytes<int64_t>({ 0 })  }
    };
    auto graph    = builder.Build();
    auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
    ASSERT_EQ(imported.inputs.size(), 2U);
    ASSERT_EQ(imported.tensor_data.Initializers().size(), 2U);

    const pir::Value runtime_shape = imported.inputs[1];
    const pir::Value const_suffix  = imported.tensor_data.Initializers()[0];
    const pir::Value output        = imported.outputs[0];

    std::vector<int64_t> values;
    EXPECT_TRUE(imported.tensor_data.IsInitializer(const_suffix));
    EXPECT_TRUE(imported.tensor_data.ReadInt64(const_suffix, &values, 64));
    EXPECT_EQ(values, (std::vector<int64_t>{ -1 }));
    EXPECT_FALSE(imported.tensor_data.IsInitializer(runtime_shape));
    EXPECT_FALSE(imported.tensor_data.HasRuntimeData(runtime_shape));
    EXPECT_FALSE(imported.tensor_data.ReadInt64(runtime_shape, &values));

    namespace fe     = cinn::tile_compiler;
    const auto check = [&](const SpineDims & shape, const SpineDims & expected) {
        auto scope = imported.tensor_data.ScopeRuntimeData();
        scope.BindInt64(runtime_shape, shape);
        EXPECT_TRUE(imported.tensor_data.HasRuntimeData(runtime_shape));
        EXPECT_FALSE(imported.tensor_data.IsInitializer(runtime_shape));
        EXPECT_FALSE(imported.tensor_data.Find(runtime_shape));
        EXPECT_THROW(fe::RunPassesInferShape(imported, fe::ShapePhase::kPrepare, &scope), std::invalid_argument);
        fe::RunPassesInferShape(imported, fe::ShapePhase::kBound, &scope);
        EXPECT_EQ(imported.outputs.front(), output);
        EXPECT_EQ(pir::ValueDims(output), expected);
        const auto & analysis = pir::ShapeAnalysisManager::Instance().Get(imported.program.get());
        for (auto value : { runtime_shape, output.defining_op()->operand_source(1) }) {
            auto * entry = analysis.TryGetShapeOrDataForValue(value);
            ASSERT_NE(entry, nullptr);
            EXPECT_FALSE(entry->data());
        }
        EXPECT_FALSE(output.defining_op()->HasAttribute("resolved_shape"));
    };
    check({ 3, 2, 4 }, { 3, 8 });
    check({ 4, 3, 2 }, { 4, 6 });
    check({ 3, 2, 4 }, { 3, 8 });
    EXPECT_FALSE(imported.tensor_data.HasRuntimeData(runtime_shape));
    EXPECT_THROW(fe::RunPassesInferShape(imported, fe::ShapePhase::kBound), std::invalid_argument);
    EXPECT_THROW(check({ 5, 2, 4 }, {}), std::invalid_argument);
    EXPECT_FALSE(imported.tensor_data.HasRuntimeData(runtime_shape));
    // A past successful binding cannot become the next preparation's proof.
    fe::RunPassesInferShape(imported, fe::ShapePhase::kPrepare);
    EXPECT_EQ(pir::ValueDims(output), (SpineDims{ -1, -1 }));
    check({ 4, 3, 2 }, { 4, 6 });
}
}  // namespace spacemit::optimizer_test
