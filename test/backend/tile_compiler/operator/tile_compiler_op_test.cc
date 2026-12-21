// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Single-operator lowering contracts. These assert what a graph LOWERS to --
// which operator the Tile backend claims, how caller-port edges are grouped,
// how the compile fan-out behaves, and what scratch it allocates -- rather
// than what it computes.
// Numerical behaviour belongs to the E2E suite.
//
// Every graph comes from test/common/spine_model_test_builder.h. Allocation and
// validation contracts use small lowered IR fixtures directly.

#include "paddle/common/conv_transpose_quantization.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backend/default/spine_default_capability.h"
#include "backend/tile_compiler/spine_tile_compiler_capability.h"
#include "paddle/cinn/backends/codegen_c_spine_ir.h"
#include "paddle/cinn/backends/kernel_abi.h"
#include "paddle/cinn/backends/spe_kernel_emitc_prologue.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_group_cluster_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_matmul_rows_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_op_specialization_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_prepack_hoist_pass.h"
#include "paddle/cinn/hlir/framework/operator_call.h"
#include "paddle/cinn/hlir/framework/spine_group_cost_model.h"
#include "paddle/cinn/hlir/framework/spine_group_lowering.h"
#include "paddle/cinn/hlir/framework/spine_loop_schedule_analysis.h"
#include "paddle/cinn/hlir/framework/spine_tile_geometry.h"
#include "paddle/cinn/hlir/framework/spmd_parallel_interface.h"
#include "paddle/cinn/hlir/framework/spmd_temp_buffer_analysis.h"
#include "paddle/cinn/hlir/framework/spmd_temp_buffer_interface.h"
#include "paddle/cinn/hlir/framework/target_capabilities.h"
#include "paddle/cinn/hlir/framework/tile_compiler.h"
#include "paddle/cinn/hlir/spe/loop_schedule_declare.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/cinn/ir/stmt_visitors.h"
#include "paddle/cinn/ir/tensor.h"
#include "paddle/cinn/ir/utils/ir_compare.h"
#include "paddle/cinn/ir/utils/ir_copy.h"
#include "paddle/cinn/ir/utils/ir_nodes_collector.h"
#include "paddle/cinn/ir/utils/stmt_converter.h"
#include "paddle/cinn/optim/replace_var_with_expr.h"
#include "paddle/cinn/optim/spmd_alloc_temp_buffers_pass.h"
#include "paddle/cinn/pass/pass_manager.h"
#include "paddle/cinn/utils/task_pool.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/common_subexpression_elimination_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/matmul_canonicalize_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/frontend/passes_frontend_common.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/pir/include/core/program.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_dialect.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_op.h"
#include "paddle/pir/include/pass/pass_manager.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_cxx.h"
#include "spine_graph_test_builder.h"
#include "spine_model_test_builder.h"

namespace onnxruntime::spacemit {
namespace {

namespace framework = ::cinn::hlir::framework;

framework::TileCompilerOption K3Option(uint32_t runtime_threads) {
    framework::TileCompilerOption option;
    option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
    option.num_threads = runtime_threads;
    return option;
}

TEST(TileCompilerGridSampleTest, BuilderDerivesSpatialExtentsFromGridForWholeOperator) {
    auto * ctx = ::pir::IrContext::Instance();
    ::paddle::dialect::RegisterOperatorDialect();
    ::pir::Program program(ctx);
    ::pir::Builder builder(ctx, program.block());
    const auto x    = program.block()->AddArg(::pir::MakeTensorType(ctx, ::pir::Float16Type::get(ctx), { 2, 4, 3, 5 }));
    const auto grid = program.block()->AddArg(::pir::MakeTensorType(ctx, ::pir::Float32Type::get(ctx), { 2, 1, 7, 2 }));
    const auto sample = builder.Build<::paddle::dialect::GridSampleOp>(x, grid);
    EXPECT_EQ(::pir::ValueDims(sample.result(0)), (::spacemit::core::SpineDims{ 2, 4, 1, 7 }));
    EXPECT_NO_THROW(::cinn::hlir::framework::ValidateWholeOperator(*sample.operation()));
}

TEST(TileCompilerConvTransposeTest, IntegerSafetyAccountsForDilationStridePhaseOverlap) {
    using ::common::conv_transpose::Int32AccumulationSafe;
    const ::spacemit::core::SpineDims shape{ 70000, 1, 1, 4 };
    const std::vector<int8_t>         weights(70000 * 4, 127);
    // One tap per phase fits; four overlapping taps do not. A full-kernel
    // bound would unnecessarily reject the non-overlapping native algorithm.
    EXPECT_TRUE(Int32AccumulationSafe(weights, shape, 1, { 1, 4 }, { 1, 1 }, 0));
    EXPECT_FALSE(Int32AccumulationSafe(weights, shape, 1, { 1, 1 }, { 1, 1 }, 0));
    EXPECT_FALSE(Int32AccumulationSafe(weights, shape, 1, { 1, 4 }, { 1, 2 }, 0));
    EXPECT_FALSE(Int32AccumulationSafe(weights, shape, 1, { 1, 4 }, { 1, 1 }, -128));
    EXPECT_FALSE(::common::conv_transpose::QuantizedScaleSafe({ 1e30 }, { 1e30 }, { 1e30 }));
    EXPECT_FALSE(::common::conv_transpose::QuantizedScaleSafe({ 1e-30 }, { 1e-30 }, { 1.0 }));
}

TEST(TileCompilerConvTransposeTest, IntegerScratchUsesFourByteColumnsAndOneBytePacking) {
    const auto scratch = ::cinn::hlir::spe::PlanConvTransposeScratch(16, 32, 16, 17, 8, 1, true, 4);
    EXPECT_EQ(scratch.packed_input_channels, 32);
    EXPECT_EQ(scratch.output_width, 128);
    EXPECT_EQ(scratch.lhs, 512);
    EXPECT_EQ(scratch.col, 2048);
    EXPECT_EQ(scratch.acc, 16384);
    EXPECT_EQ(scratch.rhs, 1024);
    EXPECT_EQ(scratch.pad, 64);
    EXPECT_EQ(scratch.Total(), 20032);
}

// IOHW has a per-group output channel axis. Packing must preserve each tap's
// independent channel tail; merging taps into N would corrupt grouped tails.
TEST(TileCompilerConvTransposeTest, SpecializationKeepsPerTapGroupedWeightAndFloatBias) {
    ::paddle::dialect::RegisterOperatorDialect();
    auto *         ctx = ::pir::IrContext::Instance();
    ::pir::Program program(ctx);
    const auto     arg = [&](const ::spacemit::core::SpineDims & shape) {
        return program.block()->AddArg(::pir::MakeTensorType(ctx, ::pir::Float16Type::get(ctx), shape));
    };
    const auto array = [&](std::vector<int64_t> values) {
        std::vector<::pir::Attribute> attrs;
        for (auto value : values) {
            attrs.push_back(::pir::Int64Attribute::get(ctx, value));
        }
        return ::pir::ArrayAttribute::get(ctx, attrs);
    };
    const auto output_type = ::pir::MakeTensorType(ctx, ::pir::Float16Type::get(ctx), { 1, 4, 9, 70 });
    auto *     generic     = ::pir::Operation::Create(
        {
            arg({ 1, 4, 6, 26 }
            ), arg({ 26, 35, 1, 4 }
            ), arg({ 70 }
            )
    },
        { { "data_format", ::pir::StrAttribute::get(ctx, "NHWC") },
                  { "strides", array({ 1, 1 }) },
                  { "dilations", array({ 1, 1 }) },
                  { "paddings", array({ 0, 0, 0, 0 }) },
                  { "output_padding", array({ 0, 0 }) },
                  { "groups", ::pir::Int64Attribute::get(ctx, 2) } },
        { output_type }, ctx->GetRegisteredOpInfo("pd_op.conv2d_transpose"));
    program.block()->push_back(generic);
    std::vector<::pir::Value> outputs{ generic->result(0) };
    ::pir::PassManager        manager(ctx);
    const auto                target = K3Option(4).target;
    auto                      pass   = ::cinn::dialect::ir::CreateOpSpecializationPass(target);
    ::pir::PirGraphContext    pass_graph{ outputs };
    pass_graph.Attach(*pass);
    manager.AddPass(std::move(pass));
    ASSERT_TRUE(manager.Run(&program));
    auto * specialized = outputs[0].defining_op();
    ASSERT_EQ(specialized->name(), "pd_op.conv2d_transpose_mmt4d");
    EXPECT_EQ(specialized->attribute("group").dyn_cast<::pir::Int64Attribute>().data(), 2);
    EXPECT_EQ(specialized->attribute("output_channels").dyn_cast<::pir::Int64Attribute>().data(), 70);
    EXPECT_TRUE(::pir::ValueDtype(specialized->operand_source(2)).isa<::pir::Float32Type>());
    auto * pack = specialized->operand_source(1).defining_op();
    ASSERT_NE(pack, nullptr);
    EXPECT_EQ(pack->name(), "pd_op.conv2d_transpose_mmt4d_pack_weight");
    const auto config =
        framework::DecideConvTransposeMmt4d(framework::MakeTargetCapabilities(target), ::pir::Float16Type::get(ctx));
    const auto &               tile = config.tile;
    const std::vector<int64_t> expected_shape{ 2,
                                               4,
                                               (35 + tile.nb - 1) / tile.nb,
                                               (13 + tile.kb - 1) / tile.kb,
                                               tile.perm_inner ? tile.kb : tile.nb,
                                               tile.perm_inner ? tile.nb : tile.kb };
    EXPECT_EQ(specialized->attribute<::pir::StrAttribute>("matrix_kernel").AsString(), config.matrix_kernel);
    EXPECT_EQ(::common::vectorize<int64_t>(pack->result(0).type().dyn_cast<::pir::DenseTensorType>().dims()),
              expected_shape);
}

TEST(TileCompilerConvTransposeTest, NativeLowerKeepsIntegerColumnsUntilOneFinalQuantization) {
    namespace spe = ::cinn::hlir::spe;
    namespace ir  = ::cinn::ir;
    ::paddle::dialect::RegisterOperatorDialect();
    auto *         context = ::pir::IrContext::Instance();
    ::pir::Program program(context);
    ::pir::Builder builder(context, program.block());
    const auto     argument = [&](::pir::Type dtype, ::spacemit::core::SpineDims shape) {
        return program.block()->AddArg(::pir::MakeTensorType(context, dtype, shape));
    };
    const auto                        i8  = ::pir::Int8Type::get(context);
    const auto                        i32 = ::pir::Int32Type::get(context);
    const auto                        f32 = ::pir::Float32Type::get(context);
    const ::spacemit::core::SpineDims output_shape{ 1, 1, 128, 70 };
    const auto                        op = builder.Build<::paddle::dialect::Conv2dTransposeMmt4dOp>(
        argument(i8, { 1, 1, 16, 34 }), argument(i8, { 2, 8, 2, 2, 32, 16 }), argument(f32, { 70 }), ::pir::Value{},
        ::pir::Value{}, output_shape, 16, 32, 16, false, std::vector<int64_t>{ 1, 8 },
        std::vector<int64_t>{ 0, 0, 0, 0 }, std::vector<int64_t>{ 1, 1 }, std::vector<int64_t>{ 1, 8 }, 2,
        "spe_mmt4d_quantize", true, argument(f32, { 35 }), argument(i32, { 32, 32 }), argument(i8, { 1 }),
        argument(i8, { 1 }));
    const auto decl = spe::DeclareConv2dTransposeMmt4dSchedule(
        op, 17, { ir::Expr(int64_t(1)), ir::Expr(int64_t(1)), ir::Expr(int64_t(128)), ir::Expr(int64_t(35)) },
        { 1, 1, 128, 35 }, 1);
    EXPECT_EQ(spe::EvaluateScratchFootprint(decl.problem, {}), 20032);
    EXPECT_TRUE(spe::SolveLoopScheduleScored(decl.problem, 20032).solved);
    EXPECT_FALSE(spe::SolveLoopScheduleScored(decl.problem, 20031).solved);
    framework::OperationTilePlan plan;
    plan.source_op    = op.operation();
    plan.output_shape = output_shape;
    plan.tile_axes    = {
        { 3, 70, 35, 2 }
    };
    plan.tile_count = plan.parallel_grid = 2;
    framework::WriteOperationTilePlan(op.operation(), plan);
    framework::LogicalShapeTable       shapes;
    std::vector<spe::TileStorageView>  views;
    std::vector<std::optional<size_t>> mapping;
    for (size_t slot = 0; slot < op.num_operands(); ++slot) {
        const auto value = op.operand_source(slot);
        if (!value) {
            mapping.emplace_back();
            continue;
        }
        const auto            type = value.type().cast<::pir::DenseTensorType>();
        const auto            dims = ::common::vectorize<int64_t>(type.dims());
        std::vector<ir::Expr> extent;
        for (auto d : dims) {
            extent.emplace_back(d);
        }
        const auto scalar = type.dtype().isa<::pir::Int8Type>()  ? ::cinn::common::I8() :
                            type.dtype().isa<::pir::Int32Type>() ? ::cinn::common::I32() :
                                                                   ::cinn::common::F32();
        mapping.emplace_back(views.size());
        views.push_back(spe::BindTileStorageView(
            spe::MakeTempTensor("native_ct_arg_" + std::to_string(slot), extent, scalar), spe::Residency::kDdr,
            framework::LogicalDomain(dims), std::vector<ir::Expr>(dims.size(), ir::Expr(int64_t(0))),
            framework::LogicalDomain(dims)));
        shapes[value] = dims;
    }
    shapes[op.result(0)] = output_shape;
    spe::TileOutput output;
    output.storage = spe::BindTileStorageView(
        spe::MakeTempTensor(
            "native_ct_out",
            { ir::Expr(int64_t(1)), ir::Expr(int64_t(1)), ir::Expr(int64_t(128)), ir::Expr(int64_t(77)) },
            ::cinn::common::I8()),
        spe::Residency::kDdr, framework::LogicalDomain(output_shape), std::vector<ir::Expr>(4, ir::Expr(int64_t(0))),
        framework::LogicalDomain(output_shape));
    output.iteration_region         = output.storage.logical_domain;
    output.iteration_region.axes[3] = { ir::Expr(int64_t(35)), ir::Expr(int64_t(35)) };
    output.defined_region = output.storage.available_region = output.iteration_region;
    const auto access =
        framework::GetSpmdParallelInterface("conv2d_transpose_mmt4d")->DescribeTileAccess(*op.operation(), shapes);
    auto invocation = spe::MakeOpTileInvocation(op.operation(), mapping, views, { output }, access);
    spe::VerifyInvocationCoverage(&invocation, {}, {});
    spe::TileLoweringContext ctx;
    ctx.schedule_budget = 20032;
    const auto body     = spe::LowerConv2dTransposeMmt4d(invocation, ctx);
    const auto calls =
        ir::ir_utils::CollectIRNodes(body, [](const ir::Expr * e) { return e->As<ir::Call>() != nullptr; });
    size_t matrices = 0, accumulates = 0, finalizes = 0;
    for (const auto & expression : calls) {
        const auto * call = expression.As<ir::Call>();
        if (call->name == "spe_mmt4d_quantize") {
            ++matrices;
            EXPECT_EQ(std::get<std::string>(call->attrs.at("spe.out_dtype")), "int32_t");
            EXPECT_EQ(std::get<int>(call->attrs.at("spe.epilogue_type")), int(::paddle::dialect::SpineEpilogue::kNone));
            EXPECT_EQ(call->read_args[8].As<ir::Call>()->read_args[1].as_int64(), 128);
        } else if (call->name == "spe_col2im_2d_nc") {
            ++accumulates;
            EXPECT_EQ(std::get<std::string>(call->attrs.at("spe.dtype")), "int32_t");
            EXPECT_EQ(std::get<std::string>(call->attrs.at("spe.out_dtype")), "int32_t");
            EXPECT_EQ(call->read_args[0].as_tensor()->type(), ::cinn::common::I32());
            EXPECT_EQ(call->read_args[1].as_tensor()->type(), ::cinn::common::I32());
        } else if (call->name == "spe_conv2d_transpose_finalize_quantize") {
            ++finalizes;
            ASSERT_EQ(call->read_args.size(), 9U);
            EXPECT_EQ(call->read_args[6].As<ir::Call>()->read_args[1].as_int64(), 77);
        }
    }
    EXPECT_EQ(matrices, 1U);
    EXPECT_EQ(accumulates, 1U);
    EXPECT_EQ(finalizes, 1U);
}

// Every MV layout uses the same five-parameter ABI, including explicit false.
TEST(MvKernelAbiTest, EveryLayoutUsesExplicitPermutationTemplateArgument) {
    namespace abi      = ::cinn::backends;
    namespace ir       = ::cinn::ir;
    const auto * entry = abi::GetKernelAbi("spekernel_ext", "spe_mv");
    ASSERT_NE(entry, nullptr);
    EXPECT_EQ(entry->min_reads, 7U);
    EXPECT_EQ(entry->max_reads, 7U);

    struct Layout {
        const char * dtype;
        int          nb;
        int          kb;
        bool         perm_inner;
    };

    for (const auto & layout : {
             Layout{ "float",      1,  1, false },
             Layout{ "_spe_fp16_", 1,  1, false },
             Layout{ "_spe_fp16_", 32, 8, false },
             Layout{ "_spe_fp16_", 32, 8, true  },
             Layout{ "float",      16, 8, true  }
    }) {
        const auto [dtype, nb, kb, perm_inner] = layout;
        auto expression   = ::cinn::hlir::spe::MakeSpeCall("spe_mv", std::vector<ir::Expr>(7, ir::Expr(int64_t(0))),
                                                           {
        },
                                                           { { "spe.name_space", std::string("spekernel_ext") },
                                                             { "spe.dtype", std::string(dtype) },
                                                             { "spe.nb", nb },
                                                             { "spe.kb", kb },
                                                             { "spe.epilogue_type", int(EPILOGUE_TYPE_NONE) },
                                                             { "spe.perm_inner", int(perm_inner) } });
        const auto * call = expression.As<ir::Call>();
        EXPECT_EQ(entry->template_maker(call), std::string(dtype) + ", " + std::to_string(nb) + ", " +
                                                   std::to_string(kb) + ", EPILOGUE_TYPE_NONE, " +
                                                   (perm_inner ? "true" : "false"));
        EXPECT_EQ(entry->selector(0, call).arch, abi::SpeKernelArch::kScalar);
    }
}

TEST(ConvTransposeKernelAbiTest, Col2imDispatchAndEmissionUseBothTypes) {
    namespace abi = ::cinn::backends;
    namespace ir  = ::cinn::ir;
    namespace spe = ::cinn::hlir::spe;
    for (bool fixed : { false, true }) {
        const std::string name  = fixed ? "spe_col2im_2d_nc" : "spe_col2im_2d_nc_common";
        const auto *      entry = abi::GetKernelAbi("spekernel_ext", name);
        ASSERT_NE(entry, nullptr);
        EXPECT_EQ(entry->min_reads, fixed ? 14U : 20U);
        EXPECT_EQ(entry->max_reads, entry->min_reads);
        for (const auto & types : std::vector<std::pair<std::string, std::string>>{
                 { "_spe_fp16_", "_spe_fp16_" },
                 { "_spe_fp16_", "float"      },
                 { "float",      "float"      },
                 { "int32_t",    "int32_t"    },
                 { "float",      "_spe_fp16_" },
                 { "int8_t",     "int32_t"    }
        }) {
            SCOPED_TRACE(name + "<" + types.first + "," + types.second + ">");
            const auto   expr = spe::MakeSpeCall(name, std::vector<ir::Expr>(entry->min_reads, ir::Expr(int64_t(0))),
                                                 {
            },
                                                 { { "spe.name_space", std::string("spekernel_ext") },
                                                   { "spe.dtype", types.first },
                                                   { "spe.out_dtype", types.second },
                                                   { "spe.kh", 1 },
                                                   { "spe.kw", 4 },
                                                   { "spe.sh", 1 },
                                                   { "spe.sw", 1 } });
            const auto * call = expr.As<ir::Call>();
            EXPECT_EQ(entry->template_maker(call), types.first + ", " + types.second + (fixed ? ", 1, 4, 1, 1" : ""));
            const bool supported = !(types.first == "float" && types.second == "_spe_fp16_") && types.first != "int8_t";
            if (supported) {
                EXPECT_NO_THROW(entry->selector(0, call));
            } else {
                EXPECT_THROW(entry->selector(0, call), std::invalid_argument);
            }
        }
    }
}

struct ConvTransposeScheduleFixture {
    ::pir::Program                            program{ ::pir::IrContext::Instance() };
    ::paddle::dialect::Conv2dTransposeMmt4dOp op;
    const ::spacemit::core::SpineDims         input_shape{ 1, 3, 5, 18 };
    ::spacemit::core::SpineDims               output_shape;
    ::spacemit::core::SpineDims               packed_shape;

    bool half{ false };

    ConvTransposeScheduleFixture(int64_t     kh     = 8,
                                 int64_t     kw     = 8,
                                 int64_t     sh     = 8,
                                 int64_t     sw     = 8,
                                 std::string matrix = "spe_mmt4d_transb") :
        half(matrix == "spe_mmt4d") {
        ::paddle::dialect::RegisterOperatorDialect();
        auto *         ctx = ::pir::IrContext::Instance();
        ::pir::Builder builder(ctx, program.block());
        const auto     arg = [&](const ::spacemit::core::SpineDims & shape, bool bias = false) {
            return program.block()->AddArg(::pir::MakeTensorType(
                ctx,
                half && !bias ? ::pir::Type(::pir::Float16Type::get(ctx)) : ::pir::Type(::pir::Float32Type::get(ctx)),
                shape));
        };
        output_shape = { 1, 2 * sh + kh, 4 * sw + kw, 70 };
        packed_shape =
            half ? std::vector<int64_t>{ 2, kh * kw, 2, 2, 32, 8 } : std::vector<int64_t>{ 2, kh * kw, 2, 2, 8, 32 };
        const auto tile = half ? framework::InnerTile{ 16, 32, 8, false } : framework::ConvTransposeMmt4dConfig{}.tile;
        op              = builder.Build<::paddle::dialect::Conv2dTransposeMmt4dOp>(
            arg(input_shape), arg(packed_shape), arg({ 70 }, true), ::pir::Value{}, ::pir::Value{}, output_shape,
            tile.mb, tile.nb, tile.kb, tile.perm_inner, std::vector<int64_t>{ sh, sw },
            std::vector<int64_t>{ 0, 0, 0, 0 }, std::vector<int64_t>{ 1, 1 }, std::vector<int64_t>{ kh, kw }, 2, matrix,
            half);
    }

    framework::LogicalShapeTable Shapes() const {
        return {
            { op.operand_source(0), input_shape  },
            { op.operand_source(1), packed_shape },
            { op.operand_source(2), { 70 }       },
            { op.result(0),         output_shape }
        };
    }
};

TEST(TileCompilerConvTransposeTest, PackUsesOnlyThePublicByteMemrefContract) {
    namespace abi = ::cinn::backends;
    ASSERT_NE(abi::GetKernelAbi("spekernel", "spe_pack"), nullptr);
    EXPECT_EQ(abi::GetKernelAbi("spekernel_ext", "spe_pack"), nullptr)
        << "packing belongs to the shared public matrix interface";
    EXPECT_EQ(abi::GetKernelAbi("spekernel_ext", "spe_mmt4d_pack_lhs"), nullptr);
}

TEST(TileCompilerConvTransposeTest, PublicMatrixLayoutFollowsDtypeAndTarget) {
    auto *     ctx = ::pir::IrContext::Instance();
    const auto f16 = framework::DecideConvTransposeMmt4d({}, ::pir::Float16Type::get(ctx));
    EXPECT_EQ(f16.matrix_kernel, "spe_mmt4d");
    EXPECT_EQ(f16.tile.mb, 16);
    EXPECT_EQ(f16.tile.nb, 32);
    EXPECT_EQ(f16.tile.kb, 8);
    EXPECT_FALSE(f16.tile.perm_inner);
    EXPECT_TRUE(f16.pack_pad_row);
    const auto f32 = framework::DecideConvTransposeMmt4d({}, ::pir::Float32Type::get(ctx));
    EXPECT_EQ(f32.matrix_kernel, "spe_mmt4d_transb");
    EXPECT_EQ(f32.tile.mb, 8);
    EXPECT_EQ(f32.tile.nb, 32);
    EXPECT_EQ(f32.tile.kb, 8);
    EXPECT_TRUE(f32.tile.perm_inner);
    EXPECT_FALSE(f32.pack_pad_row);

    framework::TargetCapabilities caps;
    caps.arch_info.fields.vector_info              = 32;
    caps.arch_info.fields.core_ext_info.fields.rvv = 1;
    caps.arch_info.fields.core_ext_info.fields.ime = 1;
    caps.kernel_capabilities                       = ::cinn::backends::kSpeKernelRvv | ::cinn::backends::kSpeKernelIme1;
    for (::pir::Type dtype : { ::pir::Type(::pir::Float16Type::get(ctx)), ::pir::Type(::pir::Float32Type::get(ctx)) }) {
        const auto narrow = framework::DecideConvTransposeMmt4d(caps, dtype);
        EXPECT_EQ((std::array<int64_t, 3>{ narrow.tile.mb, narrow.tile.nb, narrow.tile.kb }),
                  (std::array<int64_t, 3>{ 8, 16, 8 }));
        EXPECT_EQ(narrow.matrix_kernel, "spe_mmt4d_transb");
        EXPECT_TRUE(narrow.tile.perm_inner);
        EXPECT_FALSE(narrow.pack_pad_row);
    }
    const auto check_int8 = [&](std::array<int64_t, 3> expected) {
        const auto i8 = framework::DecideConvTransposeMmt4d(caps, ::pir::Int8Type::get(ctx));
        EXPECT_EQ((std::array<int64_t, 3>{ i8.tile.mb, i8.tile.nb, i8.tile.kb }), expected);
        EXPECT_EQ(i8.matrix_kernel, "spe_mmt4d_quantize");
        EXPECT_FALSE(i8.tile.perm_inner);
        EXPECT_FALSE(i8.tile.hp_epilogue);
        EXPECT_TRUE(i8.pack_pad_row);
    };
    check_int8({ 8, 16, 8 });
    caps.kernel_capabilities = 0;
    check_int8({ 16, 32, 16 });
    caps.arch_info.fields.vector_info              = 128;
    caps.arch_info.fields.core_ext_info.fields.ime = 2;
    caps.kernel_capabilities                       = ::cinn::backends::kSpeKernelIme2;
    check_int8({ 16, 32, 16 });

    EXPECT_EQ(::cinn::backends::GetKernelAbi("spekernel_ext", "spe_mmt4d_packed"), nullptr)
        << "ConvTranspose must not retain a private matrix ABI";
}

TEST(TileCompilerConvTransposeTest, Ime2PadDeclarationMatchesPhysicalAllocationAndTraffic) {
    namespace spe = ::cinn::hlir::spe;
    using ::cinn::ir::Expr;
    ::paddle::dialect::RegisterOperatorDialect();
    auto *         ctx = ::pir::IrContext::Instance();
    ::pir::Program program(ctx);
    ::pir::Builder builder(ctx, program.block());
    const auto     arg = [&](::spacemit::core::SpineDims dims) {
        return program.block()->AddArg(::pir::MakeTensorType(ctx, ::pir::Float16Type::get(ctx), dims));
    };
    const auto op = builder.Build<::paddle::dialect::Conv2dTransposeMmt4dOp>(
        arg({ 1, 1, 8, 1 }), arg({ 1, 1, 1, 1, 32, 8 }), ::pir::Value{}, ::pir::Value{}, ::pir::Value{},
        std::vector<int64_t>{ 1, 1, 8, 17 }, 16, 32, 8, false, std::vector<int64_t>{ 1, 1 },
        std::vector<int64_t>{ 0, 0, 0, 0 }, std::vector<int64_t>{ 1, 1 }, std::vector<int64_t>{ 1, 1 }, 1, "spe_mmt4d",
        true);
    const auto decl = spe::DeclareConv2dTransposeMmt4dSchedule(
        op, 1, { Expr(int64_t(1)), Expr(int64_t(1)), Expr(int64_t(8)), Expr(int64_t(17)) }, { 1, 1, 8, 17 }, 2);
    const auto expected = spe::PlanConvTransposeScratch(16, 32, 8, 1, 1, 2, true);
    ASSERT_EQ(decl.problem.footprints.size(), 5U);
    EXPECT_EQ(decl.pad_bytes, expected.pad);
    EXPECT_EQ(spe::EvaluateScratchFootprint(decl.problem, {}), expected.Total());
    EXPECT_TRUE(spe::SolveLoopScheduleScored(decl.problem, expected.Total()).solved);
    EXPECT_FALSE(spe::SolveLoopScheduleScored(decl.problem, expected.Total() - 1).solved);
    EXPECT_EQ(decl.problem.calls[0].write_numel.back(), expected.pad);
    auto caps                                      = framework::TargetCapabilities{};
    caps.arch_info.fields.vector_info              = 128;
    caps.arch_info.fields.core_ext_info.fields.rvv = 1;
    caps.arch_info.fields.core_ext_info.fields.ime = 2;
    caps.kernel_capabilities                       = 0;
    EXPECT_EQ(caps.ComputeFlopsPerSecond(*op.operation()), caps.per_core_flops_per_sec)
        << "a public family name does not imply an accelerated artifact";
    caps.kernel_capabilities = ::cinn::backends::kSpeKernelRvv | ::cinn::backends::kSpeKernelIme2;
    EXPECT_EQ(caps.ComputeFlopsPerSecond(*op.operation()), caps.per_core_fp16_matrix_flops_per_sec);
}

TEST(TileCompilerConvTransposeTest, ScheduleUsesProvidedTileDimensions) {
    namespace spe = ::cinn::hlir::spe;
    using ::cinn::ir::Expr;
    ::paddle::dialect::RegisterOperatorDialect();
    auto *         ctx = ::pir::IrContext::Instance();
    ::pir::Program program(ctx);
    ::pir::Builder builder(ctx, program.block());
    const auto     arg = [&](::spacemit::core::SpineDims dims) {
        return program.block()->AddArg(::pir::MakeTensorType(ctx, ::pir::Float16Type::get(ctx), dims));
    };
    // Use a synthetic tuple to exercise the schedule independently of the matrix artifact inventory.
    const auto op = builder.Build<::paddle::dialect::Conv2dTransposeMmt4dOp>(
        arg({ 1, 1, 8, 1 }), arg({ 1, 1, 1, 1, 4, 24 }), ::pir::Value{}, ::pir::Value{}, ::pir::Value{},
        std::vector<int64_t>{ 1, 1, 8, 17 }, 12, 24, 4, true, std::vector<int64_t>{ 1, 1 },
        std::vector<int64_t>{ 0, 0, 0, 0 }, std::vector<int64_t>{ 1, 1 }, std::vector<int64_t>{ 1, 1 }, 1,
        "spe_mmt4d_transb", false);
    const auto decl = spe::DeclareConv2dTransposeMmt4dSchedule(
        op, 1, { Expr(int64_t(1)), Expr(int64_t(1)), Expr(int64_t(8)), Expr(int64_t(17)) }, { 1, 1, 8, 17 }, 2);
    EXPECT_EQ(decl.base_output_width, 12);
    EXPECT_EQ(decl.packed_input_channels, 4);
    EXPECT_EQ(spe::EvaluateScratchFootprint(decl.problem, {}),
              spe::PlanConvTransposeScratch(12, 24, 4, 1, 1, 2, false).Total());
}

TEST(TileCompilerConvTransposeTest, PackedWeightRejectsUnrepresentableBlockedBytes) {
    ::paddle::dialect::RegisterOperatorDialect();
    auto *         ctx = ::pir::IrContext::Instance();
    ::pir::Program program(ctx);
    ::pir::Builder builder(ctx, program.block());
    // Raw IOHW bytes fit int64, but rounding OC up to NB32 does not.
    const auto     weight = program.block()->AddArg(
        ::pir::MakeTensorType(ctx, ::pir::Float32Type::get(ctx), { int64_t(1) << 59, 1, 1, 1 }));
    try {
        builder.Build<::paddle::dialect::Conv2dTransposeMmt4dPackWeightOp>(weight, 32, 8, true, 1);
        FAIL() << "blocked bytes exceed int64 although raw tensor bytes fit";
    } catch (const ::common::enforce::EnforceNotMet & error) {
        EXPECT_EQ(error.code(), ::common::ErrorCode::RESOURCE_EXHAUSTED);
        EXPECT_NE(std::string(error.what()).find("packed weight bytes"), std::string::npos);
    }
}

TEST(TileCompilerConvTransposeTest, ScheduleRejectsUnrepresentablePackedFeatureBytes) {
    namespace spe = ::cinn::hlir::spe;
    using ::cinn::ir::Expr;
    ConvTransposeScheduleFixture fixture;
    try {
        spe::DeclareConv2dTransposeMmt4dSchedule(
            fixture.op, int64_t(1) << 59, { Expr(int64_t(1)), Expr(int64_t(1)), Expr(int64_t(64)), Expr(int64_t(35)) },
            { 1, 1, 64, 35 }, 4);
        FAIL() << "schedule must reject overflowing feature packs before solving";
    } catch (const ::common::enforce::EnforceNotMet & error) {
        EXPECT_EQ(error.code(), ::common::ErrorCode::RESOURCE_EXHAUSTED);
        EXPECT_NE(std::string(error.what()).find("packed feature bytes"), std::string::npos);
    }
}

TEST(TileCompilerConvTransposeTest, InverseStrideAccessRequiresMaterializedFeature) {
    ConvTransposeScheduleFixture fixture;
    const auto *                 iface = framework::GetSpmdParallelInterface("conv2d_transpose_mmt4d");
    ASSERT_NE(iface, nullptr);
    EXPECT_TRUE(iface->RequiresBoundaryFeatureInput(*fixture.op.operation()));
    EXPECT_FALSE(iface->ForbidsGroupMerge());  // output ownership remains parallel
    const auto access = iface->DescribeTileAccess(*fixture.op.operation(), fixture.Shapes());
    ASSERT_EQ(access.tensor_reads.size(), 3U);
    const auto & axes = access.tensor_reads[0].input_axes;
    ASSERT_EQ(axes.size(), 4U);
    EXPECT_EQ(axes[0].kind, framework::AxisAccessKind::kMapped);
    EXPECT_EQ(axes[0].output_axis, 0);
    for (int axis : { 1, 2, 3 }) {
        EXPECT_EQ(axes[axis].kind, framework::AxisAccessKind::kFull);
    }
}

TEST(TileCompilerConvTransposeTest, StreamingScratchDoesNotScaleWithKernelArea) {
    namespace spe = ::cinn::hlir::spe;
    using ::cinn::ir::Expr;
    std::vector<int64_t> bytes;
    for (int64_t height : { 1, 8 }) {
        ConvTransposeScheduleFixture fixture(height, 8, height, 8);
        const auto                   decl = spe::DeclareConv2dTransposeMmt4dSchedule(
            fixture.op, 9, { Expr(int64_t(1)), Expr(int64_t(1)), Expr(int64_t(128)), Expr(int64_t(35)) },
            { 1, 1, 128, 35 }, 4);
        ASSERT_EQ(decl.problem.calls.size(), 1U);
        ASSERT_EQ(decl.problem.footprints.size(), 4U);
        const auto required = spe::EvaluateScratchFootprint(decl.problem, {});
        EXPECT_FALSE(spe::SolveLoopScheduleScored(decl.problem, required - 1).solved);
        const auto solved = spe::SolveLoopScheduleScored(decl.problem, required);
        ASSERT_TRUE(solved.solved);
        EXPECT_LE(spe::EvaluateScratchFootprint(decl.problem, solved.decision), required);
        EXPECT_GT(solved.traffic.ddr_read_bytes, 0);
        EXPECT_GT(solved.traffic.tcm_write_bytes, 0);
        EXPECT_GT(solved.traffic.compute_ops, 0);
        bytes.push_back(required);
    }
    EXPECT_EQ(bytes[0], bytes[1]) << "single-tap storage must not materialize KH*KW columns";
}

TEST(TileCompilerConvTransposeTest, SchedulePricesEveryOwnedGroupWithoutReplicatingScratch) {
    namespace spe = ::cinn::hlir::spe;
    using ::cinn::ir::Expr;
    ConvTransposeScheduleFixture          fixture;
    std::vector<spe::LoopScheduleTraffic> traffic;
    std::vector<int64_t>                  scratch;
    for (int64_t channels : { 35, 70 }) {
        const auto decl = spe::DeclareConv2dTransposeMmt4dSchedule(
            fixture.op, 9, { Expr(int64_t(1)), Expr(int64_t(1)), Expr(int64_t(64)), Expr(channels) },
            { 1, 1, 64, channels }, 4);
        traffic.push_back(spe::EvaluateLoopScheduleTraffic(decl.problem, {}));
        scratch.push_back(spe::EvaluateScratchFootprint(decl.problem, {}));
    }
    EXPECT_EQ(scratch[0], scratch[1]);
    EXPECT_EQ(traffic[1].ddr_read_bytes, 2 * traffic[0].ddr_read_bytes);
    EXPECT_EQ(traffic[1].tcm_write_bytes, 2 * traffic[0].tcm_write_bytes);
    EXPECT_EQ(traffic[1].compute_ops, 2 * traffic[0].compute_ops);
    // Two N blocks each clear 64*32 float lanes, then execute eight tap
    // pack/GEMM/scatter/copy writes. Reusing four buffers must not erase the
    // recurrence traffic from the schedule's ledger.
    const int64_t per_block = 64 * 32 * 4 + 8 * (8 * 16 * 4 + 8 * 32 * 4 + 8 * 32 * 4 + 16 * 32 * 4);
    EXPECT_EQ(traffic[0].tcm_write_bytes, 2 * per_block);
}

TEST(TileCompilerConvTransposeTest, LowerKeepsAccumulationBeforeOnePitchedFinalize) {
    namespace spe = ::cinn::hlir::spe;
    namespace ir  = ::cinn::ir;
    for (const std::string matrix : { "spe_mmt4d_transb", "spe_mmt4d" }) {
        SCOPED_TRACE(matrix);
        ConvTransposeScheduleFixture fixture(8, 8, 8, 8, matrix);
        framework::OperationTilePlan plan;
        plan.source_op    = fixture.op.operation();
        plan.output_shape = fixture.output_shape;
        plan.tile_axes    = {
            { 3, 70, 35, 2 }
        };
        plan.tile_count    = 2;
        plan.parallel_grid = 2;
        framework::WriteOperationTilePlan(fixture.op.operation(), plan);
        const auto bind = [&](const char * name, const ::spacemit::core::SpineDims & shape, bool pitched = false,
                              bool bias = false) {
            auto capacity = shape;
            if (pitched) {
                capacity.back() += 7;
            }
            std::vector<ir::Expr> dims;
            for (auto dim : capacity) {
                dims.emplace_back(dim);
            }
            return spe::BindTileStorageView(
                spe::MakeTempTensor(name, dims, fixture.half && !bias ? ::cinn::common::F16() : ::cinn::common::F32()),
                spe::Residency::kDdr, framework::LogicalDomain(shape),
                std::vector<ir::Expr>(shape.size(), ir::Expr(int64_t(0))), framework::LogicalDomain(shape));
        };
        spe::TileOutput output;
        output.storage          = bind("ct_test_output", fixture.output_shape, true);
        output.iteration_region = output.defined_region = output.storage.logical_domain;
        output.iteration_region.axes[3]                 = { ir::Expr(int64_t(35)), ir::Expr(int64_t(35)) };
        output.defined_region                           = output.iteration_region;
        output.storage.available_region                 = output.defined_region;
        const auto access                               = framework::GetSpmdParallelInterface("conv2d_transpose_mmt4d")
                                ->DescribeTileAccess(*fixture.op.operation(), fixture.Shapes());
        auto invocation = spe::MakeOpTileInvocation(
            fixture.op.operation(), { 0, 1, 2, {}, {}, {}, {}, {}, {} },
            { bind("ct_test_feature", fixture.input_shape, true), bind("ct_test_weight", fixture.packed_shape),
              bind("ct_test_bias", { 70 }, false, true) },
            { output }, access);
        spe::VerifyInvocationCoverage(&invocation, {}, {});
        spe::TileLoweringContext ctx;
        ctx.schedule_budget  = 393216;
        const auto body      = spe::LowerConv2dTransposeMmt4d(invocation, ctx);
        const auto calls     = ir::ir_utils::CollectIRNodes(body, [](const ir::Expr * expression) {
            const auto * call = expression->As<ir::Call>();
            return call && (call->name == "spe_col2im_2d_nc" || call->name == "spe_conv2d_transpose_finalize");
        });
        size_t     finalizes = 0, accumulations = 0;
        for (const auto & expression : calls) {
            const auto * call = expression.As<ir::Call>();
            if (call->name == "spe_col2im_2d_nc") {
                ++accumulations;
                EXPECT_EQ(std::get<std::string>(call->attrs.at("spe.dtype")), fixture.half ? "_spe_fp16_" : "float");
                EXPECT_EQ(std::get<std::string>(call->attrs.at("spe.out_dtype")), "float");
                ASSERT_EQ(call->read_args.size(), 14U);
                ASSERT_EQ(call->write_args.size(), 1U);
                EXPECT_EQ(call->read_args[1], call->write_args[0]) << "col2im is a read-modify-write recurrence";
                EXPECT_EQ(call->read_args[0].as_tensor()->type(),
                          fixture.half ? ::cinn::common::F16() : ::cinn::common::F32());
                EXPECT_EQ(call->read_args[1].as_tensor()->type(), ::cinn::common::F32())
                    << "col storage follows dtype, while overlap always accumulates in FP32";
            } else {
                ++finalizes;
                ASSERT_EQ(call->read_args.size(), 9U);
                const auto * stride = call->read_args[5].As<ir::Call>();
                ASSERT_NE(stride, nullptr);
                EXPECT_EQ(stride->read_args[1].as_int64(), 77) << "finalize must preserve output physical pitch";
                ASSERT_NE(call->read_args[7].As<ir::FloatImm>(), nullptr);
                ASSERT_NE(call->read_args[8].As<ir::FloatImm>(), nullptr);
                EXPECT_TRUE(std::isinf(call->read_args[7].As<ir::FloatImm>()->value));
                EXPECT_TRUE(std::isinf(call->read_args[8].As<ir::FloatImm>()->value));
            }
        }
        EXPECT_EQ(accumulations, 1U);
        EXPECT_EQ(finalizes, 1U);
        const auto packs = ir::ir_utils::CollectIRNodes(body, [](const ir::Expr * expression) {
            const auto * call = expression->As<ir::Call>();
            return call && call->name == "spe_pack";
        });
        ASSERT_EQ(packs.size(), 1U);
        const auto * pack_call = packs.begin()->As<ir::Call>();
        ASSERT_EQ(pack_call->read_args.size(), 9U);
        EXPECT_EQ(std::get<std::string>(pack_call->attrs.at("spe.name_space")), "spekernel");
        const auto * input_stride = pack_call->read_args[2].As<ir::Call>();
        ASSERT_NE(input_stride, nullptr);
        EXPECT_EQ(input_stride->read_args[0].as_int64(), 25 * (fixture.half ? 2 : 4))
            << "group input uses full physical Cin pitch in bytes";
        EXPECT_EQ(input_stride->read_args[1].as_int64(), fixture.half ? 2 : 4);
        if (!fixture.half) {
            const auto * pad_cast = pack_call->read_args[8].As<ir::Cast>();
            ASSERT_NE(pad_cast, nullptr) << "read-only typed constant adapts to the existing void* ABI";
            const auto * pad = pad_cast->v().As<ir::Call>();
            ASSERT_NE(pad, nullptr);
            EXPECT_EQ(pad->name, "spe_fill_value") << "a typed f32 pad is valid even when ICg=1";
            EXPECT_EQ(std::get<std::string>(pad->attrs.at("spe.dtype")), "float");
        }
        const auto matrices = ir::ir_utils::CollectIRNodes(body, [&](const ir::Expr * expression) {
            const auto * call = expression->As<ir::Call>();
            return call && call->name == matrix;
        });
        ASSERT_EQ(matrices.size(), 1U);
        const auto * mm = matrices.begin()->As<ir::Call>();
        ASSERT_EQ(mm->read_args.size(), 15U);
        EXPECT_EQ(std::get<std::string>(mm->attrs.at("spe.name_space")), "spekernel");
        for (const char * key : { "spe.lhs_dtype", "spe.rhs_dtype", "spe.out_dtype" }) {
            EXPECT_EQ(std::get<std::string>(mm->attrs.at(key)), fixture.half ? "_spe_fp16_" : "float");
        }
        const auto * epi = mm->read_args[14].As<ir::Call>();
        ASSERT_NE(epi, nullptr);
        EXPECT_EQ(epi->name, "make_epilogue");
        size_t declarations = 0;
        ir::stmt::Visit(
            body,
            [&](const ir::stmt::StmtRef & statement) {
                if (!statement.isa<ir::stmt::Evaluate>()) {
                    return;
                }
                const auto * call = statement.as<ir::stmt::Evaluate>()->value().As<ir::Call>();
                if (call && call->name == "make_epilogue") {
                    ++declarations;
                    EXPECT_EQ(call->attrs.at("spe.epilogue_name"), epi->attrs.at("spe.epilogue_name"));
                }
                if (call && call->name == matrix) {
                    EXPECT_EQ(declarations, 1U) << "neutral epilogue must be declared before the tap call";
                }
            },
            [](const ir::stmt::StmtRef &) {});
        EXPECT_EQ(declarations, 1U);
        EXPECT_EQ(mm->read_args[12].as_int64(), 0);
        EXPECT_EQ(mm->read_args[13].as_int64(), 0);
        const auto * row = mm->read_args[8].As<ir::Call>();
        ASSERT_NE(row, nullptr);
        EXPECT_EQ(row->read_args[1].as_int64(), 32 * (fixture.half ? 2 : 4));
        ctx.schedule_budget = 1;
        EXPECT_ANY_THROW(spe::LowerConv2dTransposeMmt4d(invocation, ctx));
    }
}

TEST(TileCompilerReductionAbiTest, ExtensionAndPublicDeclarationsStayDistinct) {
    namespace abi = ::cinn::backends;
    namespace ir  = ::cinn::ir;
    namespace spe = ::cinn::hlir::spe;

    struct ReduceCase {
        std::string stem;
        std::string semantic;
        std::string enum_name;
        bool        quantized;
    };

    const std::vector<ReduceCase> cases = {
        { "spe_reduce_",          "pd_op.sum",  "spe_reduce_op::ReduceSum",  false },
        { "spe_reduce_",          "pd_op.mean", "spe_reduce_op::ReduceMean", false },
        { "spe_reduce_",          "pd_op.max",  "spe_reduce_op::ReduceMax",  false },
        { "spe_reduce_",          "pd_op.min",  "spe_reduce_op::ReduceMin",  false },
        { "spe_reduce_quantize_", "pd_op.sum",  "spe_reduce_op::ReduceSum",  true  },
        { "spe_reduce_quantize_", "pd_op.mean", "spe_reduce_op::ReduceMean", true  },
    };
    for (const std::string axis : { "nc", "cn" }) {
        for (const auto & item : cases) {
            const auto name = item.stem + axis;
            SCOPED_TRACE(name + "/" + item.semantic);
            const auto * entry = abi::GetKernelAbi("spekernel_ext", name);
            ASSERT_NE(entry, nullptr);
            EXPECT_EQ(entry->min_reads, item.quantized ? 12U : 8U);
            EXPECT_EQ(entry->max_reads, entry->min_reads);
            const std::string input  = item.quantized ? "int8_t" : "uint64_t";
            const std::string output = item.quantized && item.semantic == "pd_op.mean" ? "_spe_fp16_" : input;
            const auto   expr = spe::MakeSpeCall(name, std::vector<ir::Expr>(entry->min_reads, ir::Expr(int64_t(0))),
                                                 {
            },
                                                 { { "spe.name_space", std::string("spekernel_ext") },
                                                   { "spe.semantic", item.semantic },
                                                   { "spe.dtype", input },
                                                   { "spe.out_dtype", output } });
            const auto * call = expr.As<ir::Call>();
            EXPECT_EQ(abi::MakeTemplate(call), input + ", " + output + ", " + item.enum_name);
            const auto ns = entry->selector(0, call);
            EXPECT_EQ(ns.scope, abi::SpeKernelScope::kSpeKernelExt);
            const auto decl = abi::SpeKernelEmitCDecls({
                { ns, name }
            });
            EXPECT_NE(decl.find("template <typename in_type, typename out_type, spe_reduce_op op>\nvoid " + name + "("),
                      std::string::npos);
            EXPECT_NE(
                decl.find(item.quantized ? "float out_scale, int32_t out_zero_point);" : "int64_t c, int64_t n);"),
                std::string::npos);
            EXPECT_EQ(decl.find("epilogue"), std::string::npos);
        }
        // Third-party entries keep their op-named signature and runtime epilogue.
        const auto   name = "spe_reduce_avg_" + axis;
        const auto * core = abi::GetKernelAbi("spekernel", name);
        ASSERT_NE(core, nullptr);
        EXPECT_EQ(core->min_reads, 10U);
        EXPECT_EQ(core->max_reads, 10U);
        const auto expr =
            spe::MakeSpeCall(name, std::vector<ir::Expr>(10, ir::Expr(int64_t(0))),
                             {
        },
                             { { "spe.name_space", std::string("spekernel") }, { "spe.dtype", std::string("float") } });
        const auto * call = expr.As<ir::Call>();
        EXPECT_EQ(abi::MakeTemplate(call), "float, float, EPILOGUE_TYPE_MINMAXCLIP");
        const auto decl = abi::SpeKernelEmitCDecls({
            { core->selector(0, call), name }
        });
        EXPECT_NE(decl.find("size_t epilogue_type>\nvoid " + name + "("), std::string::npos);
        EXPECT_NE(decl.find("int64_t n_start, void * epilogue);"), std::string::npos);
    }
}

// Dispatch depends on the physical view, not an NHWC label or a model shape.
TEST(TileCompilerMeanTest, PhysicalChannelContiguitySelectsExtension) {
    namespace ir  = ::cinn::ir;
    namespace spe = ::cinn::hlir::spe;
    for (int layout = 0; layout < 4; ++layout) {
        SCOPED_TRACE(layout);
        const bool                        trailing = layout == 3;
        const ::spacemit::core::SpineDims shape{ 2, 5, 7 };
        const std::vector<int64_t>        axes{ trailing ? 2 : 1 };
        const ::spacemit::core::SpineDims output_shape =
            trailing ? std::vector<int64_t>{ 2, 5, 1 } : std::vector<int64_t>{ 2, 1, 7 };
        auto               graph    = BuildMeanBlock(ModelPrecision::kF32, shape, axes);
        auto               imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        ::pir::Operation * op       = nullptr;
        for (auto & candidate : *imported.program->block()) {
            if (candidate.name() == "pd_op.mean") {
                op = &candidate;
            }
        }
        ASSERT_NE(op, nullptr);
        const auto bind = [](const char * name, const std::vector<int64_t> & logical) {
            std::vector<ir::Expr> capacity;
            for (auto dim : logical) {
                capacity.emplace_back(dim);
            }
            // Extra physical channels preserve a nontrivial row pitch.
            capacity.back() = ir::Expr(logical.back() + 3);
            return spe::BindTileStorageView(spe::MakeTempTensor(name, capacity, ::cinn::common::Float(32)),
                                            spe::Residency::kDdr, framework::LogicalDomain(logical),
                                            std::vector<ir::Expr>(logical.size(), ir::Expr(int64_t(0))),
                                            framework::LogicalDomain(logical));
        };
        auto            input = bind("mean_input", shape);
        spe::TileOutput output;
        output.storage          = bind("mean_output", output_shape);
        output.iteration_region = output.defined_region = output.storage.logical_domain;
        if (layout == 0) {
            output.iteration_region.axes.back().begin = ir::Expr(int64_t(2));
            output.iteration_region.axes.back().size  = ir::Expr(int64_t(3));
            output.defined_region = output.storage.available_region = output.iteration_region;
        }
        if (layout == 1 || layout == 2) {
            auto & view = layout == 1 ? input : output.storage;
            for (auto & stride : view.strides_elements) {
                stride = ir::Expr(stride.as_int64() * 2);
            }
            view.tensor->buffer->strides = view.strides_elements;
        }
        framework::LogicalShapeTable shapes{
            { op->operand_source(0), shape        },
            { op->result(0),         output_shape }
        };
        const auto access     = framework::GetSpmdParallelInterface("reduce_mean")->DescribeTileAccess(*op, shapes);
        auto       invocation = spe::MakeOpTileInvocation(op, { size_t(0) }, { input }, { output }, access);
        spe::VerifyInvocationCoverage(&invocation, {}, {});
        const auto body  = spe::LowerMean(invocation, {});
        const auto calls = ir::ir_utils::CollectIRNodes(body, [](const ir::Expr * e) {
            const auto * call = e->As<ir::Call>();
            return call && (call->name == "spe_reduce_nc" || call->name == "spe_reduce_cn");
        });
        ASSERT_EQ(calls.size(), 1U);
        const auto * call = calls.begin()->As<ir::Call>();
        EXPECT_EQ(call->name, trailing ? "spe_reduce_cn" : "spe_reduce_nc");
        EXPECT_EQ(std::get<std::string>(call->attrs.at("spe.name_space")), "spekernel_ext");
        EXPECT_EQ(std::get<std::string>(call->attrs.at("spe.semantic")), "pd_op.mean");
        EXPECT_EQ(call->attrs.count("spe.epilogue_type"), 0U);
        ASSERT_EQ(call->read_args.size(), 8U);
        ASSERT_EQ(call->write_args.size(), 2U);
        EXPECT_TRUE(ir::ir_utils::IRCompare(call->read_args[3], call->write_args[0]));
        EXPECT_TRUE(ir::ir_utils::IRCompare(call->read_args[4], call->write_args[1]));
        EXPECT_EQ(call->read_args[6].as_int64(), layout == 0 ? 3 : 1);
        EXPECT_EQ(call->read_args[7].as_int64(), trailing ? 7 : 5);
        if (layout == 0) {
            const auto * strides = call->read_args[2].As<ir::Call>();
            ASSERT_NE(strides, nullptr);
            EXPECT_EQ(strides->read_args[0].as_int64(), 10 * sizeof(float));
            EXPECT_EQ(strides->read_args[1].as_int64(), sizeof(float));
        }
    }
}

TEST(TileCompilerOptimizer, WindowRowsShortCircuitEmptyWidthsBeforeComputingPointers) {
    namespace ir  = ::cinn::ir;
    namespace spe = ::cinn::hlir::spe;
    const auto e  = [](int64_t v) {
        return ir::Expr(v);
    };
    const spe::WindowGeometry geometry{ 3, 3, 1, 1, 2, 2 };
    const auto                tensor = spe::MakeTempTensor("row_table", { e(3), e(5), e(7) }, ::cinn::common::F32());
    const spe::WindowRowTableFrame frame{ ir::Expr(tensor), e(35), e(2), e(7) };
    // On either side of the image even a vertically valid row has no
    // readable first column. A partially overlapping view must stay live.
    for (const int64_t left : { -6, -1, 6 }) {
        const auto   table = spe::BuildWindowRowTable(geometry, frame, e(-1), e(left), e(3), e(5), e(1), e(1), "float");
        const auto * rows  = table.input_rows.As<ir::Call>();
        ASSERT_NE(rows, nullptr);
        ASSERT_EQ(rows->read_args.size(), 5U);
        EXPECT_EQ(table.input_row_count.as_int64(), 5);
        EXPECT_EQ(table.iw_stride.as_int64(), 7);
        EXPECT_EQ(framework::SimplifyTileExpr(table.valid_w_begin).as_int64(), left == -6 ? 5 : left == -1 ? 1 : 0);
        EXPECT_EQ(framework::SimplifyTileExpr(table.valid_w_end).as_int64(), left == 6 ? 0 : 5);
        for (size_t i = 0; i < 5; ++i) {
            const auto * row = rows->read_args[i].As<ir::Call>();
            ASSERT_NE(row, nullptr);
            ASSERT_EQ(row->name, "spe_row_ptr");
            const auto valid = framework::SimplifyTileExpr(row->read_args.at(0));
            ASSERT_NE(valid.As<ir::UIntImm>(), nullptr);
            EXPECT_EQ(valid.As<ir::UIntImm>()->value != 0, left == -1 && i > 0 && i < 4);
        }
    }
}

TEST(TileCompilerOptimizer, DepthwiseTailPositionsPadAtGlobalChannelForFixedAndCommonKernels) {
    namespace ir         = ::cinn::ir;
    namespace spe        = ::cinn::hlir::spe;
    using Dims           = ::spacemit::core::SpineDims;
    constexpr int64_t nb = 32, channels = nb + 1, prefix = 3;
    const Dims        image{ 1, 3, 5, channels }, packed{ 2, 3, 3, nb }, bias{ channels }, pad{ 2 * nb };
    ::paddle::dialect::RegisterOperatorDialect();
    auto * ctx = ::pir::IrContext::Instance();
    ctx->GetOrRegisterDialect<::pir::ControlFlowDialect>();
    const auto f32 = ::pir::Float32Type::get(ctx);
    for (const int64_t dilation_w : { 1, 2 }) {
        SCOPED_TRACE(dilation_w);
        ::pir::Program program(ctx);
        ::pir::Builder builder(ctx, program.block());
        const auto     arg = [&](const Dims & shape) {
            return program.block()->AddArg(::pir::MakeTensorType(ctx, f32, shape));
        };
        auto init = builder.Build<::paddle::dialect::ModuleInitOp>(
            std::vector<::pir::Type>{ ::pir::MakeTensorType(ctx, f32, pad) });
        ::pir::Builder             prepare(ctx, init.body());
        std::vector<::phi::Scalar> fills(2 * nb, ::phi::Scalar(1.f));
        fills[nb] = ::phi::Scalar(7.f);
        const auto values =
            prepare.Build<::paddle::dialect::AssignValueOp>(pad, ::phi::DataType::FLOAT32, fills, ::phi::CPUPlace());
        prepare.Build<::pir::YieldOp>(std::vector<::pir::Value>{ values.result(0) });
        const auto op = builder.Build<::paddle::dialect::Conv2dDwOp>(
            arg(image), arg(packed), arg(bias), ::pir::Value{}, ::pir::Value{}, init.result(0), image, 8, nb, "NHWC",
            Dims{ 1, 1 }, Dims{ 1, dilation_w, 1, dilation_w }, Dims{ 1, dilation_w }, Dims{ 3, 3 },
            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
        const auto bind = [](const char * name, const Dims & shape, int64_t before = 0) {
            std::vector<ir::Expr> capacity, origin(shape.size(), ir::Expr(int64_t(0)));
            for (auto extent : shape) {
                capacity.emplace_back(extent);
            }
            capacity[0] = ir::Expr(shape[0] + before);
            origin[0]   = ir::Expr(-before);
            return spe::BindTileStorageView(spe::MakeTempTensor(name, capacity, ::cinn::common::F32()),
                                            spe::Residency::kDdr, framework::LogicalDomain(shape), origin,
                                            framework::LogicalDomain(shape));
        };
        spe::TileOutput output;
        output.storage                  = bind("dw_out", image);
        output.iteration_region         = output.storage.logical_domain;
        output.iteration_region.axes[3] = { ir::Expr(nb), ir::Expr(int64_t(1)) };
        output.defined_region = output.storage.available_region = output.iteration_region;
        const framework::LogicalShapeTable shapes{
            { op.operand_source(0), image  },
            { op.operand_source(1), packed },
            { op.operand_source(2), bias   },
            { init.result(0),       pad    },
            { op.result(0),         image  }
        };
        const auto access =
            framework::GetSpmdParallelInterface("conv2d_dw")->DescribeTileAccess(*op.operation(), shapes);
        std::vector<std::optional<size_t>> slots(op.num_operands());
        slots[0]        = 0;
        slots[1]        = 1;
        slots[2]        = 2;
        slots[5]        = 3;
        auto invocation = spe::MakeOpTileInvocation(
            op.operation(), slots,
            { bind("dw_in", image), bind("dw_weight", packed), bind("dw_bias", bias), bind("dw_pad", pad, prefix) },
            { output }, access);
        spe::VerifyInvocationCoverage(&invocation, {}, {});
        spe::TileLoweringContext lowering;
        lowering.schedule_budget = 393216;
        const auto body          = spe::LowerDwConv(invocation, lowering);
        const auto calls         = ir::ir_utils::CollectIRNodes(body, [](const ir::Expr * e) {
            const auto * call = e->As<ir::Call>();
            return call && (call->name == "spe_conv2d_dw_nc" || call->name == "spe_conv2d_dw_nc_common");
        });
        ASSERT_EQ(calls.size(), 1U);
        const auto * call = calls.begin()->As<ir::Call>();
        EXPECT_EQ(call->name, dilation_w == 1 ? "spe_conv2d_dw_nc" : "spe_conv2d_dw_nc_common");
        ASSERT_EQ(call->read_args.size(), dilation_w == 1 ? 14U : 20U);
        const auto * pad_ptr = call->read_args.back().As<ir::Add>();
        ASSERT_NE(pad_ptr, nullptr);
        EXPECT_EQ(pad_ptr->a().as_tensor()->name, "dw_pad");
        auto offset = ir::ir_utils::IRCopy(pad_ptr->b());
        // The tail worker starts at local block zero but owns global channel
        // NB. Only the physical prefix and this channel belong in the offset.
        ::cinn::optim::ReplaceVarWithExpr(&offset, ir::Var("ocb"), ir::Expr(int64_t(0)));
        EXPECT_EQ(framework::SimplifyTileExpr(offset).as_int64(), prefix + nb);
    }
}

TEST(TileCompilerReductionAbiTest, NchwQuantizedPoolUsesTrailingSpatialRowsAtChannelOffset) {
    namespace ir  = ::cinn::ir;
    namespace spe = ::cinn::hlir::spe;
    using Dims    = ::spacemit::core::SpineDims;
    ::paddle::dialect::RegisterOperatorDialect();
    auto *         ctx = ::pir::IrContext::Instance();
    ::pir::Program program(ctx);
    ::pir::Builder builder(ctx, program.block());
    const Dims     input{ 1, 5, 2, 3 }, output{ 1, 5, 1, 1 };
    const auto     i8  = ::pir::Int8Type::get(ctx);
    const auto     f32 = ::pir::Float32Type::get(ctx);
    const auto     arg = [&](::pir::Type type, const Dims & shape) {
        return program.block()->AddArg(::pir::MakeTensorType(ctx, type, shape));
    };
    const auto op = builder.Build<::paddle::dialect::PoolNdGlobalAvgOp>(
        arg(i8, input), output, 32, "NCHW", arg(f32, { 1 }), arg(i8, { 1 }), arg(f32, { 1 }), arg(i8, { 1 }), "int8");
    const auto bind = [](const std::string & name, const Dims & shape, ::cinn::common::Type type) {
        std::vector<ir::Expr> extents;
        for (auto dim : shape) {
            extents.emplace_back(dim);
        }
        return spe::BindTileStorageView(
            spe::MakeTempTensor(name, extents, type), spe::Residency::kDdr, framework::LogicalDomain(shape),
            std::vector<ir::Expr>(shape.size(), ir::Expr(int64_t(0))), framework::LogicalDomain(shape));
    };
    framework::LogicalShapeTable shapes{
        { op.result(0), output }
    };
    std::vector<spe::TileStorageView> views;
    for (size_t slot = 0; slot < op.num_operands(); ++slot) {
        const Dims shape = slot == 0 ? input : Dims{ 1 };
        shapes.emplace(op.operand_source(slot), shape);
        views.push_back(
            bind("pool_" + std::to_string(slot), shape, slot % 2 ? ::cinn::common::F32() : ::cinn::common::I8()));
    }
    spe::TileOutput out;
    out.storage                  = bind("pool_out", output, ::cinn::common::I8());
    out.iteration_region         = out.storage.logical_domain;
    out.iteration_region.axes[1] = { ir::Expr(int64_t(2)), ir::Expr(int64_t(3)) };
    out.defined_region = out.storage.available_region = out.iteration_region;
    const auto access =
        framework::GetSpmdParallelInterface("poolnd_global_avg")->DescribeTileAccess(*op.operation(), shapes);
    auto invocation = spe::MakeOpTileInvocation(op.operation(), { 0, 1, 2, 3, 4 }, views, { out }, access);
    spe::VerifyInvocationCoverage(&invocation, {}, {});
    const auto body  = spe::LowerPoolNdGlobalAvg(invocation, {});
    const auto calls = ir::ir_utils::CollectIRNodes(body, [](const ir::Expr * expr) {
        const auto * call = expr->As<ir::Call>();
        return call && call->name == "spe_reduce_quantize_cn";
    });
    ASSERT_EQ(calls.size(), 1U);
    const auto * call = calls.begin()->As<ir::Call>();
    EXPECT_EQ(std::get<std::string>(call->attrs.at("spe.semantic")), "pd_op.mean");
    ASSERT_EQ(call->read_args.size(), 12U);
    const auto first = [](const ir::Expr & expr) {
        auto e = ir::ir_utils::IRCopy(expr);
        for (const auto * var : { "n", "ci" }) {
            ::cinn::optim::ReplaceVarWithExpr(&e, ir::Var(var), ir::Expr(int64_t(0)));
        }
        return framework::SimplifyTileExpr(e).as_int64();
    };
    EXPECT_EQ(first(call->read_args[1]), 2 * 6);
    EXPECT_EQ(first(call->read_args[4]), 2);
    EXPECT_EQ(first(call->read_args[6]), 3);
    EXPECT_EQ(first(call->read_args[7]), 6);
    const auto * strides = call->read_args[2].As<ir::Call>();
    ASSERT_NE(strides, nullptr);
    EXPECT_EQ(first(strides->read_args[0]), 6);
    EXPECT_EQ(first(strides->read_args[1]), 1);
}

TEST(TileCompilerOptimizer, QuantizedGlobalAverageEmitsNcReductionAbi) {
    namespace abi       = ::cinn::backends;
    namespace ir        = ::cinn::ir;
    const auto option   = K3Option(1);
    const auto graph    = BuildPoolChannelTail(ModelPrecision::kQdqInt8, true, true);
    auto       imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(
        *graph, BuildPoolChannelTailInitializerData(*graph));
    ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
    const auto   lowered = framework::TileCompilerLowerWithMetadata(imported, option);
    const auto * entry   = abi::GetKernelAbi("spekernel_ext", "spe_reduce_quantize_nc");
    ASSERT_NE(entry, nullptr);
    EXPECT_EQ(entry->min_reads, 12U);
    EXPECT_EQ(entry->max_reads, 12U);
    size_t reductions = 0;
    for (const auto & function : lowered.module->functions) {
        const auto is_average = [](const ir::Expr * expr) {
            const auto * call = expr->As<ir::Call>();
            return call && call->name == "spe_reduce_quantize_nc";
        };
        const auto calls = function->body_block.defined() ?
                               ir::ir_utils::CollectIRNodes(function->body_block, is_average) :
                               ir::ir_utils::CollectIRNodes(function->body, is_average);
        for (const auto & expression : calls) {
            ++reductions;
            const auto * call = expression.As<ir::Call>();
            EXPECT_EQ(std::get<std::string>(call->attrs.at("spe.semantic")), "pd_op.mean");
            EXPECT_EQ(call->attrs.count("spe.epilogue_type"), 0U);
            ASSERT_EQ(call->read_args.size(), 12U);
            ASSERT_EQ(call->write_args.size(), 2U);
            EXPECT_TRUE(ir::ir_utils::IRCompare(call->read_args[3], call->write_args[0]));
            EXPECT_TRUE(ir::ir_utils::IRCompare(call->read_args[4], call->write_args[1]));
            EXPECT_EQ(framework::SimplifyTileExpr(call->read_args[7]).as_int64(), 9);
            EXPECT_TRUE(call->read_args[8].type().is_float(32));
            EXPECT_TRUE(call->read_args[9].type().is_int(32));
            EXPECT_TRUE(call->read_args[10].type().is_float(32));
            EXPECT_TRUE(call->read_args[11].type().is_int(32));
        }
    }
    EXPECT_GT(reductions, 0U);
    abi::SpineEmitCHostConfig config;
    config.region_id                = 1;
    config.grid_size                = option.num_threads;
    config.input_tensor_count       = imported.inputs.size();
    config.initializer_tensor_count = imported.constant_bindings.sources.size();
    config.output_tensor_count      = imported.outputs.size();
    SpineArchInfoDef arch{};
    arch.fields.vector_info              = 128;
    arch.fields.core_ext_info.fields.rvv = 1;
    config.arch                          = arch.value;
    for (const bool rvv : { false, true }) {
        config.kernel_capabilities = rvv ? abi::kSpeKernelRvv : 0;
        abi::CodeGenCSpine emitter(option.target);
        const auto         unit = emitter.CompileSpine(lowered.module, abi::BuildSpineEmitCRequest(lowered, config));
        const std::string  ns   = rvv ? "spekernel_ext::rvv::" : "spekernel_ext::scalar::";
        EXPECT_NE(unit.forward_source.find(ns + "spe_reduce_quantize_nc<int8_t, int8_t, spe_reduce_op::ReduceMean>("),
                  std::string::npos);
        EXPECT_EQ(unit.forward_source.find("spe_reduce_quantize_cn"), std::string::npos);
    }
}

TEST(TileCompilerSumTest, LoweringAndEmitCSelectSumKernelsByLayout) {
    namespace codegen = ::cinn::backends;
    const auto option = K3Option(2);
    for (bool fp16 : { false, true }) {
        const auto   dtype   = fp16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
        const char * storage = fp16 ? "_spe_fp16_" : "float";
        for (const int axis : { 1, 2 }) {
            SCOPED_TRACE(axis);
            SCOPED_TRACE(storage);
            const ::spacemit::core::SpineDims in_shape{ 2, 5, 7 };
            const ::spacemit::core::SpineDims out_shape =
                axis == 2 ? ::spacemit::core::SpineDims{ 2, 5, 1 } : ::spacemit::core::SpineDims{ 2, 1, 7 };
            SpineGraphTestBuilder builder("reduce_sum_emitc");
            builder.AddInput("x", in_shape, dtype);
            builder.AddInitializer("axes", { 1 }, ::spacemit::core::dtype::kInt64);
            builder.AddOutput("y", out_shape, dtype);
            auto & node = builder.AddNode("sum", "ReduceSum", { "x", "axes" }, { "y" });
            node.SetSinceVersion(13);
            node.AddAttribute("keepdims", 1);
            auto graph = builder.Build();
            auto axes  = std::make_shared<ONNX_NAMESPACE::TensorProto>();
            axes->set_name("axes");
            axes->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
            axes->add_dims(1);
            axes->add_int64_data(axis);
            graph->AddInitializerData(axes, true);

            // Opset < 13 cannot spell ReduceSum axes as input 1.
            node.SetSinceVersion(11);
            EXPECT_ANY_THROW(::spacemit::backend::SpineTileCompilerCapability::CheckAndLegalizeGraph(*graph));
            node.SetSinceVersion(13);
            EXPECT_NO_THROW(::spacemit::backend::SpineTileCompilerCapability::CheckAndLegalizeGraph(*graph));
            EXPECT_TRUE(::spacemit::backend::SpineTileCompilerCapability::Support(node));

            std::unordered_map<std::string, std::vector<uint8_t>> constants;
            const auto &                                          raw = graph->Initializers().at("axes").RawData();
            constants.emplace("axes", std::vector<uint8_t>(raw.begin(), raw.end()));
            auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, constants);
            ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
            const auto lowered = framework::TileCompilerLowerWithMetadata(imported, option);

            codegen::SpineEmitCHostConfig config;
            config.region_id                = 1;
            config.grid_size                = option.num_threads;
            config.input_tensor_count       = imported.inputs.size();
            config.initializer_tensor_count = imported.constant_bindings.sources.size();
            config.output_tensor_count      = imported.outputs.size();
            SpineArchInfoDef arch{};
            arch.fields.vector_info              = 128;
            arch.fields.core_ext_info.fields.rvv = 1;
            config.arch                          = arch.value;
            const bool        trailing           = axis == 2;
            const std::string kernel             = trailing ? "spe_reduce_cn" : "spe_reduce_nc";
            for (bool rvv : { false, true }) {
                SCOPED_TRACE(rvv);
                config.kernel_capabilities = rvv ? codegen::kSpeKernelRvv : 0;
                codegen::CodeGenCSpine emitter(option.target);
                const auto             unit =
                    emitter.CompileSpine(lowered.module, codegen::BuildSpineEmitCRequest(lowered, config));
                const std::string ns = rvv ? "spekernel_ext::rvv::" : "spekernel_ext::scalar::";
                EXPECT_NE(unit.forward_source.find(ns + kernel + "<" + storage + ", " + storage +
                                                   ", spe_reduce_op::ReduceSum>("),
                          std::string::npos);
            }
        }
    }
}

TEST(TileCompilerClipTest, FloatingClipLowersAndEmitsSpeClip2D) {
    namespace codegen = ::cinn::backends;
    const auto option = K3Option(1);
    for (const bool fp16 : { false, true }) {
        const auto   dtype   = fp16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
        const char * storage = fp16 ? "_spe_fp16_" : "float";
        SCOPED_TRACE(storage);
        SpineGraphTestBuilder builder("clip_float_emitc");
        builder.AddInput("x", { 2, 5, 7 }, dtype);
        builder.AddInput("lo", { 1 }, dtype);
        builder.AddOutput("y", { 2, 5, 7 }, dtype);
        builder.AddNode("clip", "Clip", { "x", "lo" }, { "y" }).SetSinceVersion(13);
        auto graph    = builder.Build();
        auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        const auto lowered = framework::TileCompilerLowerWithMetadata(imported, option);

        codegen::SpineEmitCHostConfig config;
        config.region_id                = 1;
        config.grid_size                = option.num_threads;
        config.input_tensor_count       = imported.inputs.size();
        config.initializer_tensor_count = imported.constant_bindings.sources.size();
        config.output_tensor_count      = imported.outputs.size();
        SpineArchInfoDef arch{};
        arch.fields.vector_info              = 128;
        arch.fields.core_ext_info.fields.rvv = 1;
        config.arch                          = arch.value;
        for (const bool rvv : { false, true }) {
            SCOPED_TRACE(rvv);
            config.kernel_capabilities = rvv ? codegen::kSpeKernelRvv : 0;
            codegen::CodeGenCSpine emitter(option.target);
            const auto unit = emitter.CompileSpine(lowered.module, codegen::BuildSpineEmitCRequest(lowered, config));
            const std::string ns = rvv ? "spekernel_ext::rvv::" : "spekernel_ext::scalar::";
            EXPECT_NE(unit.forward_source.find(ns + "spe_clip_2d<" + storage + ">("), std::string::npos);
            EXPECT_EQ(unit.forward_source.find("spe_unary_2d"), std::string::npos);
        }
    }
}

TEST(TileCompilerIm2colArtifactTest, Im2colTemplateRequiresAnExportedInstance) {
    // A scalar namespace fallback is not proof of a linkable specialization.
    // Retain the existing fixed-geometry path for all supported input dtypes,
    // while arbitrary valid convolution geometries require the common ABI.
    for (const auto * dtype_name : { "float", "_spe_fp16_", "int8_t" }) {
        const auto dtype = ::cinn::backends::SpeKernelDTypeId(dtype_name);
        EXPECT_TRUE(::cinn::backends::IsSpeIm2col2dNcSpecialized(dtype, 1, 1, 1, 1));
        EXPECT_TRUE(::cinn::backends::IsSpeIm2col2dNcSpecialized(dtype, 3, 3, 2, 2));
        EXPECT_FALSE(::cinn::backends::IsSpeIm2col2dNcSpecialized(dtype, 7, 7, 1, 1));
        EXPECT_FALSE(::cinn::backends::IsSpeIm2col2dNcSpecialized(dtype, 16, 16, 16, 16));
    }
    EXPECT_FALSE(
        ::cinn::backends::IsSpeIm2col2dNcSpecialized(::cinn::backends::SpeKernelDTypeId("double"), 3, 3, 2, 2));
}

TEST(TileCompilerAxisRoleTest, LayerNormResidualKeepsChannelCoordinatesAndFullRowConstraint) {
    SpineGraphTestBuilder builder("layernorm_coordinate_residual");
    builder.AddInput("x", { 1, 2, 3, 4 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("gamma", { 4 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("beta", { 4 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("normalized", { 1, 2, 3, 4 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("y", { 1, 2, 3, 4 }, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("ln", "LayerNormalization", { "x", "gamma", "beta" }, { "normalized" }).AddAttribute("axis", -1);
    builder.AddNode("residual", "Add", { "normalized", "x" }, { "y" });
    auto       graph    = builder.Build();
    auto       imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    const auto roles    = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
    for (auto & op : *imported.program->block()) {
        if (op.name() != "pd_op.layer_norm" && op.name() != "pd_op.add") {
            continue;
        }
        EXPECT_EQ(roles.at(&op).back(), ::paddle::dialect::AxisRole::kChannel);
        if (op.name() == "pd_op.layer_norm") {
            EXPECT_EQ(framework::GetSpmdParallelInterface("layer_norm")->FullOutputAxes(op),
                      (std::vector<int64_t>{ 3 }));
        }
    }
}

TEST(TileCompilerLayerNormParameterTest, OwnsEverySuffixAxis) {
    SpineGraphTestBuilder builder("layernorm_suffix_ownership");
    builder.AddInput("x", { 2, 3, 5 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("gamma", { 3, 5 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 3, 5 }, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("normalize", "LayerNormalization", { "x", "gamma" }, { "y" }).AddAttribute("axis", 1);
    auto         graph    = builder.Build();
    auto         imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    const auto & op       = imported.program->block()->front();
    ASSERT_EQ(op.name(), "pd_op.layer_norm");
    EXPECT_EQ(framework::GetSpmdParallelInterface("layer_norm")->FullOutputAxes(op), (std::vector<int64_t>{ 1, 2 }));
}

TEST(TileCompilerLayerNormParameterTest, BroadcastViewsPreserveChannelAlignment) {
    namespace ir  = ::cinn::ir;
    namespace spe = ::cinn::hlir::spe;
    // The fusion pass preserves singleton dimensions. Such a view must reach
    // the vector ABI without mistaking the same number of values on a different
    // axis for valid per-channel parameters.
    for (const bool aligned : { true, false }) {
        SCOPED_TRACE(aligned);
        const ::spacemit::core::SpineDims feature_shape{ 2, 3, 5 };
        const ::spacemit::core::SpineDims parameter_shape =
            aligned ? std::vector<int64_t>{ 1, 1, 5 } : std::vector<int64_t>{ 1, 5, 1 };
        SpineGraphTestBuilder builder("layernorm_parameter_view");
        builder.AddInput("x", feature_shape, ::spacemit::core::dtype::kFloat32);
        builder.AddInput("gamma", parameter_shape, ::spacemit::core::dtype::kFloat32);
        builder.AddInput("beta", parameter_shape, ::spacemit::core::dtype::kFloat32);
        builder.AddOutput("y", feature_shape, ::spacemit::core::dtype::kFloat32);
        auto & node = builder.AddNode("ln", "LayerNormalization", { "x", "gamma", "beta" }, { "y" });
        node.AddAttribute("axis", 2);
        node.AddAttribute("epsilon", 1e-5f);
        auto graph    = builder.Build();
        auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        if (!aligned) {
            EXPECT_THROW(::cinn::tile_compiler::RunPassesFrontendCommon(imported), std::invalid_argument);
            continue;
        }
        ::pir::Operation * op = nullptr;
        for (auto & candidate : *imported.program->block()) {
            if (candidate.name() == "pd_op.layer_norm") {
                op = &candidate;
            }
        }
        ASSERT_NE(op, nullptr);
        const auto bind = [](const char * name, const ::spacemit::core::SpineDims & shape) {
            std::vector<ir::Expr> dims, origin(shape.size(), ir::Expr(int64_t(0)));
            for (const auto dim : shape) {
                dims.emplace_back(dim);
            }
            return spe::BindTileStorageView(spe::MakeTempTensor(name, dims, ::cinn::common::Float(32)),
                                            spe::Residency::kDdr, framework::LogicalDomain(shape), origin,
                                            framework::LogicalDomain(shape));
        };
        auto            input = bind("ln_input", feature_shape);
        auto            gamma = bind("ln_gamma", parameter_shape);
        auto            beta  = bind("ln_beta", parameter_shape);
        spe::TileOutput output;
        output.storage          = bind("ln_output", feature_shape);
        output.iteration_region = output.defined_region = output.storage.logical_domain;
        framework::LogicalShapeTable shapes{
            { op->operand_source(0), feature_shape   },
            { op->operand_source(1), parameter_shape },
            { op->operand_source(2), parameter_shape },
            { op->result(0),         feature_shape   }
        };
        const auto access = framework::GetSpmdParallelInterface("layer_norm")->DescribeTileAccess(*op, shapes);
        std::vector<std::optional<size_t>> slots(op->num_operands());
        slots[0]        = 0;
        slots[1]        = 1;
        slots[2]        = 2;
        auto invocation = spe::MakeOpTileInvocation(op, slots, { input, gamma, beta }, { output }, access);
        spe::VerifyInvocationCoverage(&invocation, {}, {});
        if (aligned) {
            EXPECT_NO_THROW(spe::LowerLayerNormalization(invocation, spe::TileLoweringContext{}));
            output.iteration_region.axes.back().size = ir::Expr(int64_t(4));
            output.defined_region                    = output.iteration_region;
            auto partial = spe::MakeOpTileInvocation(op, slots, { input, gamma, beta }, { output }, access);
            EXPECT_ANY_THROW({
                spe::VerifyInvocationCoverage(&partial, {}, {});
                spe::LowerLayerNormalization(partial, spe::TileLoweringContext{});
            }) << "coordinate-preserving roles must not allow a partial normalization row";
        } else {
            EXPECT_ANY_THROW(spe::LowerLayerNormalization(invocation, spe::TileLoweringContext{}));
        }
    }
}

TEST(TileCompilerLayerNormStorageTest, RequiresOnePhysicalSuffixStepForReadsAndWrites) {
    namespace spe = ::cinn::hlir::spe;
    SpineGraphTestBuilder builder("layernorm_physical_suffix");
    builder.AddInput("x", { 2, 3, 5 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("gamma", { 3, 5 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 3, 5 }, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("ln", "LayerNormalization", { "x", "gamma" }, { "y" }).AddAttribute("axis", 1);
    auto         graph    = builder.Build();
    auto         imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    const auto & op       = imported.program->block()->front();
    for (bool output : { false, true }) {
        EXPECT_TRUE(spe::AcceptsSectionStorage(op, 0, output, ::cinn::common::F32(), { 2, 3, 5 }, { 80, 10, 2 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(op, 0, output, ::cinn::common::F32(), { 2, 3, 5 }, { 80, 12, 2 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(op, 0, output, ::cinn::common::F32(), { 2, 1, 5 }, { 80, 99, 2 }));
    }
    EXPECT_TRUE(spe::AcceptsSectionStorage(op, 1, false, ::cinn::common::F32(), { 3, 5 }, { 5, 1 }));
    EXPECT_FALSE(spe::AcceptsSectionStorage(op, 1, false, ::cinn::common::F32(), { 3, 5 }, { 10, 2 }));
    EXPECT_FALSE(spe::AcceptsSectionStorage(op, 1, false, ::cinn::common::F32(), { 15 }, { 1 }));
}

TEST(TileCompilerLayerNormParameterTest, SuffixCallsKeepByteAbiAndRejectEveryPartialAxis) {
    namespace ir  = ::cinn::ir;
    namespace spe = ::cinn::hlir::spe;
    using Dims    = ::spacemit::core::SpineDims;
    for (const Dims shape : {
             Dims{ 3, 3, 5 },
             Dims{ 3, 5 },
             Dims{ 15 }
    }) {
        const int64_t axis = shape.size() == 3 ? 1 : 0;
        SCOPED_TRACE(::testing::Message() << "rank=" << shape.size() << " axis=" << axis);
        SpineGraphTestBuilder builder("layernorm_suffix_call");
        const Dims            affine(shape.begin() + axis, shape.end());
        builder.AddInput("x", shape, ::spacemit::core::dtype::kFloat32);
        builder.AddInput("gamma", affine, ::spacemit::core::dtype::kFloat32);
        builder.AddOutput("y", shape, ::spacemit::core::dtype::kFloat32);
        builder.AddNode("ln", "LayerNormalization", { "x", "gamma" }, { "y" })
            .AddAttribute("axis", static_cast<int>(axis));
        auto       graph    = builder.Build();
        auto       imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        auto *     op       = &imported.program->block()->front();
        const auto bind     = [](const char * name, const Dims & dims, int64_t prefix_padding) {
            std::vector<ir::Expr> capacity, origin(dims.size(), ir::Expr(int64_t(0)));
            for (auto extent : dims) {
                capacity.emplace_back(extent);
            }
            if (prefix_padding) {
                capacity[0] = ir::Expr(dims[0] + 1);
                origin[0]   = ir::Expr(int64_t(-1));
            }
            return spe::BindTileStorageView(spe::MakeTempTensor(name, capacity, ::cinn::common::F32()),
                                                spe::Residency::kDdr, framework::LogicalDomain(dims), origin,
                                                framework::LogicalDomain(dims));
        };
        auto            input = bind("ln_suffix_x", shape, axis > 0);
        auto            gamma = bind("ln_suffix_gamma", affine, 0);
        spe::TileOutput output;
        output.storage          = bind("ln_suffix_y", shape, 0);
        output.iteration_region = output.defined_region = output.storage.logical_domain;
        if (axis) {
            output.iteration_region.axes[0] = { ir::Expr(int64_t(1)), ir::Expr(int64_t(2)) };
            output.defined_region           = output.iteration_region;
        }
        output.storage.available_region = output.defined_region;
        framework::LogicalShapeTable shapes{
            { op->operand_source(0), shape  },
            { op->operand_source(1), affine },
            { op->result(0),         shape  }
        };
        const auto access = framework::GetSpmdParallelInterface("layer_norm")->DescribeTileAccess(*op, shapes);
        std::vector<std::optional<size_t>> slots(op->num_operands());
        slots[0]                  = 0;
        slots[1]                  = 1;
        const auto invocation_for = [&](const spe::TileOutput & selected) {
            auto invocation = spe::MakeOpTileInvocation(op, slots, { input, gamma }, { selected }, access);
            spe::VerifyInvocationCoverage(&invocation, {}, {});
            return invocation;
        };
        auto       lowered = spe::LowerLayerNormalization(invocation_for(output), {});
        const auto calls =
            ir::ir_utils::CollectIRNodes(ir::ConvertStmtBlockToExprBlock(lowered), [](const ir::Expr * expr) {
                return expr->As<ir::Call>() && expr->As<ir::Call>()->name == "spe_layernorm_nc";
            });
        ASSERT_EQ(calls.size(), 1u);
        const auto * call = calls.begin()->As<ir::Call>();
        ASSERT_EQ(call->read_args.size(), 16u);
        EXPECT_EQ(call->read_args[12].as_int64(), axis ? 2 : 1);
        EXPECT_EQ(call->read_args[13].as_int64(), 15);
        EXPECT_EQ(call->read_args[3].as_int64(), 4);
        EXPECT_EQ(call->read_args[11].as_int64(), 4);
        EXPECT_EQ(call->read_args[1].as_int64(), axis ? 120 : 0);
        EXPECT_EQ(call->read_args[9].as_int64(), axis ? 60 : 0);
        EXPECT_EQ(call->write_args.size(), 2u);
        for (size_t partial = axis; partial < shape.size(); ++partial) {
            auto sliced                                = output;
            sliced.iteration_region.axes[partial].size = ir::Expr(shape[partial] - 1);
            sliced.defined_region                      = sliced.iteration_region;
            sliced.storage.available_region            = sliced.defined_region;
            EXPECT_ANY_THROW(spe::LowerLayerNormalization(invocation_for(sliced), {}));
        }
    }
}

TEST(TileCompilerLayerNormStorageTest, MaterializesPitchedSuffixAndDeclinesPitchedWriterRedirect) {
    for (bool writer : { false, true }) {
        SCOPED_TRACE(writer);
        SpineGraphTestBuilder builder("layernorm_suffix_materialization");
        builder.AddInput("x", { 1, 2, 3, writer ? 5 : 8 }, ::spacemit::core::dtype::kFloat32);
        builder.AddInput("gamma", { 3, 5 }, ::spacemit::core::dtype::kFloat32);
        builder.AddTensor("root", { 1, 2, 3, writer ? 5 : 8 }, ::spacemit::core::dtype::kFloat32);
        builder.AddNode("producer", "Relu", { "x" }, { "root" });
        if (writer) {
            builder.AddInput("other", { 1, 2, 3, 3 }, ::spacemit::core::dtype::kFloat32);
            builder.AddTensor("norm", { 1, 2, 3, 5 }, ::spacemit::core::dtype::kFloat32);
            builder.AddOutput("y", { 1, 2, 3, 8 }, ::spacemit::core::dtype::kFloat32);
            builder.AddNode("ln", "LayerNormalization", { "root", "gamma" }, { "norm" }).AddAttribute("axis", 2);
            builder.AddNode("join", "Concat", { "norm", "other" }, { "y" }).AddAttribute("axis", 3);
        } else {
            builder.AddTensor("piece", { 1, 2, 3, 5 }, ::spacemit::core::dtype::kFloat32);
            builder.AddTensor("unused", { 1, 2, 3, 3 }, ::spacemit::core::dtype::kFloat32);
            builder.AddOutput("y", { 1, 2, 3, 5 }, ::spacemit::core::dtype::kFloat32);
            auto & split = builder.AddNode("split", "Split", { "root" }, { "piece", "unused" });
            split.AddAttribute("axis", 3);
            split.AddAttribute("split", std::vector<int64_t>{ 5, 3 });
            builder.AddNode("ln", "LayerNormalization", { "piece", "gamma" }, { "y" }).AddAttribute("axis", 2);
        }
        auto graph    = builder.Build();
        auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        const auto   lowered = framework::TileCompilerLowerWithMetadata(imported, K3Option(3));
        const auto & buffers = lowered.bufferization;
        bool         copied = false, normalized = false;
        for (const auto & group : buffers.groups()) {
            for (const auto * op : group.compute_ops) {
                if (op->name() == (writer ? "pd_op.concat" : "pd_op.split")) {
                    copied |= !buffers.Copies(op).empty();
                }
                if (op->name() == "pd_op.layer_norm") {
                    normalized        = true;
                    const auto & view = buffers.View(buffers.ViewId(writer ? op->result(0) : op->operand_source(0)));
                    EXPECT_EQ(view.strides_elements[2], 5);
                    EXPECT_EQ(view.strides_elements[3], 1);
                }
            }
        }
        EXPECT_TRUE(normalized);
        EXPECT_TRUE(copied) << "an NC-inexpressible suffix must retain its dense materialization";
    }
}

// A zero headroom is a real search result, not permission to use all TCM.
TEST(TileCompilerCostModelTest, ExplicitZeroScratchBudgetRemainsZero) {
    ::cinn::hlir::spe::TileLoweringContext lowering;
    lowering.target = K3Option(4).target;
    ASSERT_GT(lowering.TcmCapacity(), 0U);
    lowering.schedule_budget = 0;
    EXPECT_EQ(lowering.TcmCapacity(), 0U);
}

TEST(TileCompilerFrontendPreparationTest, DirectConvAdmitsFeatureOnlyResidency) {
    const auto    option           = K3Option(4);
    const auto    capacity         = framework::MakeTargetCapabilities(option.target).PerCoreTcmBytes();
    // Host backends may expose a larger emulated TCM than a physical K3.
    // Straddle that backend's conservative feature threshold, while keeping
    // the admitted geometry's mandatory weight block over the same budget.
    const int64_t fitting_channels = capacity / (3 * 2 * 16 * 8 * 2) * 8;
    ASSERT_GT(fitting_channels, 0);
    for (int64_t channels : { fitting_channels, fitting_channels + 8 }) {
        SpineGraphTestBuilder builder("direct_feature_admission");
        builder.AddInput("x", { 1, 7, 7, channels }, ::spacemit::core::dtype::kFloat16);
        builder.AddInitializer("w", { 32, channels, 3, 3 }, ::spacemit::core::dtype::kFloat16);
        builder.AddOutput("y", { 1, 7, 7, 32 }, ::spacemit::core::dtype::kFloat16);
        auto & conv = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.AddAttribute("data_format", "NHWC");
        conv.AddAttribute("kernel_shape", std::vector<int64_t>{ 3, 3 });
        conv.AddAttribute("pads", std::vector<int64_t>{ 1, 1, 1, 1 });
        conv.AddAttribute("strides", std::vector<int64_t>{ 1, 1 });
        auto graph    = builder.Build();
        auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        framework::RunPassesTargetSpecialization(imported, K3Option(4));
        size_t direct = 0, im2col = 0;
        for (const auto & op : *imported.program->block()) {
            direct += op.name() == "pd_op.conv2d_direct";
            im2col += op.name() == "pd_op.conv2d_im2col_mmt4d";
        }
        EXPECT_EQ(direct, channels == fitting_channels ? 1U : 0U);
        EXPECT_EQ(im2col, channels == fitting_channels ? 0U : 1U);
    }
}

struct DirectScheduleFixture {
    ::pir::Program                    program{ ::pir::IrContext::Instance() };
    ::paddle::dialect::Conv2dDirectOp op;
    int64_t                           ic, oc;

    DirectScheduleFixture(int64_t channels, int64_t outputs, bool quantized = false, int64_t groups = 1) :
        ic(channels),
        oc(outputs) {
        ::paddle::dialect::RegisterOperatorDialect();
        auto *         ctx = ::pir::IrContext::Instance();
        ::pir::Builder builder(ctx, program.block());
        const auto     arg = [&](::spacemit::core::SpineDims shape, ::pir::Type dtype) {
            return program.block()->AddArg(::pir::DenseTensorType::get(ctx, dtype, ::common::make_ddim(shape)));
        };
        const auto dtype =
            quantized ? ::pir::Type(::pir::Int8Type::get(ctx)) : ::pir::Type(::pir::Float16Type::get(ctx));
        const auto    f32 = ::pir::Float32Type::get(ctx);
        const int64_t kb  = quantized ? 16 : 8;
        op                = builder.Build<::paddle::dialect::Conv2dDirectOp>(
            arg({ 1, 7, 35, ic }, dtype),
            arg({ groups * ((oc / groups + 31) / 32), (ic / groups + kb - 1) / kb, 3, 3, 32, kb }, dtype),
            arg({ oc }, f32), ::pir::Value{}, ::pir::Value{}, ::pir::Value{}, std::vector<int64_t>{ 1, 7, 35, oc }, 16,
            32, kb, quantized ? 140 : 136, "NHWC", std::vector<int64_t>{ 1, 1 }, std::vector<int64_t>{ 1, 1, 1, 1 },
            std::vector<int64_t>{ 1, 1 }, std::vector<int64_t>{ 3, 3 }, groups,
            quantized ? arg({ oc }, f32) : ::pir::Value{},
            quantized ? arg({ (oc + 31) / 32, 32 }, ::pir::Int32Type::get(ctx)) : ::pir::Value{},
            quantized ? arg({ 1 }, dtype) : ::pir::Value{}, quantized ? "int8" : "float");
    }
};

TEST(SpeDirectConvScheduleTest, AggregationPreservesKernelRhsMicroblockReads) {
    namespace spe = ::cinn::hlir::spe;
    using ::cinn::ir::Expr;
    using ::cinn::ir::Var;
    for (bool quantized : { false, true }) {
        DirectScheduleFixture fixture(64, 97, quantized);
        for (int mode : { 0, 1, 2 }) {  // DDR, local staging, prepared
            for (bool materialized : { false, true }) {
                SCOPED_TRACE(::testing::Message()
                             << "int8=" << quantized << " mode=" << mode << " materialized=" << materialized);
                auto problem = spe::DeclareConv2dDirectSchedule(
                                   fixture.op, fixture.ic,
                                   { Expr(int64_t{ 1 }), Expr(int64_t{ 7 }), Expr(int64_t{ 35 }), Expr(fixture.oc) },
                                   { 1, 7, 35, fixture.oc }, quantized ? 1 : 2, 393216, 0, mode == 2, materialized,
                                   nullptr, nullptr, true, false, mode == 1)
                                   .problem;
                spe::LoopScheduleDecision macro;
                macro.steps = {
                    { Var("ocb"), 96 }
                };
                if (!materialized) {
                    macro.steps.push_back({ Var("oh"), 3 });
                    macro.steps.push_back({ Var("wi"), 32 });
                }
                // Evaluate complete calls first: INT8 appends scale/correction
                // slots that must keep all positional read metadata aligned.
                EXPECT_NO_THROW(spe::EvaluateLoopScheduleTraffic(problem, macro));
                problem.calls.erase(std::remove_if(problem.calls.begin(), problem.calls.end(),
                                                   [](const auto & call) { return call.id != spe::kCallCompute; }),
                                    problem.calls.end());
                ASSERT_EQ(problem.calls.size(), 1U);
                auto & compute = problem.calls.front();
                if (mode == 0) {
                    ASSERT_FALSE(compute.ddr_reads.empty());
                    compute.ddr_reads.resize(1);  // RHS, before epilogue reads
                    compute.reads.clear();
                    compute.read_scale_axes.clear();
                    compute.read_tail_clipped_axes.clear();
                } else {
                    const auto rhs = std::find(compute.reads.begin(), compute.reads.end(), "dc_weight_tcm");
                    ASSERT_NE(rhs, compute.reads.end());
                    const auto index   = static_cast<size_t>(rhs - compute.reads.begin());
                    compute.reads      = { "dc_weight_tcm" };
                    compute.read_numel = { compute.read_numel[index] };
                    compute.read_scale = { compute.read_scale[index] };
                    compute.read_elem_bytes.clear();
                    compute.read_scale_axes        = { compute.read_scale_axes[index] };
                    compute.read_tail_clipped_axes = { compute.read_tail_clipped_axes[index] };
                    compute.ddr_reads.clear();
                }
                const int64_t expected = 7 * 3 * 4 * 64 * 3 * 3 * 32 * (quantized ? 1 : 2);
                for (const auto & decision : { spe::LoopScheduleDecision{}, macro }) {
                    const auto traffic = spe::EvaluateLoopScheduleTraffic(problem, decision);
                    EXPECT_EQ(mode ? traffic.tcm_read_bytes : traffic.ddr_read_bytes, expected);
                }
            }
        }
    }
}

TEST(SpeDirectConvScheduleTest, OptionalRhsRemovesOnlyWeightCapacityAndCopy) {
    namespace spe = ::cinn::hlir::spe;
    using ::cinn::ir::Expr;
    for (int64_t channels : { 576, 768 }) {
        DirectScheduleFixture                 fixture(channels, 192);
        std::vector<spe::LoopScheduleProblem> candidates;
        for (bool staged : { true, false }) {
            auto decl = spe::DeclareConv2dDirectSchedule(
                fixture.op, channels,
                { Expr(int64_t{ 1 }), Expr(int64_t{ 7 }), Expr(int64_t{ 35 }), Expr(int64_t{ 192 }) },
                { 1, 7, 35, 192 }, 2, 393216, 0, false, false, nullptr, nullptr, true, false, staged);
            EXPECT_EQ(decl.stage_rhs, staged);
            EXPECT_EQ(decl.problem.staged_read_operands, staged ? std::vector<int64_t>{ 1 } : std::vector<int64_t>{});
            EXPECT_EQ(std::count_if(decl.problem.calls.begin(), decl.problem.calls.end(),
                                    [](const auto & call) { return call.id == spe::kCallWeightCopy; }),
                      staged ? 1 : 0);
            EXPECT_EQ(std::count_if(decl.problem.footprints.begin(), decl.problem.footprints.end(),
                                    [](const auto & fp) { return fp.buffer == "dc_weight_tcm"; }),
                      staged ? 1 : 0);
            candidates.push_back(std::move(decl.problem));
        }
        EXPECT_FALSE(spe::SolveLoopScheduleCandidates({ candidates.front() }, 393216).result.solved);
        const auto selected = spe::SolveLoopScheduleCandidates(candidates, 393216);
        ASSERT_TRUE(selected.result.solved);
        EXPECT_TRUE(selected.result.decision.staged_read_operands.empty());
        EXPECT_LE(spe::EvaluateScratchFootprint(candidates[selected.problem_index], selected.result.decision), 393216);
    }
}

TEST(TileCompilerDirectConvTest, FrozenRhsResidencyReplaysGlobalPackedOffsets) {
    namespace spe = ::cinn::hlir::spe;
    namespace ir  = ::cinn::ir;
    for (int64_t groups : { 1, 3 }) {
        const int64_t                channels = groups * 16;
        const int64_t                outputs  = groups == 1 ? 97 : groups * 35;
        DirectScheduleFixture        fixture(channels, outputs, false, groups);
        const int64_t                channel_begin = groups == 1 ? 64 : 35;
        const int64_t                channel_count = groups == 1 ? 33 : 35;
        framework::OperationTilePlan plan;
        plan.source_op    = fixture.op.operation();
        plan.output_shape = { 1, 7, 35, outputs };
        plan.tile_axes    = {
            { 3, outputs, channel_count, (outputs + channel_count - 1) / channel_count }
        };
        plan.tile_count    = (outputs + channel_count - 1) / channel_count;
        plan.parallel_grid = 4;
        framework::WriteOperationTilePlan(fixture.op.operation(), plan);
        const auto bind = [&](const char * name, const ::spacemit::core::SpineDims & shape, bool bias = false,
                              bool prefixed = false) {
            std::vector<ir::Expr> dims, origin(shape.size(), ir::Expr(int64_t{ 0 }));
            auto                  capacity = shape;
            if (prefixed) {
                origin[0] = ir::Expr(int64_t{ -1 });
                ++capacity[0];
            }
            for (auto dim : capacity) {
                dims.emplace_back(dim);
            }
            return spe::BindTileStorageView(
                spe::MakeTempTensor(name, dims, bias ? ::cinn::common::Float(32) : ::cinn::common::Float16()),
                spe::Residency::kDdr, framework::LogicalDomain(shape), origin, framework::LogicalDomain(shape));
        };
        const auto                        packed_shape = ::pir::ValueDims(fixture.op.operation()->operand_source(1));
        const ::spacemit::core::SpineDims rhs_shape(packed_shape.begin(), packed_shape.end());
        auto                              output_storage = bind("direct_out", { 1, 7, 35, outputs });
        spe::TileOutput                   output;
        output.storage          = output_storage;
        output.iteration_region = output.defined_region = output_storage.logical_domain;
        output.iteration_region.axes[3]                 = { ir::Expr(channel_begin), ir::Expr(channel_count) };
        output.defined_region                           = output.iteration_region;
        output.storage.available_region                 = output.defined_region;
        framework::LogicalShapeTable shapes{
            { fixture.op.operation()->operand_source(0), { 1, 7, 35, channels } },
            { fixture.op.operation()->operand_source(1), rhs_shape              },
            { fixture.op.operation()->operand_source(2), { outputs }            },
            { fixture.op.result(0),                      { 1, 7, 35, outputs }  }
        };
        const auto access =
            framework::GetSpmdParallelInterface("conv2d_direct")->DescribeTileAccess(*fixture.op.operation(), shapes);
        std::vector<std::optional<size_t>> indices(fixture.op.operation()->num_operands());
        indices[0]      = 0;
        indices[1]      = 1;
        indices[2]      = 2;
        auto invocation = spe::MakeOpTileInvocation(
            fixture.op.operation(), indices,
            { bind("direct_in", { 1, 7, 35, channels }), bind("direct_rhs", rhs_shape, false, true),
              bind("direct_bias", { outputs }, true) },
            { output }, access);
        spe::VerifyInvocationCoverage(&invocation, {}, {});
        for (bool materialized : { false, true }) {
            for (bool staged : { false, true }) {
                SCOPED_TRACE(::testing::Message()
                             << "groups=" << groups << " staged=" << staged << " materialized=" << materialized);
                const auto               decl     = spe::DeclareConv2dDirectSchedule(fixture.op, 16,
                                                                                     { ir::Expr(int64_t{ 1 }), ir::Expr(int64_t{ 7 }),
                                                                                       ir::Expr(int64_t{ 35 }), ir::Expr(channel_count) },
                                                                                     { 1, 7, 35, channel_count }, 2, 393216, 0, false,
                                                                                     materialized, nullptr, nullptr, true, false, staged);
                auto                     decision = spe::SolveLoopSchedule(decl.problem, 393216);
                spe::TileLoweringContext ctx;
                ctx.schedule_budget = 0;  // replay must not reselect residency or shape
                ctx.external_loop_schedule =
                    framework::DecodeScheduleEntry(framework::EncodeScheduleEntry(decision, nullptr)).decision;
                const auto body   = spe::LowerConv2dDirect(invocation, ctx);
                const auto calls  = ir::ir_utils::CollectIRNodes(body, [](const ir::Expr * expr) {
                    const auto * call = expr->As<ir::Call>();
                    return call && (call->name == "spe_direct_conv2d" || call->name == "spe_memcpy");
                });
                size_t     copies = 0, computes = 0;
                for (const auto & expression : calls) {
                    const auto * call = expression.As<ir::Call>();
                    if (call->name == "spe_memcpy") {
                        ++copies;
                        continue;
                    }
                    ++computes;
                    if (staged) {
                        continue;
                    }
                    ASSERT_NE(call->read_args[3].As<ir::Add>(), nullptr);
                    auto offset = ir::ir_utils::IRCopy(call->read_args[3].As<ir::Add>()->b());
                    for (const char * axis : { "group", "ocb" }) {
                        ::cinn::optim::ReplaceVarWithExpr(&offset, ir::Var(axis), ir::Expr(int64_t{ 0 }));
                    }
                    // Prefix consumes one physical packed block; global OC64
                    // or group1 starts at packed block2. The origin is applied once.
                    EXPECT_EQ(framework::SimplifyTileExpr(offset).as_int64(), 3 * 2 * 3 * 3 * 32 * 8);
                    EXPECT_EQ(framework::SimplifyTileExpr(call->read_args[4]).as_int64(), 0);
                }
                EXPECT_EQ(computes, 1U);
                EXPECT_EQ(copies, staged ? 1U : 0U);
            }
        }
    }
}

TEST(SpeConstantMatmulScheduleTest, MatrixBlocksAreNotExternalLoopLimits) {
    namespace spe = ::cinn::hlir::spe;
    using ::cinn::ir::Expr;
    ::paddle::dialect::RegisterOperatorDialect();
    auto *         context = ::pir::IrContext::Instance();
    ::pir::Program program(context);
    ::pir::Builder builder(context, program.block());
    const auto     arg = [&](const ::spacemit::core::SpineDims & shape) {
        return program.block()->AddArg(
            ::pir::DenseTensorType::get(context, ::pir::Float16Type::get(context), ::common::make_ddim(shape)));
    };
    const auto mm = builder.Build<::paddle::dialect::MatmulMmt4dConstantOp>(
        arg({ 1, 197, 768 }), arg({ 72, 96, 32, 8 }), ::pir::Value{}, ::pir::Value{}, ::pir::Value{}, ::pir::Value{},
        std::vector<int64_t>{ 1, 197, 2304 }, 16, 32, 8, 136, false, false);
    const auto decl = spe::DeclareMatmulMmt4dConstantSchedule(
        mm, 768, 96, 2304, { Expr(int64_t{ 1 }), Expr(int64_t{ 197 }), Expr(int64_t{ 576 }) }, 2, 393216);
    // The kernel already loops over microblocks internally. Search must see
    // whole-row pack and multi-column calls before choosing their scratch.
    ASSERT_EQ(decl.problem.axes.size(), 3U);
    EXPECT_EQ(decl.problem.axes[1].max_scale, 13);
    EXPECT_EQ(decl.problem.axes[2].max_scale, 18);
}

struct ConstantScheduleFixture {
    ::pir::Program                           program{ ::pir::IrContext::Instance() };
    ::paddle::dialect::MatmulMmt4dConstantOp op;
    int64_t                                  m, k, n;

    ConstantScheduleFixture(int64_t rows,
                            int64_t reduce,
                            int64_t columns,
                            bool    permuted  = false,
                            bool    quantized = false) :
        m(rows),
        k(reduce),
        n(columns) {
        ::paddle::dialect::RegisterOperatorDialect();
        auto *         ctx = ::pir::IrContext::Instance();
        ::pir::Builder b(ctx, program.block());
        const auto     arg = [&](::spacemit::core::SpineDims shape, ::pir::Type dtype) {
            return program.block()->AddArg(::pir::DenseTensorType::get(ctx, dtype, ::common::make_ddim(shape)));
        };
        const auto    f16   = ::pir::Float16Type::get(ctx);
        const auto    dtype = quantized ? ::pir::Type(::pir::Int8Type::get(ctx)) : ::pir::Type(f16);
        const auto    f32   = ::pir::Float32Type::get(ctx);
        const int64_t kb    = quantized ? 16 : 8;
        op                  = b.Build<::paddle::dialect::MatmulMmt4dConstantOp>(
            arg({ 1, m, k }, dtype),
            arg({ (n + 31) / 32, (k + kb - 1) / kb, permuted ? kb : 32, permuted ? 32 : kb }, dtype), arg({ n }, f32),
            ::pir::Value{}, ::pir::Value{}, ::pir::Value{}, std::vector<int64_t>{ 1, m, n }, 16, 32, kb,
            quantized ? 140 : 136, false, permuted, quantized ? arg({ n }, f32) : ::pir::Value{},
            quantized ? arg({ (n + 31) / 32, 32 }, ::pir::Int32Type::get(ctx)) : ::pir::Value{},
            quantized ? arg({ 1 }, ::pir::Int8Type::get(ctx)) : ::pir::Value{}, quantized ? "int8" : "float");
    }

    ::cinn::hlir::spe::LoopScheduleProblem Declare(int64_t                           columns,
                                                   bool                              staged,
                                                   ::cinn::backends::SpeKernelTarget target = 0) {
        using ::cinn::ir::Expr;
        return ::cinn::hlir::spe::DeclareMatmulMmt4dConstantSchedule(
                   op, k, (k + op.kb() - 1) / op.kb(), n, { Expr(int64_t{ 1 }), Expr(m), Expr(columns) },
                   op.precision() == "int8" ? 1 : 2, 393216, staged, false, target)
            .problem;
    }
};

TEST(SpeConstantMatmulScheduleTest, PackWorkFollowsSelectedKernelAndActiveMicroblocks) {
    namespace spe = ::cinn::hlir::spe;
    namespace abi = ::cinn::backends;
    SpineArchInfoDef hardware{};
    hardware.fields.core_ext_info.fields.rvv = 1;
    hardware.fields.core_ext_info.fields.ime = 2;
    hardware.fields.vector_info              = 128;
    for (int64_t k : { 13, 63, 64, 65 }) {
        ConstantScheduleFixture fixture(65, k, 32);
        for (uint32_t artifacts : { abi::kSpeKernelIme2, uint32_t{ 0 } }) {
            auto problem = fixture.Declare(32, false, { hardware.value, artifacts });
            problem.calls.erase(std::remove_if(problem.calls.begin(), problem.calls.end(),
                                               [](const auto & call) { return call.id != spe::kCallPack; }),
                                problem.calls.end());
            ASSERT_EQ(problem.calls.size(), 1U);
            spe::LoopScheduleDecision macro;
            macro.steps = {
                { ::cinn::ir::Var("mi"), 64 }
            };
            const auto    traffic  = spe::EvaluateLoopScheduleTraffic(problem, macro);
            const int64_t padded_k = (k + 7) / 8 * 8;
            EXPECT_EQ(traffic.tcm_write_bytes, 128 * padded_k * 2)
                << "both macro allocations must be written, including zero-only M blocks";
            EXPECT_EQ(spe::EvaluateScratchFootprint(problem, macro), 64 * padded_k * 2);
            const int64_t work = artifacts ? 80 * ((padded_k + 63) / 64 * 64) * 2 * (spe::kGatherWriteCost - 1) :
                                             traffic.tcm_write_bytes * (spe::kGatherWriteCost - 1);
            EXPECT_EQ(traffic.operation_cost_bytes, work)
                << "only selected IME2 uses full-vector K work and skips pure M-padding transposes";
            if (artifacts) {
                EXPECT_EQ(traffic.operation_cost_bytes,
                          spe::EvaluateLoopScheduleTraffic(problem, {}).operation_cost_bytes);
            }
        }
    }
}

TEST(SpeConstantMatmulScheduleTest, ResidencyAndMacroStepsShareTheCapacityDecision) {
    namespace spe = ::cinn::hlir::spe;
    // Cost units mirror the hardware bandwidth ordering; selection is not a
    // special case for a particular model or one exact shape.
    const spe::LoopScheduleCostModel costs{ 1.0 / 30e9, 1.0 / 100e9, 1.0 / 100e9, 1.0 / 1e12 };
    for (const auto geometry : {
             std::vector<int64_t>{ 197, 768,  2304, 576, 1 },
             { 129, 512,  1024, 256, 1 },
             { 197, 3072, 768,  192, 0 },
             { 50,  3072, 768,  768, 1 },
             { 1,   768,  1000, 256, 0 }
    }) {
        ConstantScheduleFixture               fixture(geometry[0], geometry[1], geometry[2]);
        std::vector<spe::LoopScheduleProblem> candidates{ fixture.Declare(geometry[3], false),
                                                          fixture.Declare(geometry[3], true) };
        const auto                            selected = spe::SolveLoopScheduleCandidates(candidates, 393216, costs);
        ASSERT_TRUE(selected.result.solved);
        const auto & decision  = selected.result.decision;
        const auto & problem   = candidates[selected.problem_index];
        const auto   footprint = spe::EvaluateScratchFootprint(problem, decision);
        EXPECT_LE(footprint, 393216);
        if (!geometry[4]) {
            EXPECT_TRUE(decision.staged_read_operands.empty())
                << "one row or repeated large-K packs cannot amortize RHS staging";
        } else {
            EXPECT_EQ(decision.staged_read_operands, (std::vector<int64_t>{ 1 }));
            int64_t m_step = 16;
            for (const auto & step : decision.steps) {
                if (step.axis->name == "mi") {
                    m_step = step.value;
                }
            }
            if (geometry[1] <= 768) {
                EXPECT_GE(m_step, geometry[0]);
            } else {
                EXPECT_LT(m_step, geometry[0]) << "large K must not force an over-budget full-M pack";
            }
        }
        // The search cache may replay this winner only while its footprint
        // still fits. A fresh solve at that lower bound must have equal cost.
        const auto cold = spe::SolveLoopScheduleCandidates(candidates, footprint, costs);
        ASSERT_TRUE(cold.result.solved);
        EXPECT_DOUBLE_EQ(cold.result.cost, selected.result.cost);
        EXPECT_EQ(cold.result.traffic.ddr_read_bytes, selected.result.traffic.ddr_read_bytes);
        EXPECT_EQ(spe::EvaluateScratchFootprintByBuffer(candidates[cold.problem_index], cold.result.decision),
                  spe::EvaluateScratchFootprintByBuffer(problem, decision));
        const auto tight = spe::SolveLoopScheduleCandidates(candidates, 24576, costs);
        if (geometry[1] == 768 && geometry[2] % 32 == 0) {
            EXPECT_TRUE(tight.result.solved);
            EXPECT_TRUE(tight.result.decision.staged_read_operands.empty());
        }
    }
    ConstantScheduleFixture rvv(65, 64, 96, true);
    EXPECT_ANY_THROW(rvv.Declare(96, true));
}

TEST(SpeConstantMatmulScheduleTest, AggregationPreservesMicroblockReadsIncludingEpilogues) {
    namespace spe = ::cinn::hlir::spe;
    using ::cinn::ir::Var;
    for (bool quantized : { false, true }) {
        ConstantScheduleFixture   fixture(197, 768, 579, false, quantized);
        const auto                problem = fixture.Declare(579, false);
        spe::LoopScheduleDecision macro;
        macro.steps = {
            { Var("mi"), 64  },
            { Var("ni"), 224 }
        };
        const auto base           = spe::EvaluateLoopScheduleTraffic(problem, {});
        const auto aggregated     = spe::EvaluateLoopScheduleTraffic(problem, macro);
        auto       staged_compute = fixture.Declare(579, true);
        staged_compute.calls.erase(std::remove_if(staged_compute.calls.begin(), staged_compute.calls.end(),
                                                  [](const auto & call) { return call.id != spe::kCallCompute; }),
                                   staged_compute.calls.end());
        const auto    staged        = spe::EvaluateLoopScheduleTraffic(staged_compute, macro);
        const int64_t element_bytes = quantized ? 1 : 2;
        const int64_t microblocks   = 13 * 19;
        EXPECT_EQ(staged.tcm_read_bytes,
                  microblocks * (768 * (16 + 32) * element_bytes + 32 * 4 * (quantized ? 2 : 1)));
        EXPECT_EQ(staged.ddr_read_bytes, quantized ? microblocks * 32 * 4 : 0)
            << "padded scale/bias are local while correction remains external";
        EXPECT_EQ(aggregated.ddr_read_bytes, base.ddr_read_bytes);
        EXPECT_EQ(aggregated.tcm_read_bytes, base.tcm_read_bytes);
        EXPECT_EQ(aggregated.compute_ops, base.compute_ops);
        EXPECT_GE(aggregated.tcm_write_bytes, base.tcm_write_bytes)
            << "pack still clears all allocated rows of its final macro tile";
    }
    ConstantScheduleFixture fixture(197, 768, 579);
    auto                    copy_only = fixture.Declare(579, true);
    copy_only.calls.erase(std::remove_if(copy_only.calls.begin(), copy_only.calls.end(),
                                         [](const auto & call) { return call.id != spe::kCallWeightCopy; }),
                          copy_only.calls.end());
    copy_only.footprints.erase(std::remove_if(copy_only.footprints.begin(), copy_only.footprints.end(),
                                              [](const auto & fp) { return fp.buffer != "mm_rhs_stage"; }),
                               copy_only.footprints.end());
    spe::LoopScheduleDecision macro;
    macro.axis_order = { Var("ni"), Var("b0"), Var("mi") };
    macro.steps      = {
        { Var("mi"), 64  },
        { Var("ni"), 224 }
    };
    macro.staged_read_operands = { 1 };
    const auto traffic         = spe::EvaluateLoopScheduleTraffic(copy_only, macro);
    EXPECT_EQ(traffic.ddr_read_bytes, 19 * 49152);
    EXPECT_EQ(traffic.tcm_write_bytes, 19 * 49152) << "copy tail uses active blocks, not allocated capacity";
    EXPECT_EQ(spe::EvaluateScratchFootprint(copy_only, macro), 7 * 49152);
    auto malformed = copy_only;
    malformed.calls[0].ddr_reads[0].tail_clipped_axes.push_back(Var("ni"));
    EXPECT_ANY_THROW(spe::EvaluateLoopScheduleTraffic(malformed, macro));
    malformed.calls[0].ddr_reads[0].tail_clipped_axes = { Var() };
    EXPECT_ANY_THROW(spe::EvaluateLoopScheduleTraffic(malformed, macro));
}

TEST(SpeConstantMatmulScheduleTest, ResidencyStampSurvivesIdentityAndRejectsMalformedLists) {
    namespace spe = ::cinn::hlir::spe;
    ConstantScheduleFixture fixture(16, 64, 32);
    auto                    problem = fixture.Declare(32, true);
    for (size_t budget : { size_t{ 0 }, size_t{ 393216 } }) {
        const auto decision = spe::SolveLoopSchedule(problem, budget);
        EXPECT_EQ(decision.staged_read_operands, (std::vector<int64_t>{ 1 }));
        const auto encoded = framework::EncodeScheduleEntry(decision, nullptr);
        EXPECT_EQ(framework::DecodeScheduleEntry(encoded).decision.staged_read_operands, decision.staged_read_operands);
    }
    for (const char * bad : { "mi,ni|||", "mi,ni|||-1", "mi,ni|||1,1", "mi,ni|||1,", "mi,ni|||1x" }) {
        EXPECT_ANY_THROW(framework::DecodeScheduleEntry(bad));
    }
    const auto none = spe::SolveLoopScheduleCandidates({ fixture.Declare(32, false), problem }, 0);
    EXPECT_FALSE(none.result.solved);
    EXPECT_EQ(none.problem_index, 0U);
}

TEST(TileCompilerMatmulAccessTest, TransposeFlagsKeepContractionWhole) {
    ::paddle::dialect::RegisterOperatorDialect();
    auto * context = ::pir::IrContext::Instance();
    for (bool tx : { false, true }) {
        for (bool ty : { false, true }) {
            SCOPED_TRACE(::testing::Message() << "transpose=" << tx << "," << ty);
            ::pir::Program             program(context);
            ::pir::Builder             builder(context, program.block());
            const std::vector<int64_t> a   = tx ? std::vector<int64_t>{ 2, 5, 17 } : std::vector<int64_t>{ 2, 17, 5 };
            const std::vector<int64_t> b   = ty ? std::vector<int64_t>{ 2, 11, 5 } : std::vector<int64_t>{ 2, 5, 11 };
            auto                       arg = [&](const auto & shape) {
                return program.block()->AddArg(
                    ::pir::DenseTensorType::get(context, ::pir::Float32Type::get(context), ::common::make_ddim(shape)));
            };
            const auto lhs = arg(a), rhs = arg(b);
            const auto op = builder.Build<::paddle::dialect::MatmulMmt4dOp>(
                lhs, rhs, ::pir::Value{}, 8, 32, 8, tx, ty, true, 136, ::pir::Value{}, ::pir::Value{}, ::pir::Value{},
                ::pir::Value{}, ::pir::Value{}, ::pir::Value{}, "float");
            framework::LogicalShapeTable shapes{
                { lhs,          a             },
                { rhs,          b             },
                { op.result(0), { 2, 17, 11 } }
            };
            const auto access =
                framework::GetSpmdParallelInterface("matmul_mmt4d")->DescribeTileAccess(*op.operation(), shapes);
            ASSERT_EQ(access.tensor_reads.size(), 2U);
            for (const auto & read : access.tensor_reads) {
                const bool left      = read.operand_index == 0;
                const auto free_axis = left ? (tx ? 2 : 1) : (ty ? 1 : 2);
                EXPECT_EQ(read.input_axes[free_axis].kind, framework::AxisAccessKind::kMapped);
                EXPECT_EQ(read.input_axes[free_axis].output_axis, left ? 1 : 2);
                EXPECT_EQ(read.input_axes[3 - free_axis].kind, framework::AxisAccessKind::kFull);
            }
        }
    }
}

TEST(TileCompilerRuntimeMatmulBoundaryTest, RejectsBroadcastBeforeMappingLeadingAxes) {
    ::paddle::dialect::RegisterOperatorDialect();
    auto * context = ::pir::IrContext::Instance();
    for (bool unequal_rank : { false, true }) {
        ::pir::Program program(context);
        ::pir::Builder builder(context, program.block());
        const auto     arg = [&](const std::vector<int64_t> & shape) {
            return program.block()->AddArg(
                ::pir::DenseTensorType::get(context, ::pir::Float32Type::get(context), ::common::make_ddim(shape)));
        };
        const std::vector<int64_t> a =
            unequal_rank ? std::vector<int64_t>{ 32, 67 } : std::vector<int64_t>{ 1, 32, 67 };
        const std::vector<int64_t> b{ 3, 67, 32 }, out{ 3, 32, 32 };
        const auto                 lhs = arg(a), rhs = arg(b);
        const auto                 mm =
            builder.Build<::paddle::dialect::MatmulMmt4dOp>(lhs, rhs, ::pir::Value{}, 8, 32, 8, false, false, true, 1);
        framework::LogicalShapeTable shapes{
            { lhs,          a   },
            { rhs,          b   },
            { mm.result(0), out }
        };
        EXPECT_ANY_THROW(
            framework::GetSpmdParallelInterface("matmul_mmt4d")->DescribeTileAccess(*mm.operation(), shapes));
    }
}

TEST(TileCompilerRuntimeMatmulBoundaryTest, EqualBatchExtentsReachKernelLowering) {
    // Equal numeric batch extents must not depend on the identity of the
    // independently constructed IR expressions bound to the two inputs.
    SpineGraphTestBuilder builder("equal_batch_runtime_matmul");
    builder.AddInput("lhs", { 2, 17, 5 }, ::spacemit::core::dtype::kFloat16);
    builder.AddInput("rhs", { 2, 5, 11 }, ::spacemit::core::dtype::kFloat16);
    builder.AddOutput("out", { 2, 17, 11 }, ::spacemit::core::dtype::kFloat16);
    builder.AddNode("matmul", "MatMul", { "lhs", "rhs" }, { "out" });
    auto graph    = builder.Build();
    auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
    auto lowered      = framework::TileCompilerLowerWithMetadata(imported, K3Option(1));
    bool found_kernel = false;
    for (const auto & function : lowered.module->functions) {
        const auto calls =
            ::cinn::ir::ir_utils::CollectIRNodes(function->body_block, [](const ::cinn::ir::Expr * expr) {
                const auto * call = expr->As<::cinn::ir::Call>();
                return call && (call->name == "spe_mmt4d" || call->name == "spe_mmt4d_transb");
            });
        found_kernel |= !calls.empty();
    }
    EXPECT_TRUE(found_kernel);
}

TEST(TileCompilerMatmulAccessTest, ConstantWeightTransposeUsesCanonicalFlag) {
    ::paddle::dialect::RegisterOperatorDialect();
    auto *         context = ::pir::IrContext::Instance();
    ::pir::Program program(context);
    ::pir::Builder builder(context, program.block());
    const auto     arg = [&](const ::spacemit::core::SpineDims & shape) {
        return program.block()->AddArg(
            ::pir::DenseTensorType::get(context, ::pir::Float16Type::get(context), ::common::make_ddim(shape)));
    };
    for (bool transB : { false, true }) {
        const auto rhs  = arg(transB ? ::spacemit::core::SpineDims{ 65, 9 } : ::spacemit::core::SpineDims{ 9, 65 });
        auto       pack = builder.Build<::paddle::dialect::MatmulMmt4dPackWeightOp>(rhs, 32, 8, transB, false);
        EXPECT_EQ(pack.transB(), transB);
        EXPECT_EQ(pack->attribute("transB").dyn_cast<::pir::BoolAttribute>().data(), transB);
        // Both physical orientations must yield three N blocks and two K blocks.
        EXPECT_EQ(::pir::ValueDims(pack.result(0)), (::spacemit::core::SpineDims{ 3, 2, 32, 8 }));
        auto matrix = builder.Build<::paddle::dialect::MatmulMmt4dConstantOp>(
            arg({ 3, 9 }), pack.result(0), ::pir::Value{}, ::pir::Value{}, ::pir::Value{}, ::pir::Value{},
            std::vector<int64_t>{ 3, 65 }, 16, 32, 8, 0, transB, false);
        EXPECT_EQ(matrix.transB(), transB);
        EXPECT_EQ(matrix->attribute("transB").dyn_cast<::pir::BoolAttribute>().data(), transB);
    }
}

// The epilogue indexes bias by global N and may copy the complete tail-padded
// vector. A column tile must therefore retain full parameter backing.
TEST(TileCompilerMatmulAccessTest, RuntimeBiasRetainsFullBacking) {
    ::paddle::dialect::RegisterOperatorDialect();
    auto *         context = ::pir::IrContext::Instance();
    ::pir::Program program(context);
    ::pir::Builder builder(context, program.block());
    const auto     arg = [&](const ::spacemit::core::SpineDims & shape) {
        return program.block()->AddArg(
            ::pir::DenseTensorType::get(context, ::pir::Float32Type::get(context), ::common::make_ddim(shape)));
    };
    const auto lhs = arg({ 3, 13 }), rhs = arg({ 13, 35 }), bias = arg({ 35 });
    const auto mm = builder.Build<::paddle::dialect::MatmulMmt4dOp>(lhs, rhs, bias, 16, 32, 8, false, false, false, 8);
    framework::LogicalShapeTable shapes{
        { lhs,          { 3, 13 }  },
        { rhs,          { 13, 35 } },
        { bias,         { 35 }     },
        { mm.result(0), { 3, 35 }  }
    };
    const auto access =
        framework::GetSpmdParallelInterface("matmul_mmt4d")->DescribeTileAccess(*mm.operation(), shapes);
    ASSERT_EQ(access.tensor_reads.size(), 3U);
    const auto bias_read = std::find_if(access.tensor_reads.begin(), access.tensor_reads.end(),
                                        [](const auto & read) { return read.operand_index == 2; });
    ASSERT_NE(bias_read, access.tensor_reads.end());
    ASSERT_EQ(bias_read->input_axes.size(), 1U);
    EXPECT_EQ(bias_read->input_axes[0].kind, framework::AxisAccessKind::kFull);
}

TEST(TileCompilerRuntimeMatmulBiasTest, SpecializationUsesLogicalColumnsAndFloatEpilogue) {
    for (bool tx : { false, true }) {
        for (bool ty : { false, true }) {
            for (int64_t n : { 13, 35 }) {
                SCOPED_TRACE(::testing::Message() << "transpose=" << tx << "," << ty << " N=" << n);
                SpineGraphTestBuilder builder("runtime_bias_contract");
                builder.AddInput("lhs",
                                 tx ? ::spacemit::core::SpineDims{ 13, 3 } : ::spacemit::core::SpineDims{ 3, 13 },
                                 ::spacemit::core::dtype::kFloat16);
                builder.AddInput("rhs",
                                 ty ? ::spacemit::core::SpineDims{ n, 13 } : ::spacemit::core::SpineDims{ 13, n },
                                 ::spacemit::core::dtype::kFloat16);
                builder.AddInput("bias", { n }, ::spacemit::core::dtype::kFloat16);
                builder.AddOutput("out", { 3, n }, ::spacemit::core::dtype::kFloat16);
                auto & gemm = builder.AddNode("mm", "Gemm", { "lhs", "rhs", "bias" }, { "out" });
                gemm.AddAttribute("transA", static_cast<int>(tx));
                gemm.AddAttribute("transB", static_cast<int>(ty));
                auto graph    = builder.Build();
                auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
                for (const auto & op : *imported.program->block()) {
                    if (op.name() == "pd_op.matmul") {
                        ASSERT_TRUE(op.attribute("transA").isa<::pir::BoolAttribute>());
                        ASSERT_TRUE(op.attribute("transB").isa<::pir::BoolAttribute>());
                        EXPECT_EQ(op.attribute("transA").dyn_cast<::pir::BoolAttribute>().data(), tx);
                        EXPECT_EQ(op.attribute("transB").dyn_cast<::pir::BoolAttribute>().data(), ty);
                    }
                }
                ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
                framework::RunPassesTargetSpecialization(imported, K3Option(4));
                size_t count = 0;
                for (const auto & op : *imported.program->block()) {
                    if (op.name() != "pd_op.matmul_mmt4d") {
                        continue;
                    }
                    ++count;
                    EXPECT_EQ(op.attribute("transA").dyn_cast<::pir::BoolAttribute>().data(), tx);
                    EXPECT_EQ(op.attribute("transB").dyn_cast<::pir::BoolAttribute>().data(), ty);
                    EXPECT_TRUE(::pir::ValueDtype(op.operand_source(2)).isa<::pir::Float32Type>())
                        << "AddBias always reads float, including an FP16 runtime bias";
                }
                EXPECT_EQ(count, 1U);
            }
        }
    }
}

TEST(TileCompilerRuntimeMatmulBiasTest, BroadcastMatrixBiasIsNotAPerColumnVector) {
    SpineGraphTestBuilder builder("runtime_matrix_bias");
    builder.AddInput("lhs", { 3, 13 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("rhs", { 13, 35 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("bias", { 3, 35 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("out", { 3, 35 }, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("mm", "Gemm", { "lhs", "rhs", "bias" }, { "out" });
    auto graph    = builder.Build();
    auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
    EXPECT_ANY_THROW(framework::RunPassesTargetSpecialization(imported, K3Option(4)));
}

TEST(TileCompilerRuntimeMatmulBiasTest, DirectSpecializedOpRejectsHalfBiasAtLowering) {
    namespace spe = ::cinn::hlir::spe;
    namespace ir  = ::cinn::ir;
    ::paddle::dialect::RegisterOperatorDialect();
    auto *         context = ::pir::IrContext::Instance();
    ::pir::Program program(context);
    ::pir::Builder builder(context, program.block());
    const auto     arg = [&](const ::spacemit::core::SpineDims & shape, bool half = false) {
        const ::pir::Type dtype =
            half ? ::pir::Type(::pir::Float16Type::get(context)) : ::pir::Type(::pir::Float32Type::get(context));
        return program.block()->AddArg(::pir::DenseTensorType::get(context, dtype, ::common::make_ddim(shape)));
    };
    const auto lhs = arg({ 3, 13 }), rhs = arg({ 13, 35 }), bias = arg({ 35 }, true);
    const auto mm = builder.Build<::paddle::dialect::MatmulMmt4dOp>(lhs, rhs, bias, 16, 32, 8, false, false, false, 8);
    const auto bind = [&](const char * name, const ::spacemit::core::SpineDims & shape, bool half = false) {
        std::vector<ir::Expr> dims, zero(shape.size(), ir::Expr(int64_t{ 0 }));
        for (auto dim : shape) {
            dims.emplace_back(dim);
        }
        return spe::BindTileStorageView(
            spe::MakeTempTensor(name, dims, (half ? ::cinn::common::Float16() : ::cinn::common::Float(32))),
            spe::Residency::kDdr, framework::LogicalDomain(shape), zero, framework::LogicalDomain(shape));
    };
    spe::TileOutput output;
    output.storage          = bind("invalid_bias_out", { 3, 35 });
    output.iteration_region = output.defined_region = output.storage.logical_domain;
    framework::LogicalShapeTable shapes{
        { lhs,          { 3, 13 }  },
        { rhs,          { 13, 35 } },
        { bias,         { 35 }     },
        { mm.result(0), { 3, 35 }  }
    };
    const auto access =
        framework::GetSpmdParallelInterface("matmul_mmt4d")->DescribeTileAccess(*mm.operation(), shapes);
    std::vector<std::optional<size_t>> indices(mm.operation()->num_operands());
    indices[0] = 0;
    indices[1] = 1;
    indices[2] = 2;
    auto invocation =
        spe::MakeOpTileInvocation(mm.operation(), indices,
                                  { bind("invalid_bias_lhs", { 3, 13 }), bind("invalid_bias_rhs", { 13, 35 }),
                                    bind("invalid_bias", { 35 }, true) },
                                  { output }, access);
    spe::VerifyInvocationCoverage(&invocation, {}, {});
    try {
        spe::LowerMatmulMmt4d(invocation, {});
        FAIL() << "a directly constructed op must not expose half storage through a float AddBias pointer";
    } catch (const std::exception & error) {
        EXPECT_NE(std::string(error.what()).find("FP32 bias"), std::string::npos);
    }
}

TEST(TileCompilerRuntimeMatmulScheduleTest, ColumnTileFitsWhenFullRhsExceedsTcm) {
    namespace spe = ::cinn::hlir::spe;
    using ::cinn::ir::Expr;
    ::paddle::dialect::RegisterOperatorDialect();
    auto *         context = ::pir::IrContext::Instance();
    ::pir::Program program(context);
    ::pir::Builder builder(context, program.block());
    const auto     arg = [&](const ::spacemit::core::SpineDims & shape) {
        return program.block()->AddArg(
            ::pir::DenseTensorType::get(context, ::pir::Float16Type::get(context), ::common::make_ddim(shape)));
    };
    const auto mm = builder.Build<::paddle::dialect::MatmulMmt4dOp>(arg({ 1, 513 }), arg({ 513, 1003 }), ::pir::Value{},
                                                                    16, 32, 8, false, false, false, 0);
    const auto decl   = spe::DeclareMatmulMmt4dSchedule(mm, 513, 65, 1003, { Expr(int64_t{ 1 }), Expr(int64_t{ 256 }) },
                                                        { 1, 256 }, 2, 393216);
    const auto solved = spe::SolveLoopScheduleCandidates({ decl.problem }, 393216).result;
    ASSERT_TRUE(solved.solved) << "the packed RHS belongs to this N tile, not all logical columns";
    EXPECT_EQ(spe::EvaluateScratchFootprint(decl.problem, solved.decision), (16 + 256) * 520 * 2);
    EXPECT_EQ(decl.rhs_nc, 8);
    auto rhs_only = decl.problem;
    rhs_only.calls.erase(std::remove_if(rhs_only.calls.begin(), rhs_only.calls.end(),
                                        [](const auto & call) { return call.id != spe::kCallPackRhs; }),
                         rhs_only.calls.end());
    EXPECT_EQ(spe::EvaluateLoopScheduleTraffic(rhs_only, solved.decision).ddr_read_bytes, 256 * 513 * 2);
}

TEST(TileCompilerRuntimeMatmulScheduleTest, EmittedPackUsesStaticCapacityWithSymbolicTail) {
    namespace spe = ::cinn::hlir::spe;
    namespace ir  = ::cinn::ir;
    ::paddle::dialect::RegisterOperatorDialect();
    auto * context = ::pir::IrContext::Instance();
    for (bool scratch : { false, true }) {
        for (bool ty : { false, true }) {
            SCOPED_TRACE(::testing::Message() << "scratch=" << scratch << " transB=" << ty);
            ::pir::Program program(context);
            ::pir::Builder builder(context, program.block());
            const auto     arg = [&](const ::spacemit::core::SpineDims & shape) {
                return program.block()->AddArg(
                    ::pir::DenseTensorType::get(context, ::pir::Float32Type::get(context), ::common::make_ddim(shape)));
            };
            const ::spacemit::core::SpineDims rhs_shape =
                ty ? std::vector<int64_t>{ 131, 13 } : std::vector<int64_t>{ 13, 131 };
            const auto lhs = arg({ 3, 13 }), rhs = arg(rhs_shape);
            const auto mm = builder.Build<::paddle::dialect::MatmulMmt4dOp>(lhs, rhs, ::pir::Value{}, 16, 32, 8, false,
                                                                            ty, false, 0);
            framework::OperationTilePlan plan;
            plan.source_op    = mm.operation();
            plan.output_shape = { 3, 131 };
            plan.tile_axes    = {
                { 1, 131, 64, 3 }
            };
            plan.tile_count    = 3;
            plan.parallel_grid = 4;
            framework::WriteOperationTilePlan(mm.operation(), plan);
            const auto bind = [&](const char * name, const ::spacemit::core::SpineDims & shape) {
                std::vector<ir::Expr> dims, zero(shape.size(), ir::Expr(int64_t{ 0 }));
                for (auto dim : shape) {
                    dims.emplace_back(dim);
                }
                return spe::BindTileStorageView(spe::MakeTempTensor(name, dims, ::cinn::common::Float(32)),
                                                spe::Residency::kDdr, framework::LogicalDomain(shape), zero,
                                                framework::LogicalDomain(shape));
            };
            const ir::Var   worker("worker", ::cinn::common::Int(64));
            const ir::Expr  begin    = ir::Expr(worker) * ir::Expr(int64_t{ 64 });
            const ir::Expr  active   = ir::Min::Make(ir::Expr(int64_t{ 64 }), ir::Expr(int64_t{ 131 }) - begin);
            const int64_t   capacity = scratch ? 96 : 64;
            spe::TileOutput output;
            output.iteration_region             = framework::LogicalDomain({ 3, 131 });
            output.iteration_region.axes.back() = { begin, active };
            output.defined_region               = output.iteration_region;
            output.storage                      = scratch ?
                                                      spe::BindTileStorageView(
                                     spe::MakeTempTensor("runtime_out", { ir::Expr(int64_t{ 3 }), ir::Expr(capacity) },
                                                                              ::cinn::common::Float(32)),
                                     spe::Residency::kTcmScratch, framework::LogicalDomain({ 3, 131 }),
                                     { ir::Expr(int64_t{ 0 }), begin }, output.iteration_region) :
                                                      bind("runtime_out", { 3, 131 });
            // This invocation defines only its worker tile, even when the DDR
            // allocation spans the complete logical output.
            output.storage.available_region     = output.defined_region;
            framework::LogicalShapeTable shapes{
                { lhs,          { 3, 13 }  },
                { rhs,          rhs_shape  },
                { mm.result(0), { 3, 131 } }
            };
            const auto access =
                framework::GetSpmdParallelInterface("matmul_mmt4d")->DescribeTileAccess(*mm.operation(), shapes);
            std::vector<std::optional<size_t>> operand_indices(mm.operation()->num_operands());
            operand_indices[0] = 0;
            operand_indices[1] = 1;
            auto invocation    = spe::MakeOpTileInvocation(
                mm.operation(), operand_indices, { bind("runtime_lhs", { 3, 13 }), bind("runtime_rhs", rhs_shape) },
                { output }, access);
            spe::VerifyInvocationCoverage(&invocation, { worker }, { 3 });
            const auto declared = spe::DeclareMatmulMmt4dSchedule(
                mm, 13, 2, 131, { ir::Expr(int64_t{ 3 }), ir::Expr(capacity) }, { 3, capacity }, 4, 393216);
            spe::TileLoweringContext lowering;
            lowering.schedule_budget = 393216;
            const auto decision      = spe::SolveLoopSchedule(declared.problem, 393216);
            lowering.external_loop_schedule =
                framework::DecodeScheduleEntry(framework::EncodeScheduleEntry(decision, nullptr)).decision;
            const auto body      = spe::LowerMatmulMmt4d(invocation, lowering);
            const auto calls     = ir::ir_utils::CollectIRNodes(body, [](const ir::Expr * expr) {
                const auto * call = expr->As<ir::Call>();
                return call && call->name == "spe_pack";
            });
            size_t     rhs_packs = 0;
            for (const auto & expression : calls) {
                const auto * call  = expression.As<ir::Call>();
                const auto * input = call->read_args[0].as_tensor();
                if (input->name != "runtime_rhs") {
                    continue;
                }
                ++rhs_packs;
                const auto * packed = call->read_args[3].as_tensor();
                EXPECT_EQ(packed->shape[0].as_int64(), capacity / 32);
                EXPECT_EQ(call->read_args[7].As<ir::Call>()->read_args[0].as_int64(), capacity / 32);
                auto source_offset = ir::ir_utils::IRCopy(call->read_args[1]);
                ::cinn::optim::ReplaceVarWithExpr(&source_offset, worker, ir::Expr(int64_t{ 2 }));
                EXPECT_EQ(framework::SimplifyTileExpr(source_offset).as_int64(), 128 * (ty ? 13 : 1) * 4);
                auto count = ir::ir_utils::IRCopy(call->read_args[6].As<ir::Call>()->read_args[0]);
                ::cinn::optim::ReplaceVarWithExpr(&count, worker, ir::Expr(int64_t{ 2 }));
                EXPECT_EQ(framework::SimplifyTileExpr(count).as_int64(), 3);
            }
            EXPECT_EQ(rhs_packs, 1U);
        }
    }
}

TEST(TileCompilerMatmulRowsTest, SharedWeightsAmortizePaddedRowsWithoutLosingEpilogue) {
    for (const auto & shape : {
             ::spacemit::core::SpineDims{ 197, 1,  768 },
             ::spacemit::core::SpineDims{ 2,   19, 13  }
    }) {
        auto graph    = BuildConstantMatmulRows(ModelPrecision::kF16, shape, 35, true);
        auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        size_t frontend_matrices = 0;
        for (auto & op : *imported.program->block()) {
            if (op.name() != "pd_op.matmul") {
                continue;
            }
            ++frontend_matrices;
            EXPECT_EQ(::common::vectorize(op.result(0).type().dyn_cast<::pir::DenseTensorType>().dims()),
                      (::spacemit::core::SpineDims{ shape[0], shape[1], 35 }))
                << "the target-independent frontend must preserve the logical batch and row frame";
        }
        EXPECT_EQ(frontend_matrices, 1U);
        framework::RunPassesTargetSpecialization(imported, K3Option(4));
        size_t matrices = 0;
        for (auto & op : *imported.program->block()) {
            if (!op.isa<::paddle::dialect::MatmulMmt4dConstantOp>()) {
                continue;
            }
            ++matrices;
            const auto mm   = op.dyn_cast<::paddle::dialect::MatmulMmt4dConstantOp>();
            const auto type = mm.result(0).type().dyn_cast<::pir::DenseTensorType>();
            EXPECT_EQ(::common::vectorize(type.dims()), (::spacemit::core::SpineDims{ shape[0] * shape[1], 35 }))
                << "independent rows sharing weights must fill M blocks across batch boundaries";
            EXPECT_TRUE(mm.operand_source(3)) << "row folding must follow and retain Relu epilogue fusion";
        }
        EXPECT_EQ(matrices, 1U);
        ASSERT_EQ(imported.outputs.size(), 1U);
        const auto type = imported.outputs[0].type().dyn_cast<::pir::DenseTensorType>();
        EXPECT_EQ(::common::vectorize(type.dims()), (::spacemit::core::SpineDims{ shape[0], shape[1], 35 }))
            << "external output handles retain the original rank and shape";
    }
}

TEST(TileCompilerMatmulRowsTest, RankTwoDoesNotAcquireViewBoundaries) {
    for (const auto & shape : {
             ::spacemit::core::SpineDims{ 197, 768 },
             ::spacemit::core::SpineDims{ 32,  13  }
    }) {
        auto graph    = BuildConstantMatmulRows(ModelPrecision::kF16, shape, 35);
        auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        framework::RunPassesTargetSpecialization(imported, K3Option(4));
        auto expected   = shape;
        expected.back() = 35;
        size_t matrices = 0;
        for (auto & op : *imported.program->block()) {
            if (!op.isa<::paddle::dialect::MatmulMmt4dConstantOp>()) {
                continue;
            }
            ++matrices;
            EXPECT_EQ(::common::vectorize(op.result(0).type().dyn_cast<::pir::DenseTensorType>().dims()), expected);
            EXPECT_EQ(imported.outputs[0], op.result(0)) << "a canonical matrix must not acquire view boundaries";
        }
        EXPECT_EQ(matrices, 1U);
    }
}

TEST(TileCompilerMatmulRowsTest, OnlyTargetPaddingSavingsJustifyViewBoundaries) {
    for (const auto precision : { ModelPrecision::kF16, ModelPrecision::kF32 }) {
        for (const auto rows : { int64_t{ 16 }, int64_t{ 15 }, int64_t{ 9 } }) {
            SCOPED_TRACE(rows);
            auto graph    = BuildConstantMatmulRows(precision, { 2, rows, 13 }, 35);
            auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
            ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
            for (auto & op : *imported.program->block()) {
                if (op.name() == "pd_op.matmul") {
                    EXPECT_EQ(::pir::ValueDims(op.result(0)), (::spacemit::core::SpineDims{ 2, rows, 35 }));
                }
            }
            framework::RunPassesTargetSpecialization(imported, K3Option(4));
            // K3 FP16 uses M=16 blocks and FP32 uses M=8 blocks. Joining
            // two nine-row batches removes one padded block only for FP32.
            const bool                        saves_padding = precision == ModelPrecision::kF32 && rows == 9;
            const ::spacemit::core::SpineDims expected = saves_padding ? ::spacemit::core::SpineDims{ 2 * rows, 35 } :
                                                                         ::spacemit::core::SpineDims{ 2, rows, 35 };
            size_t                            matrices = 0, views = 0;
            for (auto & op : *imported.program->block()) {
                views += op.name() == "pd_op.reshape";
                if (op.name() == "pd_op.matmul_mmt4d_constant") {
                    ++matrices;
                    EXPECT_EQ(::pir::ValueDims(op.result(0)), expected);
                }
            }
            EXPECT_EQ(matrices, 1U);
            EXPECT_EQ(views, saves_padding ? 2U : 0U)
                << "a batch boundary alone does not justify flatten/restore groups";
            EXPECT_EQ(::pir::ValueDims(imported.outputs[0]), (::spacemit::core::SpineDims{ 2, rows, 35 }));
        }
    }
}

TEST(TileCompilerMatmulRowsTest, UnsupportedInputsRetainTheirOriginalContract) {
    for (int scenario = 0; scenario < 6; ++scenario) {
        SCOPED_TRACE(scenario);
        auto               graph    = BuildConstantMatmulRows(ModelPrecision::kF16, { 2, 19, 13 }, 35);
        auto               imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        ::pir::Operation * mm       = nullptr;
        for (auto & op : *imported.program->block()) {
            if (op.name() == "pd_op.matmul") {
                mm = &op;
            }
        }
        ASSERT_NE(mm, nullptr);
        auto * ctx = mm->ir_context();
        if (scenario < 3) {
            auto shape = ::spacemit::core::SpineDims{ 2, 19, 13 };
            shape[0]   = scenario == 0 ? -1 : scenario == 1 ? 0 : std::numeric_limits<int64_t>::max();
            mm->operand_source(0).set_type(::pir::MakeTensorType(ctx, ::pir::ValueDtype(mm->operand_source(0)), shape));
            shape.back() = 35;
            mm->result(0).set_type(::pir::MakeTensorType(ctx, ::pir::ValueDtype(mm->result(0)), shape));
        } else if (scenario == 3) {
            imported.tensor_data.RemoveInitializer(mm->operand_source(1));
        } else if (scenario == 4) {
            mm->set_attribute("transA", ::pir::BoolAttribute::get(ctx, true));
        } else {
            // An explicit nonfloating encoding must not enter this float rewrite.
            mm->set_attribute("precision", ::pir::StrAttribute::get(ctx, "int8"));
        }
        const auto             original = mm->result(0);
        ::pir::PassManager     manager(ctx);
        auto                   pass = ::cinn::dialect::ir::CreateMatmulRowsPass(K3Option(4).target);
        ::pir::PirGraphContext pass_graph{ imported.outputs, &imported.tensor_data };
        pass_graph.Attach(*pass);
        manager.AddPass(std::move(pass));
        ASSERT_TRUE(manager.Run(imported.program.get()));
        EXPECT_EQ(imported.outputs[0], original);
    }
}

TEST(TileCompilerMatmulRowsTest, ClipBoundsRetainDefinitionOrder) {
    auto   graph      = BuildConstantMatmulRows(ModelPrecision::kF16, { 2, 19, 13 }, 35, true);
    auto   imported   = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    auto & block      = *imported.program->block();
    auto * activation = imported.outputs[0].defining_op();
    ASSERT_EQ(activation->name(), "pd_op.relu");
    auto *     ctx         = activation->ir_context();
    const auto scalar_type = ::pir::MakeTensorType(ctx, ::pir::Float16Type::get(ctx), { 1 });
    const auto scalar      = block.AddArg(scalar_type);
    // A runtime bound defined after MatMul must still dominate the new Clip.
    auto *     bound       = ::pir::CreateOpBefore(activation, block, "pd_op.relu", { scalar }, {}, scalar_type);
    auto *     clip =
        ::pir::CreateOpBefore(activation, block, "pd_op.clip", { activation->operand_source(0), bound->result(0), {} },
                              {}, activation->result(0).type());
    imported.outputs[0] = clip->result(0);
    activation->Erase();
    ::pir::PassManager     manager(ctx);
    auto                   pass = ::cinn::dialect::ir::CreateMatmulRowsPass(K3Option(4).target);
    ::pir::PirGraphContext pass_graph{ imported.outputs, &imported.tensor_data };
    pass_graph.Attach(*pass);
    manager.AddPass(std::move(pass));
    ASSERT_TRUE(manager.Run(imported.program.get()));
    bool   saw_bound = false;
    size_t clips     = 0;
    for (auto & op : block) {
        if (&op == bound) {
            saw_bound = true;
        }
        if (op.name() != "pd_op.clip") {
            continue;
        }
        ++clips;
        EXPECT_TRUE(saw_bound) << "moving the epilogue before its runtime bound breaks SSA dominance";
        EXPECT_EQ(op.operand_source(1), bound->result(0));
        EXPECT_EQ(::pir::ValueDims(op.result(0)), (::spacemit::core::SpineDims{ 38, 35 }));
    }
    EXPECT_EQ(clips, 1U);
    EXPECT_EQ(::pir::ValueDims(imported.outputs[0]), (::spacemit::core::SpineDims{ 2, 19, 35 }));
}

TEST(TileCompilerMatmulRowsTest, OnlyColumnBiasSurvivesRowCollapse) {
    for (const auto & bias_shape : {
             ::spacemit::core::SpineDims{ 35 },
             ::spacemit::core::SpineDims{ 2, 19, 35 }
    }) {
        auto   graph    = BuildConstantMatmulRows(ModelPrecision::kF16, { 2, 19, 13 }, 35);
        auto   imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * mm       = imported.outputs[0].defining_op();
        ASSERT_EQ(mm->name(), "pd_op.matmul");
        auto * ctx = mm->ir_context();
        auto   bias =
            imported.program->block()->AddArg(::pir::MakeTensorType(ctx, ::pir::Float16Type::get(ctx), bias_shape));
        mm->operand(2).set_source(bias);
        const auto             original = mm->result(0);
        ::pir::PassManager     manager(ctx);
        auto                   pass = ::cinn::dialect::ir::CreateMatmulRowsPass(K3Option(4).target);
        ::pir::PirGraphContext pass_graph{ imported.outputs, &imported.tensor_data };
        pass_graph.Attach(*pass);
        manager.AddPass(std::move(pass));
        ASSERT_TRUE(manager.Run(imported.program.get()));
        if (bias_shape.size() > 1) {
            EXPECT_EQ(imported.outputs[0], original) << "batch/row bias cannot retain its broadcasting shape";
        } else {
            auto * folded = imported.outputs[0].defining_op()->operand_source(0).defining_op();
            EXPECT_EQ(::pir::ValueDims(folded->result(0)), (::spacemit::core::SpineDims{ 38, 35 }));
            EXPECT_EQ(folded->operand_source(2), bias);
        }
    }
}

TEST(TileCompilerMatmulRowsTest, RestoredRoleDeclarationsAreChecked) {
    using Role    = ::paddle::dialect::AxisRole;
    auto graph    = BuildConstantMatmulRows(ModelPrecision::kF16, { 2, 19, 13 }, 35);
    auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
    framework::RunPassesTargetSpecialization(imported, K3Option(4));
    auto * restored = imported.outputs[0].defining_op();
    ASSERT_NE(restored, nullptr);
    const auto roles = ::paddle::dialect::GetReshapeResultRoles(restored);
    ASSERT_TRUE(roles.has_value());
    EXPECT_EQ(*roles, (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
    EXPECT_TRUE(restored->HasAttribute("result_axis_roles"));
    EXPECT_FALSE(restored->HasAttribute("spine.reshape_result_roles"));
    const auto declaration = restored->attribute("result_axis_roles");
    auto *     context     = restored->ir_context();
    for (auto invalid :
         std::vector<::pir::Attribute>{ ::pir::StrAttribute::get(context, "batch,spatial,channel"),
                                        ::pir::ArrayAttribute::get(context, { ::pir::Int64Attribute::get(context, 0),
                                                                              ::pir::Int64Attribute::get(context, 1),
                                                                              ::pir::Int64Attribute::get(context, 2) }),
                                        ::pir::ArrayAttribute::get(context, {}) }) {
        restored->set_attribute("result_axis_roles", invalid);
        EXPECT_ANY_THROW(::paddle::dialect::GetReshapeResultRoles(restored));
    }
    restored->set_attribute("result_axis_roles", declaration);
    EXPECT_ANY_THROW(::paddle::dialect::SetReshapeResultRoles(restored, { Role::kSpatial, Role::kChannel }));
    EXPECT_ANY_THROW(
        ::paddle::dialect::SetReshapeResultRoles(restored, { Role::kBatch, static_cast<Role>(99), Role::kChannel }));
    auto * matrix = restored->operand_source(0).defining_op();
    EXPECT_ANY_THROW(::paddle::dialect::SetReshapeResultRoles(matrix, { Role::kSpatial, Role::kChannel }));
    // The ordinary input reshape carries no semantic override.
    EXPECT_FALSE(::paddle::dialect::GetReshapeResultRoles(matrix->operand_source(0).defining_op()).has_value());
}

TEST(TileCompilerMatmulRowsTest, SequenceFirstProducerPreservesSpatialRoleAcrossResidualAdd) {
    using Role                = ::paddle::dialect::AxisRole;
    const auto            f32 = ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder("sequence_first_matmul_rows_residual");
    builder.AddInput("x4", { 1, 1, 197, 768 }, f32);
    builder.AddTensor("x_bsc", { 1, 197, 768 }, f32);
    builder.AddTensor("x_act", { 1, 197, 768 }, f32);
    builder.AddTensor("x_sbc", { 197, 1, 768 }, f32);
    builder.AddTensor("proj", { 197, 1, 768 }, f32);
    builder.AddTensor("skip", { 197, 1, 768 }, f32);
    builder.AddOutput("y", { 197, 1, 768 }, f32);
    builder.AddInitializer("weight", { 768, 768 }, f32);
    auto & sq = builder.AddNode("sq", "Squeeze", { "x4" }, { "x_bsc" });
    sq.SetSinceVersion(11);
    sq.AddAttribute("axes", std::vector<int64_t>{ 1 });
    builder.AddNode("act", "Relu", { "x_bsc" }, { "x_act" });
    builder.AddNode("to_sbc", "Transpose", { "x_act" }, { "x_sbc" })
        .AddAttribute("perm", std::vector<int64_t>{ 1, 0, 2 });
    builder.AddNode("mm", "MatMul", { "x_sbc", "weight" }, { "proj" });
    builder.AddNode("skip_t", "Transpose", { "x_bsc" }, { "skip" })
        .AddAttribute("perm", std::vector<int64_t>{ 1, 0, 2 });
    builder.AddNode("residual", "Add", { "proj", "skip" }, { "y" });

    auto graph    = builder.Build();
    auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
    framework::RunPassesTargetSpecialization(imported, K3Option(4));

    auto * add = imported.outputs[0].defining_op();
    ASSERT_NE(add, nullptr);
    ASSERT_EQ(add->name(), "pd_op.add");
    auto * restored = add->operand_source(0).defining_op();
    ASSERT_NE(restored, nullptr);
    ASSERT_EQ(restored->name(), "pd_op.reshape");
    EXPECT_FALSE(::paddle::dialect::GetReshapeResultRoles(restored).has_value())
        << "single non-singleton row prefix [197, 1, 768] must not overwrite spatial axis 0 with a batch fallback";
    auto * folded = restored->operand_source(0).defining_op();
    ASSERT_NE(folded, nullptr);
    ASSERT_TRUE(folded->isa<::paddle::dialect::MatmulMmt4dConstantOp>());
    EXPECT_EQ(::pir::ValueDims(folded->result(0)), (::spacemit::core::SpineDims{ 197, 768 }));

    const auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
    EXPECT_EQ(roles.at(add)[0], Role::kSpatial);
    EXPECT_EQ(roles.at(add)[2], Role::kChannel);
}

// These frontend normal forms follow index order and broadcast semantics, not
// a model name or a kernel tile size.
class FrontendCanonicalGraph {
  public:
    using Dims                    = std::vector<int64_t>;
    ::pir::IrContext *        ctx = ::pir::IrContext::Instance();
    ::pir::Program            program{ ctx };
    ::pir::TensorDataContext  constants;
    std::vector<::pir::Value> outputs;
    ::pir::Type               dtype;

    explicit FrontendCanonicalGraph(bool fp16 = false) :
        dtype(fp16 ? ::pir::Type(::pir::Float16Type::get(ctx)) : ::pir::Type(::pir::Float32Type::get(ctx))) {
        ::paddle::dialect::RegisterOperatorDialect();
    }

    ::pir::Value Arg(const Dims & dims) { return program.block()->AddArg(::pir::MakeTensorType(ctx, dtype, dims)); }

    ::pir::Value Constant(const Dims & dims, const std::vector<float> & data) {
        if (dtype.isa<::pir::Float16Type>()) {
            std::vector<phi::dtype::float16> values;
            values.reserve(data.size());
            for (float value : data) {
                values.emplace_back(value);
            }
            return constants.RegisterF16(program.block(), dims, values);
        }
        return constants.RegisterF32(program.block(), dims, data);
    }

    ::pir::Value Sections(bool constant) {
        auto value = program.block()->AddArg(::pir::MakeTensorType(ctx, ::pir::Int64Type::get(ctx), { 3 }));
        if (constant) {
            const int64_t        widths[] = { 2, 3, 4 };
            std::vector<uint8_t> bytes;
            bytes.resize(sizeof(widths));
            std::memcpy(bytes.data(), widths, sizeof(widths));
            constants.DeclareInitializer(value);
            constants.ReplaceConstant(value, std::move(bytes));
        }
        return value;
    }

    ::pir::Operation * Op(const char *              name,
                          std::vector<::pir::Value> inputs,
                          const std::vector<Dims> & dims,
                          ::pir::AttributeMap       attrs = {}) {
        std::vector<::pir::Type> types;
        for (const auto & shape : dims) {
            types.push_back(::pir::MakeTensorType(ctx, dtype, shape));
        }
        ::paddle::dialect::NormalizeQuantizationOperands(name, &inputs, &attrs, ctx);
        auto * op = ::pir::Operation::Create(inputs, attrs, types, ctx->GetRegisteredOpInfo(name));
        program.block()->push_back(op);
        return op;
    }

    ::pir::Attribute Array(const Dims & values) {
        std::vector<::pir::Attribute> attrs;
        for (auto x : values) {
            attrs.push_back(::pir::Int64Attribute::get(ctx, x));
        }
        return ::pir::ArrayAttribute::get(ctx, attrs);
    }

    ::pir::Value View(::pir::Value x, const Dims & dims) {
        return Op("pd_op.reshape",
                  {
                      x
        },
                  { dims }, { { "shape", Array(dims) } })
            ->result(0);
    }

    ::pir::Value Transpose(::pir::Value x, const Dims & perm) {
        Dims dims;
        for (auto i : perm) {
            dims.push_back(::pir::ValueDims(x)[i]);
        }
        return Op("pd_op.transpose",
                  {
                      x
        },
                  { dims }, { { "perm", Array(perm) } })
            ->result(0);
    }

    std::vector<::pir::Operation *> Find(const char * name) {
        std::vector<::pir::Operation *> result;
        for (auto & op : *program.block()) {
            if (op.name() == name) {
                result.push_back(&op);
            }
        }
        return result;
    }

    void Optimize() { ::cinn::tile_compiler::RunPassesFrontendStructure(&program, { outputs, &constants }); }
};

TEST(TileCompilerSegmentedReadTest, CoverageAndPhysicalBindingsAreCertifiedTogether) {
    namespace spe = ::cinn::hlir::spe;
    namespace ir  = ::cinn::ir;
    FrontendCanonicalGraph g;
    auto                   a = g.Arg({ 2, 5 }), b = g.Arg({ 2, 1 });
    auto *                 op   = g.Op("pd_op.concat",
                                       {
                         a, b
    },
                                       { { 2, 6 } }, { { "axis", ::pir::Int64Attribute::get(g.ctx, 1) } });
    const auto             bind = [&](const char * name, int64_t columns, int64_t origin, int64_t logical_columns) {
        const auto domain       = framework::LogicalDomain({ 2, logical_columns });
        auto       available    = framework::LogicalDomain({ 2, columns });
        available.axes[1].begin = ir::Expr(origin);
        return spe::BindTileStorageView(
            spe::MakeTempTensor(name, { ir::Expr(int64_t{ 2 }), ir::Expr(columns) }, ::cinn::common::Float(32)),
            spe::Residency::kDdr, domain, { ir::Expr(int64_t{ 0 }), ir::Expr(origin) }, available);
    };
    spe::TileOutput output;
    output.storage           = bind("seg_output", 6, 0, 6);
    output.storage.residency = spe::Residency::kTcmScratch;
    output.iteration_region = output.defined_region = output.storage.logical_domain;
    framework::LogicalShapeTable shapes{
        { a,             { 2, 5 } },
        { b,             { 2, 1 } },
        { op->result(0), { 2, 6 } }
    };
    const auto access     = framework::GetSpmdParallelInterface("concat")->DescribeTileAccess(*op, shapes);
    auto       invocation = spe::MakeOpTileInvocation(
        op, { size_t(0), size_t(1) }, { bind("seg_logical", 5, 0, 5), bind("seg_rhs", 1, 0, 1) }, { output }, access);
    invocation.operands[0].copy_sources = { bind("seg_left", 2, 0, 5), bind("seg_right", 3, 2, 5) };
    ASSERT_NO_THROW(spe::VerifyInvocationCoverage(&invocation, {}, {}));
    EXPECT_NO_THROW(spe::VerifyOperandAccess(invocation, 0, 0));
    // Coverage alone cannot preserve a certificate after a physical binding changes.
    auto changed                                  = invocation;
    changed.operands[0].copy_sources[1].origin[1] = ir::Expr(int64_t{ 1 });
    EXPECT_ANY_THROW(spe::VerifyOperandAccess(changed, 0, 0));
    // A count/volume check alone would miss overlapping pieces with a matching hole.
    auto overlap                        = invocation;
    overlap.operands[0].copy_sources[1] = bind("seg_overlap", 3, 1, 5);
    EXPECT_ANY_THROW(spe::VerifyInvocationCoverage(&overlap, {}, {}));
    auto hole = invocation;
    hole.operands[0].copy_sources.pop_back();
    EXPECT_ANY_THROW(spe::VerifyInvocationCoverage(&hole, {}, {}));
    auto changed_domain                                            = invocation;
    changed_domain.operands[0].tensor->logical_domain.axes[1].size = ir::Expr(int64_t{ 4 });
    EXPECT_ANY_THROW(spe::VerifyOperandAccess(changed_domain, 0, 0));
    // A complete single leaf can be the logical tensor itself; expansion is
    // attached to the consumer edge and must not recurse by tensor identity.
    auto identity                     = invocation;
    identity.operands[0].copy_sources = { *identity.operands[0].tensor };
    ASSERT_NO_THROW(spe::VerifyInvocationCoverage(&identity, {}, {}));
    spe::TileLoweringContext context;
    EXPECT_NO_THROW(spe::LowerOpMulti(identity, context));

    // Symmetric write-side certification on general-axis permute.
    auto   pin = g.Arg({ 1, 2, 4, 2 });
    auto * pop =
        g.Op("pd_op.permute_single_axis",
             {
                 pin
    },
             { { 1, 4, 2, 2 } },
             { { "from", ::pir::Int64Attribute::get(g.ctx, 2) }, { "to", ::pir::Int64Attribute::get(g.ctx, 1) } });
    const auto bind4 = [&](const char * name, int64_t dim1, int64_t origin1, int64_t full1) {
        const auto domain       = framework::LogicalDomain({ 1, full1, 2, 2 });
        auto       available    = framework::LogicalDomain({ 1, dim1, 2, 2 });
        available.axes[1].begin = ir::Expr(origin1);
        return spe::BindTileStorageView(
            spe::MakeTempTensor(
                name, { ir::Expr(int64_t{ 1 }), ir::Expr(dim1), ir::Expr(int64_t{ 2 }), ir::Expr(int64_t{ 2 }) },
                ::cinn::common::Float(32)),
            spe::Residency::kDdr, domain,
            { ir::Expr(int64_t{ 0 }), ir::Expr(origin1), ir::Expr(int64_t{ 0 }), ir::Expr(int64_t{ 0 }) }, available);
    };
    spe::TileOutput pout;
    pout.storage          = bind4("pout_logical", 4, 0, 4);
    pout.iteration_region = pout.defined_region = pout.storage.logical_domain;
    pout.copy_destinations                      = { bind4("pout_a", 1, 0, 4), bind4("pout_b", 3, 1, 4) };
    framework::LogicalShapeTable pshapes{
        { pin,            { 1, 2, 4, 2 } },
        { pop->result(0), { 1, 4, 2, 2 } }
    };
    const auto paccess = framework::GetSpmdParallelInterface("permute_single_axis")->DescribeTileAccess(*pop, pshapes);
    const auto pindom  = framework::LogicalDomain({ 1, 2, 4, 2 });
    auto       pinv    = spe::MakeOpTileInvocation(
        pop, { size_t(0) },
        { spe::BindTileStorageView(
            spe::MakeTempTensor(
                "pin_ddr",
                { ir::Expr(int64_t{ 1 }), ir::Expr(int64_t{ 2 }), ir::Expr(int64_t{ 4 }), ir::Expr(int64_t{ 2 }) },
                ::cinn::common::Float(32)),
            spe::Residency::kDdr, pindom, std::vector<ir::Expr>(4, ir::Expr(int64_t{ 0 })), pindom) },
        { pout }, paccess);
    ASSERT_NO_THROW(spe::VerifyInvocationCoverage(&pinv, {}, {}));
    EXPECT_NO_THROW(spe::LowerOpMulti(pinv, context));
    auto pchanged                                      = pinv;
    pchanged.outputs[0].copy_destinations[1].origin[1] = ir::Expr(int64_t{ 2 });
    EXPECT_ANY_THROW(spe::VerifyOperandAccess(pchanged, 0, 0));
    auto poverlap                            = pinv;
    poverlap.outputs[0].copy_destinations[1] = bind4("pout_ov", 3, 0, 4);
    EXPECT_ANY_THROW(spe::VerifyInvocationCoverage(&poverlap, {}, {}));
    auto phole = pinv;
    phole.outputs[0].copy_destinations.pop_back();
    EXPECT_ANY_THROW(spe::VerifyInvocationCoverage(&phole, {}, {}));
}

TEST(TileCompilerLayerNormParameterTest, Int8SuffixUsesWholeChannelWorkspaceAndPrefixCallLedger) {
    namespace ir  = ::cinn::ir;
    namespace spe = ::cinn::hlir::spe;
    FrontendCanonicalGraph g;
    const auto             gamma = g.Arg({ 3, 5 }), beta = g.Arg({ 3, 5 });
    const auto             xs = g.Arg({}), ys = g.Arg({});
    g.dtype      = ::pir::Int8Type::get(g.ctx);
    const auto x = g.Arg({ 2, 4, 3, 5 }), xz = g.Arg({}), yz = g.Arg({});
    auto *     op = g.Op(
        "pd_op.layer_norm",
        {
            x, gamma, beta, xs, xz, ys, yz
    },
        { { 2, 4, 3, 5 } },
        { { "axis", ::pir::Int64Attribute::get(g.ctx, 2) }, { "precision", ::pir::StrAttribute::get(g.ctx, "int8") } });
    framework::LogicalShapeTable       shapes;
    std::vector<spe::TileStorageView>  views;
    std::vector<std::optional<size_t>> slots(7);
    for (size_t i = 0; i < 7; ++i) {
        const auto value        = op->operand_source(i);
        auto       dims         = ::pir::ValueDims(value);
        const auto logical_dims = dims;
        shapes[value]           = dims;
        // The compiler's scalar backing uses [1], preserving logical rank zero.
        if (dims.empty()) {
            dims.push_back(1);
        }
        std::vector<ir::Expr> extents;
        for (auto dim : dims) {
            extents.emplace_back(dim);
        }
        const auto type = i == 0 || i == 4 || i == 6 ? ::cinn::common::I8() : ::cinn::common::F32();
        views.push_back(spe::BindTileStorageView(spe::MakeTempTensor("ln_i8_" + std::to_string(i), extents, type),
                                                 spe::Residency::kDdr, framework::LogicalDomain(logical_dims),
                                                 std::vector<ir::Expr>(logical_dims.size(), ir::Expr(int64_t(0))),
                                                 framework::LogicalDomain(logical_dims)));
        slots[i] = i;
    }
    const std::vector<int64_t> shape{ 2, 4, 3, 5 };
    shapes[op->result(0)] = shape;
    spe::TileOutput output;
    output.storage = spe::BindTileStorageView(
        spe::MakeTempTensor("ln_i8_out",
                            { ir::Expr(int64_t(2)), ir::Expr(int64_t(4)), ir::Expr(int64_t(3)), ir::Expr(int64_t(5)) },
                            ::cinn::common::I8()),
        spe::Residency::kDdr, framework::LogicalDomain(shape), std::vector<ir::Expr>(4, ir::Expr(int64_t(0))),
        framework::LogicalDomain(shape));
    output.iteration_region = output.defined_region = output.storage.logical_domain;
    const auto   access  = framework::GetSpmdParallelInterface("layer_norm")->DescribeTileAccess(*op, shapes);
    const auto & feature = access.tensor_reads.front();
    EXPECT_EQ(feature.input_axes[0].output_axis, 0);
    EXPECT_EQ(feature.input_axes[1].output_axis, 1);
    EXPECT_EQ(feature.input_axes[2].kind, framework::AxisAccessKind::kFull);
    EXPECT_EQ(feature.input_axes[3].kind, framework::AxisAccessKind::kFull);
    auto invocation = spe::MakeOpTileInvocation(op, slots, views, { output }, access);
    spe::VerifyInvocationCoverage(&invocation, {}, {});
    const auto lowered = spe::LowerLayerNormalization(invocation, {});
    const auto calls   = ir::ir_utils::CollectIRNodes(lowered, [](const ir::Expr * expr) {
        return expr->As<ir::Call>() && expr->As<ir::Call>()->name == "spe_layernorm_quantize_nc";
    });
    ASSERT_EQ(calls.size(), 1u);
    const auto * call = calls.begin()->As<ir::Call>();
    ASSERT_EQ(call->read_args.size(), 20u);
    EXPECT_EQ(call->read_args[12].as_int64(), 4);
    EXPECT_EQ(call->read_args[13].as_int64(), 15);
    EXPECT_EQ(call->read_args[19].as_tensor()->shape[0].as_int64(), 45);
    const auto budget = framework::GetSpmdTempBufferInterface("layer_norm")->GetBudget(shape, *op);
    EXPECT_EQ(budget.temp_buffer_size, 90);
    framework::OperationTilePlan plan;
    plan.source_op      = op;
    plan.output_shape   = shape;
    plan.tile_count     = 1;
    const auto declared = framework::DeclareLoopSchedule(*op, plan, spe::FeatureSource::kDdr, 0, 0, 0);
    ASSERT_TRUE(declared);
    EXPECT_EQ(spe::EvaluateScratchFootprint(declared->problem, {}), 90);
    ASSERT_EQ(declared->problem.calls.size(), 1u);
    // 120 elements, 8 rows, and 2 calls each converting gamma+beta (15 values).
    EXPECT_EQ(declared->problem.calls[0].compute_ops, 120 * 13 + 8 * 8 + 2 * 15 * 2);
    plan.tile_axes = {
        { 2, 3, 2, 2 }
    };
    EXPECT_ANY_THROW(framework::DeclareLoopSchedule(*op, plan, spe::FeatureSource::kDdr, 0, 0, 0));
}

TEST(TileCompilerFrontendMatmulTransposeTest, FoldsLastTwoAxesAndComposesExistingFlag) {
    for (const int rank : { 2, 3, 4 }) {
        for (const bool transposed : { false, true }) {
            SCOPED_TRACE(::testing::Message() << "rank=" << rank << " transB=" << transposed);
            FrontendCanonicalGraph      g;
            ::spacemit::core::SpineDims prefix(rank - 2, 2), lhs_shape = prefix, rhs_shape = prefix,
                                                             output_shape = prefix;
            lhs_shape.insert(lhs_shape.end(), { 3, 7 });
            rhs_shape.insert(rhs_shape.end(), { transposed ? 7 : 11, transposed ? 11 : 7 });
            output_shape.insert(output_shape.end(), { 3, 11 });
            ::spacemit::core::SpineDims perm;
            for (int axis = 0; axis < rank; ++axis) {
                perm.push_back(axis);
            }
            std::swap(perm[rank - 2], perm[rank - 1]);
            const auto rhs = g.Arg(rhs_shape);
            auto *     mm  = g.Op("pd_op.matmul",
                                  {
                                 g.Arg(lhs_shape), g.Transpose(rhs, perm)
            },
                                  { output_shape }, { { "transB", ::pir::BoolAttribute::get(g.ctx, transposed) } });
            g.outputs      = { mm->result(0) };
            for (int iteration = 0; iteration < 2; ++iteration) {
                g.Optimize();
                ASSERT_EQ(g.Find("pd_op.matmul").size(), 1U);
                const auto * actual = g.Find("pd_op.matmul").front();
                EXPECT_EQ(actual->operand_source(1), rhs);
                EXPECT_EQ(actual->attribute("transB").dyn_cast<::pir::BoolAttribute>().data(), !transposed);
                EXPECT_EQ(::pir::ValueDims(actual->result(0)), output_shape);
                EXPECT_EQ(g.outputs.front(), actual->result(0));
                EXPECT_TRUE(g.Find("pd_op.transpose").empty());
            }
        }
    }
}

TEST(TileCompilerFrontendMatmulTransposeTest, SharedTransposeRemainsForItsOtherConsumer) {
    FrontendCanonicalGraph g;
    const auto             rhs        = g.Arg({ 2, 11, 7 });
    const auto             transposed = g.Transpose(rhs, { 0, 2, 1 });
    const auto             lhs        = g.Arg({ 2, 3, 7 });
    auto *                 first      = g.Op("pd_op.matmul",
                                             {
                            lhs, transposed
    },
                                             { { 2, 3, 11 } });
    auto *                 second     = g.Op("pd_op.matmul",
                                             {
                             lhs, transposed
    },
                                             { { 2, 3, 11 } });
    auto *                 observer   = g.Op("pd_op.relu",
                                             {
                               transposed
    },
                                             { { 2, 7, 11 } });
    g.outputs                         = { first->result(0), second->result(0), observer->result(0) };
    ::pir::PassManager     manager(g.ctx);
    auto                   pass = ::pir::CreateMatmulTransposeFoldPass();
    ::pir::PirGraphContext pass_graph{ g.outputs };
    pass_graph.Attach(*pass);
    manager.AddPass(std::move(pass));
    ASSERT_TRUE(manager.Run(&g.program));
    EXPECT_EQ(first->operand_source(1), rhs);
    EXPECT_EQ(second->operand_source(1), rhs);
    EXPECT_EQ(observer->operand_source(0), transposed);
    EXPECT_EQ(g.Find("pd_op.transpose").size(), 1U);
}

TEST(TileCompilerFrontendMatmulTransposeTest, ExportedTransposeRemainsAfterItsMatmulUseIsFolded) {
    FrontendCanonicalGraph g;
    const auto             rhs        = g.Arg({ 11, 7 });
    const auto             transposed = g.Transpose(rhs, { 1, 0 });
    auto *                 mm         = g.Op("pd_op.matmul",
                                             {
                         g.Arg({ 3, 7 }
                         ), transposed
    },
                                             { { 3, 11 } });
    g.outputs                         = { transposed, mm->result(0) };
    ::pir::PassManager     manager(g.ctx);
    auto                   pass = ::pir::CreateMatmulTransposeFoldPass();
    ::pir::PirGraphContext pass_graph{ g.outputs };
    pass_graph.Attach(*pass);
    manager.AddPass(std::move(pass));
    ASSERT_TRUE(manager.Run(&g.program));
    EXPECT_EQ(mm->operand_source(1), rhs);
    EXPECT_EQ(g.outputs.front(), transposed);
    EXPECT_EQ(g.Find("pd_op.transpose").size(), 1U);
}

TEST(TileCompilerFrontendMatmulTransposeTest, RejectsBatchPermutation) {
    FrontendCanonicalGraph g;
    const auto             rhs        = g.Arg({ 2, 7, 11 });
    const auto             transposed = g.Transpose(rhs, { 1, 0, 2 });
    auto *                 mm         = g.Op("pd_op.matmul",
                                             {
                         g.Arg({ 7, 3, 2 }
                         ), transposed
    },
                                             { { 7, 3, 11 } });
    ::pir::PassManager     manager(g.ctx);
    manager.AddPass(::pir::CreateMatmulTransposeFoldPass());
    ASSERT_TRUE(manager.Run(&g.program));
    EXPECT_EQ(mm->operand_source(1), transposed);
    EXPECT_EQ(g.Find("pd_op.transpose").size(), 1U);
}

TEST(TileCompilerScratchLivenessTest, ProjectionFixtureRetainsTheCanonicalBiasAndResidualBoundary) {
    auto graph    = BuildNormalizedGeluProjection(ModelPrecision::kF16, { 2, 16, 19 }, 11);
    auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(
        *graph, BuildNormalizedGeluProjectionInitializerData(ModelPrecision::kF16, 19, 11));
    ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
    framework::RunPassesTargetSpecialization(imported, K3Option(4));
    size_t matrices = 0, norms = 0, activations = 0, residuals = 0;
    for (auto & op : *imported.program->block()) {
        EXPECT_NE(op.name(), "pd_op.reshape")
            << "exporter adapters must disappear before this scheduling fixture is measured";
        norms += op.name() == "pd_op.layer_norm";
        activations += op.name() == "pd_op.gelu";
        if (op.name() == "pd_op.matmul_mmt4d_constant") {
            ++matrices;
            EXPECT_EQ(::pir::ValueDims(op.result(0)), (::spacemit::core::SpineDims{ 2, 16, 11 }));
            EXPECT_TRUE(op.operand_source(2)) << "bias belongs to the matrix epilogue, not a separate rounded Add";
        }
        residuals += op.name() == "pd_op.add";
    }
    EXPECT_EQ(matrices, 1U);
    EXPECT_EQ(norms, 1U);
    EXPECT_EQ(activations, 1U);
    EXPECT_EQ(residuals, 1U);
    EXPECT_NO_THROW(::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get()));
}

TEST(TileCompilerScratchLivenessTest, ProgramOrderRetainsHaloAndLongLivedResidual) {
    FrontendCanonicalGraph                    g;
    const ::spacemit::core::SpineDims         shape{ 2, 12, 8 };
    auto *                                    a = g.Op("pd_op.relu", { g.Arg(shape) }, { shape });
    auto *                                    b = g.Op("pd_op.relu", { a->result(0) }, { shape });
    auto *                                    c = g.Op("pd_op.relu", { b->result(0) }, { shape });
    auto *                                    d = g.Op("pd_op.add", { a->result(0), c->result(0) }, { shape });
    const std::vector<::pir::Operation *>     ops{ a, b, c, d };
    std::vector<framework::OperationTilePlan> plans;
    // Plans are deliberately stored in reverse order: returned liveness is
    // indexed by execution order, not by a plan or pointer-keyed container.
    for (auto it = ops.rbegin(); it != ops.rend(); ++it) {
        framework::OperationTilePlan plan;
        plan.source_op    = *it;
        plan.output_shape = shape;
        plan.tile_axes    = {
            { 1, 12, 3, 4 }
        };
        plan.tile_count    = 4;
        plan.parallel_grid = 4;
        plans.push_back(plan);
    }
    constexpr int64_t                       tile_bytes = 2 * 3 * 8 * sizeof(float);
    const std::vector<std::vector<int64_t>> no_level_b(plans.size());
    const auto check = [&](const std::unordered_map<::pir::Operation *, framework::GroupHalo> * halos,
                           const std::vector<int64_t> &                                         expected) {
        const auto live = framework::AnalyzeTempBuffers(ops, plans, 4096, halos);
        EXPECT_EQ(live.intermediate_live_by_op, expected)
            << "the residual stays live through its last consumer, including its materialized halo";
        EXPECT_EQ(live.intermediate_peak, *std::max_element(expected.begin(), expected.end()));
        EXPECT_EQ(live.constant_total, 0);
        EXPECT_EQ(live.temp_total, 0);
        EXPECT_EQ(live.total, framework::EvaluateUnifiedFootprint(ops, plans, no_level_b, 4096, halos))
            << "local headroom and final allocation must share the same inclusive intervals";
    };
    check(nullptr, { tile_bytes, 2 * tile_bytes, 3 * tile_bytes, 2 * tile_bytes });
    std::unordered_map<::pir::Operation *, framework::GroupHalo> halos{
        { a, { { 0, 1, 0 }, { 0, 2, 0 } } }
    };
    check(&halos, { 2 * tile_bytes, 3 * tile_bytes, 4 * tile_bytes, 3 * tile_bytes });
    // An externally observed intermediate is proxy-backed, not Level-C
    // scratch, even while it still feeds an in-group consumer.
    g.Op("pd_op.relu", { b->result(0) }, { shape });
    check(&halos, { 2 * tile_bytes, 2 * tile_bytes, 3 * tile_bytes, 3 * tile_bytes });
}

TEST(TileCompilerScheduleBudgetTest, FragmentedLocalWinnerRetainsTheCompleteUniformCandidate) {
    namespace spe = ::cinn::hlir::spe;
    // Geometry chosen so the local-headroom winner still fragments above TCM
    // even under the two-order (largest-first + bottleneck-pressure) allocator,
    // exercising RunGroupCluster's fallback to the complete uniform candidate.
    ConstantScheduleFixture fixture(19, 624, 624);
    auto *                  ctx   = ::pir::IrContext::Instance();
    auto *                  block = fixture.program.block();
    auto *                  first = fixture.op.operation();
    const auto              shape = ::pir::ValueDims(first->result(0));
    const auto              plain = [&](const char * name, std::vector<::pir::Value> inputs) {
        ::pir::AttributeMap attrs;
        ::paddle::dialect::NormalizeQuantizationOperands(name, &inputs, &attrs, ctx);
        auto * op =
            ::pir::Operation::Create(inputs, attrs, { first->result(0).type() }, ctx->GetRegisteredOpInfo(name));
        block->push_back(op);
        return op;
    };
    auto *         residual = plain("pd_op.relu", { first->result(0) });
    ::pir::Builder builder(ctx, block);
    auto           second = builder.Build<::paddle::dialect::MatmulMmt4dConstantOp>(
        residual->result(0), first->operand_source(1), first->operand_source(2), ::pir::Value{}, ::pir::Value{},
        ::pir::Value{}, shape, fixture.op.mb(), fixture.op.nb(), fixture.op.kb(), fixture.op.epilogue(), false, false,
        ::pir::Value{}, ::pir::Value{}, ::pir::Value{}, "float");
    auto *                                    branch = plain("pd_op.relu", { first->result(0) });
    auto *                                    joined = plain("pd_op.add", { second->result(0), branch->result(0) });
    auto *                                    output = plain("pd_op.add", { residual->result(0), joined->result(0) });
    const std::vector<::pir::Operation *>     ops{ first, residual, second.operation(), branch, joined, output };
    std::vector<framework::OperationTilePlan> plans;
    for (auto * op : ops) {
        framework::OperationTilePlan plan;
        plan.source_op     = op;
        plan.output_shape  = shape;
        plan.tile_count    = 1;
        plan.parallel_grid = 1;
        plans.push_back(plan);
    }
    const auto    option   = K3Option(1);
    const auto    caps     = framework::MakeTargetCapabilities(option.target);
    const int64_t capacity = caps.PerCoreTcmBytes();
    const auto    live     = framework::AnalyzeTempBuffers(ops, plans, capacity);
    ASSERT_LT(live.intermediate_peak, capacity);
    ASSERT_LT(live.intermediate_live_by_op.front(), live.intermediate_peak);
    const int64_t                     uniform_budget = capacity - live.intermediate_peak;
    std::vector<std::vector<int64_t>> uniform(plans.size()), local(plans.size());
    for (std::size_t i = 0; i < ops.size(); ++i) {
        for (bool use_local : { false, true }) {
            const int64_t headroom = use_local ? capacity - live.intermediate_live_by_op[i] : uniform_budget;
            const auto    source   = i == 0 ? spe::FeatureSource::kDdr : spe::FeatureSource::kTcmScratch;
            const auto    declared =
                framework::DeclareLoopSchedule(*ops[i], plans[i], source, 0, headroom, caps.KernelTarget());
            if (!declared) {
                continue;
            }
            std::vector<spe::LoopScheduleProblem> problems{ declared->problem };
            problems.insert(problems.end(), declared->alternatives.begin(), declared->alternatives.end());
            const auto cost = framework::GroupTileScheduleCostModel(caps, caps.ComputeFlopsPerSecond(*ops[i]), 1, 1);
            const auto selected = spe::SolveLoopScheduleCandidates(problems, headroom, cost);
            ASSERT_TRUE(selected.result.solved);
            const auto & problem = problems[selected.problem_index];
            EXPECT_LE(spe::EvaluateScratchFootprint(problem, selected.result.decision), headroom);
            for (const auto & buffer : spe::EvaluateScratchFootprintByBuffer(problem, selected.result.decision)) {
                (use_local ? local : uniform)[i].push_back(buffer.second);
            }
        }
    }
    // The long-lived branches leave physical holes: every local solve fits
    // its live-C headroom, but their chosen buffers cannot coexist in TCM.
    // The same graph/tile/residency under uniform peak-C headroom still fits.
    const std::vector<int64_t> no_prepared(plans.size(), 0);
    EXPECT_LE(framework::EvaluateUnifiedFootprint(ops, plans, uniform, capacity, nullptr, 0, &no_prepared), capacity);
    EXPECT_GT(framework::EvaluateUnifiedFootprint(ops, plans, local, capacity, nullptr, 0, &no_prepared), capacity);

    std::vector<::pir::Value> outputs{ output->result(0) };
    const auto                roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(&fixture.program);
    ::cinn::dialect::ir::RunGroupCluster(&fixture.program, outputs, option.target, option.num_threads, roles);
    std::size_t groups = 0;
    for (auto & top : *block) {
        const auto dispatch = top.dyn_cast<::paddle::dialect::ParallelDispatchOp>();
        if (!dispatch) {
            continue;
        }
        ++groups;
        std::vector<::pir::Operation *> grouped_ops;
        for (auto & op : *dispatch.body()) {
            if (op.name() == "pd_op.extract_tensor" || op.name() == "pd_op.insert_tensor" || op.name() == "cf.yield") {
                continue;
            }
            grouped_ops.push_back(&op);
            EXPECT_EQ(framework::ReadOperationTilePlan(op).tile_count, 1);
        }
        ASSERT_EQ(grouped_ops.size(), ops.size())
            << "rejecting local fragmentation must retain the whole uniform group";
        const auto budgets = framework::DecodeOperationScheduleBudgets(top, grouped_ops, capacity);
        for (auto * op : grouped_ops) {
            EXPECT_EQ(budgets.at(op), uniform_budget);
        }
        EXPECT_EQ(top.attribute("prepare_capacity").dyn_cast<::pir::Int64Attribute>().data(), 0);
    }
    EXPECT_EQ(groups, 1U);
}

TEST(TileCompilerScheduleBudgetTest, StampKeepsOperationOrderAndLegacyAbsence) {
    FrontendCanonicalGraph                g;
    auto *                                a = g.Op("pd_op.relu",
                                                   {
                        g.Arg({ 2, 3 }
                        )
    },
                                                   { { 2, 3 } });
    auto *                                b = g.Op("pd_op.relu",
                                                   {
                        a->result(0)
    },
                                                   { { 2, 3 } });
    auto *                                c = g.Op("pd_op.relu",
                                                   {
                        b->result(0)
    },
                                                   { { 2, 3 } });
    const std::vector<::pir::Operation *> ops{ a, b, c };
    ::pir::Builder                        builder(g.ctx, g.program.block());
    auto                                  dispatch = builder.Build<::paddle::dialect::ParallelDispatchOp>(4);
    dispatch->set_attribute("schedule_budget", ::pir::Int64Attribute::get(g.ctx, 32));
    EXPECT_TRUE(framework::DecodeOperationScheduleBudgets(*dispatch.operation(), ops, 256).empty())
        << "an absent per-op stamp must leave legacy scalar replay selected";
    const std::unordered_map<const ::pir::Operation *, int64_t> budgets{
        { c, 256 },
        { a, 96  },
        { b, 0   }
    };
    const auto encoded = framework::EncodeOperationScheduleBudgets(ops, budgets, 256);
    const auto entries = encoded.dyn_cast<::pir::ArrayAttribute>();
    ASSERT_TRUE(entries);
    ASSERT_EQ(entries.size(), 3U);
    EXPECT_EQ(entries.at(0).dyn_cast<::pir::Int64Attribute>().data(), 96);
    EXPECT_EQ(entries.at(1).dyn_cast<::pir::Int64Attribute>().data(), 0);
    EXPECT_EQ(entries.at(2).dyn_cast<::pir::Int64Attribute>().data(), 256);
    dispatch->set_attribute("operation_schedule_budgets", encoded);
    const auto decoded = framework::DecodeOperationScheduleBudgets(*dispatch.operation(), ops, 256);
    EXPECT_EQ(decoded, budgets)
        << "zero and capacity-sized budgets are explicit entries, not scalar fallback sentinels";
    EXPECT_EQ(dispatch->attribute("schedule_budget").dyn_cast<::pir::Int64Attribute>().data(), 32);
}

TEST(TileCompilerScheduleBudgetTest, MalformedOrIncompleteStampsFailLoudly) {
    FrontendCanonicalGraph                g;
    auto *                                a = g.Op("pd_op.relu",
                                                   {
                        g.Arg({ 2, 3 }
                        )
    },
                                                   { { 2, 3 } });
    auto *                                b = g.Op("pd_op.relu",
                                                   {
                        a->result(0)
    },
                                                   { { 2, 3 } });
    const std::vector<::pir::Operation *> ops{ a, b };
    ::pir::Builder                        builder(g.ctx, g.program.block());
    auto                                  dispatch = builder.Build<::paddle::dialect::ParallelDispatchOp>(4);
    const std::vector<::pir::Attribute>   malformed{ ::pir::StrAttribute::get(g.ctx, "0,32"),
                                                   g.Array({}),
                                                   g.Array({ 32 }),
                                                   g.Array({ 0, 32, 64 }),
                                                   ::pir::ArrayAttribute::get(
                                                       g.ctx, { ::pir::Int32Attribute::get(g.ctx, 0),
                                                                  ::pir::Int64Attribute::get(g.ctx, 32) }),
                                                   g.Array({ -1, 32 }),
                                                   g.Array({ 0, 257 }) };
    for (size_t i = 0; i < malformed.size(); ++i) {
        SCOPED_TRACE(i);
        dispatch->set_attribute("operation_schedule_budgets", malformed[i]);
        EXPECT_ANY_THROW(framework::DecodeOperationScheduleBudgets(*dispatch.operation(), ops, 256));
    }
    const std::unordered_map<const ::pir::Operation *, int64_t> complete{
        { a, 0  },
        { b, 32 }
    };
    const std::unordered_map<const ::pir::Operation *, int64_t> missing{
        { a, 0 }
    };
    EXPECT_ANY_THROW(framework::EncodeOperationScheduleBudgets(ops, missing, 256));
    EXPECT_ANY_THROW(framework::EncodeOperationScheduleBudgets({ a, a }, complete, 256));
    EXPECT_ANY_THROW(framework::EncodeOperationScheduleBudgets(ops, complete, 31));
    dispatch->set_attribute("operation_schedule_budgets", g.Array({ 0, 32 }));
    EXPECT_ANY_THROW(framework::DecodeOperationScheduleBudgets(*dispatch.operation(), { a, a }, 256));
    EXPECT_ANY_THROW(framework::DecodeOperationScheduleBudgets(*dispatch.operation(), ops, -1));
}

TEST(TileCompilerScheduleBudgetTest, Conv2dIm2colMmt4dPointwiseOmitsIm2colBudget) {
    namespace spe = ::cinn::hlir::spe;
    using ::cinn::ir::Expr;
    ::paddle::dialect::RegisterOperatorDialect();
    auto * ctx   = ::pir::IrContext::Instance();
    auto * iface = framework::GetSpmdTempBufferInterface("conv2d_im2col_mmt4d");
    ASSERT_NE(iface, nullptr);

    struct Case {
        const char *         name;
        std::vector<int64_t> in_shape;
        std::vector<int64_t> out_shape;
        ::pir::Type          dtype;
        int64_t              elem_bytes;
        int64_t              mb;
        int64_t              nb;
        int64_t              kb;
        std::vector<int64_t> kernel;
        std::vector<int64_t> strides;
        std::vector<int64_t> paddings;
        int64_t              group;
        bool                 perm_inner;
        bool                 expected_pointwise;
        int64_t              expected_temp_bytes;
        bool                 check_fastvlm_384k_fit;
    };

    const auto        f16        = ::pir::Float16Type::get(ctx);
    const auto        f32        = ::pir::Float32Type::get(ctx);
    constexpr int64_t kTcm384KiB = 384 * 1024;

    const std::vector<Case> cases{
        // FastVLM K=3072 FP16 IME2 1x1 s1 p0: omitting temp_im2col reduces
        // static level-B from 384 KiB (fails fits) to 288 KiB (96 KiB headroom).
        { "fp16_ime2_1x1_s1_p0_k3072",
         { 1, 16, 16, 3072 },
         { 1, 16, 16, 768 },
         f16, 2,
         16, 32,
         8, { 1, 1 },
         { 1, 1 },
         { 0, 0, 0, 0 },
         1, false,
         true,  (384 * 16 * 8 + 384 * 32 * 8) * 2,
         true  },
        // Grouped 1x1 s1 p0 FP32 RVV with non-kb-multiple per-group ic=19 (kc=3):
        // direct-pack fast path still omits temp_im2col (768 B instead of 1376 B).
        { "fp32_rvv_grouped_1x1_s1_p0",
         { 1, 8, 8, 38 },
         { 1, 8, 8, 64 },
         f32, 4,
         8,  32,
         8, { 1, 1 },
         { 1, 1 },
         { 0, 0, 0, 0 },
         2, true,
         true,  3 * 8 * 8 * 4,
         false },
        // Negative: trailing-only non-zero padding must keep temp_im2col.
        { "fp16_1x1_s1_trailing_pad",
         { 1, 8, 8, 64 },
         { 1, 8, 9, 64 },
         f16, 2,
         16, 32,
         8, { 1, 1 },
         { 1, 1 },
         { 0, 0, 0, 1 },
         1, false,
         false, (16 * 64 + 8 * 16 * 8 + 8 * 32 * 8) * 2,
         false },
        // Negative: stride > 1 1x1 conv must keep temp_im2col.
        { "fp16_1x1_s2_p0",
         { 1, 16, 16, 64 },
         { 1, 8, 8, 64 },
         f16, 2,
         16, 32,
         8, { 1, 1 },
         { 2, 2 },
         { 0, 0, 0, 0 },
         1, false,
         false, (16 * 64 + 8 * 16 * 8 + 8 * 32 * 8) * 2,
         false },
        // Negative: 3x3 s1 p0 conv must keep temp_im2col.
        { "fp16_3x3_s1_p0",
         { 1, 10, 10, 64 },
         { 1, 8, 8, 64 },
         f16, 2,
         16, 32,
         8, { 3, 3 },
         { 1, 1 },
         { 0, 0, 0, 0 },
         1, false,
         false, (16 * 576 + 72 * 16 * 8 + 72 * 32 * 8) * 2,
         false },
    };

    for (const auto & tc : cases) {
        SCOPED_TRACE(tc.name);
        ::pir::Program program(ctx);
        ::pir::Builder builder(ctx, program.block());
        const auto     arg = [&](::spacemit::core::SpineDims shape) {
            return program.block()->AddArg(::pir::DenseTensorType::get(ctx, tc.dtype, ::common::make_ddim(shape)));
        };

        const int64_t               ic           = tc.in_shape[3] / tc.group;
        const int64_t               K            = tc.kernel[0] * tc.kernel[1] * ic;
        const int64_t               kc           = (K + tc.kb - 1) / tc.kb;
        const int64_t               oc           = tc.out_shape[3];
        const int64_t               nc_per_group = (oc / tc.group + tc.nb - 1) / tc.nb;
        ::spacemit::core::SpineDims weight_shape =
            tc.group == 1 ? ::spacemit::core::SpineDims{ nc_per_group, kc, tc.nb, tc.kb } :
                            ::spacemit::core::SpineDims{ tc.group, nc_per_group, kc, tc.nb, tc.kb };

        auto op = builder.Build<::paddle::dialect::Conv2dIm2colMmt4dOp>(
            arg(tc.in_shape), arg(weight_shape), arg({ oc }), ::pir::Value{}, ::pir::Value{}, ::pir::Value{},
            tc.out_shape, tc.mb, tc.nb, tc.kb, /*epilogue=*/0, "NHWC", tc.strides, tc.paddings,
            std::vector<int64_t>{ 1, 1 }, tc.kernel, tc.group, tc.perm_inner);

        EXPECT_EQ(spe::IsUnitPointwiseConv2dIm2colMmt4d(op), tc.expected_pointwise);

        const auto budget = iface->GetBudget(tc.out_shape, *op.operation());
        EXPECT_EQ(budget.temp_buffer_size, tc.expected_temp_bytes);

        std::vector<Expr> extent;
        extent.reserve(tc.out_shape.size());
        for (int64_t dim : tc.out_shape) {
            extent.emplace_back(dim);
        }
        const auto decl = spe::DeclareConv2dIm2colMmt4dSchedule(
            op, ic, extent, tc.out_shape, tc.elem_bytes, kTcm384KiB, /*staged_constant_bytes=*/0,
            /*weight_prepared=*/false, /*feature_in_tcm=*/false, /*a_materialized_replay=*/false);
        EXPECT_EQ(decl.is_1x1_s1, tc.expected_pointwise);
        EXPECT_EQ(budget.temp_buffer_size, spe::EvaluateScratchFootprint(decl.problem, {}))
            << "static level-B budget must match the declarer's base scratch footprint";

        if (tc.check_fastvlm_384k_fit) {
            framework::OperationTilePlan plan;
            plan.source_op      = op.operation();
            plan.output_shape   = tc.out_shape;
            plan.tile_count     = 1;
            plan.parallel_grid  = 1;
            const auto analysis = framework::AnalyzeTempBuffers({ op.operation() }, { plan }, kTcm384KiB);
            EXPECT_EQ(analysis.constant_total, 0);
            EXPECT_EQ(analysis.temp_total, tc.expected_temp_bytes);
            EXPECT_EQ(analysis.total, tc.expected_temp_bytes);
            EXPECT_TRUE(analysis.fits);
            EXPECT_EQ(analysis.schedule_available, kTcm384KiB - tc.expected_temp_bytes);
        }
    }
}

TEST(TileCompilerFrontendCanonicalTest, LayoutRoundTripIsAReshapeForArbitraryExtents) {
    for (const auto & shape : {
             ::spacemit::core::SpineDims{ 1, 14, 14, 768 },
             ::spacemit::core::SpineDims{ 2, 3,  5,  7   }
    }) {
        FrontendCanonicalGraph g;
        const auto             x = g.Arg(shape);
        const auto             a = g.Transpose(x, { 0, 3, 1, 2 });
        const auto             b = g.View(a, { shape[0], shape[3], shape[1] * shape[2] });
        g.outputs                = { g.Transpose(b, { 0, 2, 1 }) };
        g.Optimize();
        EXPECT_TRUE(g.Find("pd_op.transpose").empty());
        const auto reshapes = g.Find("pd_op.reshape");
        ASSERT_EQ(reshapes.size(), 1U);
        EXPECT_EQ(reshapes[0]->operand_source(0), x);
        EXPECT_EQ(::pir::ValueDims(g.outputs[0]),
                  (::spacemit::core::SpineDims{ shape[0], shape[1] * shape[2], shape[3] }));
        const auto endpoint = g.outputs[0];
        g.Optimize();
        EXPECT_EQ(g.outputs[0], endpoint) << "canonical views are a fixed point";
    }
}

TEST(TileCompilerFrontendCanonicalTest, SingletonPermutationAndReshapeCompositionPreservePorts) {
    FrontendCanonicalGraph g;
    const auto             x      = g.Arg({ 1, 7, 5 });
    const auto             first  = g.Transpose(x, { 1, 0, 2 });
    const auto             middle = g.View(first, { 7, 5 });
    g.outputs                     = { first, g.View(middle, { 1, 35 }) };
    g.Optimize();
    EXPECT_TRUE(g.Find("pd_op.transpose").empty());
    ASSERT_EQ(g.outputs.size(), 2U);
    EXPECT_EQ(::pir::ValueDims(g.outputs[0]), (::spacemit::core::SpineDims{ 7, 1, 5 }));
    for (auto value : g.outputs) {
        EXPECT_EQ(value.defining_op()->operand_source(0), x);
    }
}

TEST(TileCompilerFrontendCanonicalTest, NonSingletonPermutationAndRuntimeShapeRemainObservable) {
    FrontendCanonicalGraph g;
    const auto             x     = g.Arg({ 2, 7, 5 });
    const auto             trans = g.Transpose(x, { 1, 0, 2 });
    auto   shape   = g.program.block()->AddArg(::pir::MakeTensorType(g.ctx, ::pir::Int64Type::get(g.ctx), { 2 }));
    auto * dynamic = g.Op("pd_op.reshape",
                          {
                              trans, shape
    },
                          { { 14, 5 } });
    g.outputs      = { g.View(dynamic->result(0), { 2, 35 }) };
    g.Optimize();
    ASSERT_EQ(g.Find("pd_op.transpose").size(), 1U);
    ASSERT_EQ(g.Find("pd_op.reshape").size(), 2U);
}

TEST(TileCompilerFrontendCanonicalTest, BatchedLinearAbsorbsExporterViewsWithoutRefoldingSingletonBatch) {
    FrontendCanonicalGraph g;
    const auto             x    = g.Arg({ 1, 7, 5 });
    const auto             w    = g.Constant({ 11, 5 }, std::vector<float>(55, 0.25f));
    const auto             bias = g.Constant({ 11 }, std::vector<float>(11, 0.5f));
    auto *                 mm   = g.Op("pd_op.matmul",
                                       {
                         g.View(x, { 7, 5 }
                          ), w, bias
    },
                                       { { 7, 11 } }, { { "transB", ::pir::BoolAttribute::get(g.ctx, true) } });
    g.outputs                   = { g.Transpose(g.View(mm->result(0), { 7, 1, 11 }), { 1, 0, 2 }) };
    g.Optimize();
    ASSERT_EQ(g.Find("pd_op.matmul").size(), 1U);
    EXPECT_TRUE(g.Find("pd_op.reshape").empty());
    EXPECT_TRUE(g.Find("pd_op.transpose").empty());
    auto * result = g.outputs[0].defining_op();
    ASSERT_EQ(result->name(), "pd_op.matmul");
    EXPECT_EQ(result->operand_source(0), x);
    EXPECT_EQ(result->operand_source(2), bias);
    EXPECT_EQ(::pir::ValueDims(result->result(0)), (::spacemit::core::SpineDims{ 1, 7, 11 }));
    g.Optimize();
    EXPECT_TRUE(g.Find("pd_op.reshape").empty());
}

// Exercise the shared QDQ producer before the row-view consumer: a bare INT8
// Add without source-precision metadata would miss this regression.
struct QdqSplitRowsGraph {
    using Dims = ::spacemit::core::SpineDims;
    std::unique_ptr<::spacemit::framework::SpineGraph>    graph;
    std::unordered_map<std::string, std::vector<uint8_t>> data;
    Dims                                                  shape, sections;

    explicit QdqSplitRowsGraph(bool extra_batch) :
        shape(extra_batch ? Dims{ 1, 1, 11, 13 } : Dims{ 1, 7, 5 }),
        sections(extra_batch ? Dims{ 3, 2, 6 } : Dims{ 2, 3, 4 }) {
        SpineGraphTestBuilder builder("qdq_split_rows");
        const auto constant = [&](const std::string & name, const Dims & dims, DLDataType dtype, const auto & values) {
            builder.AddInitializer(name, dims, dtype);
            auto &     bytes      = data[name];
            const auto byte_count = values.size() * sizeof(values[0]);
            bytes.resize(byte_count);
            std::memcpy(bytes.data(), values.data(), byte_count);
        };
        const auto encoding = [&](const std::string & name, float scale, int8_t zero) {
            constant(name + "s", { 1 }, ::spacemit::core::dtype::kFloat32, std::vector<float>{ scale });
            constant(name + "z", { 1 }, ::spacemit::core::dtype::kInt8, std::vector<int8_t>{ zero });
        };
        const auto rows = shape[shape.size() - 2], k = shape.back();
        const auto n = std::accumulate(sections.begin(), sections.end(), int64_t(0));
        const Dims flat{ rows, 1, k }, matrix{ rows, 1, n };
        builder.AddInput("x", shape, ::spacemit::core::dtype::kInt8);
        constant("inner_shape", { 3 }, ::spacemit::core::dtype::kInt64, flat);
        builder.AddTensor("flat", flat, ::spacemit::core::dtype::kInt8);
        builder.AddNode("inner", "Reshape", { "x", "inner_shape" }, { "flat" });
        encoding("x", .125f, -3);
        encoding("w", .0625f, 0);
        encoding("m", .25f, 2);
        constant("w", { k, n }, ::spacemit::core::dtype::kInt8, std::vector<int8_t>(k * n, 1));
        builder.AddTensor("xd", flat, ::spacemit::core::dtype::kFloat32);
        builder.AddTensor("wd", { k, n }, ::spacemit::core::dtype::kFloat32);
        builder.AddTensor("real_matrix", matrix, ::spacemit::core::dtype::kFloat32);
        builder.AddTensor("matrix", matrix, ::spacemit::core::dtype::kInt8);
        builder.AddNode("xdq", "DequantizeLinear", { "flat", "xs", "xz" }, { "xd" });
        builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wd" });
        builder.AddNode("matmul", "MatMul", { "xd", "wd" }, { "real_matrix" });
        builder.AddNode("mq", "QuantizeLinear", { "real_matrix", "ms", "mz" }, { "matrix" });
        std::vector<std::string> parts;
        for (size_t i = 0; i < sections.size(); ++i) {
            const auto suffix = std::to_string(i), part = "part" + suffix, bias = "b" + suffix;
            const Dims old_shape{ rows, 1, sections[i] };
            auto       restored = shape;
            restored.back()     = sections[i];
            parts.push_back(part);
            builder.AddTensor(part, old_shape, ::spacemit::core::dtype::kInt8);
            builder.AddTensor(part + "d", old_shape, ::spacemit::core::dtype::kFloat32);
            builder.AddTensor(bias + "d", { sections[i] }, ::spacemit::core::dtype::kFloat32);
            builder.AddTensor("add" + suffix, old_shape, ::spacemit::core::dtype::kFloat32);
            builder.AddTensor("q" + suffix, old_shape, ::spacemit::core::dtype::kInt8);
            builder.AddTensor("restore" + suffix, restored, ::spacemit::core::dtype::kInt8);
            builder.AddTensor("out" + suffix, restored, ::spacemit::core::dtype::kFloat32);
            constant(bias, { sections[i] }, ::spacemit::core::dtype::kInt8, std::vector<int8_t>(sections[i], i + 1));
            encoding(bias, .03125f * (i + 1), int8_t(-5 - i));
            encoding("out" + suffix, .0625f * (i + 1), int8_t(7 + i));
            constant("restore_shape" + suffix, { int64_t(restored.size()) }, ::spacemit::core::dtype::kInt64, restored);
        }
        auto & split = builder.AddNode("split", "Split", { "matrix" }, parts);
        split.AddAttribute("axis", 2);
        split.AddAttribute("split", sections);
        for (size_t i = 0; i < sections.size(); ++i) {
            const auto suffix = std::to_string(i), part = "part" + suffix, bias = "b" + suffix;
            builder.AddNode(part + "dq", "DequantizeLinear", { part, "ms", "mz" }, { part + "d" });
            builder.AddNode(bias + "dq", "DequantizeLinear", { bias, bias + "s", bias + "z" }, { bias + "d" });
            builder.AddNode("bias" + suffix, "Add",
                            i % 2 ? std::vector<std::string>{ bias + "d", part + "d" } :
                                    std::vector<std::string>{ part + "d", bias + "d" },
                            { "add" + suffix });
            builder.AddNode("q" + suffix, "QuantizeLinear",
                            { "add" + suffix, "out" + suffix + "s", "out" + suffix + "z" }, { "q" + suffix });
            builder.AddNode("restore" + suffix, "Reshape", { "q" + suffix, "restore_shape" + suffix },
                            { "restore" + suffix });
            builder.AddNode("out" + suffix, "DequantizeLinear",
                            { "restore" + suffix, "out" + suffix + "s", "out" + suffix + "z" }, { "out" + suffix });
        }
        for (int i : { 2, 0, 1 }) {
            builder.MarkOutput("out" + std::to_string(i));
        }
        graph = builder.Build();
    }
};

TEST(TileCompilerFrontendCanonicalTest, QdqSplitRowsPreserveBranchPrecisionAndEncodings) {
    using Role = ::paddle::dialect::AxisRole;
    for (bool extra_batch : { false, true }) {
        SCOPED_TRACE(extra_batch);
        QdqSplitRowsGraph source(extra_batch);
        auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*source.graph, source.data);
        std::unordered_map<std::string, ::pir::Value> parameters;
        for (size_t i = 0; i < imported.tensor_data.Initializers().size(); ++i) {
            parameters.emplace(imported.tensor_data.SourceName(imported.tensor_data.Initializers()[i]),
                               imported.tensor_data.Initializers()[i]);
        }
        const auto find = [&](const char * name) {
            std::vector<::pir::Operation *> result;
            for (auto & op : *imported.program->block()) {
                if (op.name() == name) {
                    result.push_back(&op);
                }
            }
            return result;
        };
        const auto original_data = imported.tensor_data;
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        for (const auto & parameter : parameters) {
            EXPECT_EQ(imported.tensor_data.Find(parameter.second), original_data.Find(parameter.second));
        }
        ASSERT_EQ(find("pd_op.matmul").size(), 1U);
        auto * mm = find("pd_op.matmul")[0];
        EXPECT_EQ(mm->operand_source(0), imported.inputs[0]);
        EXPECT_EQ(::pir::ValueDims(mm->operand_source(0)), source.shape);
        EXPECT_TRUE(::pir::ValueDtype(mm->result(0)).isa<::pir::Int8Type>());
        EXPECT_EQ(mm->operand_source(1), parameters.at("w"));
        for (size_t slot = 0; slot < 6; ++slot) {
            EXPECT_EQ(mm->operand_source(3 + slot),
                      parameters.at(std::vector<std::string>{ "xs", "xz", "ws", "wz", "ms", "mz" }[slot]));
        }
        ASSERT_EQ(find("pd_op.split").size(), 1U);
        auto * split = find("pd_op.split")[0];
        EXPECT_EQ(::pir::IntAttr(split, "axis"), source.shape.size() - 1);
        ASSERT_EQ(find("pd_op.add").size(), 3U);
        for (size_t i = 0; i < 3; ++i) {
            const auto suffix = std::to_string(i), bias = "b" + suffix, output = "out" + suffix;
            auto       expected = source.shape;
            expected.back()     = source.sections[i];
            auto * add          = split->result(i).use_begin()->owner();
            ASSERT_EQ(add->name(), "pd_op.add");
            EXPECT_EQ(add->operand_source(i % 2 ? 0 : 1), parameters.at(bias));
            EXPECT_EQ(add->attribute<::pir::StrAttribute>("compute_dtype").AsString(), "float32");
            EXPECT_TRUE(::pir::ValueDtype(add->result(0)).isa<::pir::Int8Type>());
            EXPECT_EQ(::pir::ValueDims(add->result(0)), expected);
            const std::vector<std::string> maps =
                i % 2 ? std::vector<std::string>{ bias + "s", bias + "z", "ms", "mz", output + "s", output + "z" } :
                        std::vector<std::string>{ "ms", "mz", bias + "s", bias + "z", output + "s", output + "z" };
            for (size_t slot = 0; slot < maps.size(); ++slot) {
                EXPECT_EQ(add->operand_source(2 + slot), parameters.at(maps[slot]));
            }
            for (const char * key : { "quantize_type_0", "quantize_type_1", "quantize_type_out" }) {
                EXPECT_EQ(add->attribute<::pir::StrAttribute>(key).AsString(), "pertensor");
            }
            const size_t port = i == 2 ? 0 : i + 1;
            auto *       dq   = imported.outputs[port].defining_op();
            ASSERT_EQ(dq->name(), "pd_op.dequantize_linear");
            EXPECT_EQ(dq->operand_source(0), add->result(0));
            EXPECT_EQ(::pir::ValueDims(imported.outputs[port]), expected);
            EXPECT_TRUE(::pir::ValueDtype(imported.outputs[port]).isa<::pir::Float32Type>());
        }
        EXPECT_TRUE(find("pd_op.reshape").empty());
        const auto outputs = imported.outputs;
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        EXPECT_EQ(imported.outputs, outputs);
        EXPECT_TRUE(find("pd_op.reshape").empty());
        framework::RunPassesTargetSpecialization(imported, K3Option(4));
        const auto matrices = find("pd_op.matmul_mmt4d_constant");
        ASSERT_EQ(matrices.size(), 1U);
        const auto matrix = matrices[0]->dyn_cast<::paddle::dialect::MatmulMmt4dConstantOp>();
        EXPECT_NE(matrix.epilogue() &
                      (::paddle::dialect::SpineEpilogue::kRequant | ::paddle::dialect::SpineEpilogue::kHpRequant),
                  0);
        EXPECT_EQ(matrix.epilogue() & ::paddle::dialect::SpineEpilogue::kDequant, 0);
        EXPECT_TRUE(::pir::ValueDtype(matrix.result(0)).isa<::pir::Int8Type>());
        const auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
        for (auto output : imported.outputs) {
            const auto & signature = roles.at(output.defining_op());
            ASSERT_EQ(signature.size(), source.shape.size());
            EXPECT_EQ(signature[signature.size() - 2], Role::kSpatial);
            EXPECT_EQ(signature.back(), Role::kChannel);
        }
    }
}

TEST(TileCompilerFrontendCanonicalTest, IntegerSplitRowsRejectUnsupportedAddMetadataAtomically) {
    using Role = ::paddle::dialect::AxisRole;
    for (const std::string variant :
         { "legacy", "half", "unknown", "wrong_type", "unknown_attribute", "division", "perchannel" }) {
        SCOPED_TRACE(variant);
        FrontendCanonicalGraph g;
        g.dtype                     = ::pir::Int8Type::get(g.ctx);
        const auto integer_constant = [&](const FrontendCanonicalGraph::Dims & dims) {
            const auto           value = g.Arg(dims);
            std::vector<uint8_t> bytes;
            bytes.assign(std::accumulate(dims.begin(), dims.end(), int64_t(1), std::multiplies<int64_t>()), uint8_t(1));
            g.constants.DeclareInitializer(value);
            g.constants.ReplaceConstant(value, std::move(bytes));
            return value;
        };
        const auto          scale = g.constants.RegisterF32(g.program.block(), { 1 }, { .125f });
        const auto          zero = integer_constant({ 1 }), x = g.Arg({ 1, 7, 5 }), inner = g.View(x, { 7, 1, 5 });
        ::pir::AttributeMap attrs{
            { "precision", ::pir::StrAttribute::get(g.ctx, "int8") }
        };
        for (const char * suffix : { "0", "1", "out" }) {
            attrs[std::string("quantize_type_") + suffix] = ::pir::StrAttribute::get(g.ctx, "pertensor");
        }
        auto *                          mm    = g.Op("pd_op.matmul",
                                                     {
                             inner, integer_constant({ 5, 9 }
                              ), {},
                              scale, zero, scale, zero, scale, zero
        },
                                                     { { 7, 1, 9 } }, attrs);
        auto *                          split = g.Op("pd_op.split",
                                                     {
                                mm->result(0)
        },
                                                     { { 7, 1, 2 }, { 7, 1, 3 }, { 7, 1, 4 } },
                                                     { { "axis", ::pir::Int64Attribute::get(g.ctx, -1) }, { "split", g.Array({ 2, 3, 4 }) } });
        std::vector<::pir::Operation *> adds;
        for (size_t i = 0; i < 3; ++i) {
            auto add_attrs = attrs;
            if (variant != "legacy") {
                add_attrs["compute_dtype"] = ::pir::StrAttribute::get(g.ctx, "float32");
            }
            auto * add = g.Op(
                "pd_op.add",
                {
                    split->result(i), integer_constant({ int64_t(i + 2) }
                     ), scale, zero, scale, zero, scale, zero
            },
                { { 7, 1, int64_t(i + 2) } }, add_attrs);
            adds.push_back(add);
            g.outputs.push_back(g.View(add->result(0), { 1, 7, int64_t(i + 2) }));
            ::paddle::dialect::SetReshapeResultRoles(g.outputs.back().defining_op(),
                                                     { Role::kBatch, Role::kSpatial, Role::kChannel });
        }
        auto * invalid = adds.back();
        if (variant == "half" || variant == "unknown") {
            invalid->set_attribute("compute_dtype",
                                   ::pir::StrAttribute::get(g.ctx, variant == "half" ? "float16" : "other"));
        }
        if (variant == "wrong_type") {
            invalid->set_attribute("compute_dtype", ::pir::Int32Attribute::get(g.ctx, 32));
        }
        if (variant == "unknown_attribute") {
            invalid->set_attribute("unknown_semantics", ::pir::BoolAttribute::get(g.ctx, true));
        }
        if (variant == "division") {
            invalid->set_attribute("quantize_dtype", ::pir::StrAttribute::get(g.ctx, "float32"));
        }
        if (variant == "perchannel") {
            invalid->set_attribute("quantize_type_0", ::pir::StrAttribute::get(g.ctx, "perchannel"));
        }
        const auto             outputs = g.outputs;
        ::pir::PassManager     manager(g.ctx);
        auto                   pass = ::pir::CreateMatmulViewFoldPass();
        ::pir::PirGraphContext pass_graph{ g.outputs, &g.constants };
        pass_graph.Attach(*pass);
        manager.AddPass(std::move(pass));
        ASSERT_TRUE(manager.Run(&g.program));
        if (variant == "legacy") {
            ASSERT_EQ(g.Find("pd_op.matmul").size(), 1U);
            EXPECT_EQ(g.Find("pd_op.matmul")[0]->operand_source(0), x);
        } else {
            EXPECT_EQ(mm->operand_source(0), inner);
            EXPECT_EQ(g.outputs, outputs) << "one rejected branch must preserve the complete chain";
            EXPECT_EQ(g.Find("pd_op.add"), adds);
            for (auto output : g.outputs) {
                EXPECT_EQ(::paddle::dialect::GetReshapeResultRoles(output.defining_op()),
                          (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
            }
        }
    }
}

TEST(TileCompilerFrontendCanonicalTest, SplitBranchesRestoreTheBatchedLinearFrame) {
    using Role = ::paddle::dialect::AxisRole;
    for (int variant = 0; variant < 3; ++variant) {
        const ::spacemit::core::SpineDims shape =
            variant == 2 ? ::spacemit::core::SpineDims{ 1, 1, 11, 5 } : ::spacemit::core::SpineDims{ 1, 7, 5 };
        const bool             direct_split = variant == 1;
        FrontendCanonicalGraph g;
        const auto             x    = g.Arg(shape);
        const auto             rows = shape[shape.size() - 2];
        const auto             w    = g.Constant({ 9, 5 }, std::vector<float>(45, 0.25f));
        auto *                 mm =
            g.Op("pd_op.matmul",
                 {
                     g.View(x, direct_split ? ::spacemit::core::SpineDims{ rows, 1, 5 }
                        :
                                              ::spacemit::core::SpineDims{ rows, 5 }
                        ),
                     w
        },
                 { direct_split ? ::spacemit::core::SpineDims{ rows, 1, 9 } : ::spacemit::core::SpineDims{ rows, 9 } },
                 { { "transB", ::pir::BoolAttribute::get(g.ctx, true) } });
        const auto middle = direct_split ? mm->result(0) : g.View(mm->result(0), { rows, 1, 9 });
        if (!direct_split) {
            ::paddle::dialect::SetReshapeResultRoles(middle.defining_op(),
                                                     { Role::kBatch, Role::kSpatial, Role::kChannel });
        }
        const auto                sections = shape.size() == 4 ? g.Sections(true) : ::pir::Value();
        std::vector<::pir::Value> split_inputs{ middle };
        if (sections) {
            split_inputs.push_back(sections);
        }
        auto * split = g.Op("pd_op.split", split_inputs,
                            {
                                { rows, 1, 2 },
                                { rows, 1, 3 },
                                { rows, 1, 4 }
        },
                            { { "axis", ::pir::Int64Attribute::get(g.ctx, 2) }, { "split", g.Array({ 2, 3, 4 }) } });
        // Bias fusion must expose the terminal views within this same frontend run.
        for (int i : { 2, 0, 1 }) {
            const auto bias      = g.Constant({ i + 2 }, std::vector<float>(i + 2, float(i)));
            auto *     add       = g.Op("pd_op.add",
                                        {
                                  bias, split->result(i)
            },
                                        { { rows, 1, i + 2 } });
            auto       out_shape = shape;
            out_shape.back()     = i + 2;
            g.outputs.push_back(g.View(add->result(0), out_shape));
        }
        g.Optimize();
        ASSERT_EQ(g.Find("pd_op.matmul").size(), 1U);
        ASSERT_EQ(g.Find("pd_op.split").size(), 1U);
        EXPECT_TRUE(g.Find("pd_op.reshape").empty());
        EXPECT_TRUE(g.Find("pd_op.add").empty());
        auto * fused = g.Find("pd_op.matmul")[0];
        EXPECT_EQ(fused->operand_source(0), x);
        EXPECT_EQ(fused->operand_source(2).defining_op()->name(), "pd_op.concat");
        auto * result = g.Find("pd_op.split")[0];
        if (sections) {
            EXPECT_EQ(result->operand_source(1), sections);
        }
        EXPECT_EQ(result->operand_source(0), fused->result(0));
        EXPECT_EQ(::pir::IntAttr(result, "axis"), shape.size() - 1);
        for (size_t i = 0; i < 3; ++i) {
            auto expected   = shape;
            expected.back() = i + 2;
            EXPECT_EQ(::pir::ValueDims(result->result(i)), expected);
        }
        EXPECT_EQ(g.outputs[0], result->result(2));
        g.Optimize();
        EXPECT_TRUE(g.Find("pd_op.reshape").empty());
        EXPECT_EQ(g.Find("pd_op.concat").size(), 1U);
    }
}

TEST(TileCompilerFrontendCanonicalTest, SplitViewCancellationRequiresCompletePrivateRowPreservation) {
    using Role = ::paddle::dialect::AxisRole;
    // Each variant breaks one necessary proof; no partial branch rewrite is legal.
    for (int invalid = 0; invalid < 10; ++invalid) {
        SCOPED_TRACE(invalid);
        FrontendCanonicalGraph g;
        const auto             x  = g.Arg({ 1, 7, 5 });
        const auto             w  = g.Constant({ 5, 9 }, std::vector<float>(45, 0.25f));
        auto *                 mm = g.Op(
            "pd_op.matmul",
            {
                g.View(x, invalid == 9 ? ::spacemit::core::SpineDims{ 7, 1, 5 }
                     : ::spacemit::core::SpineDims{ 7, 5 }
                     ),
                w
        },
            { invalid == 9 ? ::spacemit::core::SpineDims{ 7, 1, 9 } : ::spacemit::core::SpineDims{ 7, 9 } });
        const auto                middle = invalid == 9 ? mm->result(0) : g.View(mm->result(0), { 7, 1, 9 });
        std::vector<::pir::Value> split_inputs{ middle };
        if (invalid == 8) {
            split_inputs.push_back(g.Sections(false));
        }
        auto * split = g.Op("pd_op.split", split_inputs,
                            {
                                { 7, 1, 2 },
                                { 7, 1, 3 },
                                { 7, 1, 4 }
        },
                            { { "axis", ::pir::Int64Attribute::get(g.ctx, -1) }, { "split", g.Array({ 2, 3, 4 }) } });
        for (int i = 0; i < 3; ++i) {
            g.outputs.push_back(g.View(split->result(i), { 1, 7, i + 2 }));
        }
        if (invalid == 0 || invalid == 9) {
            g.outputs.push_back(mm->result(0));
        }
        if (invalid == 1) {
            g.outputs.push_back(middle);
        }
        if (invalid == 2) {
            g.outputs.push_back(split->result(1));
        }
        if (invalid == 3) {
            auto * terminal = g.outputs[1].defining_op();
            g.outputs[1]    = split->result(1);
            terminal->Erase();
        }
        if (invalid == 4) {
            ::paddle::dialect::SetReshapeResultRoles(middle.defining_op(),
                                                     { Role::kSpatial, Role::kBatch, Role::kChannel });
        }
        if (invalid == 5) {
            ::paddle::dialect::SetReshapeResultRoles(g.outputs[1].defining_op(),
                                                     { Role::kSpatial, Role::kBatch, Role::kChannel });
        }
        if (invalid == 6) {
            auto * terminal = g.outputs[1].defining_op();
            g.outputs[1]    = g.View(split->result(1), { 1, 3, 7 });
            terminal->Erase();
        }
        if (invalid == 7) {
            split->set_attribute("split", g.Array({ 2, 4, 3 }));
        }
        g.Optimize();
        ASSERT_EQ(g.Find("pd_op.matmul").size(), 1U);
        EXPECT_NE(g.Find("pd_op.matmul")[0]->operand_source(0), x);
        EXPECT_EQ(::pir::ValueDims(g.Find("pd_op.split")[0]->result(1)), (::spacemit::core::SpineDims{ 7, 1, 3 }));
    }
}

TEST(TileCompilerFrontendCanonicalTest, SplitBiasConcatenatesInResultOrder) {
    FrontendCanonicalGraph g;
    const auto             x     = g.Arg({ 1, 7, 5 });
    const auto             w     = g.Constant({ 5, 9 }, std::vector<float>(45, 0.25f));
    auto *                 mm    = g.Op("pd_op.matmul",
                                        {
                         x, w
    },
                                        { { 1, 7, 9 } });
    auto *                 split = g.Op("pd_op.split",
                                        {
                            mm->result(0)
    },
                                        { { 1, 7, 2 }, { 1, 7, 3 }, { 1, 7, 4 } },
                                        { { "axis", ::pir::Int64Attribute::get(g.ctx, -1) }, { "split", g.Array({ 2, 3, 4 }) } });
    for (int i : { 2, 0, 1 }) {
        const auto n    = ::pir::ValueDims(split->result(i)).back();
        const auto bias = g.Constant({ n }, std::vector<float>(n, float(i + 1)));
        auto *     add  = g.Op("pd_op.add", { bias, split->result(i) }, { ::pir::ValueDims(split->result(i)) });
        g.outputs.push_back(add->result(0));
    }
    const auto initializer_count = g.constants.Initializers().size();
    g.Optimize();
    EXPECT_EQ(g.constants.Initializers().size(), initializer_count) << "frontend must retain the preparation DAG";
    EXPECT_TRUE(g.Find("pd_op.add").empty());
    const auto matrices = g.Find("pd_op.matmul");
    ASSERT_EQ(matrices.size(), 1U);
    ASSERT_TRUE(matrices[0]->operand_source(2));
    auto * concat = matrices[0]->operand_source(2).defining_op();
    ASSERT_NE(concat, nullptr);
    ASSERT_EQ(concat->name(), "pd_op.concat");
    EXPECT_EQ(::pir::IntAttr(concat, "axis"), 0);
    EXPECT_EQ(::pir::ValueDims(concat->result(0)), (::spacemit::core::SpineDims{ 9 }));
    ASSERT_EQ(concat->num_operands(), 3U);
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(g.constants.Read(concat->operand_source(i)), std::vector<double>(i + 2, double(i + 1)));
    }
    const auto bias = matrices[0]->operand_source(2);
    g.Optimize();
    EXPECT_EQ(g.Find("pd_op.matmul")[0]->operand_source(2), bias);
}

TEST(TileCompilerFrontendCanonicalTest, PrepackOwnsOnlyConstantConcatClosures) {
    for (bool runtime : { false, true }) {
        FrontendCanonicalGraph g;
        const auto             a      = g.Constant({ 2, 3 }, std::vector<float>(6, 1.0f));
        const auto             b      = runtime ? g.Arg({ 2, 2 }) : g.Constant({ 2, 2 }, std::vector<float>(4, 2.0f));
        auto *                 concat = g.Op("pd_op.concat",
                                             {
                                 a, b
        },
                                             { { 2, 5 } }, { { "axis", ::pir::Int64Attribute::get(g.ctx, 1) } });
        const auto             x      = g.Arg({ 2, 5 });
        g.outputs                     = {
            g.Op("pd_op.add", { x, concat->result(0) },
             { { 2, 5 } }
             )->result(0)
        };
        ::pir::PassManager     pm(g.ctx);
        auto                   pass = ::cinn::dialect::ir::CreatePrepackHoistPass(g.constants.Initializers());
        ::pir::PirGraphContext pass_graph{ g.outputs };
        pass_graph.Attach(*pass);
        pm.AddPass(std::move(pass));
        ASSERT_TRUE(pm.Run(&g.program));
        EXPECT_EQ(g.Find("pd_op.concat").size(), runtime ? 1U : 0U);
        const auto inits = g.Find("pd_op.module_init");
        ASSERT_EQ(inits.size(), runtime ? 0U : 1U);
        if (!runtime) {
            auto init = inits[0]->dyn_cast<::paddle::dialect::ModuleInitOp>();
            EXPECT_EQ(init.body()->front().name(), "pd_op.concat");
            EXPECT_EQ(g.outputs[0].defining_op()->operand_source(1).defining_op(), inits[0]);
        }
    }
}

TEST(TileCompilerFrontendCanonicalTest, FusedBiasConcatAndCastStayInInit) {
    for (auto precision : { ModelPrecision::kF16, ModelPrecision::kF32 }) {
        auto       graph                 = BuildFrontendCanonicalLinear(precision);
        // Membership and type/shape are sufficient: frontend must not read bytes.
        auto       imported              = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        const auto original_initializers = imported.tensor_data.Initializers().size();
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        EXPECT_EQ(imported.tensor_data.Initializers().size(), original_initializers);
        size_t frontend_concats = 0;
        for (auto & op : *imported.program->block()) {
            frontend_concats += op.name() == "pd_op.concat";
        }
        EXPECT_EQ(frontend_concats, 1U);
        framework::RunPassesTargetSpecialization(imported, K3Option(4));
        size_t init_concats = 0, bias_casts = 0, matrices = 0;
        for (auto & op : *imported.program->block()) {
            EXPECT_NE(op.name(), "pd_op.concat") << "constant bias concatenation cannot execute per inference";
            if (auto init = op.dyn_cast<::paddle::dialect::ModuleInitOp>()) {
                for (auto & prep : *init.body()) {
                    init_concats += prep.name() == "pd_op.concat";
                    if (prep.name() == "pd_op.cast" && prep.operand_source(0).defining_op() &&
                        prep.operand_source(0).defining_op()->name() == "pd_op.concat") {
                        ++bias_casts;
                    }
                }
            }
            if (op.name() == "pd_op.matmul_mmt4d_constant") {
                ++matrices;
                ASSERT_TRUE(op.operand_source(2));
                ASSERT_NE(op.operand_source(2).defining_op(), nullptr);
                EXPECT_EQ(op.operand_source(2).defining_op()->name(), "pd_op.module_init");
            }
        }
        EXPECT_EQ(init_concats, 1U);
        EXPECT_EQ(bias_casts, precision == ModelPrecision::kF16 ? 1U : 0U);
        EXPECT_EQ(matrices, 1U);
    }
}

class InitViewGraph {
  public:
    ::pir::IrContext *                            context = ::pir::IrContext::Instance();
    ::cinn::tile_compiler::SpineGraphImportResult imported;

    InitViewGraph() {
        ::paddle::dialect::RegisterOperatorDialect();
        imported.program = std::make_unique<::pir::Program>(context);
    }

    ::pir::Value Arg(const std::vector<int64_t> & shape, bool half = false) {
        const ::pir::Type dtype =
            half ? ::pir::Type(::pir::Float16Type::get(context)) : ::pir::Type(::pir::Float32Type::get(context));
        return imported.program->block()->AddArg(::pir::MakeTensorType(context, dtype, shape));
    }

    ::pir::Attribute Array(const std::vector<int64_t> & values) {
        std::vector<::pir::Attribute> attrs;
        for (auto value : values) {
            attrs.push_back(::pir::Int64Attribute::get(context, value));
        }
        return ::pir::ArrayAttribute::get(context, attrs);
    }

    ::pir::Value Op(const char *                      name,
                    const std::vector<::pir::Value> & inputs,
                    const std::vector<int64_t> &      shape,
                    ::pir::AttributeMap               attrs = {},
                    bool                              half  = false) {
        const ::pir::Type dtype =
            half ? ::pir::Type(::pir::Float16Type::get(context)) : ::pir::Type(::pir::Float32Type::get(context));
        auto * op = ::pir::Operation::Create(inputs, attrs, { ::pir::MakeTensorType(context, dtype, shape) },
                                             context->GetRegisteredOpInfo(name));
        imported.program->block()->push_back(op);
        return op->result(0);
    }

    ::pir::Value View(::pir::Value value, const std::vector<int64_t> & shape) {
        return Op("pd_op.reshape",
                  {
                      value
        },
                  shape, { { "shape", Array(shape) } });
    }

    ::pir::Value CastHalf(::pir::Value value) {
        return Op("pd_op.cast",
                  {
                      value
        },
                  ::pir::ValueDims(value),
                  { { "dtype", ::paddle::dialect::DataTypeAttribute::get(context, phi::DataType::FLOAT16) } }, true);
    }

    ::cinn::backends::SpineEmitCHostConfig Config(const framework::TileCompilerOption & option) {
        ::cinn::backends::SpineEmitCHostConfig config;
        config.region_id = 1;
        config.grid_size = option.num_threads;
        SpineArchInfoDef arch{};
        SpineCoreInfo::GetSpineCoreArchInfo(
            arch, SpineCoreArchID(spert::backend_info(option.target.backend_handle()).core_arch_id));
        config.arch                     = arch.value;
        config.input_tensor_count       = imported.inputs.size();
        config.initializer_tensor_count = imported.constant_bindings.sources.size();
        config.output_tensor_count      = imported.outputs.size();
        return config;
    }
};

TEST(TileCompilerInitViewTest, PreparedViewChainsShareOwnedStorageAndLifetime) {
    InitViewGraph g;
    const auto    input = g.Arg({ 1, 5, 8 }), gamma = g.Arg({ 1, 8, 1 });
    const auto    first = g.Arg({ 1, 4, 1 }), last = g.Arg({ 1, 4, 1 });
    g.imported.inputs = { input };
    g.imported.tensor_data.DeclareInitializer(gamma);
    g.imported.tensor_data.DeclareInitializer(first);
    g.imported.tensor_data.DeclareInitializer(last);
    const auto scale    = g.View(gamma, { 8 });
    const auto prepared = g.Op("pd_op.concat",
                               {
                                   first, last
    },
                               { 1, 8, 1 }, { { "axis", ::pir::Int64Attribute::get(g.context, 1) } });
    const auto matrix   = g.View(prepared, { 2, 4 });
    const auto bias     = g.View(matrix, { 8 });
    g.imported.outputs  = {
        g.Op("pd_op.layer_norm", { input, scale, bias, {}, {}, {}, {} },
         { 1, 5, 8 },
              { { "axis", ::pir::Int64Attribute::get(g.context, 2) },
                                  { "epsilon", ::pir::FloatAttribute::get(g.context, 1e-5f) },
                                  { "precision", ::pir::StrAttribute::get(g.context, "float") } }
         )
    };
    const auto   option  = K3Option(1);
    auto         lowered = framework::TileCompilerLowerWithMetadata(g.imported, option);
    const auto & plan    = lowered.bufferization;
    const auto & root    = plan.View(plan.ViewId(prepared));
    for (const auto value : { matrix, bias }) {
        ASSERT_TRUE(plan.Copies(value.defining_op()).empty()) << "compatible prepared views must not copy";
        const auto & view = plan.View(plan.ViewId(value));
        EXPECT_NE(view.value, root.value);
        EXPECT_EQ(view.buffer_id, root.buffer_id);
        EXPECT_EQ(view.offset_bytes, root.offset_bytes);
        EXPECT_EQ(view.SpanBytes(), root.SpanBytes());
    }
    EXPECT_FALSE(plan.Copies(scale.defining_op()).empty()) << "a raw initializer cannot escape into Forward";
    ASSERT_EQ(plan.constant_lifetimes().size(), 2u) << "only the owned affine and concat roots need storage";
    EXPECT_TRUE(std::any_of(plan.constant_lifetimes().begin(), plan.constant_lifetimes().end(), [&](const auto & life) {
        return life.offset_bytes == root.offset_bytes && life.size_bytes == root.SpanBytes() &&
               life.death == static_cast<int64_t>(plan.init_ops().size());
    })) << "Forward reads only the alias, so that alias must pin the producer's root";
    const auto request = ::cinn::backends::BuildSpineEmitCRequest(lowered, g.Config(option));
    EXPECT_EQ(request.init_pack_bindings.size(), 3u) << "one owned affine copy plus two concat section writes";
    ::cinn::backends::CodeGenCSpine codegen(option.target);
    EXPECT_NO_THROW(codegen.CompileSpine(lowered.module, request));
}

TEST(TileCompilerInitViewTest, BorrowedViewFeedsRealPreparation) {
    InitViewGraph g;
    const auto    input = g.Arg({ 1, 5, 8 }, true), raw = g.Arg({ 1, 8, 1 });
    g.imported.inputs = { input };
    g.imported.tensor_data.DeclareInitializer(raw);
    const auto view      = g.View(raw, { 8 });
    const auto prepared  = g.CastHalf(view);
    g.imported.outputs   = { g.Op("pd_op.add", { input, prepared }, { 1, 5, 8 }, {}, true) };
    const auto   option  = K3Option(1);
    auto         lowered = framework::TileCompilerLowerWithMetadata(g.imported, option);
    const auto & plan    = lowered.bufferization;
    const auto & alias   = plan.View(plan.ViewId(view));
    EXPECT_TRUE(plan.Copies(view.defining_op()).empty());
    ASSERT_EQ(plan.Buffer(alias.buffer_id).owner, framework::SpineBufferOwner::kInitializer);
    EXPECT_EQ(alias.offset_bytes, 0);
    EXPECT_EQ(plan.Buffer(alias.buffer_id).external_index, 0);
    const auto request = ::cinn::backends::BuildSpineEmitCRequest(lowered, g.Config(option));
    ASSERT_EQ(request.init_pack_bindings.size(), 1u) << "only the cast materializes data";
    ASSERT_EQ(request.init_pack_bindings.front().sources.size(), 1u);
    EXPECT_EQ(request.init_pack_bindings.front().sources.front().external_index, 0);
    EXPECT_EQ(request.init_pack_bindings.front().sources.front().constant_index, -1);
    ::cinn::backends::CodeGenCSpine codegen(option.target);
    EXPECT_NO_THROW(codegen.CompileSpine(lowered.module, request));
}

TEST(TileCompilerInitViewTest, AliasReadsRequireCompletedProducer) {
    namespace ir = ::cinn::ir;
    InitViewGraph g;
    const auto    input = g.Arg({ 1, 5, 8 }, true), first = g.Arg({ 1, 4, 1 }), last = g.Arg({ 1, 4, 1 });
    g.imported.inputs = { input };
    g.imported.tensor_data.DeclareInitializer(first);
    g.imported.tensor_data.DeclareInitializer(last);
    const auto root    = g.Op("pd_op.concat",
                              {
                               first, last
    },
                              { 1, 8, 1 }, { { "axis", ::pir::Int64Attribute::get(g.context, 1) } });
    const auto alias   = g.View(root, { 8 });
    const auto cast    = g.CastHalf(alias);
    g.imported.outputs = { g.Op("pd_op.add", { input, cast }, { 1, 5, 8 }, {}, true) };
    const auto option  = K3Option(1);
    auto       lowered = framework::TileCompilerLowerWithMetadata(g.imported, option);
    ASSERT_TRUE(lowered.bufferization.Copies(alias.defining_op()).empty());
    const auto      config  = g.Config(option);
    const auto      request = ::cinn::backends::BuildSpineEmitCRequest(lowered, config);
    ir::LoweredFunc init;
    for (const auto & function : lowered.module.functions()) {
        if (function->name == "spine_init") {
            init = function;
        }
    }
    ASSERT_TRUE(init.defined());
    const auto original = init->body_block->stmts();
    ASSERT_EQ(original.size(), 2u) << "one concat preparation group followed by its cast consumer";
    ASSERT_TRUE(original.front().isa<ir::stmt::Schedule>());
    auto       group  = original.front().as<ir::stmt::Schedule>();
    const auto body   = group->body();
    const auto reads  = group->read_buffers();
    const auto writes = group->write_buffers();
    init->body_block->set_stmts({ original.back() });
    EXPECT_ANY_THROW(::cinn::backends::BuildSpineEmitCRequest(lowered, config));
    init->body_block->set_stmts(original);
    // Keep flattened calls/output order intact, so only the explicit alias
    // origin's unfinished top-level statement can reject this mutation.
    const auto * consumer = original.back().as<ir::stmt::Evaluate>()->value().As<ir::Call>();
    ASSERT_NE(consumer, nullptr);
    const auto output          = consumer->write_args.front().as_tensor_ref();
    auto       combined_writes = writes;
    combined_writes.push_back(ir::_BufferRange_::Make(
        ir::Expr(output->buffer),
        { ir::Var(ir::Expr(int64_t(0)), ir::Expr(output->buffer->numel()), "consumer_range") }));
    auto combined = body->stmts();
    combined.push_back(original.back());
    const auto alias_tensor   = lowered.bufferization.Tensor(alias);
    auto       combined_reads = reads;
    combined_reads.push_back(ir::_BufferRange_::Make(
        ir::Expr(alias_tensor->buffer),
        { ir::Var(ir::Expr(int64_t(0)), ir::Expr(alias_tensor->buffer->numel()), "alias_range") }));
    group->set_read_buffers(combined_reads);
    group->set_write_buffers(combined_writes);
    group->set_body(ir::stmt::BlockRef(combined));
    init->body_block->set_stmts({ original.front() });
    const auto rejects_unfinished = [&](const auto & operation) {
        try {
            operation();
            ADD_FAILURE() << "the alias origin must complete before its consumer";
        } catch (const std::exception & error) {
            EXPECT_NE(std::string(error.what()).find("completion"), std::string::npos) << error.what();
        }
    };
    rejects_unfinished([&] { ::cinn::backends::BuildSpineEmitCRequest(lowered, config); });
    ::cinn::backends::CodeGenCSpine codegen(option.target);
    rejects_unfinished([&] { codegen.CompileSpine(lowered.module, request); });
    group->set_read_buffers(reads);
    group->set_write_buffers(writes);
    group->set_body(body);
    init->body_block->set_stmts(original);
    EXPECT_NO_THROW(codegen.CompileSpine(lowered.module, request));
}

TEST(TileCompilerInitViewTest, IncompatibleForwardReshapeRetainsCopy) {
    SpineGraphTestBuilder builder("pitched_section_reshape");
    builder.AddInput("x", { 2, 3, 4, 12 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("left", { 2, 3, 4, 4 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("right", { 2, 3, 4, 8 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("flat", { 2, 48 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("weight", { 48, 5 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("out", { 2, 5 }, ::spacemit::core::dtype::kFloat32);
    auto & split = builder.AddNode("split", "Split", { "x" }, { "left", "right" });
    split.AddAttribute("axis", 3);
    split.AddAttribute("split", std::vector<int>{ 4, 8 });
    builder.AddNode("reshape", "Reshape", { "left" }, { "flat" }).AddAttribute("shape", std::vector<int>{ 2, 48 });
    builder.AddNode("consume", "MatMul", { "flat", "weight" }, { "out" });
    auto          graph = builder.Build();
    InitViewGraph g;
    g.imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    ::cinn::tile_compiler::RunPassesFrontendCommon(g.imported);
    const auto option  = K3Option(1);
    auto       lowered = framework::TileCompilerLowerWithMetadata(g.imported, option);
    bool       copied  = false;
    for (const auto & group : lowered.bufferization.groups()) {
        for (auto * op : group.compute_ops) {
            if (op->name() != "pd_op.reshape") {
                continue;
            }
            for (const auto & copy : lowered.bufferization.Copies(op)) {
                const auto & source      = lowered.bufferization.View(copy.source);
                const auto & destination = lowered.bufferization.View(copy.destination);
                EXPECT_EQ(source.shape, destination.shape);
                EXPECT_NE(source.strides_elements, destination.strides_elements);
                copied = true;
            }
        }
    }
    EXPECT_TRUE(copied) << "flattening across section pitch must retain materialization";
    const auto                      request = ::cinn::backends::BuildSpineEmitCRequest(lowered, g.Config(option));
    ::cinn::backends::CodeGenCSpine codegen(option.target);
    EXPECT_NO_THROW(codegen.CompileSpine(lowered.module, request));
}

TEST(TileCompilerFrontendCanonicalTest, RelativeShapesResolveBeforeComposition) {
    FrontendCanonicalGraph g;
    const auto             x     = g.Arg({ 2, 3, 4 });
    const auto             first = g.View(x, { 6, 4 });
    auto *                 last  = g.Op("pd_op.reshape",
                                        {
                           first
    },
                                        { { 6, 2, 2 } }, { { "shape", g.Array({ 0, 2, -1 }) } });
    g.outputs                    = { last->result(0) };
    g.Optimize();
    ASSERT_EQ(g.Find("pd_op.reshape").size(), 1U);
    EXPECT_EQ(g.outputs[0].defining_op()->operand_source(0), x);
    EXPECT_EQ(::pir::IntArrayAttr(g.outputs[0].defining_op(), "shape"), (::spacemit::core::SpineDims{ 6, 2, 2 }));
}

TEST(TileCompilerFrontendCanonicalTest, ExportedTransposeAndIdentityRoleDeclarationSurviveCleanup) {
    using Role = ::paddle::dialect::AxisRole;
    FrontendCanonicalGraph g;
    const auto             x        = g.Arg({ 2, 3, 5 });
    const auto             trans    = g.Transpose(x, { 1, 0, 2 });
    const auto             back     = g.Transpose(trans, { 1, 0, 2 });
    const auto             declared = g.View(back, { 2, 3, 5 });
    ::paddle::dialect::SetReshapeResultRoles(declared.defining_op(), { Role::kBatch, Role::kSpatial, Role::kChannel });
    g.outputs = { trans, declared };
    for (int i = 0; i < 2; ++i) {
        g.Optimize();
        EXPECT_EQ(g.outputs[0], trans);
        EXPECT_EQ(g.outputs[1], declared);
        EXPECT_EQ(g.Find("pd_op.transpose").size(), 1U);
        EXPECT_TRUE(::paddle::dialect::GetReshapeResultRoles(g.outputs[1].defining_op()).has_value());
    }
}

TEST(TileCompilerFrontendCanonicalTest, CsePreservesDistinctRoleDeclarations) {
    using Role = ::paddle::dialect::AxisRole;
    FrontendCanonicalGraph g;
    const auto             x      = g.Arg({ 2, 3, 5 });
    const auto             a      = g.View(x, { 2, 3, 5 });
    const auto             b      = g.View(x, { 2, 3, 5 });
    const auto             absent = g.View(x, { 2, 3, 5 });
    const auto             same   = g.View(x, { 2, 3, 5 });
    ::paddle::dialect::SetReshapeResultRoles(a.defining_op(), { Role::kBatch, Role::kSpatial, Role::kChannel });
    ::paddle::dialect::SetReshapeResultRoles(b.defining_op(), { Role::kSpatial, Role::kBatch, Role::kChannel });
    ::paddle::dialect::SetReshapeResultRoles(same.defining_op(), { Role::kBatch, Role::kSpatial, Role::kChannel });
    auto *             observer = g.Op("pd_op.concat",
                                       {
                               a, same, b, absent
    },
                                       { { 2, 12, 5 } }, { { "axis", ::pir::Int64Attribute::get(g.ctx, 1) } });
    ::pir::PassManager manager(g.ctx);
    manager.AddPass(::pir::CreateCommonSubexpressionEliminationPass());
    ASSERT_TRUE(manager.Run(&g.program));
    EXPECT_EQ(g.Find("pd_op.reshape").size(), 3U);
    EXPECT_EQ(observer->operand_source(0), observer->operand_source(1));
    EXPECT_NE(observer->operand_source(0), observer->operand_source(2));
    EXPECT_NE(observer->operand_source(0), observer->operand_source(3));
    EXPECT_NE(observer->operand_source(2), observer->operand_source(3));
}

TEST(TileCompilerFrontendCanonicalTest, LinearViewFoldRespectsRuntimeWeightsPortsAndRoles) {
    using Role = ::paddle::dialect::AxisRole;
    for (int scenario = 0; scenario < 5; ++scenario) {
        SCOPED_TRACE(scenario);
        FrontendCanonicalGraph g(/*fp16=*/true);
        const auto             x = g.Arg({ 1, 7, 5 });
        const auto w     = scenario == 0 ? g.Arg({ 5, 11 }) : g.Constant({ 5, 11 }, std::vector<float>(55, 0.25f));
        const auto inner = g.View(x, { 7, 5 });
        auto *     mm    = g.Op("pd_op.matmul",
                                {
                             inner, w
        },
                                { { 7, 11 } });
        const auto outer = g.View(mm->result(0), { 1, 7, 11 });
        g.outputs        = { outer };
        if (scenario == 1) {
            g.outputs.push_back(mm->result(0));
        }
        if (scenario == 2) {
            ::paddle::dialect::SetReshapeResultRoles(inner.defining_op(), { Role::kChannel, Role::kSpatial });
        }
        if (scenario == 3) {
            ::paddle::dialect::SetReshapeResultRoles(outer.defining_op(),
                                                     { Role::kSpatial, Role::kBatch, Role::kChannel });
        }
        if (scenario == 4) {
            auto bias = g.Arg({ 7, 11 });
            mm->operand(2).set_source(bias);
        }
        const auto matrix = mm->result(0);
        g.Optimize();
        EXPECT_EQ(g.Find("pd_op.matmul")[0]->result(0), matrix);
        EXPECT_FALSE(g.Find("pd_op.reshape").empty());
    }
}

TEST(TileCompilerFrontendCanonicalTest, AnnotatedTransposedBiasedLinearViewsFoldWithSharedInputObservers) {
    using Role = ::paddle::dialect::AxisRole;
    for (bool shared_inner : { false, true }) {
        SCOPED_TRACE(shared_inner);
        FrontendCanonicalGraph  g(/*fp16=*/true);
        const auto              x      = g.Arg({ 1, 197, 768 });
        const auto              weight = g.Constant({ 768, 768 }, std::vector<float>(768 * 768, 0.25f));
        const auto              bias   = g.Constant({ 768 }, std::vector<float>(768, 0.5f));
        const auto              inner  = g.View(x, { 197, 768 });
        const std::vector<Role> row_roles{ Role::kSpatial, Role::kChannel };
        ::paddle::dialect::SetReshapeResultRoles(inner.defining_op(), row_roles);
        auto * matrix               = g.Op("pd_op.matmul",
                                           {
                                 inner, weight, bias
        },
                                           { { 197, 768 } },
                                           { { "transA", ::pir::BoolAttribute::get(g.ctx, false) },
                                             { "transB", ::pir::BoolAttribute::get(g.ctx, true) },
                                             { "alpha", ::pir::FloatAttribute::get(g.ctx, 1.0f) },
                                             { "beta", ::pir::FloatAttribute::get(g.ctx, 1.0f) } });
        g.outputs                   = { g.View(matrix->result(0), { 1, 197, 768 }) };
        ::pir::Operation * observer = nullptr;
        if (shared_inner) {
            observer = g.Op("pd_op.relu",
                            {
                                inner
            },
                            { { 197, 768 } });
            g.outputs.push_back(observer->result(0));
        }
        const auto initializers = g.constants.Initializers();
        for (int iteration = 0; iteration < 2; ++iteration) {
            g.Optimize();
            const auto matrices = g.Find("pd_op.matmul");
            ASSERT_EQ(matrices.size(), 1U);
            const auto * natural = matrices.front();
            EXPECT_EQ(natural->operand_source(0), x);
            EXPECT_EQ(natural->operand_source(1), weight);
            EXPECT_EQ(natural->operand_source(2), bias);
            EXPECT_FALSE(natural->attribute("transA").dyn_cast<::pir::BoolAttribute>().data());
            EXPECT_TRUE(natural->attribute("transB").dyn_cast<::pir::BoolAttribute>().data());
            EXPECT_FLOAT_EQ(natural->attribute("alpha").dyn_cast<::pir::FloatAttribute>().data(), 1.0f);
            EXPECT_FLOAT_EQ(natural->attribute("beta").dyn_cast<::pir::FloatAttribute>().data(), 1.0f);
            EXPECT_EQ(::pir::ValueDims(natural->result(0)), (::spacemit::core::SpineDims{ 1, 197, 768 }));
            EXPECT_TRUE(::pir::ValueDtype(natural->result(0)).isa<::pir::Float16Type>());
            EXPECT_EQ(g.outputs[0], natural->result(0));
            EXPECT_EQ(g.constants.Initializers(), initializers);
            EXPECT_EQ(g.Find("pd_op.reshape").size(), shared_inner ? 1U : 0U);
            if (shared_inner) {
                EXPECT_EQ(observer->operand_source(0), inner);
                EXPECT_EQ(g.outputs[1], observer->result(0));
                EXPECT_EQ(::paddle::dialect::GetReshapeResultRoles(inner.defining_op()), row_roles)
                    << "folding the linear edge must retain the declared frame of another observer";
            }
        }
    }
}

TEST(TileCompilerAxisRoleTest, ResidualSignatureConstrainsEveryUseOfAnExternalInput) {
    using Role = ::paddle::dialect::AxisRole;
    const std::vector<Role> expected{ Role::kBatch, Role::kSpatial, Role::kChannel };
    FrontendCanonicalGraph  g;
    const auto              x              = g.Arg({ 2, 3, 5 });
    auto *                  cast           = g.Op("pd_op.cast",
                                                  {
                           x
    },
                                                  { { 2, 3, 5 } });
    auto *                  other          = g.Op("pd_op.relu",
                                                  {
                            x
    },
                                                  { { 2, 3, 5 } });
    auto                    explicit_value = g.View(g.Arg({ 2, 3, 5 }), { 2, 3, 5 });
    ::paddle::dialect::SetReshapeResultRoles(explicit_value.defining_op(), expected);
    auto *     add   = g.Op("pd_op.add",
                            {
                          cast->result(0), explicit_value
    },
                            { { 2, 3, 5 } });
    const auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
    EXPECT_EQ(roles.at(cast), expected);
    EXPECT_EQ(roles.at(other), expected) << "constraints belong to the input, not one residual edge";
    EXPECT_EQ(roles.at(add), expected);
}

TEST(TileCompilerAxisRoleTest, ConstantProjectionReadsPreservedRowsThroughUnresolvedLayerNorm) {
    using Role = ::paddle::dialect::AxisRole;
    for (const std::string kind : { "projection", "unanchored", "mixed_row" }) {
        SCOPED_TRACE(kind);
        FrontendCanonicalGraph g;
        auto                   input = g.Arg({ 1, 3, 5, 2 });
        auto *                 channel_first =
            g.Op("pd_op.permute_single_axis",
                 {
                     input
        },
                 { { 1, 2, 3, 5 } },
                 { { "from", ::pir::Int64Attribute::get(g.ctx, 3) }, { "to", ::pir::Int64Attribute::get(g.ctx, 1) } });
        auto                        view    = g.View(channel_first->result(0), { 1, 6, 5 });
        auto                        feature = view;
        ::spacemit::core::SpineDims dims{ 1, 6, 5 };
        if (kind != "mixed_row") {
            dims    = { 1, 5, 6 };
            feature = g.Op("pd_op.permute_single_axis",
                           {
                               view
            },
                           { dims },
                           { { "from", ::pir::Int64Attribute::get(g.ctx, 2) },
                             { "to", ::pir::Int64Attribute::get(g.ctx, 1) } })
                          ->result(0);
        }
        auto * norm = g.Op("pd_op.layer_norm",
                           {
                               feature, g.Arg({ dims.back() }
                                ), g.Arg({ dims.back() }
                                )
        },
                           { dims }, { { "axis", ::pir::Int64Attribute::get(g.ctx, -1) } });
        if (kind != "unanchored") {
            auto output   = dims;
            output.back() = 4;
            g.Op("pd_op.matmul_mmt4d_constant", { norm->result(0), g.Arg({ 1, 1, 32, 8 }) }, { output });
        }
        if (kind == "projection") {
            const auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
            EXPECT_EQ(roles.at(norm)[1], Role::kSpatial);
            EXPECT_EQ(roles.at(norm).back(), Role::kChannel);
            EXPECT_EQ(roles.at(view.defining_op())[1], Role::kChannel);
        } else {
            EXPECT_ANY_THROW(::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program));
        }
    }
}

TEST(TileCompilerAxisRoleTest, RuntimeMatmulResidualConstrainsOnlyExternalFreeAxes) {
    using Role = ::paddle::dialect::AxisRole;
    const std::vector<Role> feature{ Role::kBatch, Role::kSpatial, Role::kChannel };
    for (bool specialized : { false, true }) {
        for (bool transA : { false, true }) {
            for (bool transB : { false, true }) {
                SCOPED_TRACE(::testing::Message() << specialized << "/" << transA << "/" << transB);
                FrontendCanonicalGraph g;
                const auto             lhs_shape =
                    transA ? ::spacemit::core::SpineDims{ 2, 7, 3 } : ::spacemit::core::SpineDims{ 2, 3, 7 };
                const auto rhs_shape =
                    transB ? ::spacemit::core::SpineDims{ 2, 11, 7 } : ::spacemit::core::SpineDims{ 2, 7, 11 };
                const auto         lhs = g.Arg(lhs_shape), rhs = g.Arg(rhs_shape);
                auto *             lhs_observer = g.Op("pd_op.relu", { lhs }, { lhs_shape });
                auto *             rhs_observer = g.Op("pd_op.copy", { rhs }, { rhs_shape });
                ::pir::Operation * matrix;
                if (specialized) {
                    ::pir::Builder builder(g.ctx, g.program.block());
                    matrix = builder
                                 .Build<::paddle::dialect::MatmulMmt4dOp>(lhs, rhs_observer->result(0), ::pir::Value{},
                                                                          16, 32, 8, transA, transB, false, 0)
                                 .operation();
                } else {
                    matrix = g.Op("pd_op.matmul",
                                  {
                                      lhs, rhs_observer->result(0)
                    },
                                  { { 2, 3, 11 } },
                                  { { "transA", ::pir::BoolAttribute::get(g.ctx, transA) },
                                    { "transB", ::pir::BoolAttribute::get(g.ctx, transB) } });
                }
                // A constant projection's row-restoration boundary declares the
                // residual's feature frame; it does not declare either K axis.
                const auto signature = g.View(g.Arg({ 2, 3, 11 }), { 2, 3, 11 });
                ::paddle::dialect::SetReshapeResultRoles(signature.defining_op(), feature);
                auto *     add   = g.Op("pd_op.add",
                                        {
                                      signature, matrix->result(0)
                },
                                        { { 2, 3, 11 } });
                const auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
                EXPECT_EQ(roles.at(matrix), feature);
                EXPECT_EQ(roles.at(add), feature);
                EXPECT_EQ(roles.at(lhs_observer), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kSpatial }));
                const auto rhs_roles = transB ? std::vector<Role>{ Role::kBatch, Role::kChannel, Role::kSpatial } :
                                                std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel };
                EXPECT_EQ(roles.at(rhs_observer), rhs_roles)
                    << "all input users share the free-axis constraint; K keeps its fallback";
            }
        }
    }
}

TEST(TileCompilerAxisRoleTest, RuntimeMatmulConstraintsMergeIndependentFreeAxes) {
    using Role = ::paddle::dialect::AxisRole;
    FrontendCanonicalGraph g;
    const auto             rhs      = g.Arg({ 2, 7, 11 });
    auto *                 observer = g.Op("pd_op.relu",
                                           {
                               rhs
    },
                                           { { 2, 7, 11 } });
    for (bool transB : { false, true }) {
        const int64_t k = transB ? 11 : 7, n = transB ? 7 : 11;
        auto *        matrix    = g.Op("pd_op.matmul",
                                       {
                                 g.Arg({ 2, 3, k }
                                 ), rhs
        },
                                       { { 2, 3, n } }, { { "transB", ::pir::BoolAttribute::get(g.ctx, transB) } });
        const auto    signature = g.View(g.Arg({ 2, 3, n }), { 2, 3, n });
        ::paddle::dialect::SetReshapeResultRoles(signature.defining_op(),
                                                 { Role::kBatch, Role::kSpatial, Role::kChannel });
        g.Op("pd_op.add",
             {
                 signature, matrix->result(0)
        },
             { { 2, 3, n } });
    }
    // Each multiplication constrains a different free axis. Its unobserved K
    // must not freeze a fallback that would conflict with the other use's N.
    EXPECT_EQ(::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program).at(observer),
              (std::vector<Role>{ Role::kBatch, Role::kChannel, Role::kChannel }));
}

TEST(TileCompilerAxisRoleTest, RuntimeMatmulResidualCannotOverwritePositionProducers) {
    using Role = ::paddle::dialect::AxisRole;
    for (bool join_features : { false, true }) {
        FrontendCanonicalGraph g;
        const auto             rhs = g.View(g.Arg({ 2, 11, 7 }), { 2, 11, 7 });
        ::paddle::dialect::SetReshapeResultRoles(rhs.defining_op(), { Role::kBatch, Role::kSpatial, Role::kChannel });
        auto * matrix = g.Op("pd_op.matmul",
                             {
                                 g.Arg({ 2, 3, 7 }
                                 ), rhs
        },
                             { { 2, 3, 11 } }, { { "transB", ::pir::BoolAttribute::get(g.ctx, true) } });
        if (join_features) {
            const auto signature = g.View(g.Arg({ 2, 3, 11 }), { 2, 3, 11 });
            ::paddle::dialect::SetReshapeResultRoles(signature.defining_op(),
                                                     { Role::kBatch, Role::kSpatial, Role::kChannel });
            g.Op("pd_op.add",
                 {
                     signature, matrix->result(0)
            },
                 { { 2, 3, 11 } });
            EXPECT_ANY_THROW(::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program));
        } else {
            EXPECT_EQ(::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program).at(matrix),
                      (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kSpatial }));
        }
    }
}

TEST(TileCompilerAxisRoleTest, ExternalConstraintsKeepFallbackBarriersAndConflicts) {
    using Role = ::paddle::dialect::AxisRole;
    {
        FrontendCanonicalGraph g;
        auto *                 unary = g.Op("pd_op.relu",
                                            {
                                g.Arg({ 2, 3, 5 }
                                )
        },
                                            { { 2, 3, 5 } });
        EXPECT_EQ(::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program).at(unary),
                  (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kSpatial }));
    }
    for (bool barrier : { false, true }) {
        FrontendCanonicalGraph g;
        const auto             x        = g.Arg({ 2, 3, 5 });
        auto                   residual = barrier ? g.View(x,
                                                           {
                                             2, 3, 5
        }) :
                                                    g.Op("pd_op.copy", { x }, { { 2, 3, 5 } })->result(0);
        auto                   first    = g.View(g.Arg({ 2, 3, 5 }), { 2, 3, 5 });
        ::paddle::dialect::SetReshapeResultRoles(first.defining_op(), { Role::kBatch, Role::kSpatial, Role::kChannel });
        g.Op("pd_op.add",
             {
                 residual, first
        },
             { { 2, 3, 5 } });
        if (!barrier) {
            auto second = g.View(g.Arg({ 2, 3, 5 }), { 2, 3, 5 });
            ::paddle::dialect::SetReshapeResultRoles(second.defining_op(),
                                                     { Role::kBatch, Role::kChannel, Role::kSpatial });
            g.Op("pd_op.add",
                 {
                     x, second
            },
                 { { 2, 3, 5 } });
        }
        EXPECT_ANY_THROW(::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program));
    }
}

TEST(TileCompilerAxisRoleTest, SingletonConstraintsDoNotConflict) {
    using Role = ::paddle::dialect::AxisRole;
    FrontendCanonicalGraph g;
    const auto             x      = g.Arg({ 1, 1, 3, 4 });
    auto *                 branch = g.Op("pd_op.relu",
                                         {
                             x
    },
                                         { { 1, 1, 3, 4 } });
    for (auto second : { Role::kSpatial, Role::kBatch }) {
        auto signature = g.View(g.Arg({ 1, 1, 3, 4 }), { 1, 1, 3, 4 });
        ::paddle::dialect::SetReshapeResultRoles(signature.defining_op(),
                                                 { Role::kBatch, second, Role::kSpatial, Role::kChannel });
        g.Op("pd_op.add",
             {
                 x, signature
        },
             { { 1, 1, 3, 4 } });
    }
    const auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
    EXPECT_EQ(roles.at(branch), (std::vector<Role>{ Role::kBatch, Role::kSingleton, Role::kSpatial, Role::kChannel }));
}

TEST(TileCompilerFrontendCanonicalTest, FlattenedMultiBatchGemmRestoresResidualRoles) {
    using Role = ::paddle::dialect::AxisRole;
    for (const auto & shape : {
             ::spacemit::core::SpineDims{ 2, 3, 5 },
             ::spacemit::core::SpineDims{ 2, 3, 7, 5 }
    }) {
        for (bool transpose_weight : { false, true }) {
            FrontendCanonicalGraph g;
            const auto             x = g.Arg(shape);
            const auto rows = std::accumulate(shape.begin(), shape.end() - 1, int64_t{ 1 }, std::multiplies<int64_t>());
            const auto weight_shape =
                transpose_weight ? ::spacemit::core::SpineDims{ 11, 5 } : ::spacemit::core::SpineDims{ 5, 11 };
            const auto weight = g.Constant(weight_shape, std::vector<float>(55, 0.25f));
            const auto inner  = g.View(x, { rows, 5 });
            auto *     matrix =
                g.Op("pd_op.matmul",
                     {
                         inner, weight
            },
                     { { rows, 11 } }, { { "transB", ::pir::BoolAttribute::get(g.ctx, transpose_weight) } });
            if (transpose_weight) {
                matrix->operand(2).set_source(g.Constant({ 11 }, std::vector<float>(11, 0.5f)));
            }
            auto output_shape       = shape;
            output_shape.back()     = 11;
            const auto        outer = g.View(matrix->result(0), output_shape);
            std::vector<Role> expected(shape.size(), Role::kBatch);
            expected[expected.size() - 2] = Role::kSpatial;
            expected.back()               = Role::kChannel;
            // The residual already owns a semantic row/channel signature;
            // generic graph-input roles alone do not declare a MatMul frame.
            const auto residual           = g.View(g.Arg(output_shape), output_shape);
            ::paddle::dialect::SetReshapeResultRoles(residual.defining_op(), expected);
            auto * add = g.Op("pd_op.add", { outer, residual }, { output_shape });
            g.outputs  = { add->result(0) };
            for (int iteration = 0; iteration < 2; ++iteration) {
                g.Optimize();
                ASSERT_EQ(g.Find("pd_op.matmul").size(), 1U);
                auto * natural = g.Find("pd_op.matmul")[0];
                EXPECT_EQ(natural->operand_source(0), x);
                EXPECT_EQ(::pir::ValueDims(natural->result(0)), output_shape);
                EXPECT_EQ(add->operand_source(0), natural->result(0));
                EXPECT_EQ(g.Find("pd_op.reshape").size(), 1U)
                    << "only the independent residual role declaration remains";
                const auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
                EXPECT_EQ(roles.at(add), expected) << "restored row axes must agree with the residual batch axes";
                EXPECT_EQ(g.outputs[0], add->result(0));
            }
        }
    }
}

TEST(TileCompilerFrontendCanonicalTest, SharedLinearRestoresFoldOnlyAsACompleteEquivalentSet) {
    for (int scenario = 0; scenario < 6; ++scenario) {
        SCOPED_TRACE(scenario);
        FrontendCanonicalGraph g;
        const auto             x      = g.Arg({ 2, 3, 5 });
        const auto             weight = g.Constant({ 5, 11 }, std::vector<float>(55, .25f));
        const auto             inner  = g.View(x, { 6, 5 });
        auto *                 matrix = g.Op("pd_op.matmul",
                                             {
                                 inner, weight
        },
                                             { { 6, 11 } });
        const auto             first  = g.View(matrix->result(0), { 2, 3, 11 });
        const auto             second = scenario == 5 ?
                                            g.Op("pd_op.reshape",
                                                 {
                                         matrix->result(0), g.Sections(false)
        },
                                                 { { 2, 3, 11 } })
                                    ->result(0) :
                                            g.View(matrix->result(0), scenario == 1 ? ::spacemit::core::SpineDims{ 3, 2, 11 } :
                                                                                      ::spacemit::core::SpineDims{ 2, 3, 11 });
        auto * consumer = g.Op("pd_op.relu",
                                           {
                                   first
        },
                                           { { 2, 3, 11 } });
        g.outputs                     = { first, second, consumer->result(0) };
        if (scenario == 2) {
            g.outputs.push_back(matrix->result(0));
        }
        if (scenario == 3) {
            auto * direct = g.Op("pd_op.relu",
                                 {
                                     matrix->result(0)
            },
                                 { { 6, 11 } });
            g.outputs.push_back(direct->result(0));
        }
        if (scenario == 4) {
            ::paddle::dialect::SetReshapeResultRoles(
                second.defining_op(), { ::paddle::dialect::AxisRole::kSpatial, ::paddle::dialect::AxisRole::kBatch,
                                        ::paddle::dialect::AxisRole::kChannel });
        }
        // Drive this pass directly: an earlier CSE must not hide its all-use
        // obligation, including live output handles and a multi-use restore.
        for (int iteration = 0; iteration < 2; ++iteration) {
            ::pir::PassManager     manager(g.ctx);
            auto                   pass = ::pir::CreateMatmulViewFoldPass();
            ::pir::PirGraphContext pass_graph{ g.outputs, &g.constants };
            pass_graph.Attach(*pass);
            manager.AddPass(std::move(pass));
            ASSERT_TRUE(manager.Run(&g.program));
            ASSERT_EQ(g.Find("pd_op.matmul").size(), 1U);
            auto * actual = g.Find("pd_op.matmul")[0];
            if (scenario == 0) {
                EXPECT_EQ(actual->operand_source(0), x);
                EXPECT_EQ(::pir::ValueDims(actual->result(0)), (::spacemit::core::SpineDims{ 2, 3, 11 }));
                EXPECT_EQ(g.outputs[0], actual->result(0));
                EXPECT_EQ(g.outputs[1], actual->result(0));
                EXPECT_EQ(consumer->operand_source(0), actual->result(0));
            } else {
                EXPECT_EQ(actual, matrix);
                EXPECT_EQ(g.outputs[0], first);
                EXPECT_EQ(g.outputs[1], second);
            }
        }
    }
}

TEST(TileCompilerFrontendCanonicalTest, FlattenedMultiBatchRolesRequireReversibleLinearViews) {
    using Role = ::paddle::dialect::AxisRole;
    for (int scenario = 0; scenario < 3; ++scenario) {
        SCOPED_TRACE(scenario);
        FrontendCanonicalGraph g;
        const auto             x      = g.Arg({ 2, 3, 5 });
        const auto             weight = g.Constant({ 5, 11 }, std::vector<float>(55, 0.25f));
        const auto             inner  = g.View(x, { 6, 5 });
        auto *                 matrix = g.Op("pd_op.matmul",
                                             {
                                 inner, weight
        },
                                             { { 6, 11 } });
        const auto outer = g.View(matrix->result(0), scenario == 0 ? ::spacemit::core::SpineDims{ 3, 2, 11 } :
                                                                     ::spacemit::core::SpineDims{ 2, 3, 11 });
        if (scenario == 1) {
            matrix->operand(2).set_source(g.Arg({ 6, 11 }));
        }
        if (scenario == 2) {
            ::paddle::dialect::SetReshapeResultRoles(outer.defining_op(),
                                                     { Role::kSpatial, Role::kBatch, Role::kChannel });
        }
        g.outputs                     = { outer };
        const auto             before = ::paddle::dialect::GetReshapeResultRoles(outer.defining_op());
        ::pir::PassManager     manager(g.ctx);
        auto                   pass = ::pir::CreateMatmulViewFoldPass();
        ::pir::PirGraphContext pass_graph{ g.outputs, &g.constants };
        pass_graph.Attach(*pass);
        manager.AddPass(std::move(pass));
        ASSERT_TRUE(manager.Run(&g.program));
        EXPECT_EQ(g.outputs[0], outer);
        EXPECT_EQ(::paddle::dialect::GetReshapeResultRoles(outer.defining_op()), before);
        EXPECT_EQ(matrix->operand_source(0), inner);
    }
}

TEST(TileCompilerFrontendCanonicalTest, SplitBiasRequiresCompletePrivateConstantBranches) {
    for (int scenario = 0; scenario < 6; ++scenario) {
        SCOPED_TRACE(scenario);
        FrontendCanonicalGraph g;
        const auto             x     = g.Arg({ 1, 7, 5 });
        const auto             w     = g.Constant({ 5, 6 }, std::vector<float>(30, 0.25f));
        auto *                 mm    = g.Op("pd_op.matmul",
                                            {
                             x, w
        },
                                            { { 1, 7, 6 } });
        auto *                 split = g.Op("pd_op.split",
                                            {
                                mm->result(0)
        },
                                            { { 1, 7, 2 }, { 1, 7, 4 } },
                                            { { "axis", ::pir::Int64Attribute::get(g.ctx, -1) }, { "split", g.Array({ 2, 4 }) } });
        for (int i = 0; i < 2; ++i) {
            if (scenario == 0 && i == 1) {
                g.outputs.push_back(split->result(i));
                continue;
            }
            const int  n    = i == 0 ? 2 : 4;
            const auto bias = scenario == 1 && i == 1 ? g.Arg({ n }) : g.Constant({ n }, std::vector<float>(n, 1.0f));
            g.outputs.push_back(
                g.Op("pd_op.add", { split->result(i), bias }, { ::pir::ValueDims(split->result(i)) })->result(0));
        }
        if (scenario == 2) {
            g.outputs.push_back(mm->result(0));
        }
        if (scenario == 3) {
            g.outputs.push_back(split->result(0));
        }
        if (scenario == 4) {
            mm->set_attribute("alpha", ::pir::FloatAttribute::get(g.ctx, 0.5f));
        }
        if (scenario == 5) {
            mm->operand(2).set_source(g.Constant({ 6 }, std::vector<float>(6, 0.25f)));
        }
        const auto before = g.constants.Initializers().size();
        g.Optimize();
        EXPECT_EQ(g.constants.Initializers().size(), before) << "rejected patterns must not register partial bias data";
        EXPECT_EQ(g.Find("pd_op.add").size(), scenario == 0 ? 1U : 2U);
    }
}

TEST(TileCompilerFrontendCanonicalTest, FullFrontendPipelineIsIdempotent) {
    auto                                                  graph = BuildFrontendCanonicalLinear(ModelPrecision::kF32);
    std::unordered_map<std::string, std::vector<uint8_t>> payloads;
    for (const auto & pair : std::vector<std::pair<std::string, int>>{
             { "w",     63 },
             { "bias0", 2  },
             { "bias1", 3  },
             { "bias2", 4  }
    }) {
        std::vector<float> values(pair.second, 0.25f);
        auto &             data = payloads[pair.first];
        data.resize(values.size() * sizeof(float));
        std::memcpy(data.data(), values.data(), data.size());
    }
    auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, payloads);
    ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
    const auto count             = imported.program->block()->size();
    const auto outputs           = imported.outputs;
    const auto initializer_count = imported.tensor_data.Initializers().size();
    ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
    EXPECT_EQ(imported.program->block()->size(), count);
    EXPECT_EQ(imported.outputs, outputs);
    EXPECT_EQ(imported.tensor_data.Initializers().size(), initializer_count);
}

TEST(TileCompilerCostModelTest, LocalScheduleAndGroupCostRankTheSameTraffic) {
    framework::TargetCapabilities caps;
    constexpr double              rate = 1.0e12;
    namespace spe                      = ::cinn::hlir::spe;
    const spe::LoopScheduleTraffic direct{ 100000, 1000, 2000, 3000, 4000 };
    const spe::LoopScheduleTraffic staged{ 10000, 15000, 25000, 35000, 45000 };
    for (const auto counts : {
             std::pair<int64_t, uint32_t>{ 1, 1 },
              { 2, 8 },
              { 8, 4 },
              { 5, 2 }
    }) {
        const auto [tiles, workers] = counts;
        const auto rounds           = tiles / workers + (tiles % workers != 0);
        const auto model            = framework::GroupTileScheduleCostModel(caps, rate, tiles, rounds);
        const auto local            = [&](const spe::LoopScheduleTraffic & traffic) {
            return traffic.ddr_read_bytes * model.ddr_seconds_per_byte +
                   (traffic.tcm_read_bytes + traffic.tcm_write_bytes) * model.tcm_seconds_per_byte +
                   traffic.operation_cost_bytes * model.operation_seconds_per_byte +
                   traffic.compute_ops * model.compute_seconds_per_op;
        };
        const auto group = [&](const spe::LoopScheduleTraffic & traffic) {
            framework::GroupCostFacts facts;
            facts.active_workers            = workers;
            facts.tiles_per_worker          = rounds;
            facts.fits                      = true;
            facts.ddr_read_bytes            = traffic.ddr_read_bytes * tiles;
            facts.tile_tcm_read_bytes       = traffic.tcm_read_bytes;
            facts.tile_tcm_write_bytes      = traffic.tcm_write_bytes;
            facts.tile_operation_cost_bytes = traffic.operation_cost_bytes;
            facts.tile_compute_seconds      = traffic.compute_ops / rate;
            return framework::EvaluateGroupCost(facts, caps).total;
        };
        EXPECT_NEAR((local(direct) - local(staged)) * rounds, group(direct) - group(staged), 1e-15);
    }
    EXPECT_ANY_THROW(framework::GroupTileScheduleCostModel(caps, rate, 0, 1));
    EXPECT_ANY_THROW(framework::GroupTileScheduleCostModel(caps, 0, 1, 1));
}

TEST(TileCompilerCostModelTest, CalibratedRatesFollowDtypeAndImplementation) {
    for (auto precision : { ModelPrecision::kQdqInt8, ModelPrecision::kF16, ModelPrecision::kF32 }) {
        SCOPED_TRACE(static_cast<int>(precision));
        auto graph    = BuildConvClassifier(precision, 16);
        auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(
            *graph, precision == ModelPrecision::kQdqInt8 ? BuildQdqModelInitializerData(*graph) :
                                                            std::unordered_map<std::string, std::vector<uint8_t>>{});
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        const auto option = K3Option(4);
        framework::RunPassesTargetSpecialization(imported, option);
        auto caps = framework::MakeTargetCapabilities(option.target);
        ASSERT_TRUE(caps.HasIme2());
        size_t matrices = 0;
        for (const auto & op : *imported.program->block()) {
            const bool matrix = op.name() == "pd_op.conv2d_direct" || op.name() == "pd_op.conv2d_im2col_mmt4d" ||
                                op.name() == "pd_op.matmul_mmt4d_constant";
            const double expected = !matrix || precision == ModelPrecision::kF32 ? 20.0e9 :
                                    precision == ModelPrecision::kQdqInt8        ? 600.0e9 :
                                                                                   400.0e9;
            EXPECT_DOUBLE_EQ(caps.ComputeFlopsPerSecond(op), expected) << op.name();
            matrices += matrix;
            auto vector_caps                                      = caps;
            vector_caps.arch_info.fields.core_ext_info.fields.ime = 0;
            EXPECT_DOUBLE_EQ(vector_caps.ComputeFlopsPerSecond(op), 20.0e9)
                << "matrix acceleration must not price vector implementations";
        }
        EXPECT_GT(matrices, 0U);
    }
}

TEST(TileCompilerCostModelTest, SmallWeightsDoNotEndSpatialFusionSearch) {
    for (const auto & shape : {
             ::spacemit::core::SpineDims{ 1, 512, 640, 16 },
             ::spacemit::core::SpineDims{ 1, 257, 320, 16 }
    }) {
        auto graph = BuildQuantizedSpatialConvChain(shape);
        auto imported =
            ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, BuildQdqModelInitializerData(*graph));
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        const auto lowered = framework::TileCompilerLowerWithMetadata(imported, K3Option(4));
        size_t     fused   = 0;
        for (const auto & group : lowered.bufferization.groups()) {
            const auto count = std::count_if(group.compute_ops.begin(), group.compute_ops.end(),
                                             [](const auto * op) { return op->name() == "pd_op.conv2d_direct"; });
            if (count == 2) {
                ++fused;
                if (shape[1] == 512) {
                    // The former full-prepare stop accepted k=4 (32 rows).
                    // A later, smaller outer window frees kernel scratch.
                    const auto plan = framework::ReadOperationTilePlan(*group.compute_ops.back());
                    EXPECT_GT(plan.parallel_loop_size, 4);
                }
            }
        }
        EXPECT_EQ(fused, 1U) << "small resident weights do not justify keeping large feature intermediates in DDR";
    }
}

TEST(TileCompilerCostModelTest, EscapingSpatialProducerKeepsHaloOwnershipBoundary) {
    auto graph = BuildQuantizedSpatialConvChain({ 1, 257, 320, 16 }, true);
    auto imported =
        ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, BuildQdqModelInitializerData(*graph));
    ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
    const auto lowered      = framework::TileCompilerLowerWithMetadata(imported, K3Option(4));
    size_t     convolutions = 0;
    for (const auto & group : lowered.bufferization.groups()) {
        const auto count = std::count_if(group.compute_ops.begin(), group.compute_ops.end(),
                                         [](const auto * op) { return op->name() == "pd_op.conv2d_direct"; });
        EXPECT_LE(count, 1) << "a neighboring worker must not read an unfinished caller-visible producer";
        convolutions += count;
    }
    EXPECT_EQ(convolutions, 2U);
}

class TileCompilerDepthToSpaceStorageTest : public ::testing::Test {
  protected:
    void SetUp() override {
        namespace ir  = ::cinn::ir;
        namespace spe = ::cinn::hlir::spe;
        auto graph    = BuildDepthToSpace(::spacemit::core::dtype::kFloat32, 2, "CRD", true);
        imported      = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        for (auto & candidate : *imported.program->block()) {
            if (candidate.name() == "pd_op.depth_to_space") {
                op = &candidate;
            }
        }
        ASSERT_NE(op, nullptr);
        // Physical width contains one leading and one trailing padding column.
        // The negative storage origin makes the first logical element offset nonzero.
        const auto bind = [](const char * name, ::spacemit::core::SpineDims shape) {
            auto capacity = shape;
            capacity[2] += 2;
            std::vector<ir::Expr> dims;
            for (auto dim : capacity) {
                dims.emplace_back(dim);
            }
            auto tensor = spe::MakeTempTensor(name, dims, ::cinn::common::Float(32));
            return spe::BindTileStorageView(
                tensor, spe::Residency::kDdr, framework::LogicalDomain(shape),
                { ir::Expr(int64_t(0)), ir::Expr(int64_t(0)), ir::Expr(int64_t(-1)), ir::Expr(int64_t(0)) },
                framework::LogicalDomain(shape));
        };
        input                   = bind("d2s_input", { 2, 3, 5, 12 });
        output.storage          = bind("d2s_output", { 2, 6, 10, 3 });
        output.iteration_region = output.defined_region = output.storage.logical_domain;
        framework::LogicalShapeTable shapes{
            { op->operand_source(0), { 2, 3, 5, 12 } },
            { op->result(0),         { 2, 6, 10, 3 } }
        };
        const auto * iface = framework::GetSpmdParallelInterface("depth_to_space");
        ASSERT_NE(iface, nullptr);
        ASSERT_TRUE(iface->ForbidsGroupMerge());
        access = iface->DescribeTileAccess(*op, shapes);
    }

    ::cinn::hlir::spe::OpTileInvocation Bind() {
        auto invocation = ::cinn::hlir::spe::MakeOpTileInvocation(op, { size_t(0) }, { input }, { output }, access);
        ::cinn::hlir::spe::VerifyInvocationCoverage(&invocation, {}, {});
        return invocation;
    }

    ::cinn::tile_compiler::SpineGraphImportResult imported;
    ::pir::Operation *                            op{ nullptr };
    ::cinn::hlir::spe::TileStorageView            input;
    ::cinn::hlir::spe::TileOutput                 output;
    framework::OpTileAccess                       access;
};

TEST_F(TileCompilerDepthToSpaceStorageTest, CopyUsesBoundOffsetsAndBytePitches) {
    namespace ir          = ::cinn::ir;
    auto       invocation = Bind();
    const auto body       = ::cinn::hlir::spe::LowerDepthToSpace(invocation, {});
    const auto calls =
        ir::ir_utils::CollectIRNodes(body, [](const ir::Expr * expr) { return expr->As<ir::Call>() != nullptr; });
    ASSERT_EQ(calls.size(), 1U);
    const auto * call = calls.begin()->As<ir::Call>();
    ASSERT_EQ(call->name, "spe_memcpy2d");
    ASSERT_EQ(call->read_args.size(), 8U);
    EXPECT_EQ(call->read_args[2].as_int64(), 12 * 4);
    EXPECT_EQ(call->read_args[5].as_int64(), 2 * 3 * 4);
    EXPECT_EQ(call->read_args[6].as_int64(), 5);
    EXPECT_EQ(call->read_args[7].as_int64(), 1);
    for (const auto slot : { 1, 4 }) {
        auto offset = ir::ir_utils::IRCopy(call->read_args[slot]);
        for (const char * name : { "d2s_n", "d2s_c", "d2s_h", "d2s_dh", "d2s_dw" }) {
            ::cinn::optim::ReplaceVarWithExpr(&offset, ir::Var(name, ::cinn::common::Int(64)), ir::Expr(int64_t(0)));
        }
        EXPECT_EQ(framework::SimplifyTileExpr(offset).as_int64(), slot == 1 ? 12 * 4 : 3 * 4);
    }
}

TEST_F(TileCompilerDepthToSpaceStorageTest, ClippedInputCannotHideBehindIntersectedAccess) {
    // The old intersected read proof accepts this smaller logical domain. The
    // operator must nevertheless require the full PIR shape before copying.
    input.logical_domain.axes[2].size = ::cinn::ir::Expr(int64_t(4));
    input.available_region            = input.logical_domain;
    auto invocation                   = Bind();
    EXPECT_ANY_THROW(::cinn::hlir::spe::LowerDepthToSpace(invocation, {}));
}

TEST_F(TileCompilerDepthToSpaceStorageTest, EmptyWorkerGuardsPointersAndCalls) {
    namespace ir                          = ::cinn::ir;
    output.iteration_region.empty         = ir::Expr(true);
    output.defined_region.empty           = ir::Expr(true);
    output.storage.available_region.empty = ir::Expr(true);
    input.available_region.empty          = ir::Expr(true);
    auto       invocation                 = Bind();
    const auto body                       = ::cinn::hlir::spe::LowerDepthToSpace(invocation, {});
    ASSERT_EQ(body->stmts().size(), 1U);
    ASSERT_TRUE(body->stmts().front().isa<ir::stmt::IfThenElse>());
    const auto guard = body->stmts().front().as<ir::stmt::IfThenElse>();
    EXPECT_FALSE(guard->condition().as_bool());
}

TEST(TileCompilerGatherLoweringTest, RetainedLastAxisUsesRemainingWorkerBudget) {
    auto                 graph = BuildBatchSwapGather({ 2, 1, 65536 });
    const int64_t        indices[]{ 1, 0 };
    std::vector<uint8_t> bytes(sizeof(indices));
    std::memcpy(bytes.data(), indices, sizeof(indices));
    auto   imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, {
                                                                                             { "indices", bytes }
    });
    auto   lowered  = framework::TileCompilerLowerWithMetadata(imported, K3Option(8));
    size_t gathers  = 0;
    for (const auto & group : lowered.bufferization.groups()) {
        for (const auto * op : group.compute_ops) {
            if (op->name() != "pd_op.gather") {
                continue;
            }
            ++gathers;
            const auto plan = framework::ReadOperationTilePlan(*op);
            EXPECT_EQ(plan.parallel_grid, 8U);
            EXPECT_EQ(plan.tile_count, 8) << "two indices must not strand six workers";
            EXPECT_EQ(framework::BuildNominalTileShape(plan), (std::vector<int64_t>{ 1, 1, 16384 }));
        }
    }
    EXPECT_EQ(gathers, 1U);
}

TEST(TileCompilerGatherLoweringTest, CoalescesOnlyPhysicallyContiguousRetainedSuffix) {
    namespace ir  = ::cinn::ir;
    namespace spe = ::cinn::hlir::spe;
    for (const bool clipped_columns : { false, true }) {
        auto                 graph = BuildBatchSwapGather({ 2, 512, 256 });
        const int64_t        indices[]{ 1, 0 };
        std::vector<uint8_t> bytes(sizeof(indices));
        std::memcpy(bytes.data(), indices, sizeof(indices));
        auto imported =
            ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, {
                                                                                     { "indices", bytes }
        });
        ::pir::Operation * op = nullptr;
        for (auto & candidate : *imported.program->block()) {
            if (candidate.name() == "pd_op.gather") {
                op = &candidate;
            }
        }
        ASSERT_NE(op, nullptr);
        const auto bind = [](const char * name, const ::spacemit::core::SpineDims & shape, ::cinn::common::Type dtype) {
            std::vector<ir::Expr> dims;
            for (auto extent : shape) {
                dims.emplace_back(extent);
            }
            return spe::BindTileStorageView(
                spe::MakeTempTensor(name, dims, dtype), spe::Residency::kDdr, framework::LogicalDomain(shape),
                std::vector<ir::Expr>(shape.size(), ir::Expr(int64_t(0))), framework::LogicalDomain(shape));
        };
        auto            input = bind("gather_input", { 2, 512, 256 }, ::cinn::common::F16());
        auto            index = bind("gather_index", { 2 }, ::cinn::common::I64());
        spe::TileOutput output;
        output.storage          = bind("gather_output", { 2, 512, 256 }, ::cinn::common::F16());
        output.iteration_region = output.defined_region = output.storage.logical_domain;
        output.iteration_region.axes[0]                 = { ir::Expr(int64_t(1)), ir::Expr(int64_t(1)) };
        output.iteration_region.axes[1]                 = { ir::Expr(int64_t(128)), ir::Expr(int64_t(128)) };
        if (clipped_columns) {
            output.iteration_region.axes[2] = { ir::Expr(int64_t(7)), ir::Expr(int64_t(31)) };
        }
        output.defined_region = output.storage.available_region = output.iteration_region;
        framework::LogicalShapeTable shapes{
            { op->operand_source(0), { 2, 512, 256 } },
            { op->operand_source(1), { 2 }           },
            { op->result(0),         { 2, 512, 256 } }
        };
        const auto access = framework::GetSpmdParallelInterface("gather")->DescribeTileAccess(*op, shapes);
        auto invocation = spe::MakeOpTileInvocation(op, { size_t(0), size_t(1) }, { input, index }, { output }, access);
        spe::VerifyInvocationCoverage(&invocation, {}, {});
        const auto body  = spe::LowerGather(invocation, {});
        const auto calls = ir::ir_utils::CollectIRNodes(body, [](const ir::Expr * expr) {
            const auto * call = expr->As<ir::Call>();
            return call && call->name == "spe_gather";
        });
        ASSERT_EQ(calls.size(), 1U);
        const auto * call = calls.begin()->As<ir::Call>();
        EXPECT_EQ(framework::SimplifyTileExpr(call->read_args[8]).as_int64(), clipped_columns ? 31 : 128 * 256)
            << "clipped columns leave a physical row gap; full rows must share one checked index";
    }
}

TEST(TileCompilerGatherLoweringTest, ScalarIndexStillPartitionsIndependentOutputCoordinates) {
    SpineGraphTestBuilder builder("gather_parallel_output");
    builder.AddInput("x", { 4, 65, 7 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("indices", {}, ::spacemit::core::dtype::kInt64);
    builder.AddOutput("y", { 65, 7 }, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("gather", "Gather", { "x", "indices" }, { "y" }).AddAttribute("axis", 0);
    const int64_t        index = -1;
    std::vector<uint8_t> bytes(sizeof(index));
    std::memcpy(bytes.data(), &index, sizeof(index));
    auto   graph    = builder.Build();
    auto   imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, {
                                                                                             { "indices", bytes }
    });
    // Exercise the native backend contract directly: frontend optimization now
    // canonicalizes this proven scalar initializer into Slice + Reshape.
    auto   lowered  = framework::TileCompilerLowerWithMetadata(imported, K3Option(4));
    size_t count    = 0;
    for (const auto & group : lowered.bufferization.groups()) {
        for (const auto * op : group.compute_ops) {
            if (op->name() != "pd_op.gather") {
                continue;
            }
            ++count;
            const auto plan = framework::ReadOperationTilePlan(*op);
            EXPECT_GT(plan.parallel_grid, 1U) << "one index is not one output task";
            EXPECT_GT(plan.tile_count, 1);
            const auto * interface = framework::GetSpmdParallelInterface("gather");
            EXPECT_FALSE(interface->ForbidsGroupMerge());
            EXPECT_TRUE(interface->RequiresBoundaryFeatureInput(*op));
        }
    }
    EXPECT_EQ(count, 1U);
}

TEST(TileCompilerDepthToSpaceTest, AtomicPlanOwnsOneFullOutput) {
    auto graph    = BuildDepthToSpace(::spacemit::core::dtype::kFloat32, 2, "CRD", true);
    auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
    const auto lowered = framework::TileCompilerLowerWithMetadata(imported, K3Option(4));
    size_t     count   = 0;
    for (const auto & group : lowered.bufferization.groups()) {
        for (const auto * op : group.compute_ops) {
            if (op->name() != "pd_op.depth_to_space") {
                continue;
            }
            ++count;
            EXPECT_EQ(group.compute_ops.size(), 1U);
            const auto plan = framework::ReadOperationTilePlan(*op);
            EXPECT_EQ(plan.parallel_grid, 1U);
            EXPECT_EQ(plan.tile_count, 1);
            EXPECT_NE(lowered.bufferization.View(lowered.bufferization.ViewId(op->operand_source(0))).buffer_id,
                      lowered.bufferization.View(lowered.bufferization.ViewId(op->result(0))).buffer_id);
        }
    }
    EXPECT_EQ(count, 1U);
}

TEST(SpePackDispatchTest, Public8x8HonorsAllInnerStridesAtBothVectorLengths) {
    namespace abi      = ::cinn::backends;
    namespace ir       = ::cinn::ir;
    namespace spe      = ::cinn::hlir::spe;
    const auto * entry = abi::GetKernelAbi("spekernel", "spe_pack");
    ASSERT_NE(entry, nullptr);
    for (int vector_bytes : { 32, 128 }) {
        SpineArchInfoDef arch{};
        arch.fields.vector_info              = vector_bytes;
        arch.fields.core_ext_info.fields.rvv = 1;
        const abi::SpeKernelTarget target(arch.value, abi::kSpeKernelRvv);
        for (int bytes : { 2, 4 }) {
            SCOPED_TRACE(vector_bytes);
            SCOPED_TRACE(bytes);
            for (const ir::Expr & inner : { ir::Expr(int64_t(bytes)), ir::Expr(int64_t(2 * bytes)),
                                            ir::Expr(ir::Var("pack_inner_stride", ::cinn::common::Int(64))) }) {
                std::vector<ir::Expr> reads(9, ir::Expr(int64_t(0)));
                reads[2]          = spe::MakeSpeArray({ ir::Expr(int64_t(2048)), inner });
                auto         expr = spe::MakeSpeCall("spe_pack", reads,
                                                     {
                },
                                                     { { "spe.name_space", std::string("spekernel") },
                                                       { "spe.dtype", std::string(bytes == 2 ? "_spe_fp16_" : "float") },
                                                       { "spe.mb", 8 },
                                                       { "spe.kb", 8 },
                                                       { "spe.perm_inner", 0 },
                                                       { "spe.perm_outer", 0 } });
                const auto * call = expr.As<ir::Call>();
                EXPECT_EQ(entry->selector(target, call).scope, abi::SpeKernelScope::kSpeKernel);
                EXPECT_EQ(entry->selector(target, call).arch, abi::SpeKernelArch::kRvv)
                    << "this public tuple supports dynamic VL and the full byte-stride ABI";
                EXPECT_EQ(entry->selector(abi::SpeKernelTarget(arch.value, 0), call).arch, abi::SpeKernelArch::kScalar);
            }
        }
    }
}

TEST(SpePackDispatchTest, LegacyArtifactsRequireContiguousInnerInput) {
    namespace abi      = ::cinn::backends;
    namespace ir       = ::cinn::ir;
    namespace spe      = ::cinn::hlir::spe;
    const auto * entry = abi::GetKernelAbi("spekernel", "spe_pack");
    ASSERT_NE(entry, nullptr);
    // Explicit inventory exercises device eligibility even on an x86 compiler.
    for (const bool ime2 : { false, true }) {
        SpineArchInfoDef arch{};
        arch.fields.core_ext_info.fields.rvv = 1;
        arch.fields.core_ext_info.fields.ime = ime2 ? 2 : 0;
        arch.fields.vector_info              = ime2 ? 128 : 32;
        const abi::SpeKernelTarget target(arch.value, abi::kSpeKernelRvv | abi::kSpeKernelIme2);
        const int                  mb = ime2 ? 32 : 8;
        std::vector<ir::Expr>      reads(9, ir::Expr(int64_t(0)));
        reads[2]    = spe::MakeSpeArray({ ir::Expr(int64_t(1026)), ir::Expr(int64_t(2)) });
        auto   expr = spe::MakeSpeCall("spe_pack", reads,
                                       {
        },
                                       { { "spe.name_space", std::string("spekernel") },
                                         { "spe.dtype", std::string("_spe_fp16_") },
                                         { "spe.mb", mb },
                                         { "spe.kb", 8 },
                                         { "spe.perm_inner", ime2 ? 0 : 1 },
                                         { "spe.perm_outer", 0 } });
        auto * call = expr.As<ir::Call>();
        EXPECT_EQ(entry->selector(target, call).arch, ime2 ? abi::SpeKernelArch::kIme2 : abi::SpeKernelArch::kRvv);
        // A transposed physical view has a non-unit K stride. Both accelerated
        // families ignore that argument, while scalar preserves its semantics.
        for (const ir::Expr & inner :
             { ir::Expr(int64_t(2006)), ir::Expr(ir::Var("pack_inner_stride", ::cinn::common::Int(64))) }) {
            call->read_args[2] = spe::MakeSpeArray({ ir::Expr(int64_t(2)), inner });
            EXPECT_EQ(entry->selector(target, call).arch, abi::SpeKernelArch::kScalar);
        }
        call->read_args[2] = spe::MakeSpeArray({ ir::Expr(int64_t(1026)), ir::Expr(int64_t(2)) });
        EXPECT_EQ(entry->selector(abi::SpeKernelTarget(arch.value, 0), call).arch, abi::SpeKernelArch::kScalar);
    }
}

TEST(SpePermuteScheduleTest, VectorDirectDispatchKeepsCompiledArtifactFallback) {
    namespace abi = ::cinn::backends;
    auto expr     = ::cinn::hlir::spe::MakeSpeCall(
        "spe_permute",
        {
    },
        {}, { { "spe.name_space", std::string("spekernel") }, { "spe.dtype", std::string("int8_t") } });
    auto *       call  = expr.As<::cinn::ir::Call>();
    const auto * entry = abi::GetKernelAbi("spekernel", "spe_permute");
    ASSERT_NE(entry, nullptr);
    SpineArchInfoDef target{};
    target.fields.core_ext_info.fields.rvv        = 1;
    target.fields.core_ext_info.fields.ime        = 2;
    target.fields.vector_info                     = 128;
    const uint64_t original                       = target.value;
    auto           vector_target                  = target;
    vector_target.fields.core_ext_info.fields.ime = 0;
    EXPECT_EQ(abi::SpeNs(entry->selector(target.value, call)), abi::SpeNs(abi::SelectSpePermuteNs(target.value, 1)));
    call->attrs["spe.permute_vector_only"] = int{ 1 };
    EXPECT_EQ(abi::SpeNs(entry->selector(target.value, call)),
              abi::SpeNs(abi::SelectSpePermuteNs(vector_target.value, 1)));
    EXPECT_NE(entry->selector(target.value, call).arch, abi::SpeKernelArch::kIme2);
    EXPECT_EQ(entry->selector(0, call).arch, abi::SpeKernelArch::kScalar);
    EXPECT_EQ(target.value, original) << "algorithm dispatch must not mutate the shared target";
    for (const auto & dtype : { std::string("int8_t"), std::string("_spe_fp16_"), std::string("float") }) {
        call->attrs["spe.dtype"]               = dtype;
        call->attrs["spe.permute_vector_only"] = int{ 0 };
        EXPECT_EQ(abi::SpeNs(entry->selector(target.value, call)),
                  abi::SpeNs(abi::SelectSpePermuteNs(target.value, abi::SpeElementBytes(dtype))));
    }
}

TEST(SpePermuteScheduleTest, VectorDirectAttributeRejectsInvalidContracts) {
    namespace abi = ::cinn::backends;
    auto expr     = ::cinn::hlir::spe::MakeSpeCall(
        "spe_permute",
        {
    },
        {}, { { "spe.name_space", std::string("spekernel") }, { "spe.dtype", std::string("int8_t") } });
    auto *       call  = expr.As<::cinn::ir::Call>();
    const auto * entry = abi::GetKernelAbi("spekernel", "spe_permute");
    ASSERT_NE(entry, nullptr);
    call->attrs["spe.permute_vector_only"] = std::string("1");
    EXPECT_ANY_THROW(entry->selector(0, call));
    call->attrs["spe.permute_vector_only"] = int{ 2 };
    EXPECT_ANY_THROW(entry->selector(0, call));
    call->attrs["spe.permute_vector_only"] = int{ 1 };
    call->attrs["spe.dtype"]               = std::string("float");
    EXPECT_ANY_THROW(entry->selector(0, call));
}

TEST(SpePermuteScheduleTest, EightByteMatrixTransposeEmitsPublicSpePermuteKernel) {
    namespace codegen = ::cinn::backends;
    for (const auto & [dtype, name] : {
             std::pair{ ::spacemit::core::dtype::kFloat64, "f64" },
             std::pair{ ::spacemit::core::dtype::kInt64,   "i64" }
    }) {
        SpineGraphTestBuilder builder(std::string("permute_8b_") + name);
        builder.AddInput("x", { 2, 11, 13 }, dtype);
        builder.AddOutput("y", { 2, 13, 11 }, dtype);
        builder.AddNode("tr", "Transpose", { "x" }, { "y" }).AddAttribute("perm", std::vector<int>{ 0, 2, 1 });
        auto graph = builder.Build();
        EXPECT_NO_THROW(::spacemit::backend::SpineTileCompilerCapability::CheckAndLegalizeGraph(*graph));
        auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        const auto option  = K3Option(2);
        const auto lowered = framework::TileCompilerLowerWithMetadata(imported, option);

        codegen::SpineEmitCHostConfig config;
        config.region_id                = 1;
        config.grid_size                = option.num_threads;
        config.input_tensor_count       = imported.inputs.size();
        config.initializer_tensor_count = imported.constant_bindings.sources.size();
        config.output_tensor_count      = imported.outputs.size();
        SpineArchInfoDef arch{};
        arch.fields.vector_info              = 128;
        arch.fields.core_ext_info.fields.rvv = 1;
        config.arch                          = arch.value;
        for (bool rvv : { false, true }) {
            config.kernel_capabilities = rvv ? codegen::kSpeKernelRvv : 0;
            codegen::CodeGenCSpine emitter(option.target);
            const auto unit = emitter.CompileSpine(lowered.module, codegen::BuildSpineEmitCRequest(lowered, config));
            const std::string expected = rvv ? "spekernel::rvv::spe_permute<8>(" : "spekernel::scalar::spe_permute<8>(";
            EXPECT_NE(unit.forward_source.find(expected), std::string::npos) << unit.forward_source;
            EXPECT_EQ(unit.forward_source.find("spe_memcpy2d<8>("), std::string::npos) << unit.forward_source;
        }
    }
}

// Whole-op family policy is stable across candidate tilings; it is not a
// guarantee that each active worker rectangle executes an IME2 microblock.
TEST(SpePermuteScheduleTest, FullOperatorGeometrySelectsTheFamily) {
    namespace spe = ::cinn::hlir::spe;
    const spe::PermuteBlockSpec block{ 128, 128, 16384 };
    const auto admissible = [&](const ::spacemit::core::SpineDims & shape, int64_t from = 3, int64_t to = 1) {
        return spe::PermuteStagingAdmissible(shape, from, to, block);
    };
    EXPECT_FALSE(admissible({ 1, 1, 256, 37 })) << "a narrow whole-op N cannot form the selected main block";
    EXPECT_FALSE(admissible({ 1, 3, 17, 640 }, 1, 3)) << "wide N does not compensate for unmergeable channel M";
    EXPECT_FALSE(admissible({ 1, 1, 128, 127 }));
    EXPECT_TRUE(admissible({ 1, 1, 128, 128 }));
    EXPECT_FALSE(admissible({ 1, 1, 127, 128 }));
    EXPECT_TRUE(admissible({ 2, 17, 19, 193 }, -1, 1));
    EXPECT_FALSE(admissible({ 2, 200, 1, 193 })) << "singleton M cannot borrow an outer prefix";
    EXPECT_FALSE(admissible({ 2, 200, 3, 640 }, 2, 3))
        << "the common non-batch prefix must also be adjacent on the output side";
    EXPECT_FALSE(admissible({ 200, 3, 193, 1 }, 2, 0)) << "batch remains outside the matrix family";
    EXPECT_FALSE(admissible({ 1, -1, 19, 193 }));
    EXPECT_ANY_THROW(admissible({ 1, std::numeric_limits<int64_t>::max(), 2, 128 }));
}

TEST(SpePermuteScheduleTest, FamilyAdmissibilityDoesNotFollowCandidateTileSize) {
    namespace spe = ::cinn::hlir::spe;
    using ::cinn::ir::Expr;
    const spe::PermuteBlockSpec block{ 128, 128, 16384 };
    const bool                  family = spe::PermuteStagingAdmissible({ 1, 80, 80, 144 }, 3, 1, block);
    ASSERT_TRUE(family);
    for (const auto & nominal : std::vector<std::vector<int64_t>>{
             { 1, 144, 20, 80 },
             { 1, 144, 1,  80 },
             { 1, 36,  80, 80 }
    }) {
        std::vector<Expr> extents;
        for (const int64_t dim : nominal) {
            extents.emplace_back(dim);
        }
        const auto decl = spe::DeclarePermuteSchedule(extents, 3, 1, 1, spe::FeatureSource::kDdr, block, 49152,
                                                      std::nullopt, 0, 0, family);
        ASSERT_TRUE(decl.staged) << "H1 or channel-first tiles cannot change a fixed logical family";
        EXPECT_EQ(spe::EvaluateScratchFootprint(decl.problem, {}), 49152);
        const auto traffic = spe::EvaluateLoopScheduleTraffic(decl.problem, {});
        EXPECT_EQ(traffic.ddr_read_bytes, nominal[2] * ((nominal[1] + 127) / 128) * 16384)
            << "family admissibility must not overwrite the candidate's actual nominal ledger";
    }
}

TEST(SpePermuteScheduleTest, FamilySelectionDoesNotReselectFrozenTailsOrCountHalo) {
    namespace spe      = ::cinn::hlir::spe;
    const auto declare = [](int64_t n, bool family, std::optional<bool> replay, int64_t halo) {
        const std::vector<::cinn::ir::Expr> extents{ ::cinn::ir::Expr(int64_t{ 1 }), ::cinn::ir::Expr(n),
                                                     ::cinn::ir::Expr(int64_t{ 2 }), ::cinn::ir::Expr(int64_t{ 19 }) };
        return spe::DeclarePermuteSchedule(extents, 3, 1, 1, spe::FeatureSource::kDdr,
                                           spe::PermuteBlockSpec{ 128, 128, 16384 }, 49152, replay, halo, halo, family);
    };
    EXPECT_FALSE(declare(127, false, std::nullopt, 200).staged)
        << "halo expands reads but cannot create logical family admissibility";
    auto tail = declare(16, false, true, 0);
    EXPECT_TRUE(tail.staged) << "a frozen staged algorithm survives a short actual M/N tail";
    EXPECT_EQ(spe::EvaluateScratchFootprint(tail.problem, {}), 49152);
    EXPECT_FALSE(declare(256, true, false, 0).staged) << "a frozen direct algorithm survives a larger active rectangle";
}

TEST(SpePermuteScheduleTest, BudgetAndStampedAlgorithmStayConsistent) {
    namespace spe = ::cinn::hlir::spe;
    const std::vector<::cinn::ir::Expr> extents{ ::cinn::ir::Expr(int64_t(1)), ::cinn::ir::Expr(int64_t(144)),
                                                 ::cinn::ir::Expr(int64_t(20)), ::cinn::ir::Expr(int64_t(80)) };
    const spe::PermuteBlockSpec         block{ 128, 128, 16384 };
    const auto                          declare = [&](std::size_t budget, std::optional<bool> replay = std::nullopt) {
        return spe::DeclarePermuteSchedule(
            extents, 3, 1, 1, spe::FeatureSource::kDdr, block, budget, replay, 0, 0,
            spe::PermuteStagingAdmissible({ 1, 20, 80, 144 }, 3, 1, spe::PermuteBlockSpec{ 128, 128, 16384 }));
    };
    EXPECT_FALSE(declare(0).staged);
    EXPECT_FALSE(declare(49151).staged);
    EXPECT_TRUE(declare(49152).staged);
    EXPECT_FALSE(declare(393216, false).staged);
    EXPECT_ANY_THROW(declare(49151, true));
    EXPECT_ANY_THROW(
        spe::DeclarePermuteSchedule(extents, 3, 1, 1, spe::FeatureSource::kDdr, std::nullopt, 393216, true));
    auto staged = declare(49152);
    EXPECT_EQ(spe::EvaluateScratchFootprint(staged.problem, {}), 49152);
    EXPECT_EQ(spe::EvaluateScratchFootprintByBuffer(staged.problem, {}).size(), 3U);
}

TEST(SpePermuteScheduleTest, NominalTrafficIncludesEveryCacheBlock) {
    namespace spe = ::cinn::hlir::spe;
    const std::vector<::cinn::ir::Expr> extents{ ::cinn::ir::Expr(int64_t(1)), ::cinn::ir::Expr(int64_t(144)),
                                                 ::cinn::ir::Expr(int64_t(20)), ::cinn::ir::Expr(int64_t(80)) };
    const auto                          declare = [&](spe::FeatureSource source) {
        return spe::DeclarePermuteSchedule(
            extents, 3, 1, 1, source, spe::PermuteBlockSpec{ 128, 128, 16384 }, 49152, std::nullopt, 0, 0,
            spe::PermuteStagingAdmissible({ 1, 20, 80, 144 }, 3, 1, spe::PermuteBlockSpec{ 128, 128, 16384 }));
    };
    const auto        ddr     = declare(spe::FeatureSource::kDdr);
    const auto        traffic = spe::EvaluateLoopScheduleTraffic(ddr.problem, {});
    // 20 outer rows x ceil(80/128) x ceil(144/128). Even though those
    // row kernels use RVV, coalescing may use IME2 and must already price C.
    constexpr int64_t blocks = 40, bytes = 16384;
    EXPECT_EQ(traffic.ddr_read_bytes, blocks * bytes);
    EXPECT_EQ(traffic.tcm_read_bytes, blocks * bytes * 3);
    EXPECT_EQ(traffic.tcm_write_bytes, blocks * bytes * 3);
    const auto tcm = spe::EvaluateLoopScheduleTraffic(declare(spe::FeatureSource::kTcmScratch).problem, {});
    EXPECT_EQ(tcm.ddr_read_bytes, 0);
    EXPECT_EQ(tcm.tcm_read_bytes, blocks * bytes * 4);
    EXPECT_EQ(tcm.tcm_write_bytes, traffic.tcm_write_bytes);
}

TEST(SpePermuteScheduleTest, FixedAxesReplayRejectsMalformedDecision) {
    namespace spe = ::cinn::hlir::spe;
    const std::vector<::cinn::ir::Expr> extents{ ::cinn::ir::Expr(int64_t(2)), ::cinn::ir::Expr(int64_t(145)),
                                                 ::cinn::ir::Expr(int64_t(7)), ::cinn::ir::Expr(int64_t(81)) };
    const auto                          decl = spe::DeclarePermuteSchedule(
        extents, 3, 1, 1, spe::FeatureSource::kDdr, spe::PermuteBlockSpec{ 128, 128, 16384 }, 49152, std::nullopt, 0, 0,
        spe::PermuteStagingAdmissible({ 2, 7, 81, 145 }, 3, 1, spe::PermuteBlockSpec{ 128, 128, 16384 }));
    spe::LoopScheduleDecision good;
    for (const auto & axis : decl.problem.axes) {
        good.axis_order.push_back(axis.var);
    }
    EXPECT_TRUE(*spe::PermuteStagedReplay(good));
    EXPECT_NO_THROW(spe::ValidatePermuteReplay(decl, good));
    // Absent per-axis steps retain the fixed base, as in the shared codec.
    auto partial = good;
    partial.steps.push_back({ good.axis_order.back(), 128 });
    EXPECT_NO_THROW(spe::ValidatePermuteReplay(decl, partial));
    auto bad = good;
    bad.axis_order.pop_back();
    EXPECT_ANY_THROW(spe::PermuteStagedReplay(bad));
    bad               = good;
    bad.axis_order[1] = bad.axis_order[0];
    EXPECT_ANY_THROW(spe::ValidatePermuteReplay(decl, bad));
    bad = good;
    bad.steps.push_back({ good.axis_order.back(), 256 });
    EXPECT_ANY_THROW(spe::ValidatePermuteReplay(decl, bad));
    bad       = good;
    bad.steps = {
        { good.axis_order.back(), 128 },
        { good.axis_order.back(), 128 }
    };
    EXPECT_ANY_THROW(spe::ValidatePermuteReplay(decl, bad));
    bad = good;
    bad.steps.push_back({ ::cinn::ir::Var("unknown_axis"), 128 });
    EXPECT_ANY_THROW(spe::ValidatePermuteReplay(decl, bad));
}

TEST(SpePermuteScheduleTest, StampedScheduleRequiresCompleteAxisOrder) {
    namespace spe = ::cinn::hlir::spe;
    EXPECT_FALSE(spe::PermuteStagedReplay(std::nullopt).has_value());
    // An absent stamp permits local planning. A present but empty stamp is
    // malformed, not authorization to replace a staged algorithm with direct.
    EXPECT_ANY_THROW(spe::PermuteStagedReplay(spe::LoopScheduleDecision{}));
}

// Direct calls have no matrix loop axes. Their scheduled read replaces the
// ordinary group input read and must still cover consumer halo on both M/N.
TEST(SpePermuteScheduleTest, DirectHaloPricesMatrixAndOuterAxesExactlyOnce) {
    namespace spe  = ::cinn::hlir::spe;
    auto * context = ::pir::IrContext::Instance();
    ::paddle::dialect::RegisterOperatorDialect();
    ::pir::Program program(context);
    ::pir::Builder builder(context, program.block());
    const auto     input = program.block()->AddArg(
        ::pir::DenseTensorType::get(context, ::pir::Int8Type::get(context), ::common::make_ddim({ 1, 2, 127, 129 })));
    const auto                   op = builder.Build<::paddle::dialect::PermuteSingleAxisOp>(input, 3, 1);
    framework::OperationTilePlan plan;
    plan.source_op    = op.operation();
    plan.output_shape = { 1, 129, 2, 127 };
    plan.tile_count   = 1;
    const std::vector<int64_t> before{ 0, 1, 1, 1 }, after{ 0, 2, 1, 2 };
    auto                       declared =
        framework::DeclareLoopSchedule(*op.operation(), plan, spe::FeatureSource::kDdr, 0, 0, 0, &before, &after);
    ASSERT_TRUE(declared.has_value());
    EXPECT_EQ(declared->scheduled_read_operands, std::vector<std::size_t>{ 0 });
    ASSERT_EQ(declared->problem.axes.size(), 2U);
    spe::WidenLoopScheduleForOutputHalo(&declared->problem, before, after);
    const auto solved = spe::SolveLoopScheduleScored(declared->problem, 0);
    EXPECT_TRUE(solved.solved) << "a static direct schedule has a priced identity decision";
    EXPECT_TRUE(std::isfinite(solved.cost));
    const auto & traffic = solved.traffic;
    EXPECT_EQ(traffic.ddr_read_bytes, (2 + 1 + 1) * (127 + 1 + 2) * (129 + 1 + 2));
    EXPECT_EQ(traffic.operation_cost_bytes, 4 * spe::kComputeCallCost);
    EXPECT_EQ(spe::EvaluateScratchFootprint(declared->problem, {}), 0);
}

TEST(SpePermuteScheduleTest, WholeCallIdentityRetainsTrafficWhenWorkspaceDoesNotFit) {
    namespace spe = ::cinn::hlir::spe;
    spe::SpeCallDecl setup;
    setup.id        = "whole_setup";
    setup.ddr_reads = {
        { 64, {} }
    };
    setup.writes       = { "whole_workspace" };
    setup.write_numel  = { 32 };
    const auto problem = spe::DeclareLoopSchedule(
        {
            setup
    },
        {}, { { "whole_workspace", 32 } });
    const auto fits = spe::SolveLoopScheduleScored(problem, 32);
    EXPECT_TRUE(fits.solved);
    EXPECT_EQ(fits.traffic.ddr_read_bytes, 64);
    EXPECT_EQ(fits.traffic.tcm_write_bytes, 32);
    EXPECT_TRUE(fits.decision.axis_order.empty());
    const auto short_budget = spe::SolveLoopScheduleScored(problem, 31);
    EXPECT_FALSE(short_budget.solved);
    EXPECT_TRUE(std::isfinite(short_budget.cost));
    EXPECT_EQ(short_budget.traffic.ddr_read_bytes, fits.traffic.ddr_read_bytes)
        << "failure to fit is not permission to erase a known call's traffic";
}

TEST(SpePermuteScheduleTest, DynamicElementAxesCannotBecomeOnePricedIteration) {
    namespace spe = ::cinn::hlir::spe;
    using ::cinn::ir::Expr;
    for (const bool staged : { false, true }) {
        SCOPED_TRACE(staged ? "mixed block and symbolic outer" : "symbolic outer without blocks");
        const std::vector<Expr> extents{ Expr(int64_t{ 1 }), Expr(int64_t{ 128 }),
                                         Expr(::cinn::ir::Var("unknown_outer", ::cinn::common::Int(64))),
                                         Expr(int64_t{ 128 }) };
        auto                    decl   = spe::DeclarePermuteSchedule(extents, 3, 1, 1, spe::FeatureSource::kDdr,
                                                                     spe::PermuteBlockSpec{ 128, 128, 16384 }, 49152, staged);
        const auto              solved = spe::SolveLoopScheduleScored(decl.problem, 49152);
        EXPECT_FALSE(solved.solved);
        EXPECT_FALSE(std::isfinite(solved.cost)) << "unknown element loops cannot silently contribute factor one";
    }
}

TEST(SpePermuteScheduleTest, HaloKeepsWorkspaceAndPricesNewBlocks) {
    namespace spe = ::cinn::hlir::spe;
    const std::vector<::cinn::ir::Expr> extents{ ::cinn::ir::Expr(int64_t(1)), ::cinn::ir::Expr(int64_t(129)),
                                                 ::cinn::ir::Expr(int64_t(2)), ::cinn::ir::Expr(int64_t(127)) };
    auto                                decl = spe::DeclarePermuteSchedule(
        extents, 3, 1, 1, spe::FeatureSource::kDdr, spe::PermuteBlockSpec{ 128, 128, 16384 }, 49152, std::nullopt, 0, 0,
        spe::PermuteStagingAdmissible({ 1, 2, 127, 129 }, 3, 1, spe::PermuteBlockSpec{ 128, 128, 16384 }));
    const auto before = spe::EvaluateLoopScheduleTraffic(decl.problem, {});
    EXPECT_EQ(before.ddr_read_bytes, 4 * 16384);
    // W=127 -> W=130 crosses the fixed block boundary. Pricing must double,
    // while the same three buffers are reused and no macro step is enlarged.
    spe::WidenLoopScheduleForOutputHalo(&decl.problem, { 0, 0, 0, 1 }, { 0, 0, 0, 2 });
    EXPECT_EQ(spe::EvaluateLoopScheduleTraffic(decl.problem, {}).ddr_read_bytes, 8 * 16384);
    EXPECT_EQ(spe::EvaluateScratchFootprint(decl.problem, {}), 49152);
    for (const auto & axis : decl.problem.axes) {
        if (axis.block) {
            EXPECT_EQ(axis.block, 128);
            EXPECT_EQ(axis.max_scale, 1);
        }
    }
}

// Capability is the contract that decides whether a graph runs through
// TileCompiler at all. An operator the backend silently stops claiming falls
// back to DefaultImpl, which is a performance and ABI change no numerical test
// can see: both backends compute the same answer.
TEST(TileCompilerOpTest, BackendClaimsEveryRetainedOperator) {
    struct Case {
        const char * name;
        std::unique_ptr<::spacemit::framework::SpineGraph> (*build)(ModelPrecision);
        ModelPrecision precision;
    };

    const std::vector<Case> kCases{
        { "MaxPool",           [](ModelPrecision p) { return BuildPoolBlock(p, PoolCase::kMaxWindow); },              ModelPrecision::kF16     },
        { "AvgPoolIncludePad", [](ModelPrecision p) { return BuildPoolBlock(p, PoolCase::kAvgIncludePad); },
         ModelPrecision::kF16                                                                                                                  },
        { "GlobalMaxPool",     [](ModelPrecision p) { return BuildPoolBlock(p, PoolCase::kGlobalMax); },
         ModelPrecision::kF16                                                                                                                  },
        { "PoolQdq",           [](ModelPrecision p) { return BuildPoolBlock(p, PoolCase::kMaxWindow); },
         ModelPrecision::kQdqInt8                                                                                                              },
        { "Softmax",           [](ModelPrecision p) { return BuildSoftmaxSingleOp(p, { 1, 4, 16, 8400 }, 2); },
         ModelPrecision::kF16                                                                                                                  },
        { "Resize",            [](ModelPrecision p) { return BuildResizeSingleOp(p, ResizeCase::kLinearHalfPixel); },
         ModelPrecision::kF16                                                                                                                  },
        { "ConcatSplit",       BuildConcatSplitBlock,                                                                 ModelPrecision::kQdqInt8 },
    };

    ::spacemit::backend::SpineTileCompilerCapability backend;
    for (const auto & model : kCases) {
        SCOPED_TRACE(model.name);
        auto graph = model.build(model.precision);
        ASSERT_NE(graph, nullptr);
        const auto devices = graph->GetSpineNodes();
        ASSERT_FALSE(devices.empty());
        for (const auto * node : devices) {
            EXPECT_TRUE(backend.Support(*node))
                << node->OpType() << " must stay claimed by TileCompiler, not fall back to DefaultImpl";
        }
    }
}

TEST(TileCompilerOpTest, LogSoftmaxAdmissionMatchesSingleAxisLowering) {
    for (const int version : { 11, 13 }) {
        for (const ::spacemit::core::SpineDims shape : {
                 ::spacemit::core::SpineDims{ 2,  3,  7 },
                 ::spacemit::core::SpineDims{ -1, 3,  7 },
                 ::spacemit::core::SpineDims{ 2,  -1, 7 },
                 ::spacemit::core::SpineDims{ 0,  3,  7 },
                 ::spacemit::core::SpineDims{ 2,  0,  7 }
        }) {
            SCOPED_TRACE(version);
            SCOPED_TRACE(::testing::PrintToString(shape));
            SpineGraphTestBuilder builder("log_softmax_backend_boundary");
            builder.AddInput("x", shape, ::spacemit::core::dtype::kFloat32);
            builder.AddOutput("y", shape, ::spacemit::core::dtype::kFloat32);
            auto & node = builder.AddNode("log_softmax", "LogSoftmax", { "x" }, { "y" });
            node.SetSinceVersion(version);
            node.AddAttribute("axis", 1);
            auto graph = builder.Build();
            EXPECT_TRUE(::spacemit::operator_impl::IsDefaultNodeSupported(node, *graph));
            // Legacy dynamic restoration needs Shape64, which has no TC
            // lowering; zero geometry is outside the TC view contract.
            const bool positive_static = std::all_of(shape.begin(), shape.end(), [](int64_t dim) { return dim > 0; });
            EXPECT_EQ(::spacemit::backend::SpineTileCompilerCapability::Support(node),
                      version >= 13 || positive_static);
        }
    }
}

TEST(TileCompilerOpTest, SoftmaxDeclarationsDistinguishPublicAndExtensionScopes) {
    namespace abi = ::cinn::backends;
    for (const std::string name : { "spe_softmax_nc", "spe_softmax_cn" }) {
        SCOPED_TRACE(name);
        const auto decl      = abi::SpeKernelEmitCDecls({
            { { abi::SpeKernelScope::kSpeKernel, abi::SpeKernelArch::kScalar },    name },
            { { abi::SpeKernelScope::kSpeKernelExt, abi::SpeKernelArch::kScalar }, name }
        });
        const auto signature = [&](const std::string & scope) {
            const auto begin = decl.find("namespace mlir::speir::" + scope + "::scalar {");
            return begin == std::string::npos ? std::string{} : decl.substr(begin, decl.find('}', begin) - begin);
        };
        EXPECT_NE(
            signature("spekernel").find("void " + name + "(void * input, int64_t input_offset, int64_t input_stride,"),
            std::string::npos);
        EXPECT_NE(signature("spekernel_ext").find("void " + name + "(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),"),
                  std::string::npos);
    }
}

TEST(TileCompilerOpTest, SoftmaxPreservesIndependentPitchesAndReductionExtent) {
    namespace ir  = ::cinn::ir;
    namespace spe = ::cinn::hlir::spe;
    const ::spacemit::core::SpineDims shape{ 3, 7 };
    const auto                        bind = [&](const char * name, int64_t pitch) {
        return spe::BindTileStorageView(
            spe::MakeTempTensor(name, { ir::Expr(shape[0]), ir::Expr(pitch) }, ::cinn::common::F32()),
            spe::Residency::kDdr, framework::LogicalDomain(shape), std::vector<ir::Expr>(2, ir::Expr(int64_t(0))),
            framework::LogicalDomain(shape));
    };
    for (int axis : { 0, 1 }) {
        SCOPED_TRACE(axis);
        auto   graph    = BuildSoftmaxSingleOp(ModelPrecision::kF32, shape, axis);
        auto   imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        auto & op       = imported.program->block()->front();
        ASSERT_EQ(op.name(), "pd_op.softmax");
        // Limit the NC call to two columns, with a one-column tail.
        framework::TargetCapabilities caps;
        caps.per_core_tcm_bytes = 2 * (shape[0] + 1) * sizeof(float);
        if (axis == 0) {
            const auto tile = framework::DecideSoftmaxColumnTile(caps, shape[0], shape[1]);
            ASSERT_EQ(tile, 2);
            op.set_attribute("column_tile", ::pir::Int64Attribute::get(op.ir_context(), tile));
        }
        const auto      input = bind("softmax_input", 9);
        spe::TileOutput output;
        output.storage          = bind("softmax_output", 11);
        output.iteration_region = output.defined_region = output.storage.logical_domain;
        const framework::LogicalShapeTable shapes{
            { op.operand_source(0), shape },
            { op.result(0),         shape }
        };
        const auto access     = framework::GetSpmdParallelInterface("softmax")->DescribeTileAccess(op, shapes);
        auto       invocation = spe::MakeOpTileInvocation(&op, { size_t(0) }, { input }, { output }, access);
        spe::VerifyInvocationCoverage(&invocation, {}, {});
        const auto body  = spe::LowerSoftmax(invocation, {});
        const auto calls = ir::ir_utils::CollectIRNodes(body, [](const ir::Expr * e) {
            const auto * call = e->As<ir::Call>();
            return call && (call->name == "spe_softmax_nc" || call->name == "spe_softmax_cn");
        });
        ASSERT_EQ(calls.size(), 1U);
        const auto * call = calls.begin()->As<ir::Call>();
        ASSERT_EQ(call->read_args.size(), 9U);
        for (size_t slot : { 2u, 5u }) {
            const auto * strides = call->read_args[slot].As<ir::Call>();
            ASSERT_NE(strides, nullptr);
            ASSERT_EQ(strides->read_args.size(), 2U);
            EXPECT_EQ(strides->read_args[0].as_int64(), (slot == 2 ? 9 : 11) * sizeof(float));
            EXPECT_EQ(strides->read_args[1].as_int64(), sizeof(float));
        }
        EXPECT_EQ(call->read_args[7].as_int64(), shape[axis]);
        const int64_t floats = axis == 0 ? 2 * (shape[0] + 1) : shape[1] + 8;
        EXPECT_EQ(call->read_args[8].as_tensor()->shape[0].as_int64(), floats);
        const auto budget = framework::GetSpmdTempBufferInterface("softmax")->GetBudget(shape, op);
        EXPECT_EQ(budget.temp_buffer_size, floats * sizeof(float));
    }
}

TEST(TileCompilerOpTest, SoftmaxEmitCResolvesExtensionForBothLayouts) {
    namespace codegen = ::cinn::backends;
    const auto option = K3Option(3);
    for (bool fp16 : { false, true }) {
        const auto   dtype   = fp16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
        const char * storage = fp16 ? "_spe_fp16_" : "float";
        for (const int axis : { 1, 2 }) {
            SCOPED_TRACE(axis);
            SCOPED_TRACE(storage);
            SpineGraphTestBuilder builder("softmax_extension_emitc");
            builder.AddInput("x", { 2, 3, 7 }, dtype);
            builder.AddOutput("y", { 2, 3, 7 }, dtype);
            auto & node = builder.AddNode("softmax", "Softmax", { "x" }, { "y" });
            node.SetSinceVersion(13);
            node.AddAttribute("axis", axis);
            const auto graph    = builder.Build();
            auto       imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, {});
            ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
            const auto lowered = framework::TileCompilerLowerWithMetadata(imported, option);

            codegen::SpineEmitCHostConfig config;
            config.region_id                = 1;
            config.grid_size                = option.num_threads;
            config.input_tensor_count       = imported.inputs.size();
            config.initializer_tensor_count = imported.constant_bindings.sources.size();
            config.output_tensor_count      = imported.outputs.size();
            SpineArchInfoDef arch{};
            arch.fields.vector_info              = 128;
            arch.fields.core_ext_info.fields.rvv = 1;
            config.arch                          = arch.value;
            const std::string kernel             = axis == 2 ? "spe_softmax_cn" : "spe_softmax_nc";
            for (bool rvv : { false, true }) {
                SCOPED_TRACE(rvv);
                config.kernel_capabilities = rvv ? codegen::kSpeKernelRvv : 0;
                codegen::CodeGenCSpine emitter(option.target);
                const auto             unit =
                    emitter.CompileSpine(lowered.module, codegen::BuildSpineEmitCRequest(lowered, config));
                const std::string symbol = (rvv ? "spekernel_ext::rvv::" : "spekernel_ext::scalar::") + kernel;
                EXPECT_NE(unit.forward_source.find(symbol + "<" + storage + ">("), std::string::npos);
            }
        }
    }
}

TEST(TileCompilerOpTest, DepthwiseEmitsTargetBoundChannelBlock) {
    const auto option = K3Option(1);
    const auto caps   = framework::MakeTargetCapabilities(option.target);
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16, ModelPrecision::kQdqInt8 }) {
        SCOPED_TRACE(static_cast<int>(precision));
        auto       graph    = BuildMobileNetV2DwConvSized(precision, 9, 97);
        const auto data     = precision == ModelPrecision::kQdqInt8 ?
                                  BuildQdqModelInitializerData(*graph) :
                                  std::unordered_map<std::string, std::vector<uint8_t>>{};
        auto       imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        const auto lowered = framework::TileCompilerLowerWithMetadata(imported, option);

        ::cinn::backends::SpineEmitCHostConfig config;
        config.region_id                = 1;
        config.grid_size                = option.num_threads;
        config.arch                     = caps.arch_info.value;
        config.input_tensor_count       = imported.inputs.size();
        config.initializer_tensor_count = imported.constant_bindings.sources.size();
        config.output_tensor_count      = imported.outputs.size();
        ::cinn::backends::CodeGenCSpine codegen(option.target);
        const auto                      unit =
            codegen.CompileSpine(lowered.module, ::cinn::backends::BuildSpineEmitCRequest(lowered, config));
        const bool fp32 = precision == ModelPrecision::kF32;
        const bool fp16 = precision == ModelPrecision::kF16;
        const int  nb = !caps.HasRvv() ? 64 : caps.VlenBits() == 256 ? (fp32 ? 16 : fp16 ? 32 : 64) : (fp32 ? 64 : 128);
        const std::string element = fp32 ? "float" : fp16 ? "_spe_fp16_" : "int8_t";
        EXPECT_NE(unit.forward_source.find("spe_conv2d_dw_nc<" + element + ", " + std::to_string(nb) + ","),
                  std::string::npos);
    }
}

TEST(TileCompilerOpTest, LegacyLogSoftmaxViewsReachSingleAxisLoweringAndEmitC) {
    SpineGraphTestBuilder builder("legacy_log_softmax_compile");
    builder.AddInput("x", { 2, 3, 7 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 3, 7 }, ::spacemit::core::dtype::kFloat32);
    auto & node = builder.AddNode("log_softmax", "LogSoftmax", { "x" }, { "y" });
    node.SetSinceVersion(11);
    node.AddAttribute("axis", 1);
    auto graph    = builder.Build();
    auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, {});
    ASSERT_EQ(imported.program->block()->size(), 3u);
    EXPECT_EQ(imported.program->block()->front().name(), "pd_op.reshape");
    EXPECT_EQ(imported.program->block()->back().name(), "pd_op.reshape");
    ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
    auto   option        = K3Option(3);
    auto   lowered       = framework::TileCompilerLowerWithMetadata(imported, option);
    size_t softmax_count = 0;
    for (const auto & group : lowered.bufferization.groups()) {
        for (const auto * op : group.compute_ops) {
            EXPECT_NE(op->name(), "pd_op.shape64");
            if (op->name() != "pd_op.log_softmax") {
                continue;
            }
            ++softmax_count;
            EXPECT_EQ(::pir::ValueDims(op->operand_source(0)), (std::vector<int64_t>{ 2, 21 }));
            EXPECT_EQ(::pir::ValueDims(op->result(0)), (std::vector<int64_t>{ 2, 21 }));
            EXPECT_FALSE(op->HasAttribute("flatten_suffix"));
        }
    }
    EXPECT_EQ(softmax_count, 1u);
    EXPECT_EQ(::pir::ValueDims(imported.outputs.front()), (std::vector<int64_t>{ 2, 3, 7 }));
    ::cinn::backends::SpineEmitCHostConfig config;
    config.region_id = 1;
    config.grid_size = option.num_threads;
    SpineArchInfoDef arch{};
    SpineCoreInfo::GetSpineCoreArchInfo(
        arch, SpineCoreArchID(spert::backend_info(option.target.backend_handle()).core_arch_id));
    config.arch                     = arch.value;
    config.input_tensor_count       = imported.inputs.size();
    config.initializer_tensor_count = imported.constant_bindings.sources.size();
    config.output_tensor_count      = imported.outputs.size();
    ::cinn::backends::CodeGenCSpine codegen(option.target);
    const auto unit = codegen.CompileSpine(lowered.module, ::cinn::backends::BuildSpineEmitCRequest(lowered, config));
    EXPECT_NE(unit.forward_source.find("spe_log_softmax_cn"), std::string::npos);
    EXPECT_EQ(unit.forward_source.find("spe_softmax_cn"), std::string::npos);
    EXPECT_EQ(unit.forward_source.find("BindContribOperatorWorkspace"), std::string::npos);
}

TEST(TileCompilerResizeTest, OnlyTwoDimensionalResizeIsAdmitted) {
    for (int rank : { 1, 2, 3 }) {
        ::spacemit::core::SpineDims input(rank + 2, 3), output(rank + 2, 6);
        input.front() = output.front() = 2;
        input.back() = output.back() = 35;
        SpineGraphTestBuilder builder("resize_backend_boundary");
        builder.AddInput("x", input, ::spacemit::core::dtype::kFloat32);
        builder.AddOutput("y", output, ::spacemit::core::dtype::kFloat32);
        builder.AddInitializer("scales", { rank + 2 }, ::spacemit::core::dtype::kFloat32);
        auto & node     = builder.AddNode("resize", "Resize", { "x", "", "scales" }, { "y" });
        node.OpDomain() = ::spacemit::framework::kMSInternalNHWCDomain;
        auto graph      = builder.Build();
        EXPECT_TRUE(::spacemit::operator_impl::IsDefaultNodeSupported(node, *graph));
        EXPECT_EQ(::spacemit::backend::SpineTileCompilerCapability::Support(node), rank == 2);
    }
}

TEST(TileCompilerResizeTest, RenamedTwoDimensionalOpKeepsExistingLower) {
    auto                 graph = BuildResizeSingleOp(ModelPrecision::kF32, ResizeCase::kLinearHalfPixel);
    const auto &         spec  = DescribeResizeCase(ResizeCase::kLinearHalfPixel);
    const float          scales[]{ 1.f, float(spec.h_scale), float(spec.w_scale), 1.f };
    std::vector<uint8_t> bytes(sizeof(scales));
    std::memcpy(bytes.data(), scales, sizeof(scales));
    auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, {
                                                                                             { "scales", bytes }
    });
    ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
    auto option = K3Option(3);
    framework::RunPassesTargetSpecialization(imported, option);
    EXPECT_EQ(imported.outputs.front().defining_op()->name(), "pd_op.resize2d");
    EXPECT_NO_THROW(framework::TileCompilerLowerWithMetadata(imported, option));
}

// One caller-port edge (a graph-input Concat branch and an exported Split
// section) must be materialized by an ordinary, tileable pd_op.copy that owns
// its own group; the atomic view ops around it stay untiled. A copy absorbed by
// the atomic view group would execute serially on tile zero, which is exactly
// what the frontend external-port pass exists to prevent.
TEST(TileCompilerOpTest, CallerPortCopiesGetTheirOwnTiledGroup) {
    auto graph    = BuildExternalPortConcatBlock(ModelPrecision::kF32);
    auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, {});
    ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
    auto option = K3Option(4);
    framework::RunPassesTargetSpecialization(imported, option);
    const auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
    ::cinn::dialect::ir::RunGroupCluster(imported.program.get(), imported.outputs, option.target, option.num_threads,
                                         roles);

    size_t copies = 0, atomic = 0, copy_groups = 0;
    for (auto & top : *imported.program->block()) {
        const auto dispatch = top.dyn_cast<::paddle::dialect::ParallelDispatchOp>();
        if (!dispatch) {
            continue;
        }
        bool group_holds_copy = false, group_holds_atomic = false;
        for (auto & op : *dispatch.body()) {
            if (op.name() == "pd_op.extract_tensor" || op.name() == "pd_op.insert_tensor" || op.name() == "cf.yield") {
                continue;
            }
            const auto * iface = framework::GetSpmdParallelInterface(framework::pir::CompatibleInfo::OpName(op));
            ASSERT_NE(iface, nullptr) << op.name();
            const auto plan = framework::ReadOperationTilePlan(op);
            if (op.name() == "pd_op.copy") {
                ++copies;
                group_holds_copy = true;
                EXPECT_FALSE(iface->ForbidsGroupMerge()) << "a copy must stay a mergeable, tileable op";
                EXPECT_GT(plan.tile_count, 1) << "the moved bytes must be split across the worker grid";
                EXPECT_GT(plan.parallel_grid, 1);
                continue;
            }
            if (iface->RequiresAtomicExecutionWhenStandalone()) {
                ++atomic;
                group_holds_atomic = true;
                EXPECT_EQ(plan.parallel_grid, 1U);
                EXPECT_EQ(plan.tile_count, 1) << "the atomic view op must stay untiled: " << op.name();
            }
        }
        if (group_holds_copy) {
            ++copy_groups;
            EXPECT_FALSE(group_holds_atomic) << "a copy must not be absorbed by an atomic view group";
        }
    }
    EXPECT_EQ(copies, 2U) << "one copy per caller-port edge (graph-input branch, exported split section)";
    EXPECT_EQ(atomic, 2U) << "standalone concat and split retain their one-worker storage contract";
    EXPECT_EQ(copy_groups, 2U);
}

// The tile compiler's own fan-out is a temporary pool with three contracts the
// compile stages rely on: every index runs exactly once, a serial pool produces
// the same loop, and a failing index fails the whole `For` with that index's
// exception instead of being swallowed or reordered.
TEST(TileCompilerOpTest, CompileFanoutFailurePropagates) {
    std::vector<int>        serial_runs(32, 0), parallel_runs(32, 0);
    ::cinn::utils::TaskPool serial(1);
    serial.For(serial_runs.size(), [&](size_t index) { ++serial_runs[index]; });
    ::cinn::utils::TaskPool parallel(4);
    parallel.For(parallel_runs.size(), [&](size_t index) { ++parallel_runs[index]; });
    EXPECT_EQ(serial_runs, parallel_runs) << "the fan-out must not change which indices run";
    for (const int runs : parallel_runs) {
        EXPECT_EQ(runs, 1) << "every index must run exactly once";
    }

    // 0 and a requested count above the core count both resolve without
    // failing: a user-visible option must not become a compile error.
    EXPECT_GE(::cinn::utils::ResolveParallelThreads(0), 1);
    EXPECT_GE(::cinn::utils::ResolveParallelThreads(1000000), 1);

    // The lowest failing index is the one reported, whatever the completion
    // order; a later failure must not replace it.
    ::cinn::utils::TaskPool failing(4);
    try {
        failing.For(16, [](size_t index) {
            if (index == 5 || index == 11) {
                throw std::runtime_error("index " + std::to_string(index));
            }
        });
        FAIL() << "a failing task must fail the whole For";
    } catch (const std::runtime_error & error) {
        EXPECT_EQ(std::string(error.what()), "index 5");
    }
}

// Dispatch must provision the bytes actually addressed by Alloc, including
// lifetime reuse. Reading emitted offsets avoids using the layout calculator
// itself as the expected result of its new peak-reporting interface.
TEST(TileCompilerOpTest, ScratchPeakMatchesAllocatedOffsets) {
    namespace ir      = ::cinn::ir;
    const auto tensor = [](const std::string & name, int elements) {
        const std::vector<ir::Expr> shape{ ir::Expr(elements) };
        auto                        value = ir::_Tensor_::Make(name, ::cinn::common::Float(32), shape, shape);
        value->WithBuffer();
        return value;
    };
    // All sizes are multiples of the documented 64-byte scratch alignment,
    // so the largest emitted span includes the allocator's tail padding.
    const auto a    = tensor("scratch_a", 32);
    const auto b    = tensor("scratch_b", 16);
    const auto c    = tensor("scratch_c", 32);
    const auto call = [](const std::vector<ir::Expr> & reads, const std::vector<ir::Expr> & writes) {
        return ir::stmt::Evaluate(
            ir::Call::Make(::cinn::common::Void(), "scratch_access", reads, writes, ir::CallType::Intrinsic));
    };
    // A=[0,1], B=[1,2], C=[2,3]: A and C may reuse storage, while B overlaps
    // each at its write/read endpoint and therefore needs separate storage.
    const ir::stmt::BlockRef body({ call({}, { a }), call({ a }, { b }), call({ b }, { c }), call({ c }, {}) });
    const ir::stmt::For worker(ir::Var("worker"), ir::Expr(0), ir::Expr(4), ir::ForType::Parallel, ir::DeviceAPI::Host,
                               body);
    auto                function =
        ir::_LoweredFunc_::Make("scratch_peak", {}, ir::ConvertStmtBlockToExprBlock(ir::stmt::BlockRef({ worker })));
    function->temp_bufs                       = { a->buffer, b->buffer, c->buffer };
    std::size_t                    peak_bytes = 0;
    ::cinn::optim::FuncPassManager manager;
    manager.AddPass(::cinn::optim::CreateSpmdAllocTempBuffersPass(&peak_bytes));
    ASSERT_TRUE(manager.Run(function).succeeded());
    EXPECT_TRUE(function->temp_bufs.empty());

    ASSERT_EQ(function->body_block->stmts().size(), 1U);
    const auto allocated_body = function->body_block->stmts().front().as<ir::stmt::For>()->body();
    std::unordered_map<std::string, std::pair<int64_t, int64_t>> spans;
    std::size_t                                                  allocated_peak = 0;
    for (const auto & statement : allocated_body->stmts()) {
        if (!statement.isa<ir::stmt::Alloc>()) {
            continue;
        }
        const auto * buffer = statement.as<ir::stmt::Alloc>()->destination().As<ir::_Buffer_>();
        ASSERT_NE(buffer, nullptr);
        ASSERT_TRUE(buffer->elem_offset.is_constant());
        const int64_t offset = buffer->elem_offset.as_int64();
        const int64_t bytes  = static_cast<int64_t>(buffer->numel()) * buffer->dtype.bytes();
        ASSERT_GE(offset, 0);
        ASSERT_TRUE(spans.emplace(buffer->name, std::make_pair(offset, bytes)).second);
        allocated_peak = std::max(allocated_peak, static_cast<std::size_t>(offset + bytes));
    }
    ASSERT_EQ(spans.size(), 3U);
    const auto & first  = spans.at(a->buffer->name);
    const auto & bridge = spans.at(b->buffer->name);
    const auto & last   = spans.at(c->buffer->name);
    EXPECT_EQ(first.first, last.first) << "disjoint A/C lifetimes must reuse scratch";
    EXPECT_TRUE(first.first + first.second <= bridge.first || bridge.first + bridge.second <= first.first)
        << "B overlaps A at the handoff and cannot reuse its live bytes";
    EXPECT_TRUE(last.first + last.second <= bridge.first || bridge.first + bridge.second <= last.first)
        << "B overlaps C at the handoff and cannot reuse its live bytes";
    EXPECT_EQ(peak_bytes, allocated_peak) << "dispatch must receive the actual allocated footprint";
}

// Compiler heap addresses in temporary names must not change declaration
// order, because otherwise an unrelated storage-plan edit changes codegen.
// Read-only (never written by a Call) buffers are ordered last by offset.
TEST(TileCompilerOpTest, ScratchDeclarationsIgnoreTemporaryCollectionOrder) {
    namespace ir = ::cinn::ir;
    std::vector<std::vector<int64_t>> declarations;
    std::vector<std::string>          summaries;
    for (bool reverse : { false, true }) {
        const std::vector<ir::Expr> shape{ ir::Expr(16) };
        auto a  = ir::_Tensor_::Make(reverse ? "temp_900" : "temp_100", ::cinn::common::Float(32), shape, shape);
        auto b  = ir::_Tensor_::Make(reverse ? "temp_100" : "temp_900", ::cinn::common::Float(32), shape, shape);
        auto ro = ir::_Tensor_::Make(reverse ? "temp_500" : "temp_050", ::cinn::common::Float(32), shape, shape);
        a->WithBuffer();
        b->WithBuffer();
        ro->WithBuffer();
        const auto call = [](const std::vector<ir::Expr> & reads, const std::vector<ir::Expr> & writes) {
            return ir::stmt::Evaluate(
                ir::Call::Make(::cinn::common::Void(), "scratch_access", reads, writes, ir::CallType::Intrinsic));
        };
        const ir::stmt::BlockRef body({ call({ ro }, { a }), call({ a }, { b }), call({ b }, {}) });
        const ir::stmt::For      worker(ir::Var("worker"), ir::Expr(0), ir::Expr(1), ir::ForType::Parallel,
                                        ir::DeviceAPI::Host, body);
        auto                     fn = ir::_LoweredFunc_::Make("stable_scratch", {},
                                                              ir::ConvertStmtBlockToExprBlock(ir::stmt::BlockRef({ worker })));
        fn->temp_bufs               = reverse ? std::vector<ir::Buffer>{ ro->buffer, b->buffer, a->buffer } :
                                                std::vector<ir::Buffer>{ a->buffer, b->buffer, ro->buffer };
        ::cinn::optim::FuncPassManager manager;
        manager.AddPass(::cinn::optim::CreateSpmdAllocTempBuffersPass());
        ASSERT_TRUE(manager.Run(fn).succeeded());
        std::vector<int64_t> offsets;
        std::ostringstream   summary;
        std::string          last_name;
        for (const auto & stmt : fn->body_block->stmts().front().as<ir::stmt::For>()->body()->stmts()) {
            if (stmt.isa<ir::stmt::Alloc>()) {
                const auto * buf = stmt.as<ir::stmt::Alloc>()->destination().As<ir::_Buffer_>();
                offsets.push_back(buf->elem_offset.as_int64());
                last_name = buf->name;
                summary << buf->name << "@" << buf->elem_offset.as_int64() << " ";
            }
        }
        ASSERT_EQ(offsets.size(), 3U);
        EXPECT_EQ(last_name, ro->buffer->name) << "unwritten scratch buffer must be ordered last: " << summary.str();
        declarations.push_back(offsets);
        summaries.push_back(summary.str());
    }
    EXPECT_EQ(declarations[0], declarations[1]) << "forward=[" << summaries[0] << "] reverse=[" << summaries[1] << "]";
}

// Equal peaks do not prove equal placement: reject drift before mutating any
// descriptor, so a failed refinement/allocation handoff cannot leak offsets.
TEST(TileCompilerOpTest, ApprovedScratchOffsetsMustMatchBeforeStamping) {
    namespace ir = ::cinn::ir;
    const std::vector<ir::Expr> shape{ ir::Expr(64) };
    auto                        a = ir::_Tensor_::Make("approved_a", ::cinn::common::Int(8), shape, shape);
    auto                        b = ir::_Tensor_::Make("approved_b", ::cinn::common::Int(8), shape, shape);
    a->WithBuffer();
    b->WithBuffer();
    const auto call =
        ir::stmt::Evaluate(ir::Call::Make(::cinn::common::Void(), "scratch_access", { ir::Expr(a), ir::Expr(b) },
                                          { ir::Expr(a), ir::Expr(b) }, ir::CallType::Intrinsic));
    const ir::stmt::BlockRef body({ call });
    const ir::stmt::For worker(ir::Var("worker"), ir::Expr(0), ir::Expr(4), ir::ForType::Parallel, ir::DeviceAPI::Host,
                               body);
    auto                fn = ir::_LoweredFunc_::Make("approved_offsets", {},
                                                     ir::ConvertStmtBlockToExprBlock(ir::stmt::BlockRef({ worker })));
    fn->temp_bufs          = { a->buffer, b->buffer };
    std::optional<framework::SpmdAllocationPlan> expected =
        ::cinn::optim::ComputeSpmdScratchLayout(fn->temp_bufs, body);
    std::swap(expected->offset_by_name.at(a->buffer->name), expected->offset_by_name.at(b->buffer->name));
    ::cinn::optim::FuncPassManager manager;
    manager.AddPass(::cinn::optim::CreateSpmdAllocTempBuffersPass(nullptr, &expected));
    EXPECT_ANY_THROW(manager.Run(fn));
    EXPECT_EQ(a->buffer->elem_offset.as_int64(), 0);
    EXPECT_EQ(b->buffer->elem_offset.as_int64(), 0);
    EXPECT_EQ(fn->temp_bufs.size(), 2U);
}

// A reused output sink must not retain another function's scratch requirement
// when the allocation pass takes its empty-buffer fast path.
TEST(TileCompilerOpTest, EmptyScratchClearsReportedPeak) {
    auto        function   = ::cinn::ir::_LoweredFunc_::Make("empty_scratch", {}, ::cinn::ir::Block::Make({}));
    std::size_t peak_bytes = 123;
    ::cinn::optim::FuncPassManager manager;
    manager.AddPass(::cinn::optim::CreateSpmdAllocTempBuffersPass(&peak_bytes));
    ASSERT_TRUE(manager.Run(function).succeeded());
    EXPECT_EQ(peak_bytes, 0U) << "a function without scratch must report zero even with a reused sink";
}

// Full-span resident constants (e.g. group_prepare weights/biases) conflict
// with every other buffer and must pack contiguously at offset 0 rather than
// landing mid-arena between transient buffers and fragmenting holes.
TEST(TileCompilerOpTest, UniversalResidentConstantsPackWithoutMidArenaWall) {
    const std::vector<framework::SpmdScratchInterval> per_tensor = {
        { "c_w0", 96256,  0, 3 },
        { "c_w1", 96256,  0, 3 },
        { "t_a",  102400, 1, 1 },
        { "t_b",  94208,  1, 1 },
        { "t_d",  122880, 3, 3 },
        { "t_e",  77824,  3, 3 },
    };
    const std::vector<framework::SpmdScratchInterval> lumped = {
        { "const_lumped", 192512, 0, 3 },
        { "t_a",          102400, 1, 1 },
        { "t_b",          94208,  1, 1 },
        { "t_d",          122880, 3, 3 },
        { "t_e",          77824,  3, 3 },
    };
    const auto per_tensor_plan = framework::SimulateSpmdAllocation(per_tensor);
    const auto lumped_plan     = framework::SimulateSpmdAllocation(lumped);
    EXPECT_EQ(per_tensor_plan.peak_bytes, 393216)
        << "universal-conflict resident priority must prevent smaller constants from forming a mid-arena wall";
    EXPECT_EQ(per_tensor_plan.peak_bytes, lumped_plan.peak_bytes);
    const int64_t o0 = per_tensor_plan.offset_by_name.at("c_w0");
    const int64_t o1 = per_tensor_plan.offset_by_name.at("c_w1");
    EXPECT_EQ(std::min(o0, o1), 0);
    EXPECT_EQ(std::max(o0, o1), 96256);
}

// When largest-first fragments a non-universal multi-epoch bottleneck above the
// simultaneous-live lower bound, the deterministic bottleneck-pressure-first
// order must eliminate the wasted gap.
TEST(TileCompilerOpTest, BottleneckPressurePlacementAvoidsTwoEpochFragmentation) {
    // None of these intervals is universal (min_death = 1, max_birth = 3).
    // Simultaneous live bytes peak at epoch 2 = 393,216 B. Largest-first places
    // var_116 [0,1] (107,520) and dc_pack [1,2] (101,376) ahead of epoch-2
    // buffers, leaving a 9,216 B gap and pushing peak to 402,432 B.
    const std::vector<framework::SpmdScratchInterval> intervals = {
        { "residual",  98304,  0, 2 },
        { "var_116",   107520, 0, 1 },
        { "dc_pack",   101376, 1, 2 },
        { "var_117",   98304,  2, 3 },
        { "dc_weight", 95232,  2, 2 },
        { "tail",      65536,  3, 3 },
    };
    const auto plan = framework::SimulateSpmdAllocation(intervals);
    EXPECT_EQ(plan.peak_bytes, 393216)
        << "bottleneck-pressure-first order must pack the 2-epoch bottleneck to its exact simultaneous-live bound";
}

// Rule-derived EvaluateScratchPhases must model preamble-hoisted calls (empty
// loop_deps) as separate sequential phases ahead of the compute loop, matching
// ApplyLoopSchedule + ComputeSpmdScratchLayout on both buffer lifetimes and
// per-tensor Level-A residency.
TEST(TileCompilerScratchLivenessTest, MultiPhaseEvaluateScratchPhasesMatchesLoweringLayout) {
    namespace ir  = ::cinn::ir;
    namespace spe = ::cinn::hlir::spe;

    // 2D materialized 1x1 conv schedule: epilogue_init, bias_stage, and pack
    // have empty loop_deps (hoisted to preamble); weight_copy and compute sit
    // inside the (n, ocb) compute loop.
    ir::Var                    n("n"), ocb("ocb");
    std::vector<spe::LoopAxis> axes = {
        { n,   ir::Expr(int64_t{ 1 }),  0  },
        { ocb, ir::Expr(int64_t{ 64 }), 32 },
    };
    spe::SpeCallDecl pack_call{ ir::Expr(),     {},   { "temp_pack" }, {}, { 101376 }, {}, spe::kPackWriteCost,
                                spe::kCallPack, false };
    pack_call.tcm_tensor_reads = {
        spe::ExternalReadAccess{ 98304, {} }
    };
    std::vector<spe::SpeCallDecl> calls = {
        { ir::Expr(), {},         {},                     {},                                  {},        {}, 1, spe::kCallEpilogueInit, false },
        { ir::Expr(), {},         { "bias_pad" },         {},                                  { 64 },    {}, 1, spe::kCallBiasStage,    false },
        pack_call,
        { ir::Expr(), { ocb },    { "mmt4d_weight_tcm" }, {},                                  { 95232 }, {}, 1, spe::kCallWeightCopy,   false },
        { ir::Expr(), { n, ocb }, {},                     { "temp_pack", "mmt4d_weight_tcm" }, {},        {}, 1, spe::kCallCompute,      true  },
    };
    std::vector<spe::ScratchFootprint> footprints = {
        { "bias_pad",         256,    {}, {} },
        { "temp_pack",        101376, {}, {} },
        { "mmt4d_weight_tcm", 95232,  {}, {} },
    };
    const auto problem = spe::DeclareLoopSchedule(calls, axes, footprints);
    const auto phases  = spe::EvaluateScratchPhases(problem, spe::LoopScheduleDecision{});
    ASSERT_EQ(phases.phase_count, 4);
    EXPECT_EQ(phases.input_last_phase, 2) << "pack reads in-group input in preamble phase 2";
    EXPECT_EQ(phases.output_first_phase, 3) << "compute writes output in loop phase 3";
    ASSERT_EQ(phases.buffers.size(), 3U);
    EXPECT_EQ(phases.buffers[0].birth_phase, 1);
    EXPECT_EQ(phases.buffers[0].death_phase, 3) << "preamble-written bias_pad stays live through compute";
    EXPECT_EQ(phases.buffers[1].birth_phase, 2);
    EXPECT_EQ(phases.buffers[1].death_phase, 3) << "temp_pack bridges preamble pack and compute loop";
    EXPECT_EQ(phases.buffers[2].birth_phase, 3);
    EXPECT_EQ(phases.buffers[2].death_phase, 3) << "loop-local weight does not overlap preamble input read";

    // Build a 3-op PIR chain [producer -> conv_2d -> consumer] whose
    // intermediate tensors are 98,304 B each (1x384x128 fp16), plus a pair of
    // unaligned prepared constants (96 B + 96 B -> per-tensor 2 * 128 = 256 B
    // vs lumped 192 B).
    ::paddle::dialect::RegisterOperatorDialect();
    ::pir::Program program(::pir::IrContext::Instance());
    auto *         ctx     = ::pir::IrContext::Instance();
    auto *         block   = program.block();
    const auto     f16     = ::pir::Float16Type::get(ctx);
    const auto     type    = ::pir::DenseTensorType::get(ctx, f16, ::common::make_ddim({ 1, 384, 128 }));
    auto           arg0    = block->AddArg(type);
    const auto     mk_relu = [&](::pir::Value input) {
        ::pir::AttributeMap       attrs;
        std::vector<::pir::Value> ins{ input };
        ::paddle::dialect::NormalizeQuantizationOperands("pd_op.relu", &ins, &attrs, ctx);
        auto * op = ::pir::Operation::Create(ins, attrs, { type }, ctx->GetRegisteredOpInfo("pd_op.relu"));
        block->push_back(op);
        return op;
    };
    auto *                                    prod = mk_relu(arg0);
    auto *                                    mid  = mk_relu(prod->result(0));
    auto *                                    cons = mk_relu(mid->result(0));
    const std::vector<::pir::Operation *>     ops{ prod, mid, cons };
    std::vector<framework::OperationTilePlan> plans;
    for (auto * op : ops) {
        framework::OperationTilePlan plan;
        plan.source_op     = op;
        plan.output_shape  = { 1, 384, 128 };
        plan.tile_count    = 1;
        plan.parallel_grid = 1;
        plans.push_back(plan);
    }
    const std::vector<spe::ScheduledOpPhases> op_phases = {
        spe::ScheduledOpPhases{},
        phases,
        spe::ScheduledOpPhases{},
    };
    // Per-tensor prepared constants (96 B + 96 B) round up individually to 128 + 128 = 256 B.
    const std::vector<std::vector<int64_t>> prepared_per_tensor = {
        {},
        { 96, 96 },
        {}
    };
    const int64_t multi_phase_peak =
        framework::EvaluateUnifiedFootprint(ops, plans, op_phases, 393216, nullptr, 0, &prepared_per_tensor);

    // Lower the exact same 3-op chain using ApplyLoopSchedule for the middle op
    // and verify ComputeSpmdScratchLayout produces the identical byte peak.
    const auto mk_buf = [](const std::string & name, int64_t bytes) {
        const std::vector<ir::Expr> shape{ ir::Expr(bytes) };
        auto                        t = ir::_Tensor_::Make(name, ::cinn::common::Int(8), shape, shape);
        t->WithBuffer();
        return t;
    };
    auto       c0       = mk_buf("tcm_prepared_0", 96);
    auto       c1       = mk_buf("tcm_prepared_1", 96);
    auto       var_in   = mk_buf("var_in", 98304);
    auto       var_out  = mk_buf("var_out", 98304);
    auto       bias_pad = mk_buf("bias_pad", 256);
    auto       t_pack   = mk_buf("temp_pack", 101376);
    auto       t_weight = mk_buf("mmt4d_weight_tcm", 95232);
    const auto mk_call  = [](const std::string & fn, const std::vector<ir::Expr> & reads,
                            const std::vector<ir::Expr> & writes) {
        return ir::Call::Make(::cinn::common::Void(), fn, reads, writes, ir::CallType::Intrinsic);
    };
    std::vector<spe::SpeCallDecl> lowered_calls = calls;
    lowered_calls[0].call                       = mk_call("epilogue_init", {}, {});
    lowered_calls[1].call                       = mk_call("bias_stage", {}, { bias_pad });
    lowered_calls[2].call                       = mk_call("spe_pack", { var_in }, { t_pack });
    lowered_calls[3].call                       = mk_call("weight_copy", {}, { t_weight });
    lowered_calls[4].call                   = mk_call("compute", { t_pack, t_weight, bias_pad, c0, c1 }, { var_out });
    const ir::stmt::BlockRef       mid_body = spe::ApplyLoopSchedule(lowered_calls, axes, spe::LoopScheduleDecision{});
    std::vector<ir::stmt::StmtRef> dispatch_stmts;
    dispatch_stmts.push_back(ir::stmt::Evaluate(mk_call("prod_op", {}, { var_in })));
    for (const auto & stmt : mid_body->stmts()) {
        dispatch_stmts.push_back(stmt);
    }
    dispatch_stmts.push_back(ir::stmt::Evaluate(mk_call("cons_op", { var_out }, {})));
    const ir::stmt::IfThenElse tile_guard(ir::Expr(true), ir::stmt::BlockRef(dispatch_stmts),
                                          ir::stmt::BlockRef(std::vector<ir::stmt::StmtRef>{}));
    const ir::stmt::For        tile_loop(ir::Var("tile_inner"), ir::Expr(0), ir::Expr(2), ir::ForType::Serial,
                                         ir::DeviceAPI::Host, ir::stmt::BlockRef({ tile_guard }));
    const ir::stmt::BlockRef   full_body({
        ir::stmt::Evaluate(mk_call("prep_0", {}, { c0 })),
        ir::stmt::Evaluate(mk_call("prep_1", {}, { c1 })),
        tile_loop,
    });
    const auto                 lowered_plan = ::cinn::optim::ComputeSpmdScratchLayout(
        { c0->buffer, c1->buffer, var_in->buffer, var_out->buffer, bias_pad->buffer, t_pack->buffer, t_weight->buffer },
        full_body);
    EXPECT_EQ(multi_phase_peak, lowered_plan.peak_bytes)
        << "multi-phase EvaluateUnifiedFootprint must match ApplyLoopSchedule + ComputeSpmdScratchLayout exactly";

    // Contrast with legacy single-epoch modeling: var_in and var_out falsely
    // overlap with weight_tcm at the middle op, inflating the single-epoch peak.
    const std::vector<std::vector<int64_t>> single_epoch_b = {
        {},
        { 256, 101376, 95232 },
        {}
    };
    const std::vector<int64_t> lumped_a = { 0, 192, 0 };
    const int64_t              single_epoch_peak =
        framework::EvaluateUnifiedFootprint(ops, plans, single_epoch_b, 393216, nullptr, 0, &lumped_a);
    EXPECT_GT(single_epoch_peak, lowered_plan.peak_bytes);
}

// Keep real source operations from the shared graph builder, but construct
// the actual lowered writes separately from the metadata being checked.
class TileCompilerKernelWriteTest : public ::testing::Test {
  protected:
    void SetUp() override {
        namespace ir = ::cinn::ir;
        auto graph   = BuildElementwiseBlock(ModelPrecision::kF32);
        imported     = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, {});
        for (auto & op : *imported.program->block()) {
            if (op.name() == "pd_op.add" || op.name() == "pd_op.tanh") {
                compute_ops.push_back(&op);
            }
        }
        ASSERT_EQ(compute_ops.size(), 2U);

        const std::vector<ir::Expr> shape{ ir::Expr(64), ir::Expr(64) };
        auto first = ir::_Tensor_::Make("first__reduce_init", ::cinn::common::Float(32), shape, shape);
        second     = ir::_Tensor_::Make("second", ::cinn::common::Float(32), shape, shape);
        first->WithBuffer();
        second->WithBuffer();
        auto first_call =
            ir::Call::Make(::cinn::common::Void(), "first_kernel", {}, { first }, ir::CallType::Intrinsic);
        first_call.As<ir::Call>()->attrs["spe.kernel"] = false;  // Presence is the existing contract.
        second_call = ir::Call::Make(::cinn::common::Void(), "second_kernel", {}, { second }, ir::CallType::Intrinsic);
        second_call.As<ir::Call>()->attrs["spe.kernel"] = true;
        const ir::stmt::For first_loop(ir::Var("tile_first"), ir::Expr(0), ir::Expr(1), ir::ForType::Serial,
                                       ir::DeviceAPI::Host, ir::stmt::BlockRef({ ir::stmt::Evaluate(first_call) }));
        second_body = ir::stmt::BlockRef({ ir::stmt::Evaluate(second_call) });
        const ir::stmt::For        second_loop(ir::Var("tile_second"), ir::Expr(0), ir::Expr(1), ir::ForType::Serial,
                                               ir::DeviceAPI::Host, second_body);
        const ir::stmt::Schedule   nested({}, {}, {}, {}, "nested", ir::stmt::BlockRef({ second_loop }));
        const ir::stmt::IfThenElse conditional(ir::Expr(ir::Var("branch", ::cinn::common::Bool())),
                                               ir::stmt::BlockRef({ first_loop }), ir::stmt::BlockRef({ nested }));
        const ir::stmt::For        worker(ir::Var("worker"), ir::Expr(0), ir::Expr(1), ir::ForType::Parallel,
                                          ir::DeviceAPI::Host, ir::stmt::BlockRef({ conditional }));
        lowered.device_func = ir::_LoweredFunc_::Make("kernel_writes", {}, ir::stmt::BlockRef({ worker }));

        for (std::size_t index = 0; index < compute_ops.size(); ++index) {
            framework::pir::TileOpLoweringMetadata metadata;
            metadata.source_op          = compute_ops[index];
            metadata.plan.source_op     = compute_ops[index];
            metadata.plan.output_shape  = { 64, 64 };
            metadata.plan.tile_count    = 1;
            metadata.tile_origins       = { ir::Expr(0), ir::Expr(0) };
            metadata.actual_extents     = shape;
            metadata.tile_id_name       = index == 0 ? "tile_first" : "tile_second";
            metadata.store_tensor_names = { index == 0 ? "_first" : "_second__reduce_init" };
            metadata.body_kinds         = { "kernel" };
            lowered.tile_ops.push_back(std::move(metadata));
        }
    }

    ::cinn::tile_compiler::SpineGraphImportResult imported;
    std::vector<::pir::Operation *>               compute_ops;
    framework::SpineGroupLoweringResult           lowered;
    ::cinn::ir::Tensor                            second;
    ::cinn::ir::Expr                              second_call;
    ::cinn::ir::stmt::BlockRef                    second_body;
};

TEST_F(TileCompilerKernelWriteTest, SharedFactsCoverNestedOperations) {
    // Both branches and the generic Schedule child must contribute real
    // writes to the shared group facts, with both store-name normalizations.
    EXPECT_NO_THROW(framework::ValidateSpineTileLowering(compute_ops, lowered));
}

TEST_F(TileCompilerKernelWriteTest, MissingLaterWriteIsRejected) {
    namespace ir = ::cinn::ir;
    // The first op still has a genuine kernel write. The later op has only an
    // untagged call, a tagged call with a non-Tensor write argument, and a
    // scalar Store: none may satisfy its kernel-write metadata.
    second_call.As<ir::Call>()->attrs.erase("spe.kernel");
    auto non_tensor_write =
        ir::Call::Make(::cinn::common::Void(), "non_tensor_write", { second },
                       { ir::Load::Make(second, { ir::Expr(0), ir::Expr(0) }) }, ir::CallType::Intrinsic);
    non_tensor_write.As<ir::Call>()->attrs["spe.kernel"] = true;
    second_body->set_stmts({ ir::stmt::Evaluate(second_call), ir::stmt::Evaluate(non_tensor_write),
                             ir::stmt::Store(second, ir::Expr(0.0f), { ir::Expr(0), ir::Expr(0) }) });
    try {
        framework::ValidateSpineTileLowering(compute_ops, lowered);
        FAIL() << "metadata must not invent a later operation's missing kernel write";
    } catch (const std::exception & error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("output tensor 'second' is not written by a spine-kernel call"), std::string::npos);
        EXPECT_NE(message.find("tile loop 'tile_second'"), std::string::npos);
    }
}

TEST_F(TileCompilerKernelWriteTest, EveryOperationRequiresItsOwnLoop) {
    // A matching loop for the first op cannot satisfy the later op's distinct
    // requirement, even when every expected output is genuinely written.
    lowered.tile_ops[1].tile_id_name = "missing_second_tile";
    try {
        framework::ValidateSpineTileLowering(compute_ops, lowered);
        FAIL() << "loop membership must be checked separately for every operation";
    } catch (const std::exception & error) {
        EXPECT_NE(std::string(error.what()).find("missing operation tile loop"), std::string::npos) << error.what();
    }
}

TEST(SpeIm2colScheduleTest, Pointwise1x1MaterializesWhenPrepareCapacityIsZero) {
    namespace spe = ::cinn::hlir::spe;
    ::paddle::dialect::RegisterOperatorDialect();
    ::pir::Program program(::pir::IrContext::Instance());
    auto *         ctx = ::pir::IrContext::Instance();
    ::pir::Builder builder(ctx, program.block());
    const auto     arg = [&](::spacemit::core::SpineDims shape, ::pir::Type dtype) {
        return program.block()->AddArg(::pir::DenseTensorType::get(ctx, dtype, ::common::make_ddim(shape)));
    };
    const auto i8  = ::pir::Int8Type::get(ctx);
    const auto f32 = ::pir::Float32Type::get(ctx);
    const auto i32 = ::pir::Int32Type::get(ctx);
    // Stage-3 ResNet-50 1x1 s1 conv1 shape: [1, 14, 14, 1024] -> [1, 14, 14, 256],
    // OC-tiled across 4 workers (nominal OC tile = 64).
    auto       op  = builder.Build<::paddle::dialect::Conv2dIm2colMmt4dOp>(
        arg({ 1, 14, 14, 1024 }, i8), arg({ 8, 64, 32, 16 }, i8), arg({ 256 }, f32), ::pir::Value{}, ::pir::Value{},
        ::pir::Value{}, std::vector<int64_t>{ 1, 14, 14, 256 }, 16, 32, 16, 140, "NHWC", std::vector<int64_t>{ 1, 1 },
        std::vector<int64_t>{ 0, 0, 0, 0 }, std::vector<int64_t>{ 1, 1 }, std::vector<int64_t>{ 1, 1 }, 1, false,
        arg({ 256 }, f32), arg({ 8, 32 }, i32), arg({ 1 }, i8), "int8");

    framework::OperationTilePlan plan;
    plan.source_op    = op.operation();
    plan.output_shape = { 1, 14, 14, 256 };
    plan.tile_axes    = {
        { 3, 256, 64, 4 }
    };
    plan.tile_count    = 4;
    plan.parallel_grid = 4;

    // prepare_capacity == 0 disables whole-weight preparation (typical for
    // OC-split tiles), yet 2D full-window materialization must still be offered
    // so SolveLoopScheduleCandidates arbitrates it against operation_budget.
    const auto declared = framework::DeclareLoopSchedule(*op.operation(), plan, spe::FeatureSource::kDdr, 0, 393216, 0);
    ASSERT_TRUE(declared.has_value());
    ASSERT_EQ(declared->problem.axes.size(), 4U);
    ASSERT_EQ(declared->alternatives.size(), 1U);
    EXPECT_EQ(declared->alternatives.front().axes.size(), 2U);

    std::vector<spe::LoopScheduleProblem> problems{ declared->problem, declared->alternatives.front() };
    // Full 384 KB budget fits temp_pack (13*64*16*16 = 212992 B) + weight (65536 B) = 278528 B.
    const auto                            full_sel = spe::SolveLoopScheduleCandidates(problems, 393216);
    ASSERT_TRUE(full_sel.result.solved);
    EXPECT_EQ(full_sel.problem_index, 1U) << "2D materialized schedule should win when it fits operation_budget";

    // Tighter budget (128 KB) cannot fit 2D temp_pack, so solver falls back cleanly to 4-axis.
    const auto tight_sel = spe::SolveLoopScheduleCandidates(problems, 131072);
    ASSERT_TRUE(tight_sel.result.solved);
    EXPECT_EQ(tight_sel.problem_index, 0U) << "4-axis schedule must win when 2D exceeds operation_budget";
}

TEST(SpeIm2colScheduleTest, Pointwise1x1WTiledRejects2DMaterialization) {
    namespace spe = ::cinn::hlir::spe;
    using ::cinn::ir::Expr;
    ::paddle::dialect::RegisterOperatorDialect();
    ::pir::Program program(::pir::IrContext::Instance());
    auto *         ctx = ::pir::IrContext::Instance();
    ::pir::Builder builder(ctx, program.block());
    const auto     arg = [&](::spacemit::core::SpineDims shape, ::pir::Type dtype) {
        return program.block()->AddArg(::pir::DenseTensorType::get(ctx, dtype, ::common::make_ddim(shape)));
    };
    const auto i8  = ::pir::Int8Type::get(ctx);
    const auto f32 = ::pir::Float32Type::get(ctx);
    const auto i32 = ::pir::Int32Type::get(ctx);
    auto       op  = builder.Build<::paddle::dialect::Conv2dIm2colMmt4dOp>(
        arg({ 1, 14, 14, 256 }, i8), arg({ 4, 16, 32, 16 }, i8), arg({ 128 }, f32), ::pir::Value{}, ::pir::Value{},
        ::pir::Value{}, std::vector<int64_t>{ 1, 14, 14, 128 }, 16, 32, 16, 140, "NHWC", std::vector<int64_t>{ 1, 1 },
        std::vector<int64_t>{ 0, 0, 0, 0 }, std::vector<int64_t>{ 1, 1 }, std::vector<int64_t>{ 1, 1 }, 1, false,
        arg({ 128 }, f32), arg({ 4, 32 }, i32), arg({ 1 }, i8), "int8");

    // W-tiled multi-row window (W=7 < in_w=14, H=14 > 1): rows are not contiguous in NHWC.
    framework::OperationTilePlan plan;
    plan.source_op    = op.operation();
    plan.output_shape = { 1, 14, 14, 128 };
    plan.tile_axes    = {
        { 2, 14, 7, 2 }
    };
    plan.tile_count    = 2;
    plan.parallel_grid = 2;

    const auto declared = framework::DeclareLoopSchedule(*op.operation(), plan, spe::FeatureSource::kDdr, 0, 393216, 0);
    ASSERT_TRUE(declared.has_value());
    EXPECT_EQ(declared->problem.axes.size(), 4U);
    EXPECT_TRUE(declared->alternatives.empty()) << "W-tiled multi-row 1x1 s1 must not expose 2D materialized candidate";

    const std::vector<Expr>    ext{ Expr(int64_t{ 1 }), Expr(int64_t{ 14 }), Expr(int64_t{ 7 }), Expr(int64_t{ 128 }) };
    const std::vector<int64_t> nom{ 1, 14, 7, 128 };
    EXPECT_ANY_THROW(spe::DeclareConv2dIm2colMmt4dSchedule(op, 256, ext, nom, 1, 393216, 0, false, false, true));
}

TEST(SpeDirectConvScheduleTest, MaterializedAlternativesAvailableWhenPrepareCapacityIsZero) {
    namespace spe = ::cinn::hlir::spe;
    DirectScheduleFixture        fixture(64, 128, /*quantized=*/true);
    framework::OperationTilePlan plan;
    plan.source_op     = fixture.op.operation();
    plan.output_shape  = { 1, 7, 35, 128 };
    plan.tile_count    = 1;
    plan.parallel_grid = 1;

    const auto declared =
        framework::DeclareLoopSchedule(*fixture.op.operation(), plan, spe::FeatureSource::kDdr, 0, 393216, 0);
    ASSERT_TRUE(declared.has_value());
    EXPECT_EQ(declared->problem.axes.size(), 4U);
    // Expect 4-axis(staged) as primary, plus 2D(staged), 4-axis(ddr), 2D(ddr) as alternatives.
    ASSERT_EQ(declared->alternatives.size(), 3U);
    std::size_t count_2d = 0;
    for (const auto & alt : declared->alternatives) {
        if (alt.axes.size() == 2U) {
            ++count_2d;
        }
    }
    EXPECT_EQ(count_2d, 2U);
}

TEST(TileCompilerOpTest, WholeOperatorForwardPrepareEmitsSharedWorkspaceBinding) {
    SpineGraphTestBuilder builder("whole_op_shared_workspace_codegen");
    builder.AddInput("x", { 1, 2, 7, 8 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("cos", { 1, 7, 4 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("sin", { 1, 7, 4 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("h", { 1, 2, 7, 8 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("y", { 1, 2, 7, 8 }, ::spacemit::core::dtype::kFloat32);
    auto & rot0 = builder.AddNode("rot0", "RotaryEmbedding", { "x", "cos", "sin" }, { "h" });
    rot0.SetSinceVersion(23);
    rot0.AddAttribute("num_heads", 2);
    rot0.AddAttribute("interleaved", 1);
    auto & rot1 = builder.AddNode("rot1", "RotaryEmbedding", { "h", "cos", "sin" }, { "y" });
    rot1.SetSinceVersion(23);
    rot1.AddAttribute("num_heads", 2);
    rot1.AddAttribute("interleaved", 0);

    auto graph    = builder.Build();
    auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, {});
    ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
    const auto option  = K3Option(4);
    const auto lowered = framework::TileCompilerLowerWithMetadata(imported, option);

    ::cinn::backends::SpineEmitCHostConfig config;
    config.region_id = 1;
    config.grid_size = option.num_threads;
    SpineArchInfoDef arch{};
    SpineCoreInfo::GetSpineCoreArchInfo(
        arch, SpineCoreArchID(spert::backend_info(option.target.backend_handle()).core_arch_id));
    config.arch                     = arch.value;
    config.input_tensor_count       = imported.inputs.size();
    config.initializer_tensor_count = imported.constant_bindings.sources.size();
    config.output_tensor_count      = imported.outputs.size();
    ::cinn::backends::CodeGenCSpine codegen(option.target);
    const auto unit = codegen.CompileSpine(lowered.module, ::cinn::backends::BuildSpineEmitCRequest(lowered, config));

    const auto        site0_pos = unit.forward_source.find("RotaryEmbeddingPrepare(runtime, 0ll,");
    const auto        site1_pos = unit.forward_source.find("RotaryEmbeddingPrepare(runtime, 1ll,");
    const std::string bind_call = "mlir::speir::speoperator::BindContribOperatorWorkspace(runtime, " +
                                  std::to_string(::cinn::backends::kContribOperatorWorkspace) + "ll)";
    const auto bind_pos = unit.forward_source.find(bind_call);
    ASSERT_NE(site0_pos, std::string::npos);
    ASSERT_NE(site1_pos, std::string::npos);
    ASSERT_NE(bind_pos, std::string::npos);
    EXPECT_LT(site0_pos, site1_pos);
    EXPECT_LT(site1_pos, bind_pos);
    EXPECT_EQ(unit.forward_source.find("BindContribOperatorWorkspace", bind_pos + bind_call.size()), std::string::npos);
}

}  // namespace
}  // namespace onnxruntime::spacemit
