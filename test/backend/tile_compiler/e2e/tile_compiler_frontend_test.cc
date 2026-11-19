// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Typical model blocks exercise import and frontend optimization together.
// Model construction lives exclusively in spine_model_test_builder.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <locale>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backend/default_legacy_backend.h"
#include "backend/spine_graph_backend_partitioner.h"
#include "backend/tile_compiler_backend.h"
#include "core/env.h"
#include "optimizer/spine_graph_transformer.h"
#include "paddle/cinn/backends/codegen_c_spine_ir.h"
#include "paddle/cinn/backends/kernel_abi.h"
#include "paddle/cinn/hlir/dialect/operator/ir/op_dialect.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/cinn_to_pd_util.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_group_cluster_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_op_specialization_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_prepack_hoist_pass.h"
#include "paddle/cinn/hlir/framework/operator_call.h"
#include "paddle/cinn/hlir/framework/spine_group_lowering.h"
#include "paddle/cinn/hlir/framework/spmd_parallel_interface.h"
#include "paddle/cinn/hlir/framework/target_capabilities.h"
#include "paddle/cinn/hlir/framework/tile_compiler.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/cinn/ir/lowered_func.h"
#include "paddle/cinn/ir/tensor.h"
#include "paddle/cinn/ir/utils/ir_nodes_collector.h"
#include "paddle/common/ddim.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infer_symbolic_shape.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/yolo_decode_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/attention_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/concat_slice_elimination_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/layernorm_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/pool_global_canonicalize_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_propagate_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/scalar_gather_to_slice_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/se_module_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/swish_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/yolo_decode_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/yolo_decode_transpose_elimination_pass.h"
#include "paddle/frontend/passes_frontend_common.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/ir_mapping.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/pass/pass_manager.h"
#include "paddle/pir/include/pattern_rewrite/pattern_match.h"
#include "spine_graph_test_builder.h"
#include "spine_model_test_builder.h"
#include "tile_compiler_test_env.h"
#include "utils/node_helper.h"
#include <onnxruntime_cxx_api.h>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace {

using ::cinn::tile_compiler::RunPassesFrontendCommon;
using ::cinn::tile_compiler::RunPassesFrontendStructure;
using ::cinn::tile_compiler::SpineGraphImporter;
using ::cinn::tile_compiler::SpineGraphImportResult;

std::vector<::pir::Operation *> FindOps(::pir::Program & program, const std::string & name) {
    std::vector<::pir::Operation *> result;
    for (auto & op : *program.block()) {
        if (op.name() == name) {
            result.push_back(&op);
        }
    }
    return result;
}

// A scalar and a one-element vector may share storage but have different
// ONNX ranks. Keep that distinction on the native operation itself.
TEST(TileCompilerFrontendGatherTest, NativeScalarAndUnitVectorKeepDistinctRanks) {
    for (bool scalar : { true, false }) {
        SCOPED_TRACE(scalar);
        SpineGraphTestBuilder builder("native_gather_rank");
        builder.AddInput("x", { 2, 3, 4, 5, 7 }, ::spacemit::core::dtype::kFloat16);
        auto & indices = builder.AddInitializer("indices", { 1 }, ::spacemit::core::dtype::kInt64);
        if (scalar) {
            ONNX_NAMESPACE::TypeProto scalar_type;
            scalar_type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
            scalar_type.mutable_tensor_type()->mutable_shape();
            indices.SetDeclaredType(std::move(scalar_type));
        }
        const SpineDims expected = scalar ? SpineDims{ 2, 3, 5, 7 } : SpineDims{ 2, 3, 1, 5, 7 };
        builder.AddOutput("y", expected, ::spacemit::core::dtype::kFloat16);
        auto & node = builder.AddNode("gather", "Gather", { "x", "indices" }, { "y" });
        node.AddAttribute("axis", -3);
        ASSERT_TRUE(::spacemit::backend::TileCompilerBackend().Support(node));
        auto                 graph = builder.Build();
        const int64_t        index = -1;
        std::vector<uint8_t> bytes(sizeof(index));
        std::memcpy(bytes.data(), &index, sizeof(index));
        auto       imported = SpineGraphImporter::Import(*graph, {
                                                               { "indices", bytes }
        });
        const auto native   = FindOps(*imported.program, "pd_op.gather");
        ASSERT_EQ(native.size(), 1u);
        ASSERT_EQ(native[0]->num_operands(), 2u);
        EXPECT_EQ(native[0]->operand_source(0), imported.inputs[0]);
        EXPECT_EQ(native[0]->operand_source(1), imported.initializers[0]);
        EXPECT_EQ(::pir::ValueDims(native[0]->operand_source(1)), (SpineDims{ 1 }));
        EXPECT_EQ(native[0]->attribute<::pir::Int64Attribute>("axis").data(), 2);
        EXPECT_EQ(native[0]->attribute<::pir::BoolAttribute>("index_is_scalar").data(), scalar);
        ASSERT_NE(imported.quantization_context.Find(native[0]->operand_source(1)), nullptr);
        EXPECT_EQ(*imported.quantization_context.Find(native[0]->operand_source(1)), bytes);
        for (int iteration = 0; iteration < 2; ++iteration) {
            ASSERT_NO_THROW(RunPassesFrontendCommon(imported));
            EXPECT_EQ(::pir::ValueDims(imported.outputs[0]), expected);
            if (scalar) {
                ASSERT_TRUE(FindOps(*imported.program, "pd_op.gather").empty());
                const auto slices   = FindOps(*imported.program, "pd_op.slice");
                const auto reshapes = FindOps(*imported.program, "pd_op.reshape");
                ASSERT_EQ(slices.size(), 1u);
                ASSERT_EQ(reshapes.size(), 1u);
                EXPECT_EQ(slices[0]->operand_source(0), imported.inputs[0]);
                EXPECT_EQ(::pir::IntArrayAttr(slices[0], "starts"), (SpineDims{ 3 }));
                EXPECT_EQ(::pir::IntArrayAttr(slices[0], "ends"), (SpineDims{ 4 }));
                EXPECT_EQ(::pir::IntArrayAttr(slices[0], "axes"), (SpineDims{ 2 }));
                EXPECT_EQ(::pir::IntArrayAttr(slices[0], "strides"), (SpineDims{ 1 }));
                EXPECT_EQ(::pir::ValueDims(slices[0]->result(0)), (SpineDims{ 2, 3, 1, 5, 7 }));
                EXPECT_EQ(reshapes[0]->operand_source(0), slices[0]->result(0));
                EXPECT_EQ(::pir::IntArrayAttr(reshapes[0], "shape"), expected);
                EXPECT_EQ(imported.outputs[0], reshapes[0]->result(0));
            } else {
                ASSERT_EQ(FindOps(*imported.program, "pd_op.gather").size(), 1u);
                for (const char * name : { "pd_op.slice", "pd_op.squeeze", "pd_op.concat", "pd_op.reshape" }) {
                    EXPECT_TRUE(FindOps(*imported.program, name).empty());
                }
            }
        }
    }
}

struct ScalarGatherViewFixture {
    ::pir::IrContext *         ctx = ::pir::IrContext::Instance();
    ::pir::Program             program{ ctx };
    ::pir::QuantizationContext constants;
    std::vector<::pir::Value>  outputs;
    ::pir::Value               data, index;
    ::pir::Operation *         gather;

    ScalarGatherViewFixture(bool i32, bool rank_zero, int64_t axis, int64_t value) {
        ::paddle::dialect::RegisterOperatorDialect();
        data         = program.block()->AddArg(::pir::MakeTensorType(ctx, ::pir::Float32Type::get(ctx), { 2, 4, 3 }));
        index        = program.block()->AddArg(::pir::MakeTensorType(
            ctx, i32 ? ::pir::Type(::pir::Int32Type::get(ctx)) : ::pir::Type(::pir::Int64Type::get(ctx)),
            rank_zero ? SpineDims{} : SpineDims{ 1 }));
               auto & bytes = constants.data[index];
        bytes.resize(i32 ? sizeof(int32_t) : sizeof(int64_t));
        if (i32) {
            const int32_t narrow = value;
            std::memcpy(bytes.data(), &narrow, bytes.size());
        } else {
            std::memcpy(bytes.data(), &value, bytes.size());
        }
        constants.initializers.insert(index);
        ::pir::Builder builder(ctx, program.block());
        gather  = builder.Build<::paddle::dialect::GatherOp>(data, index, axis, true).operation();
        outputs = { gather->result(0) };
    }

    void Run() {
        auto pass = ::pir::CreateScalarGatherToSlicePass();
        pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &outputs);
        pass->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr, &constants);
        ::pir::PassManager manager(ctx);
        manager.AddPass(std::move(pass));
        manager.Run(&program);
    }
};

TEST(TileCompilerFrontendGatherTest, ScalarViewPreservesExactIndexAndAllObservers) {
    for (bool i32 : { false, true }) {
        for (bool rank_zero : { false, true }) {
            for (int64_t axis : { -3, -2, -1 }) {
                for (bool negative : { false, true }) {
                    const SpineDims shape{ 2, 4, 3 };
                    const auto      normalized = axis + 3, extent = shape[normalized];
                    const auto      selected = negative ? -extent : extent - 1;
                    SCOPED_TRACE(::testing::Message() << i32 << "/" << rank_zero << "/" << axis << "/" << selected);
                    ScalarGatherViewFixture f(i32, rank_zero, axis, selected);
                    const auto              original    = f.outputs[0];
                    const auto              result_type = original.type();
                    auto * observer = ::pir::Operation::Create({ original, original }, {}, { result_type },
                                                               f.ctx->GetRegisteredOpInfo("pd_op.add"));
                    f.program.block()->push_back(observer);
                    f.outputs          = { original, original, f.data, f.index, observer->result(0) };
                    const auto payload = f.constants.data;
                    f.Run();
                    ASSERT_TRUE(FindOps(f.program, "pd_op.gather").empty());
                    auto slices = FindOps(f.program, "pd_op.slice"), reshapes = FindOps(f.program, "pd_op.reshape");
                    ASSERT_EQ(slices.size(), 1u);
                    ASSERT_EQ(reshapes.size(), 1u);
                    const int64_t start = negative ? 0 : extent - 1;
                    EXPECT_EQ(::pir::IntArrayAttr(slices[0], "starts"), (SpineDims{ start }));
                    EXPECT_EQ(::pir::IntArrayAttr(slices[0], "ends"), (SpineDims{ start + 1 }));
                    EXPECT_EQ(::pir::IntArrayAttr(slices[0], "axes"), (SpineDims{ normalized }));
                    EXPECT_EQ(::pir::IntArrayAttr(slices[0], "strides"), (SpineDims{ 1 }));
                    auto sliced_shape        = shape;
                    sliced_shape[normalized] = 1;
                    EXPECT_EQ(::pir::ValueDims(slices[0]->result(0)), sliced_shape);
                    EXPECT_EQ(slices[0]->operand_source(0), f.data);
                    EXPECT_EQ(reshapes[0]->operand_source(0), slices[0]->result(0));
                    EXPECT_EQ(reshapes[0]->result(0).type(), result_type);
                    EXPECT_EQ(::pir::IntArrayAttr(reshapes[0], "shape"), ::pir::ValueDims(f.outputs[0]));
                    EXPECT_EQ(f.outputs[0], f.outputs[1]);
                    EXPECT_EQ(observer->operand_source(0), f.outputs[0]);
                    EXPECT_EQ(observer->operand_source(1), f.outputs[0]);
                    EXPECT_EQ(f.outputs[2], f.data);
                    EXPECT_EQ(f.outputs[3], f.index);
                    EXPECT_EQ(f.constants.data, payload);
                    std::ostringstream before, after;
                    f.program.Print(before);
                    f.Run();
                    f.program.Print(after);
                    EXPECT_EQ(before.str(), after.str());
                }
            }
        }
    }
}

TEST(TileCompilerFrontendGatherTest, ScalarViewReadsInt64WithoutFloatingRounding) {
    const int64_t           selected = (int64_t{ 1 } << 53) + 1;
    ScalarGatherViewFixture f(false, true, 1, selected);
    f.data.set_type(::pir::MakeTensorType(f.ctx, ::pir::Float32Type::get(f.ctx), { 2, selected + 2, 3 }));
    f.Run();
    ASSERT_TRUE(FindOps(f.program, "pd_op.gather").empty());
    const auto slices = FindOps(f.program, "pd_op.slice");
    ASSERT_EQ(slices.size(), 1u);
    EXPECT_EQ(::pir::IntArrayAttr(slices[0], "starts"), (SpineDims{ selected }));
    EXPECT_EQ(::pir::IntArrayAttr(slices[0], "ends"), (SpineDims{ selected + 1 }));
}

TEST(TileCompilerFrontendGatherTest, ScalarViewRefusesUnprovedConstantsAndMetadata) {
    for (const std::string kind :
         { "marker_missing", "vector", "marker_type", "runtime", "missing", "truncated", "extra", "upper", "lower",
           "min_index", "shape", "dtype", "layout", "lod", "offset", "unknown_attr", "axis", "storage" }) {
        SCOPED_TRACE(kind);
        ScalarGatherViewFixture f(false, false, 1, 1);
        auto *                  op = f.gather;
        if (kind == "marker_missing") {
            op->erase_attribute("index_is_scalar");
        }
        if (kind == "vector") {
            op->set_attribute("index_is_scalar", ::pir::BoolAttribute::get(f.ctx, false));
        }
        if (kind == "marker_type") {
            op->set_attribute("index_is_scalar", ::pir::Int64Attribute::get(f.ctx, 1));
        }
        if (kind == "runtime") {
            f.constants.initializers.erase(f.index);
        }
        if (kind == "missing") {
            f.constants.data.erase(f.index);
        }
        if (kind == "truncated") {
            f.constants.data[f.index].resize(7);
        }
        if (kind == "extra") {
            f.constants.data[f.index].resize(9);
        }
        if (kind == "upper" || kind == "lower" || kind == "min_index") {
            const int64_t v = kind == "upper" ? 4 : kind == "lower" ? -5 : std::numeric_limits<int64_t>::min();
            std::memcpy(f.constants.data[f.index].data(), &v, sizeof(v));
        }
        const auto type = op->result(0).type().cast<::pir::DenseTensorType>();
        if (kind == "shape" || kind == "dtype" || kind == "layout" || kind == "lod" || kind == "offset") {
            op->result(0).set_type(::pir::DenseTensorType::get(
                f.ctx, kind == "dtype" ? ::pir::Type(::pir::Float16Type::get(f.ctx)) : type.dtype(),
                kind == "shape" ? ::common::make_ddim({
                                      2, 2
            }) :
                                  type.dims(),
                kind == "layout" ? ::pir::DataLayout::kNHWC : type.data_layout(),
                kind == "lod" ? ::pir::DenseTensorType::LegacyLoD{ { 0, 2 } } : type.lod(),
                kind == "offset" ? 4 : type.offset()));
        }
        if (kind == "unknown_attr") {
            op->set_attribute("precision", ::pir::StrAttribute::get(f.ctx, "int8"));
        }
        if (kind == "axis") {
            op->set_attribute("axis", ::pir::Int64Attribute::get(f.ctx, 3));
        }
        if (kind == "storage") {
            f.index.set_type(::pir::MakeTensorType(f.ctx, ::pir::Int64Type::get(f.ctx), { 2 }));
        }
        std::ostringstream before, after;
        f.program.Print(before);
        f.Run();
        f.program.Print(after);
        EXPECT_EQ(before.str(), after.str());
        EXPECT_EQ(f.outputs[0], op->result(0));
    }
}

TEST(TileCompilerFrontendGatherTest, NativeMultidimensionalIndicesSurviveOptimization) {
    SpineGraphTestBuilder builder("native_nd_gather");
    builder.AddInput("x", { 2, 4, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("indices", { 2, 3 }, ::spacemit::core::dtype::kInt32);
    builder.AddOutput("y", { 2, 2, 3, 3 }, ::spacemit::core::dtype::kFloat32);
    auto & node = builder.AddNode("gather", "Gather", { "x", "indices" }, { "y" });
    node.AddAttribute("axis", -2);
    ASSERT_TRUE(::spacemit::backend::TileCompilerBackend().Support(node));
    auto                       graph = builder.Build();
    const std::vector<int32_t> indices{ -1, 0, -1, 1, 2, 0 };
    std::vector<uint8_t>       bytes(indices.size() * sizeof(int32_t));
    std::memcpy(bytes.data(), indices.data(), bytes.size());
    auto imported = SpineGraphImporter::Import(*graph, {
                                                           { "indices", bytes }
    });
    auto native   = FindOps(*imported.program, "pd_op.gather");
    ASSERT_EQ(native.size(), 1u);
    const auto data = native[0]->operand_source(0), index = native[0]->operand_source(1);
    for (int iteration = 0; iteration < 2; ++iteration) {
        ASSERT_NO_THROW(RunPassesFrontendCommon(imported));
        native = FindOps(*imported.program, "pd_op.gather");
        ASSERT_EQ(native.size(), 1u);
        ASSERT_EQ(native[0]->num_operands(), 2u);
        EXPECT_EQ(native[0]->operand_source(0), data);
        EXPECT_EQ(native[0]->operand_source(1), index);
        EXPECT_EQ(native[0]->attribute<::pir::Int64Attribute>("axis").data(), 1);
        EXPECT_FALSE(native[0]->attribute<::pir::BoolAttribute>("index_is_scalar").data());
        ASSERT_NE(imported.quantization_context.Find(index), nullptr);
        EXPECT_EQ(*imported.quantization_context.Find(index), bytes);
        EXPECT_EQ(::pir::ValueDims(imported.outputs[0]), (SpineDims{ 2, 2, 3, 3 }));
        for (const char * name : { "pd_op.slice", "pd_op.squeeze", "pd_op.concat", "pd_op.reshape" }) {
            EXPECT_TRUE(FindOps(*imported.program, name).empty());
        }
    }
    bytes.resize(2 * sizeof(int32_t));
    EXPECT_THROW(SpineGraphImporter::Import(*graph,
                                            {
                                                { "indices", bytes }
    }),
                 std::invalid_argument);
}

TEST(TileCompilerFrontendGatherTest, BuilderAndInferenceShareLogicalIndexContract) {
    auto * ctx = ::pir::IrContext::Instance();
    ::paddle::dialect::RegisterOperatorDialect();
    for (const auto & [storage, scalar] : std::vector<std::pair<SpineDims, bool>>{
             { {},       false },
             { { 1 },    true  },
             { { 1 },    false },
             { { 2, 3 }, false }
    }) {
        ::pir::Program program(ctx);
        ::pir::Builder builder(ctx, program.block());
        const auto     data =
            program.block()->AddArg(::pir::MakeTensorType(ctx, ::pir::Float32Type::get(ctx), { 2, 4, 3 }));
        const auto index = program.block()->AddArg(::pir::MakeTensorType(ctx, ::pir::Int64Type::get(ctx), storage));
        SpineDims  expected{ 2 };
        if (!scalar) {
            expected.insert(expected.end(), storage.begin(), storage.end());
        }
        expected.push_back(3);
        const auto gather = builder.Build<::paddle::dialect::GatherOp>(
            data, index,
            ::pir::AttributeMap{
                { "axis",            ::pir::Int64Attribute::get(ctx, -2)     },
                { "index_is_scalar", ::pir::BoolAttribute::get(ctx,  scalar) }
        });
        ASSERT_EQ(gather.num_operands(), 2u);
        EXPECT_EQ(::pir::ValueDims(gather.result(0)), expected);
        const auto types =
            ::paddle::dialect::InferMetaForOp("pd_op.gather", gather->operands_source(), gather->attributes());
        ASSERT_EQ(types.size(), 1u);
        EXPECT_EQ(types[0], gather.result(0).type());
        ::pir::InferSymbolicShapeContext symbolic;
        symbolic.Init({});
        ASSERT_TRUE(::paddle::dialect::RunInferSymbolicShape(gather.operation(), &symbolic));
        const auto shape = symbolic.GetShapeOrDataForValue(gather.result(0)).shape();
        ASSERT_EQ(shape.size(), expected.size());
        for (size_t axis = 0; axis < shape.size(); ++axis) {
            EXPECT_EQ(shape[axis].dyn_cast<int64_t>(), expected[axis]);
        }
        // Positional static axis and default marker must not create an axis tensor.
        const auto ordinary = builder.Build<::paddle::dialect::GatherOp>(data, index, int64_t{ -2 });
        EXPECT_EQ(ordinary.num_operands(), 2u);
        EXPECT_EQ(ordinary->attribute<::pir::Int64Attribute>("axis").data(), -2);
        EXPECT_FALSE(ordinary->attribute<::pir::BoolAttribute>("index_is_scalar").data());
        EXPECT_TRUE(FindOps(program, "pd_op.full").empty());
        SpineDims ordinary_shape{ 2 };
        ordinary_shape.insert(ordinary_shape.end(), storage.begin(), storage.end());
        ordinary_shape.push_back(3);
        EXPECT_EQ(::pir::ValueDims(ordinary.result(0)), ordinary_shape);
        const auto default_axis = builder.Build<::paddle::dialect::GatherOp>(data, index);
        EXPECT_EQ(default_axis.num_operands(), 2u);
        EXPECT_EQ(default_axis->attribute<::pir::Int64Attribute>("axis").data(), 0);
        auto default_shape = storage;
        default_shape.insert(default_shape.end(), { 4, 3 });
        EXPECT_EQ(::pir::ValueDims(default_axis.result(0)), default_shape);
    }
    for (const std::string invalid : { "marker_type", "scalar_storage", "axis_type", "axis_range" }) {
        SCOPED_TRACE(invalid);
        ::pir::Program program(ctx);
        ::pir::Builder builder(ctx, program.block());
        const auto     data =
            program.block()->AddArg(::pir::MakeTensorType(ctx, ::pir::Float32Type::get(ctx), { 2, 4, 3 }));
        const auto          index = program.block()->AddArg(::pir::MakeTensorType(
            ctx, ::pir::Int64Type::get(ctx), invalid == "scalar_storage" ? SpineDims{ 2 } : SpineDims{ 1 }));
        ::pir::AttributeMap attrs{
            { "axis",            ::pir::Int64Attribute::get(ctx, invalid == "axis_range" ? 3 : 1) },
            { "index_is_scalar", ::pir::BoolAttribute::get(ctx,  true)                            }
        };
        if (invalid == "marker_type") {
            attrs["index_is_scalar"] = ::pir::Int64Attribute::get(ctx, 1);
        }
        if (invalid == "axis_type") {
            attrs["axis"] = ::pir::BoolAttribute::get(ctx, true);
        }
        EXPECT_THROW(builder.Build<::paddle::dialect::GatherOp>(data, index, attrs), std::invalid_argument);
        EXPECT_THROW(::paddle::dialect::InferMetaForOp("pd_op.gather", { data, index }, attrs), std::invalid_argument);
        auto * raw =
            ::pir::Operation::Create({ data, index }, attrs, { data.type() }, ctx->GetRegisteredOpInfo("pd_op.gather"));
        program.block()->push_back(raw);
        ::pir::InferSymbolicShapeContext symbolic;
        symbolic.Init({});
        EXPECT_THROW(::paddle::dialect::RunInferSymbolicShape(raw, &symbolic), std::invalid_argument);
    }
}

TEST(TileCompilerFrontendGatherTest, Stage2PreservesNativeGatherLogicalRank) {
    for (bool scalar : { true, false }) {
        SpineGraphTestBuilder builder("native_gather_stage_boundary");
        builder.AddInput("x", { 2, 4, 3 }, ::spacemit::core::dtype::kFloat32);
        builder.AddInitializer("indices", scalar ? SpineDims{} : SpineDims{ 1 }, ::spacemit::core::dtype::kInt64);
        builder.AddOutput("y", scalar ? SpineDims{ 2, 3 } : SpineDims{ 2, 1, 3 }, ::spacemit::core::dtype::kFloat32);
        builder.AddNode("gather", "Gather", { "x", "indices" }, { "y" }).AddAttribute("axis", 1);
        auto                 graph = builder.Build();
        const int64_t        index = -1;
        std::vector<uint8_t> bytes(sizeof(index));
        std::memcpy(bytes.data(), &index, sizeof(index));
        auto imported = SpineGraphImporter::Import(*graph, {
                                                               { "indices", bytes }
        });
        ASSERT_EQ(FindOps(*imported.program, "pd_op.gather").size(), 1u);
        EXPECT_NO_THROW(::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {}));
        const auto gathers = FindOps(*imported.program, "pd_op.gather");
        ASSERT_EQ(gathers.size(), 1u);
        const auto type = gathers.front()->result(0).type().cast<::pir::DenseTensorType>();
        EXPECT_EQ(type.dims().size(), scalar ? 2 : 3);
    }
}

TEST(TileCompilerFrontendGatherTest, Stage2RejectsForgedResultGeometryBeforeMutation) {
    for (const std::string kind : { "dtype", "shape" }) {
        SpineGraphTestBuilder builder("forged_gather_result");
        builder.AddInput("x", { 2, 4, 3 }, ::spacemit::core::dtype::kFloat32);
        builder.AddInitializer("indices", { 1 }, ::spacemit::core::dtype::kInt64);
        builder.AddOutput("y", { 2, 1, 3 }, ::spacemit::core::dtype::kFloat32);
        builder.AddNode("gather", "Gather", { "x", "indices" }, { "y" }).AddAttribute("axis", 1);
        auto                 graph = builder.Build();
        const int64_t        index = 1;
        std::vector<uint8_t> bytes(sizeof(index));
        std::memcpy(bytes.data(), &index, sizeof(index));
        auto   imported = SpineGraphImporter::Import(*graph, {
                                                               { "indices", bytes }
        });
        auto * gather   = FindOps(*imported.program, "pd_op.gather").front();
        auto * ctx      = ::pir::IrContext::Instance();
        gather->result(0).set_type(::pir::MakeTensorType(
            ctx,
            kind == "dtype" ? ::pir::Type(::pir::Float16Type::get(ctx)) : ::pir::Type(::pir::Float32Type::get(ctx)),
            kind == "shape" ? SpineDims{ 2, 1, 2 } : SpineDims{ 2, 1, 3 }));
        std::ostringstream before, after;
        imported.program->Print(before);
        EXPECT_ANY_THROW(::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {}));
        imported.program->Print(after);
        EXPECT_EQ(before.str(), after.str());
    }
}

TEST(TileCompilerLogicalShapeTest, UnusedArgumentsNeedNoComputeShapeButLiveArgumentsRemainStrict) {
    namespace geometry = ::cinn::hlir::framework;
    auto * ctx         = ::pir::IrContext::Instance();
    ::paddle::dialect::RegisterOperatorDialect();
    for (bool keyword : { false, true }) {
        ::pir::Program program(ctx);
        auto *         block = program.block();
        const auto     type  = [&](SpineDims dims) {
            return ::pir::MakeTensorType(ctx, ::pir::Float32Type::get(ctx), dims);
        };
        const auto empty = keyword ? block->AddKwarg("unused_roi", type({ 0 })) : block->AddArg(type({ 0 }));
        const auto live  = keyword ? block->AddKwarg("input", type({ 2, 3 })) : block->AddArg(type({ 2, 3 }));
        auto *     consumer =
            ::pir::Operation::Create({ live }, {}, { type({ 2, 3 }) }, ctx->GetRegisteredOpInfo("pd_op.relu"));
        block->push_back(consumer);
        ASSERT_NO_THROW(geometry::VerifyLogicalShapes(program));
        const auto shapes = geometry::ReadLogicalShapes(program);
        EXPECT_EQ(shapes.count(empty), 0U);
        EXPECT_EQ(shapes.at(live), (std::vector<int64_t>{ 2, 3 }));
        EXPECT_ANY_THROW(geometry::ReadLogicalShape(empty));

        // External bindings may retain an empty optional initializer, but a
        // real operand still needs a positive logical compute domain.
        consumer->operand(0).set_source(empty);
        EXPECT_ANY_THROW(geometry::VerifyLogicalShapes(program));
    }
}

TEST(TileCompilerLogicalShapeTest, GroupingAndCloneKeepLogicalTypes) {
    namespace framework = ::cinn::hlir::framework;
    auto graph          = BuildConvSwishResidual(ModelPrecision::kF16, 80, 32, false);
    auto imported       = SpineGraphImporter::Import(*graph);
    RunPassesFrontendCommon(imported);
    framework::TileCompilerOption option;
    option.num_threads = 4;
    option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
    framework::RunPassesTargetSpecialization(imported, option);
    std::unordered_map<::pir::Value, ::pir::Type> original_types;
    for (const auto & op : *imported.program->block()) {
        for (auto result : op.results()) {
            original_types.emplace(result, result.type());
        }
    }
    const auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
    ::cinn::dialect::ir::RunGroupCluster(imported.program.get(), imported.outputs, option.target, 4, roles);
    bool bounded_read = false;
    for (const auto & [value, type] : original_types) {
        EXPECT_EQ(value.type(), type);
    }
    for (auto & op : *imported.program->block()) {
        if (auto dispatch = op.dyn_cast<::paddle::dialect::ParallelDispatchOp>()) {
            for (auto & member : *dispatch.body()) {
                if (auto extract = member.dyn_cast<::paddle::dialect::ExtractTensorOp>()) {
                    EXPECT_EQ(extract.result(0).type(), extract.operand_source(0).type());
                    bounded_read |= extract.sizes() != framework::ReadLogicalShape(extract.result(0));
                }
            }
        }
    }
    EXPECT_TRUE(bounded_read) << "the fixture must distinguish logical extents from a worker's read demand";
    ::pir::IrMapping mapping;
    // CopyToBlock requires explicit mappings for the imported positional ports.
    ::pir::Program   cloned(imported.program->module_op().ir_context());
    for (auto argument : imported.program->block()->args()) {
        mapping.Add(argument, cloned.block()->AddArg(argument.type()));
    }
    imported.program->CopyToBlock(mapping, cloned.block());
    for (const auto & [value, type] : original_types) {
        const auto copy = mapping.Lookup(value);
        EXPECT_EQ(copy.type(), type);
        EXPECT_EQ(framework::ReadLogicalShape(copy), framework::ReadLogicalShape(value));
        EXPECT_FALSE(copy.defining_op()->HasAttribute("spine.logical_result_shapes"));
    }
    const auto buffers = framework::RunSpineBufferization(*imported.program, imported.inputs, imported.initializers,
                                                          imported.outputs, roles);
    const framework::SpineValueNames    names(buffers, *imported.program);
    framework::SpineGroupLoweringDriver driver(option.target, 4);
    driver.SetAxisRoleMap(roles);
    const auto lowered     = driver.Run(imported.program.get(), buffers, names);
    bool       has_scratch = false;
    for (const auto & group : lowered.groups) {
        has_scratch |= group.local_scratch_bytes > 0;
        EXPECT_LT(group.local_scratch_bytes, 80U * 80U * 32U * 2U)
            << "full logical result dimensions must never inflate tile scratch";
    }
    EXPECT_TRUE(has_scratch);
}

TEST(TileCompilerLogicalShapeTest, RetiredSemanticAttributesFailBeforeRewrites) {
    for (const char * key : { "spine.logical_result_shapes", "spine.reshape_result_roles" }) {
        for (bool stage2 : { false, true }) {
            SpineGraphTestBuilder builder("legacy_shape_semantics");
            builder.AddInput("x", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
            builder.AddOutput("y", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
            builder.AddNode("relu", "Relu", { "x" }, { "y" });
            auto   graph    = builder.Build();
            auto   imported = SpineGraphImporter::Import(*graph);
            auto * op       = imported.outputs[0].defining_op();
            op->set_attribute(key, ::pir::ArrayAttribute::get(op->ir_context(), {}));
            std::ostringstream before, after;
            imported.program->Print(before);
            if (stage2) {
                EXPECT_ANY_THROW(::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {}));
            } else {
                EXPECT_ANY_THROW(RunPassesFrontendCommon(imported));
            }
            imported.program->Print(after);
            EXPECT_EQ(before.str(), after.str());
            if (std::string(key) == "spine.logical_result_shapes") {
                EXPECT_ANY_THROW(::cinn::hlir::framework::ReadLogicalShape(op->result(0)));
            } else {
                EXPECT_ANY_THROW(::paddle::dialect::GetReshapeResultRoles(op));
            }
        }
    }
}

TEST(TileCompilerLogicalShapeTest, ExtractPreservesScalarRankAndShapeTensorData) {
    auto * ctx = ::pir::IrContext::Instance();
    ::paddle::dialect::RegisterOperatorDialect();
    for (bool scalar : { false, true }) {
        ::pir::Program program(ctx);
        ::pir::Builder builder(ctx, program.block());
        const auto     source = program.block()->AddArg(
            ::pir::MakeTensorType(ctx, ::pir::Int64Type::get(ctx), scalar ? SpineDims{} : SpineDims{ 2 }));
        const auto iter    = program.block()->AddArg(::pir::MakeTensorType(ctx, ::pir::Int64Type::get(ctx), { 1 }));
        auto       extract = builder.Build<::paddle::dialect::ExtractTensorOp>(
            source, iter, scalar ? SpineDims{} : SpineDims{ 1 }, scalar ? SpineDims{} : SpineDims{ 0 });
        ::pir::InferSymbolicShapeContext context;
        context.Init({});
        const std::vector<symbol::DimExpr> shape =
            scalar ? std::vector<symbol::DimExpr>{} : std::vector<symbol::DimExpr>{ 2 };
        const std::vector<symbol::DimExpr> data =
            scalar ? std::vector<symbol::DimExpr>{ 7 } : std::vector<symbol::DimExpr>{ symbol::DimExpr{ "S0" }, 7 };
        context.SetShapeOrDataForValue(source, symbol::TensorShapeOrDataDimExprs(shape, data));
        ASSERT_TRUE(extract.InferSymbolicShape(&context));
        EXPECT_EQ(extract.result(0).type(), source.type());
        EXPECT_EQ(context.GetShapeOrDataForValue(extract.result(0)), context.GetShapeOrDataForValue(source));
        EXPECT_EQ(::cinn::hlir::framework::ReadLogicalShape(extract.result(0)), scalar ? SpineDims{} : SpineDims{ 2 });
        auto reshape = builder.Build<::paddle::dialect::ReshapeOp>(source, scalar ? SpineDims{} : SpineDims{ 2 });
        EXPECT_FALSE(reshape->HasAttribute("result_axis_roles"))
            << "an omitted role declaration must stay absent even for rank zero";
        reshape->set_attribute("result_axis_roles", ::pir::ArrayAttribute::get(ctx, {}));
        if (scalar) {
            EXPECT_TRUE(::paddle::dialect::GetReshapeResultRoles(reshape.operation())->empty());
        } else {
            EXPECT_ANY_THROW(::paddle::dialect::GetReshapeResultRoles(reshape.operation()));
        }
    }
}

// Raw PIR isolates admission and SSA preservation from shape inference.
struct PoolCanonicalizationFixture {
    SpineGraphImportResult imported;
    ::pir::Operation *     pool;
    ::pir::Value           x;

    explicit PoolCanonicalizationFixture(const std::string & kind = "avg", bool nchw = false) {
        auto * ctx = ::pir::IrContext::Instance();
        ::paddle::dialect::RegisterOperatorDialect();
        imported.program = std::make_unique<::pir::Program>(ctx);
        const auto type  = [&](const SpineDims & dims) {
            return ::pir::MakeTensorType(ctx, ::pir::Float32Type::get(ctx), dims);
        };
        x = imported.program->block()->AddArg(
            type(nchw ? std::vector<int64_t>{ 2, 5, 3, 4 } : std::vector<int64_t>{ 2, 3, 4, 5 }));
        pool = ::pir::Operation::Create(
            {
                x, { },
                 { },
                 { },
                 { },
                 { }
        },
            { { "data_format", ::pir::StrAttribute::get(ctx, nchw ? "NCHW" : "NHWC") },
              { "precision", ::pir::StrAttribute::get(ctx, "float") },
              { "padding_algorithm", ::pir::StrAttribute::get(ctx, "NOTSET") } },
            { type(nchw ? std::vector<int64_t>{ 2, 5, 1, 1 } : std::vector<int64_t>{ 2, 1, 1, 5 }) },
            ctx->GetRegisteredOpInfo(kind == "avg" ? "pd_op.pool2d_avg" : "pd_op.pool2d_max"));
        imported.program->block()->push_back(pool);
        imported.inputs  = { x };
        imported.outputs = { pool->result(0) };
        SetArray("kernel_size", { 3, 4 });
        SetArray("strides", { 3, 4 });
        SetArray("paddings", { 0, 0, 0, 0 });
        SetArray("dilations", { 1, 1 });
        SetInt("ceil_mode", 0);
        if (kind == "avg") {
            SetInt("count_include_pad", 0);
        }
    }

    void SetArray(const std::string & key, const std::vector<int64_t> & values) {
        auto *                        ctx = pool->ir_context();
        std::vector<::pir::Attribute> attrs;
        for (auto v : values) {
            attrs.push_back(::pir::Int64Attribute::get(ctx, v));
        }
        pool->set_attribute(key, ::pir::ArrayAttribute::get(ctx, attrs));
    }

    void SetInt(const std::string & key, int64_t value) {
        pool->set_attribute(key, ::pir::Int64Attribute::get(pool->ir_context(), value));
    }

    void Run() {
        RunPassesFrontendStructure(imported.program.get(), imported.outputs, &imported.quantization_context,
                                   &imported.initializers, &imported.inputs);
        pool = imported.outputs.at(0).defining_op();
    }

    bool Global() const {
        return pool->name() == "pd_op.poolnd_global_avg" || pool->name() == "pd_op.poolnd_global_max";
    }
};

TEST(TileCompilerFrontendPoolCanonicalizationTest, ExactDomainRedirectsUsesAndPreservesMetadata) {
    for (const std::string kind : { "avg", "max" }) {
        for (bool nchw : { false, true }) {
            SCOPED_TRACE(kind + (nchw ? " NCHW" : " NHWC"));
            PoolCanonicalizationFixture f(kind, nchw);
            auto                        output     = f.imported.outputs[0];
            const auto                  type       = output.type();
            const auto                  format     = f.pool->attribute("data_format");
            int                         provenance = 0;
            output.set_property(::pir::kSourceNodeProperty, { &provenance, [](void *) {
                                                             } });
            auto * consumer = ::pir::Operation::Create({ output }, {}, { type },
                                                       f.pool->ir_context()->GetRegisteredOpInfo("pd_op.exp"));
            f.imported.program->block()->push_back(consumer);
            f.imported.outputs.push_back(consumer->result(0));
            f.Run();
            ASSERT_TRUE(f.Global());
            EXPECT_EQ(f.pool->name(), kind == "avg" ? "pd_op.poolnd_global_avg" : "pd_op.poolnd_global_max");
            EXPECT_NE(f.imported.outputs[0], output);
            EXPECT_EQ(consumer->operand_source(0), f.imported.outputs[0]);
            EXPECT_EQ(f.imported.outputs[1], consumer->result(0));
            EXPECT_EQ(f.pool->operand_source(0), f.x);
            EXPECT_EQ(f.imported.outputs[0].type(), type);
            EXPECT_EQ(f.imported.outputs[0].property(::pir::kSourceNodeProperty), &provenance);
            EXPECT_EQ(f.pool->attribute("data_format"), format);
            EXPECT_EQ(f.pool->attribute("precision").dyn_cast<::pir::StrAttribute>().AsString(), "float");
            EXPECT_FALSE(f.pool->HasAttribute("kernel_size"));
            EXPECT_FALSE(f.pool->HasAttribute("pool_type"));
            EXPECT_FALSE(f.pool->HasAttribute("global_pooling"));
            const auto global_output = f.imported.outputs[0];
            f.Run();
            EXPECT_TRUE(f.Global());
            EXPECT_EQ(f.imported.outputs[0], global_output);
        }
    }
}

TEST(TileCompilerFrontendPoolCanonicalizationTest, ImportedPoolKeepsReservedEncodingSlots) {
    for (const std::string kind : { "AveragePool", "MaxPool" }) {
        SpineGraphTestBuilder builder("imported_full_domain_pool");
        builder.AddInput("x", { 1, 13, 13, 7 }, ::spacemit::core::dtype::kFloat16);
        builder.AddOutput("y", { 1, 1, 1, 7 }, ::spacemit::core::dtype::kFloat16);
        auto & node = builder.AddNode("pool", kind, { "x" }, { "y" });
        node.AddAttribute("kernel_shape", std::vector<int64_t>{ 13, 13 });
        node.AddAttribute("strides", std::vector<int64_t>{ 13, 13 });
        auto graph    = builder.Build();
        auto imported = SpineGraphImporter::Import(*graph);
        auto pools    = FindOps(*imported.program, kind == "AveragePool" ? "pd_op.pool2d_avg" : "pd_op.pool2d_max");
        ASSERT_EQ(pools.size(), 1U);
        auto * pool = pools[0];
        ASSERT_EQ(pool->num_operands(), 6U);
        const auto output   = imported.outputs[0];
        const auto operands = pool->operands_source();
        for (uint32_t i = 1; i < 6; ++i) {
            ASSERT_FALSE(operands[i]);
        }
        RunPassesFrontendCommon(imported);
        auto * global = imported.outputs[0].defining_op();
        ASSERT_NE(global, nullptr);
        EXPECT_EQ(global->name(), kind == "AveragePool" ? "pd_op.poolnd_global_avg" : "pd_op.poolnd_global_max");
        EXPECT_NE(imported.outputs[0], output);
        ASSERT_EQ(global->num_operands(), 5U);
        EXPECT_EQ(global->operand_source(0), operands[0]);
        for (uint32_t i = 1; i < 5; ++i) {
            EXPECT_FALSE(global->operand_source(i));
        }
    }
}

TEST(TileCompilerFrontendPoolCanonicalizationTest, GlobalCoverageProofOnlyNeedsConcreteSpatialAxes) {
    for (bool nchw : { false, true }) {
        for (const std::string kind : { "max", "avg" }) {
            PoolCanonicalizationFixture fixture(kind, nchw);
            auto *                      context = fixture.pool->ir_context();
            const auto                  type    = [&](const SpineDims & shape) {
                return ::pir::MakeTensorType(context, ::pir::Float32Type::get(context), shape);
            };
            fixture.x.set_type(type(nchw ? SpineDims{ -1, -1, 3, 4 } : SpineDims{ -1, 3, 4, -1 }));
            fixture.pool->result(0).set_type(type(nchw ? SpineDims{ -1, -1, 1, 1 } : SpineDims{ -1, 1, 1, -1 }));
            fixture.Run();
            EXPECT_TRUE(fixture.Global());
        }
    }
}

TEST(TileCompilerFrontendPoolCanonicalizationTest, EmptyWindowCountsAgreeBetweenMetaAndSymbolicRules) {
    for (const std::string kind : { "max", "avg" }) {
        for (bool nchw : { false, true }) {
            for (int64_t height : { 1, 2, 3, 4 }) {
                for (int64_t dilation : { 1, 2 }) {
                    for (int64_t ceil : { 0, 1 }) {
                        SCOPED_TRACE(kind + "/" + std::to_string(nchw) + "/" + std::to_string(height) + "/" +
                                     std::to_string(dilation) + "/" + std::to_string(ceil));
                        PoolCanonicalizationFixture fixture(kind, nchw);
                        auto *                      ctx = fixture.pool->ir_context();
                        fixture.x.set_type(
                            ::pir::MakeTensorType(ctx, ::pir::Float32Type::get(ctx),
                                                  nchw ? SpineDims{ 1, 2, height, 5 } : SpineDims{ 1, height, 5, 2 }));
                        fixture.SetArray("kernel_size", { 3, 3 });
                        fixture.SetArray("strides", { 2, 2 });
                        fixture.SetArray("dilations", { dilation, dilation });
                        fixture.SetInt("ceil_mode", ceil);
                        const auto types = ::paddle::dialect::InferMetaForOp(
                            fixture.pool->name(), fixture.pool->operands_source(), fixture.pool->attributes());
                        ASSERT_EQ(types.size(), 1u);
                        const auto expected = ::common::vectorize(types[0].dyn_cast<::pir::DenseTensorType>().dims());
                        const auto expected_height = std::max<int64_t>(
                            0, 1 + static_cast<int64_t>(ceil ? std::ceil(double(height - (2 * dilation + 1)) / 2) :
                                                               std::floor(double(height - (2 * dilation + 1)) / 2)));
                        EXPECT_EQ(expected[nchw ? 2 : 1], expected_height);
                        ::pir::InferSymbolicShapeContext semantic;
                        semantic.Init({});
                        ASSERT_TRUE(::paddle::dialect::RunInferSymbolicShape(fixture.pool, &semantic));
                        const auto semantic_shape = semantic.GetShapeOrDataForValue(fixture.pool->result(0)).shape();
                        ::pir::Builder                   builder(ctx, fixture.imported.program->block());
                        ::pir::InferSymbolicShapeContext specialized;
                        specialized.Init({});
                        ::pir::Value output;
                        if (kind == "avg") {
                            auto pool = builder.Build<::paddle::dialect::Pool2DAvgOp>(
                                fixture.x, ::pir::Value{}, expected, 8, 32, SpineDims{ 3, 3 }, SpineDims{ 2, 2 },
                                SpineDims{ 0, 0, 0, 0 }, nchw ? "NCHW" : "NHWC", SpineDims{ dilation, dilation }, 0,
                                ceil);
                            ASSERT_TRUE(pool.InferSymbolicShape(&specialized));
                            output = pool.result(0);
                        } else {
                            auto pool = builder.Build<::paddle::dialect::Pool2DMaxOp>(
                                fixture.x, ::pir::Value{}, expected, 8, 32, SpineDims{ 3, 3 }, SpineDims{ 2, 2 },
                                SpineDims{ 0, 0, 0, 0 }, nchw ? "NCHW" : "NHWC", SpineDims{ dilation, dilation }, ceil);
                            ASSERT_TRUE(pool.InferSymbolicShape(&specialized));
                            output = pool.result(0);
                        }
                        const auto algorithm_shape = specialized.GetShapeOrDataForValue(output).shape();
                        for (size_t axis = 0; axis < expected.size(); ++axis) {
                            EXPECT_EQ(semantic_shape[axis].dyn_cast<int64_t>(), expected[axis]);
                            EXPECT_EQ(algorithm_shape[axis].dyn_cast<int64_t>(), expected[axis]);
                        }
                    }
                }
            }
        }
    }
}

TEST(TileCompilerFrontendPoolCanonicalizationTest, PaddingRequiresTheSameAverageDivisor) {
    for (int include_pad : { -1, 0, 1 }) {
        PoolCanonicalizationFixture f;
        f.SetArray("kernel_size", { 5, 7 });
        f.SetArray("paddings", { 1, 2, 1, 1 });
        if (include_pad >= 0) {
            f.SetInt("count_include_pad", include_pad);
        }
        f.Run();
        EXPECT_EQ(f.Global(), include_pad != 1) << "ONNX's omitted include-pad defaults to zero";
    }
    // Trailing padding outside the only window does not enter its divisor.
    PoolCanonicalizationFixture f;
    f.SetInt("count_include_pad", 1);
    f.SetArray("paddings", { 0, 0, 1, 2 });
    f.Run();
    EXPECT_TRUE(f.Global());
}

TEST(TileCompilerFrontendPoolCanonicalizationTest, RejectsUnprovenGeometryAndMalformedContracts) {
    using Fixture = PoolCanonicalizationFixture;
    const std::vector<std::pair<std::string, std::function<void(Fixture &)>>> cases{
        { "multiple windows despite declared 1x1",
         [](Fixture & f) {
              f.SetArray("kernel_size", { 2, 4 });
              f.SetArray("strides", { 1, 4 });
          } },
        { "partial coverage",
         [](Fixture & f) {
              f.SetArray("kernel_size", { 2, 4 });
          } },
        { "negative numerator truncation",
         [](Fixture & f) {
              f.SetArray("kernel_size", { 4, 4 });
          } },
        { "ceil",
         [](Fixture & f) {
              f.SetInt("ceil_mode", 1);
          } },
        { "dilation",
         [](Fixture & f) {
              f.SetArray("dilations", { 2, 1 });
          } },
        { "zero stride",
         [](Fixture & f) {
              f.SetArray("strides", { 0, 1 });
          } },
        { "zero kernel",
         [](Fixture & f) {
              f.SetArray("kernel_size", { 0, 4 });
          } },
        { "negative pad",
         [](Fixture & f) {
              f.SetArray("paddings", { -1, 0, 0, 0 });
          } },
        { "wrong length",
         [](Fixture & f) {
              f.SetArray("paddings", { 0, 0 });
          } },
        { "missing kernel",
         [](Fixture & f) {
              f.pool->erase_attribute("kernel_size");
          } },
        { "array type",
         [](Fixture & f) {
              f.SetInt("strides", 1);
          } },
        { "element type",
         [](Fixture & f) {
              f.pool->set_attribute(
                  "strides", ::pir::ArrayAttribute::get(f.pool->ir_context(),
                                                        { ::pir::BoolAttribute::get(f.pool->ir_context(), true),
                                                          ::pir::Int64Attribute::get(f.pool->ir_context(), 4) }));
          } },
        { "scalar type",
         [](Fixture & f) {
              f.pool->set_attribute("ceil_mode", ::pir::BoolAttribute::get(f.pool->ir_context(), false));
          } },
        { "invalid divisor",
         [](Fixture & f) {
              f.SetInt("count_include_pad", 2);
          } },
        { "auto padding",
         [](Fixture & f) {
              f.pool->set_attribute("padding_algorithm", ::pir::StrAttribute::get(f.pool->ir_context(), "SAME_UPPER"));
          } },
        { "auto pad type",
         [](Fixture & f) {
              f.SetInt("padding_algorithm", 0);
          } },
        { "VALID with pads",
         [](Fixture & f) {
              f.pool->set_attribute("padding_algorithm", ::pir::StrAttribute::get(f.pool->ir_context(), "VALID"));
              f.SetArray("paddings", { 0, 0, 1, 1 });
          } },
        { "unknown layout",
         [](Fixture & f) {
              f.pool->set_attribute("data_format", ::pir::StrAttribute::get(f.pool->ir_context(), "CHWN"));
          } },
        { "dynamic input",
         [](Fixture & f) {
              f.x.set_type(::pir::MakeTensorType(f.pool->ir_context(), ::pir::Float32Type::get(f.pool->ir_context()),
                                                 { 2, -1, 4, 5 }));
          } },
        { "changed channels",
         [](Fixture & f) {
              f.pool->result(0).set_type(::pir::MakeTensorType(
                  f.pool->ir_context(), ::pir::Float32Type::get(f.pool->ir_context()), { 2, 1, 1, 6 }));
          } },
        { "nonunit output",
         [](Fixture & f) {
              f.pool->result(0).set_type(::pir::MakeTensorType(
                  f.pool->ir_context(), ::pir::Float32Type::get(f.pool->ir_context()), { 2, 2, 1, 5 }));
          } },
        { "overflow",
         [](Fixture & f) {
              f.SetArray("paddings", { std::numeric_limits<int64_t>::max(), 0, 0, 0 });
          } },
        { "bound encoding slots",
         [](Fixture & f) {
              auto * old = f.pool;
              f.pool     = ::pir::Operation::Create({ f.x, {}, f.x, {}, {}, {} }, old->attributes(),
                                                    { old->result(0).type() }, old->info(), 0, {}, false);
              f.imported.program->block()->push_back(f.pool);
              f.imported.outputs = { f.pool->result(0) };
              old->Erase();
          } },
        { "max indices",
         [](Fixture & f) {
              auto * old   = f.pool;
              auto   attrs = old->attributes();
              f.pool       = ::pir::Operation::Create(
                  { f.x, {}, {}, {}, {}, {} }, attrs, { old->result(0).type(), old->result(0).type() },
                  old->ir_context()->GetRegisteredOpInfo("pd_op.pool2d_max"), 0, {}, false);
              f.imported.program->block()->push_back(f.pool);
              f.imported.outputs = { f.pool->result(0), f.pool->result(1) };
              old->Erase();
          } }
    };
    for (const auto & item : cases) {
        SCOPED_TRACE(item.first);
        Fixture f;
        item.second(f);
        const auto         attrs = f.pool->attributes();
        ::pir::PassManager pm(f.pool->ir_context());
        pm.AddPass(::pir::CreatePoolGlobalCanonicalizePass());
        pm.Run(f.imported.program.get());
        EXPECT_EQ(f.pool->attributes(), attrs);
        EXPECT_FALSE(f.Global());
    }
}

TEST(TileCompilerFrontendPoolCanonicalizationTest, CanonicalizesBeforeQdqBindingAndRemainsIdempotent) {
    PoolCanonicalizationFixture f;
    auto *                      ctx       = f.pool->ir_context();
    auto *                      block     = f.imported.program->block();
    const auto                  real_type = f.x.type();
    f.x.set_type(::pir::MakeTensorType(ctx, ::pir::Int8Type::get(ctx), { 2, 3, 4, 5 }));
    const auto scale = f.imported.quantization_context.RegisterF32(block, &f.imported.initializers, { 1 }, { 0.125f });
    const auto zp    = block->AddArg(::pir::MakeTensorType(ctx, ::pir::Int8Type::get(ctx), { 1 }));
    f.imported.initializers.push_back(zp);
    f.imported.quantization_context.initializers.insert(zp);
    f.imported.quantization_context.data[zp] = { 3 };
    const ::pir::AttributeMap attrs{
        { "quantize_type", ::pir::StrAttribute::get(ctx, "pertensor") }
    };
    auto * dq = ::pir::Operation::Create({ f.x, scale, zp }, attrs, { real_type },
                                         ctx->GetRegisteredOpInfo("pd_op.dequantize_linear"));
    block->insert(block->begin(), dq);
    f.pool->operand(0).set_source(dq->result(0));
    auto * q = ::pir::Operation::Create({ f.pool->result(0), scale, zp }, attrs,
                                        { ::pir::MakeTensorType(ctx, ::pir::Int8Type::get(ctx), { 2, 1, 1, 5 }) },
                                        ctx->GetRegisteredOpInfo("pd_op.quantize_linear"));
    block->push_back(q);
    f.imported.outputs = { q->result(0) };
    const auto data    = f.imported.quantization_context.data;
    for (int iteration = 0; iteration < 2; ++iteration) {
        RunPassesFrontendCommon(f.imported);
        auto pools = FindOps(*f.imported.program, "pd_op.poolnd_global_avg");
        ASSERT_EQ(pools.size(), 1U);
        f.pool = pools[0];
        EXPECT_TRUE(f.Global());
        ASSERT_EQ(f.pool->num_operands(), 5U);
        EXPECT_EQ(f.pool->attribute("precision").dyn_cast<::pir::StrAttribute>().AsString(), "int8");
        EXPECT_EQ(f.pool->operand_source(0), f.x);
        EXPECT_EQ(f.pool->operand_source(1), scale);
        EXPECT_EQ(f.pool->operand_source(2), zp);
        EXPECT_EQ(f.pool->operand_source(3), scale);
        EXPECT_EQ(f.pool->operand_source(4), zp);
        EXPECT_EQ(f.imported.outputs[0], f.pool->result(0));
        EXPECT_EQ(f.imported.quantization_context.data, data);
    }
}

TEST(TileCompilerFrontendPoolCanonicalizationTest, CinnConversionUsesTheSameConcreteContract) {
    auto * ctx = ::pir::IrContext::Instance();
    ctx->GetOrRegisterDialect<::cinn::dialect::OperatorDialect>();

    struct Rewriter : ::pir::PatternRewriter {
        explicit Rewriter(::pir::IrContext * ctx) : PatternRewriter(ctx) {}
    };

    for (bool global : { false, true }) {
        for (const std::string kind : { "avg", "max" }) {
            PoolCanonicalizationFixture f(kind);
            auto                        attrs = f.pool->attributes();
            attrs["stride_size"]              = attrs.at("strides");
            attrs["padding_size"]             = attrs.at("paddings");
            attrs["pooling_type"]             = ::pir::StrAttribute::get(ctx, kind);
            attrs["global_pooling"]           = ::pir::BoolAttribute::get(ctx, global);
            attrs["exclusive"]                = ::pir::BoolAttribute::get(ctx, false);
            attrs["ceil_mode"]                = ::pir::BoolAttribute::get(ctx, true);
            attrs["adaptive"]                 = ::pir::BoolAttribute::get(ctx, false);
            attrs.erase("strides");
            attrs.erase("paddings");
            auto * cinn_pool = ::pir::Operation::Create({ f.x }, attrs, { f.pool->result(0).type() },
                                                        ctx->GetRegisteredOpInfo("cinn_op.pool2d"));
            f.imported.program->block()->push_back(cinn_pool);
            ::pir::IrMapping mapping;
            mapping.Add(f.x, f.x);
            Rewriter rewriter(ctx);
            rewriter.set_insertion_point(f.imported.program->block(), f.imported.program->block()->end());
            auto * converted = ::cinn::dialect::details::RewriteCinnOpToPdOp(cinn_pool, mapping, rewriter);
            EXPECT_EQ(converted->name(), std::string(global ? "pd_op.poolnd_global_" : "pd_op.pool2d_") + kind);
            EXPECT_EQ(mapping.Lookup(cinn_pool->result(0)), converted->result(0));
            EXPECT_EQ(converted->result(0).type(), cinn_pool->result(0).type());
            ASSERT_EQ(converted->num_operands(), global ? 5u : 6u);
            EXPECT_EQ(converted->operand_source(0), f.x);
            for (uint32_t slot = 1; slot < converted->num_operands(); ++slot) {
                EXPECT_FALSE(converted->operand_source(slot));
            }
            EXPECT_FALSE(converted->HasAttribute("pooling_type"));
            EXPECT_FALSE(converted->HasAttribute("global_pooling"));
            EXPECT_FALSE(converted->HasAttribute("mb"));
            EXPECT_FALSE(converted->HasAttribute("nb"));
            if (!global) {
                EXPECT_EQ(::pir::IntArrayAttr(converted, "kernel_size"), (SpineDims{ 3, 4 }));
                EXPECT_EQ(::pir::IntArrayAttr(converted, "strides"), (SpineDims{ 3, 4 }));
                EXPECT_EQ(::pir::IntArrayAttr(converted, "paddings"), (SpineDims{ 0, 0, 0, 0 }));
                EXPECT_EQ(::pir::IntAttr(converted, "ceil_mode"), 1);
                if (kind == "avg") {
                    EXPECT_EQ(::pir::IntAttr(converted, "count_include_pad"), 1);
                }
            }
        }
    }
}

TEST(TileCompilerFrontendPoolCanonicalizationTest, PreparationPreservesTypeAndIsIdempotent) {
    for (bool global : { false, true }) {
        for (const std::string kind : { "avg", "max" }) {
            PoolCanonicalizationFixture f(kind);
            if (global) {
                f.Run();
            }
            const auto name = f.pool->name();
            const auto type = f.pool->result(0).type();
            const auto run  = [&] {
                ::pir::PassManager pm(f.pool->ir_context());
                auto pass = ::cinn::dialect::ir::CreateOpSpecializationPass(::cinn::common::MakeSpacemiTTarget());
                pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &f.imported.outputs);
                pm.AddPass(std::move(pass));
                pm.Run(f.imported.program.get());
                f.pool = f.imported.outputs[0].defining_op();
            };
            run();
            EXPECT_EQ(f.pool->name(), name);
            EXPECT_EQ(f.pool->result(0).type(), type);
            ASSERT_EQ(f.pool->num_operands(), global ? 5u : 6u);
            EXPECT_GT(::pir::IntAttr(f.pool, "nb"), 0);
            EXPECT_EQ(f.pool->HasAttribute("mb"), !global);
            if (!global) {
                EXPECT_TRUE(f.pool->operand_source(1));
            }
            const auto         output   = f.pool->result(0);
            const auto         operands = f.pool->operands_source();
            std::ostringstream first;
            f.imported.program->Print(first);
            run();
            std::ostringstream second;
            f.imported.program->Print(second);
            EXPECT_EQ(second.str(), first.str());
            EXPECT_EQ(f.imported.outputs[0], output);
            EXPECT_EQ(f.pool->operands_source(), operands);
        }
    }
}

TEST(TileCompilerFrontendPoolCanonicalizationTest, PreparationRejectsPartialScheduling) {
    for (const std::string mode : { "mb_only", "nb_only", "zero_nb", "global_mb" }) {
        SCOPED_TRACE(mode);
        PoolCanonicalizationFixture f;
        if (mode == "global_mb") {
            f.Run();
        }
        if (mode != "nb_only") {
            f.SetInt("mb", 8);
        }
        if (mode != "mb_only") {
            f.SetInt("nb", mode == "zero_nb" ? 0 : 32);
        }
        ::pir::PassManager pm(f.pool->ir_context());
        pm.AddPass(::cinn::dialect::ir::CreateOpSpecializationPass(::cinn::common::MakeSpacemiTTarget()));
        try {
            pm.Run(f.imported.program.get());
            FAIL() << "Pool with incomplete scheduling must be rejected";
        } catch (const std::exception & error) {
            EXPECT_NE(std::string(error.what()).find("Pool has incomplete or invalid scheduling attributes"),
                      std::string::npos);
        }
    }
}

struct ConcatSliceFixture {
    SpineGraphImportResult imported;
    ::pir::IrContext *     ctx = ::pir::IrContext::Instance();
    ::pir::Value           source, inner, outer, slice;
    SpineDims              source_shape;

    ::pir::Type Type(const SpineDims & dims) const {
        return ::pir::MakeTensorType(ctx, ::pir::Float32Type::get(ctx), dims);
    }

    ::pir::Attribute Array(const SpineDims & values) const {
        std::vector<::pir::Attribute> attrs;
        for (auto value : values) {
            attrs.push_back(::pir::Int64Attribute::get(ctx, value));
        }
        return ::pir::ArrayAttribute::get(ctx, attrs);
    }

    ::pir::Value Append(const std::string &               name,
                        const std::vector<::pir::Value> & inputs,
                        const SpineDims &                 shape,
                        const ::pir::AttributeMap &       attrs = {}) {
        auto * op = ::pir::Operation::Create(inputs, attrs, { Type(shape) }, ctx->GetRegisteredOpInfo(name));
        imported.program->block()->push_back(op);
        return op->result(0);
    }

    explicit ConcatSliceFixture(bool nonfirst = true, bool negative_axis = false, bool rank_five = false) {
        ::paddle::dialect::RegisterOperatorDialect();
        imported.program = std::make_unique<::pir::Program>(ctx);
        auto * block     = imported.program->block();
        source_shape     = rank_five ? SpineDims{ 2, 3, 5, 2, 1 } : SpineDims{ 2, 3, 5 };
        source           = block->AddArg(Type(source_shape));
        auto pad_shape   = source_shape;
        pad_shape[1]     = 2;
        auto pad         = block->AddArg(Type(pad_shape));
        auto inner_shape = source_shape;
        inner_shape[1] += pad_shape[1];
        const int64_t rank = source_shape.size();
        inner              = Append("pd_op.concat",
                       nonfirst ?
                                        std::vector<::pir::Value>{
                               pad, source
        } :
                                        std::vector<::pir::Value>{ source, pad },
                                    inner_shape, { { "axis", ::pir::Int64Attribute::get(ctx, negative_axis ? 1 - rank : 1) } });
        pad_shape          = inner_shape;
        pad_shape[2]       = 4;
        pad                = block->AddArg(Type(pad_shape));
        auto outer_shape   = inner_shape;
        outer_shape[2] += pad_shape[2];
        outer = Append("pd_op.concat",
                       nonfirst ?
                           std::vector<::pir::Value>{
                               pad, inner
        } :
                           std::vector<::pir::Value>{ inner, pad },
                       outer_shape, { { "axis", ::pir::Int64Attribute::get(ctx, negative_axis ? 2 - rank : 2) } });
        const SpineDims starts{ nonfirst ? 2 : 0, nonfirst ? 4 : 0 };
        slice            = Append("pd_op.slice",
                                  {
                           outer
        },
                                  source_shape,
                                  { { "axes", Array({ negative_axis ? 1 - rank : 1, negative_axis ? 2 - rank : 2 }) },
                                    { "starts", Array(starts) },
                                    { "ends", Array({ starts[0] + 3, starts[1] + 5 }) },
                                    { "strides", Array({ 1, 1 }) } });
        imported.inputs  = block->args();
        imported.outputs = { slice };
    }

    void Run() {
        auto pass = ::pir::CreateConcatSliceEliminationPass();
        pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
        ::pir::PassManager manager(ctx);
        manager.AddPass(std::move(pass));
        manager.Run(imported.program.get());
    }
};

TEST(TileCompilerFrontendConcatSliceTest, RecoversWholeOperandAcrossNestedAxes) {
    for (bool nonfirst : { false, true }) {
        for (bool negative_axis : { false, true }) {
            ConcatSliceFixture f(nonfirst, negative_axis, true);
            for (int iteration = 0; iteration < 2; ++iteration) {
                f.Run();
                ASSERT_EQ(f.imported.outputs[0], f.source);
                EXPECT_EQ(f.imported.outputs[0].type(), f.Type(f.source_shape));
                EXPECT_TRUE(FindOps(*f.imported.program, "pd_op.slice").empty());
            }
        }
    }
    ConcatSliceFixture f;
    auto *             block = f.imported.program->block();
    const auto         a = block->AddArg(f.Type({ 1, 3, 5 })), b = block->AddArg(f.Type({ 1, 3, 5 }));
    const auto         selected = f.Append("pd_op.concat",
                                           {
                                       a, b
    },
                                           f.source_shape, { { "axis", ::pir::Int64Attribute::get(f.ctx, 0) } });
    selected.defining_op()->MoveTo(block, *f.inner.defining_op());
    f.inner.defining_op()->operand(1).set_source(selected);
    f.Run();
    EXPECT_EQ(f.imported.outputs[0], selected) << "a complete intermediate Concat is already a valid replacement";
}

TEST(TileCompilerFrontendConcatSliceTest, FrontendPipelineRemovesDeadConcatChain) {
    ConcatSliceFixture f;
    // Neither padding input is constant: this is a coordinate identity.
    ASSERT_TRUE(f.imported.initializers.empty());
    RunPassesFrontendCommon(f.imported);
    EXPECT_EQ(f.imported.outputs[0], f.source);
    EXPECT_TRUE(FindOps(*f.imported.program, "pd_op.slice").empty());
    EXPECT_TRUE(FindOps(*f.imported.program, "pd_op.concat").empty());
    EXPECT_TRUE(FindOps(*f.imported.program, "pd_op.copy").empty());
}

TEST(TileCompilerFrontendConcatSliceTest, KeepsSharedAndExportedConcatWhileReplacingSliceOutputs) {
    ConcatSliceFixture f;
    const auto         observer = f.Append("pd_op.relu", { f.outer }, ::pir::ValueDims(f.outer));
    const auto         consumer = f.Append("pd_op.relu", { f.slice }, f.source_shape);
    f.imported.outputs          = { f.slice, f.outer, observer, consumer };
    f.Run();
    EXPECT_EQ(f.imported.outputs[0], f.source);
    EXPECT_EQ(f.imported.outputs[1], f.outer);
    EXPECT_EQ(observer.defining_op()->operand_source(0), f.outer);
    EXPECT_EQ(consumer.defining_op()->operand_source(0), f.source);
    EXPECT_EQ(FindOps(*f.imported.program, "pd_op.concat").size(), 2u);
    EXPECT_TRUE(FindOps(*f.imported.program, "pd_op.slice").empty());
}

TEST(TileCompilerFrontendConcatSliceTest, RejectsPartialCrossingAndUnprovedMetadata) {
    const std::vector<std::string> cases{ "partial",         "crossing",
                                          "stride",          "negative_bound",
                                          "oversized_bound", "duplicate_axis",
                                          "bad_axis",        "missing_array",
                                          "wrong_array",     "wrong_element",
                                          "array_lengths",   "slice_shape",
                                          "concat_shape",    "dtype",
                                          "layout",          "offset",
                                          "dynamic",         "zero",
                                          "axis_overflow",   "concat_axis_type",
                                          "extra_operand",   "unsupported_attr",
                                          "unselected_shape" };
    for (const auto & kind : cases) {
        SCOPED_TRACE(kind);
        ConcatSliceFixture f;
        auto *             slice = f.slice.defining_op();
        auto *             inner = f.inner.defining_op();
        auto *             outer = f.outer.defining_op();
        if (kind == "partial") {
            slice->set_attribute("starts", f.Array({ 3, 4 }));
            f.slice.set_type(f.Type({ 2, 2, 5 }));
        }
        if (kind == "crossing") {
            slice->set_attribute("starts", f.Array({ 1, 4 }));
            slice->set_attribute("ends", f.Array({ 4, 9 }));
        }
        if (kind == "stride") {
            slice->set_attribute("strides", f.Array({ 2, 1 }));
            f.slice.set_type(f.Type({ 2, 2, 5 }));
        }
        if (kind == "negative_bound") {
            slice->set_attribute("starts", f.Array({ -1, 4 }));
            slice->set_attribute("ends", f.Array({ 2, 9 }));
        }
        if (kind == "oversized_bound") {
            slice->set_attribute("starts", f.Array({ 2, 5 }));
            slice->set_attribute("ends", f.Array({ 5, 10 }));
        }
        if (kind == "duplicate_axis") {
            slice->operand(0).set_source(f.inner);
            slice->set_attribute("axes", f.Array({ 1, 1 }));
            slice->set_attribute("starts", f.Array({ 2, 2 }));
            slice->set_attribute("ends", f.Array({ 5, 5 }));
        }
        if (kind == "bad_axis") {
            slice->set_attribute("axes", f.Array({ 1, 3 }));
        }
        if (kind == "missing_array") {
            slice->erase_attribute("strides");
        }
        if (kind == "wrong_array") {
            slice->set_attribute("starts", ::pir::Int64Attribute::get(f.ctx, 2));
        }
        if (kind == "wrong_element") {
            slice->set_attribute("starts", ::pir::ArrayAttribute::get(f.ctx, { ::pir::FloatAttribute::get(f.ctx, 2),
                                                                               ::pir::Int64Attribute::get(f.ctx, 4) }));
        }
        if (kind == "array_lengths") {
            slice->set_attribute("ends", f.Array({ 5 }));
        }
        if (kind == "slice_shape") {
            f.slice.set_type(f.Type({ 2, 3, 4 }));
        }
        if (kind == "concat_shape") {
            f.outer.set_type(f.Type({ 2, 5, 10 }));
        }
        if (kind == "dtype") {
            f.source.set_type(::pir::MakeTensorType(f.ctx, ::pir::Float16Type::get(f.ctx), f.source_shape));
        }
        if (kind == "layout" || kind == "offset") {
            f.source.set_type(::pir::DenseTensorType::get(
                f.ctx, ::pir::Float32Type::get(f.ctx), ::common::make_ddim(f.source_shape),
                kind == "layout" ? ::common::DataLayout::kNHWC : ::common::DataLayout::kNCHW, {},
                kind == "offset" ? 1 : 0));
        }
        if (kind == "dynamic" || kind == "zero") {
            f.source.set_type(f.Type({ 2, kind == "dynamic" ? -1 : 0, 5 }));
        }
        if (kind == "concat_axis_type") {
            inner->set_attribute("axis", ::pir::BoolAttribute::get(f.ctx, true));
        }
        if (kind == "extra_operand") {
            auto extra         = f.Append("pd_op.slice", { f.outer, f.source }, f.source_shape, slice->attributes());
            f.imported.outputs = { extra };
            slice->Erase();
        }
        if (kind == "unsupported_attr") {
            slice->set_attribute("decrease_axis", f.Array({ 0 }));
        }
        if (kind == "unselected_shape") {
            outer->operand_source(0).set_type(f.Type({ 2, 6, 4 }));
        }
        if (kind == "axis_overflow") {
            // Each operand product fits int64; only Concat's axis sum overflows.
            f.source.set_type(f.Type({ 1 }));
            inner->operand_source(0).set_type(f.Type({ INT64_MAX }));
            f.inner.set_type(f.Type({ 2 }));
            outer->operand_source(0).set_type(f.Type({ 1 }));
            f.outer.set_type(f.Type({ 3 }));
            f.slice.set_type(f.Type({ 1 }));
            inner->set_attribute("axis", ::pir::Int64Attribute::get(f.ctx, 0));
            outer->set_attribute("axis", ::pir::Int64Attribute::get(f.ctx, 0));
            slice->set_attribute("axes", f.Array({ 0 }));
            slice->set_attribute("starts", f.Array({ 2 }));
            slice->set_attribute("ends", f.Array({ 3 }));
            slice->set_attribute("strides", f.Array({ 1 }));
        }
        std::ostringstream before, after;
        f.imported.program->Print(before);
        const auto outputs = f.imported.outputs;
        ASSERT_NO_THROW(f.Run());
        f.imported.program->Print(after);
        EXPECT_EQ(before.str(), after.str());
        EXPECT_EQ(f.imported.outputs, outputs);
    }
}

// A small native core keeps the mask SSA and ordered FP16 Add boundaries visible.
struct MaskedAttentionFixture {
    SpineGraphImportResult imported;
    ::pir::Value           q, k, v, mask, shift, score, first_add, expanded, probability;
    ::pir::Operation *     last_add = nullptr;
    ::pir::IrContext *     ctx      = ::pir::IrContext::Instance();

    ::pir::Type Type(const SpineDims & dims) const {
        return ::pir::MakeTensorType(ctx, ::pir::Float16Type::get(ctx), dims);
    }

    ::pir::AttributeMap Shape(const SpineDims & dims) const {
        std::vector<::pir::Attribute> values;
        for (auto d : dims) {
            values.push_back(::pir::Int64Attribute::get(ctx, d));
        }
        return {
            { "shape", ::pir::ArrayAttribute::get(ctx, values) }
        };
    }

    ::pir::Value Append(const std::string &               name,
                        const std::vector<::pir::Value> & inputs,
                        const SpineDims &                 dims,
                        const ::pir::AttributeMap &       attrs = {}) {
        auto * op = ::pir::Operation::Create(inputs, attrs, { Type(dims) }, ctx->GetRegisteredOpInfo(name));
        imported.program->block()->push_back(op);
        return op->result(0);
    }

    explicit MaskedAttentionFixture(bool twice = false, bool trans_b = true, bool swapped = false) {
        ::paddle::dialect::RegisterOperatorDialect();
        imported.program = std::make_unique<::pir::Program>(ctx);
        auto * block     = imported.program->block();
        q                = block->AddArg(Type({ 2, 3, 5, 7 }));
        k                = block->AddArg(Type({ 2, 3, 5, 7 }));
        v                = block->AddArg(Type({ 2, 3, 5, 11 }));
        mask             = block->AddArg(Type({ 1, 3, 5, 5 }));
        imported.inputs  = { q, k, v, mask };
        auto key         = k;
        if (!trans_b) {
            key = Append(
                "pd_op.transpose",
                {
                    k
            },
                { 2, 3, 7, 5 },
                { { "perm", ::pir::ArrayAttribute::get(
                                ctx, { ::pir::Int64Attribute::get(ctx, 0), ::pir::Int64Attribute::get(ctx, 1),
                                       ::pir::Int64Attribute::get(ctx, 3), ::pir::Int64Attribute::get(ctx, 2) }) } });
        }
        score = Append("pd_op.matmul",
                       {
                           q, key, { },
                             { }
        },
                       { 2, 3, 5, 5 }, { { "transB", ::pir::BoolAttribute::get(ctx, trans_b) } });
        const ::pir::AttributeMap add_attrs{
            { "precision", ::pir::StrAttribute::get(ctx, "float") }
        };
        first_add    = Append("pd_op.add",
                           swapped ? std::vector<::pir::Value>{ mask, score, {}, {} } :
                                        std::vector<::pir::Value>{ score, mask, {}, {} },
                              { 2, 3, 5, 5 }, add_attrs);
        auto current = first_add;
        last_add     = first_add.defining_op();
        if (twice) {
            expanded = Append("pd_op.reshape", { current }, { 1, 2, 3, 5, 5 }, Shape({ 1, 2, 3, 5, 5 }));
            shift    = block->AddArg(Type({ 1, 2, 1, 5, 5 }));
            imported.inputs.push_back(shift);
            current  = Append("pd_op.add", { shift, expanded, {}, {} }, { 1, 2, 3, 5, 5 }, add_attrs);
            last_add = current.defining_op();
            current  = Append("pd_op.reshape", { current }, { 2, 3, 5, 5 }, Shape({ 2, 3, 5, 5 }));
        }
        probability      = Append("pd_op.softmax",
                                  {
                                 current
        },
                                  { 2, 3, 5, 5 }, { { "axis", ::pir::Int64Attribute::get(ctx, -1) } });
        imported.outputs = { Append("pd_op.matmul", { probability, v, {}, {} }, { 2, 3, 5, 11 }) };
    }

    ::pir::Operation * ScaleBefore(::pir::Operation * consumer,
                                   uint32_t           slot,
                                   float              factor,
                                   bool               divide  = false,
                                   bool               swapped = false) {
        const auto scalar = imported.quantization_context.RegisterF16(imported.program->block(), &imported.initializers,
                                                                      { 1 }, { phi::dtype::float16(factor) });
        const auto input  = consumer->operand_source(slot);
        auto *     scale =
            ::pir::CreateOpBefore(consumer, *imported.program->block(), divide ? "pd_op.divide" : "pd_op.multiply",
                                  swapped ?
                                      std::vector<::pir::Value>{
                                          scalar, input, { },
                                            { }
        } :
                                      std::vector<::pir::Value>{ input, scalar, {}, {} },
                                  { { "precision", ::pir::StrAttribute::get(ctx, "float") } }, input.type());
        consumer->operand(slot).set_source(scale->result(0));
        return scale;
    }

    void Fuse() {
        auto pass = ::pir::CreateAttentionFusionPass();
        pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
        pass->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr, &imported.quantization_context);
        ::pir::PassManager manager(ctx);
        manager.AddPass(std::move(pass));
        manager.Run(imported.program.get());
    }
};

TEST(TileCompilerFrontendAttentionTest, MaskedInputScalesUseExactIndependentAttributes) {
    for (bool twice : { false, true }) {
        for (bool trans_b : { false, true }) {
            for (bool native : { false, true }) {
                SCOPED_TRACE(::testing::Message()
                             << "two_masks=" << twice << " transB=" << trans_b << " native=" << native);
                MaskedAttentionFixture f(twice, trans_b);
                const std::string      name       = twice ? "pd_op.swin_attention" : "pd_op.attention";
                auto *                 q_consumer = f.score.defining_op();
                auto *                 k_consumer = trans_b ? q_consumer : q_consumer->operand_source(1).defining_op();
                auto *                 v_consumer = f.imported.outputs[0].defining_op();
                if (native) {
                    f.Fuse();
                    const auto ops = FindOps(*f.imported.program, name);
                    ASSERT_EQ(ops.size(), 1u);
                    q_consumer = k_consumer = v_consumer = ops[0];
                    q_consumer->erase_attribute("q_scale");
                }
                // This is the source model's actual FP16 initializer, not 1/sqrt(32).
                f.ScaleBefore(q_consumer, 0, 0.1767578125f, false, true);
                f.ScaleBefore(k_consumer, native || trans_b ? 1 : 0, -0.75f);
                f.ScaleBefore(v_consumer, native ? 2 : 1, 8.0f, true);
                for (int iteration = 0; iteration < 2; ++iteration) {
                    RunPassesFrontendCommon(f.imported);
                    const auto ops = FindOps(*f.imported.program, name);
                    ASSERT_EQ(ops.size(), 1u);
                    EXPECT_EQ(ops[0]->operand_source(0), f.q);
                    EXPECT_EQ(ops[0]->operand_source(1), f.k);
                    EXPECT_EQ(ops[0]->operand_source(2), f.v);
                    EXPECT_EQ(ops[0]->operand_source(3), f.mask);
                    ASSERT_TRUE(ops[0]->attribute("q_scale"));
                    EXPECT_FLOAT_EQ(ops[0]->attribute<::pir::FloatAttribute>("q_scale").data(), 0.1767578125f);
                    EXPECT_FLOAT_EQ(ops[0]->attribute<::pir::FloatAttribute>("k_scale").data(), -0.75f);
                    EXPECT_FLOAT_EQ(ops[0]->attribute<::pir::FloatAttribute>("v_scale").data(), 0.125f);
                    EXPECT_FLOAT_EQ(ops[0]->attribute<::pir::FloatAttribute>("qk_scale").data(), 1.0f);
                    EXPECT_TRUE(FindOps(*f.imported.program, "pd_op.multiply").empty());
                    EXPECT_TRUE(FindOps(*f.imported.program, "pd_op.divide").empty());
                }
            }
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, MaskedInputScalesRetainUnprovedOrObservedBoundaries) {
    for (bool twice : { false, true }) {
        for (const std::string kind :
             { "runtime", "per_channel", "missing_payload", "bad_payload", "unknown_attr", "nonfloat", "precision_type",
               "extra_operand", "null_input", "unsafe_divisor", "reciprocal_overflow", "side_consumer", "exported" }) {
            SCOPED_TRACE(::testing::Message() << "two_masks=" << twice << " kind=" << kind);
            MaskedAttentionFixture f(twice);
            const bool             divide = kind == "unsafe_divisor" || kind == "reciprocal_overflow";
            auto *                 scale  = f.ScaleBefore(f.score.defining_op(), 0,
                                         kind == "unsafe_divisor"      ? 3.0f :
                                                          kind == "reciprocal_overflow" ? std::ldexp(1.0f, -24) :
                                                                                          0.25f,
                                                          divide);
            auto                   scalar = scale->operand_source(1);
            const auto             scaled = scale->result(0);
            ::pir::Value           observer;
            if (kind == "runtime") {
                f.imported.quantization_context.initializers.erase(scalar);
            }
            if (kind == "per_channel") {
                scalar.set_type(f.Type({ 7 }));
                f.imported.quantization_context.data[scalar].resize(14);
            }
            if (kind == "missing_payload") {
                f.imported.quantization_context.data.erase(scalar);
            }
            if (kind == "bad_payload") {
                f.imported.quantization_context.data[scalar].resize(1);
            }
            if (kind == "unknown_attr") {
                scale->set_attribute("alpha", ::pir::FloatAttribute::get(f.ctx, 2.0f));
            }
            if (kind == "nonfloat") {
                scale->set_attribute("precision", ::pir::StrAttribute::get(f.ctx, "int8"));
            }
            if (kind == "precision_type") {
                scale->set_attribute("precision", ::pir::Int64Attribute::get(f.ctx, 1));
            }
            if (kind == "extra_operand") {
                scale->operand(2).set_source(scalar);
            }
            if (kind == "null_input") {
                scale->operand(1).set_source({});
            }
            if (kind == "side_consumer") {
                observer = f.Append("pd_op.relu", { scaled }, ::pir::ValueDims(scaled));
                f.imported.outputs.push_back(observer);
            }
            if (kind == "exported") {
                f.imported.outputs.push_back(scaled);
            }
            for (int iteration = 0; iteration < 2; ++iteration) {
                f.Fuse();  // Invalid raw arithmetic attrs/payloads must not be repaired first.
                const auto ops = FindOps(*f.imported.program, twice ? "pd_op.swin_attention" : "pd_op.attention");
                ASSERT_EQ(ops.size(), 1u) << "opaque scale must not block core fusion";
                EXPECT_EQ(ops[0]->operand_source(0), scaled);
                EXPECT_FLOAT_EQ(ops[0]->attribute<::pir::FloatAttribute>("q_scale").data(), 1.0f);
                if (observer) {
                    EXPECT_EQ(observer.defining_op()->operand_source(0), scaled);
                }
                if (kind == "exported") {
                    EXPECT_EQ(f.imported.outputs[1], scaled);
                }
            }
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, MaskedInputScalesKeepEarlierRoundingStages) {
    for (bool twice : { false, true }) {
        for (const std::string kind : { "two_stages", "existing_scale", "unit" }) {
            SCOPED_TRACE(::testing::Message() << "two_masks=" << twice << " kind=" << kind);
            MaskedAttentionFixture f(twice);
            f.Fuse();
            const auto ops = FindOps(*f.imported.program, twice ? "pd_op.swin_attention" : "pd_op.attention");
            ASSERT_EQ(ops.size(), 1u);
            auto *     op            = ops[0];
            // K is already canonical: retain the earlier FP16 narrowing explicitly.
            auto *     earlier       = f.ScaleBefore(op, 1, 0.375f);
            auto *     nearest       = f.ScaleBefore(op, 1, kind == "unit" ? 1.0f : 0.25f);
            const auto earlier_value = earlier->result(0), nearest_value = nearest->result(0);
            if (kind == "existing_scale") {
                op->set_attribute("k_scale", ::pir::FloatAttribute::get(f.ctx, 0.5f));
            }
            for (int iteration = 0; iteration < 2; ++iteration) {
                f.Fuse();
                EXPECT_EQ(op->operand_source(1), kind == "two_stages" ? earlier_value : nearest_value);
                EXPECT_FLOAT_EQ(op->attribute<::pir::FloatAttribute>("k_scale").data(), kind == "two_stages" ? 0.25f :
                                                                                        kind == "existing_scale" ?
                                                                                                               0.5f :
                                                                                                               1.0f);
                EXPECT_EQ(FindOps(*f.imported.program, "pd_op.multiply").size(), kind == "two_stages" ? 1u : 2u);
            }
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, MaskedFourDimensionalCoreAcceptsEquivalentKeyLayouts) {
    for (bool trans_b : { false, true }) {
        for (bool swapped : { false, true }) {
            MaskedAttentionFixture f(false, trans_b, swapped);
            for (int iteration = 0; iteration < 2; ++iteration) {
                ASSERT_NO_THROW(RunPassesFrontendCommon(f.imported));
                const auto fused = FindOps(*f.imported.program, "pd_op.attention");
                ASSERT_EQ(fused.size(), 1u);
                ASSERT_EQ(fused[0]->num_operands(), 4u);
                EXPECT_EQ(fused[0]->operands_source(), (std::vector<::pir::Value>{ f.q, f.k, f.v, f.mask }));
                EXPECT_EQ(::pir::ValueDims(fused[0]->result(0)), (SpineDims{ 2, 3, 5, 11 }));
                EXPECT_EQ(fused[0]->attribute<::pir::Int64Attribute>("q_num_heads").data(), 3);
                EXPECT_EQ(f.imported.outputs[0], fused[0]->result(0));
                EXPECT_TRUE(FindOps(*f.imported.program, "pd_op.add").empty());
                EXPECT_TRUE(FindOps(*f.imported.program, "pd_op.softmax").empty());
            }
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, NativeKeyAdaptationPreservesProducerAndSharedOutput) {
    for (bool twice : { false, true }) {
        MaskedAttentionFixture f(twice, false);
        auto *                 transpose = f.score.defining_op()->operand_source(1).defining_op();
        auto                   source    = f.imported.program->block()->AddArg(f.Type({ 2, 5, 3, 7 }));
        f.imported.inputs.push_back(source);
        transpose->operand(0).set_source(source);
        transpose->set_attribute(
            "perm", ::pir::ArrayAttribute::get(
                        f.ctx, { ::pir::Int64Attribute::get(f.ctx, 0), ::pir::Int64Attribute::get(f.ctx, 2),
                                 ::pir::Int64Attribute::get(f.ctx, 3), ::pir::Int64Attribute::get(f.ctx, 1) }));
        const auto shared = transpose->result(0);
        f.imported.outputs.push_back(shared);
        f.Fuse();
        const auto fused = FindOps(*f.imported.program, twice ? "pd_op.swin_attention" : "pd_op.attention");
        ASSERT_EQ(fused.size(), 1u);
        auto * adapted = fused[0]->operand_source(1).defining_op();
        ASSERT_NE(adapted, nullptr);
        EXPECT_EQ(adapted->name(), "pd_op.transpose");
        EXPECT_EQ(adapted->operand_source(0), shared);
        const auto perm = adapted->attribute<::pir::ArrayAttribute>("perm").AsVector();
        ASSERT_EQ(perm.size(), 4u);
        for (size_t axis = 0; axis < perm.size(); ++axis) {
            EXPECT_EQ(perm[axis].dyn_cast<::pir::Int64Attribute>().data(), (std::vector<int64_t>{ 0, 1, 3, 2 })[axis]);
        }
        EXPECT_EQ(::pir::ValueDims(adapted->result(0)), (std::vector<int64_t>{ 2, 3, 5, 7 }));
        EXPECT_EQ(f.imported.outputs.back(), shared);
        EXPECT_EQ(transpose->operand_source(0), source);
        f.Fuse();
        EXPECT_EQ(FindOps(*f.imported.program, twice ? "pd_op.swin_attention" : "pd_op.attention").size(), 1u);
    }
}

TEST(TileCompilerFrontendAttentionTest, OrderedAttentionAndShiftMaskPreserveTwoRoundingStages) {
    MaskedAttentionFixture f(true);
    for (int iteration = 0; iteration < 2; ++iteration) {
        ASSERT_NO_THROW(RunPassesFrontendCommon(f.imported));
        const auto fused = FindOps(*f.imported.program, "pd_op.swin_attention");
        ASSERT_EQ(fused.size(), 1u);
        ASSERT_EQ(fused[0]->num_operands(), 5u);
        EXPECT_EQ(fused[0]->operand_source(3), f.mask);
        const auto shifted = fused[0]->operand_source(4);
        ASSERT_NE(shifted.defining_op(), nullptr);
        EXPECT_EQ(shifted.defining_op()->name(), "pd_op.reshape");
        EXPECT_EQ(shifted.defining_op()->operand_source(0), f.shift);
        EXPECT_EQ(::pir::ValueDims(shifted), (SpineDims{ 2, 1, 5, 5 }));
        EXPECT_EQ(::pir::IntArrayAttr(shifted.defining_op(), "shape"), (SpineDims{ 2, 1, 5, 5 }));
        EXPECT_EQ(::pir::ValueDims(fused[0]->result(0)), (SpineDims{ 2, 3, 5, 11 }));
        EXPECT_TRUE(FindOps(*f.imported.program, "pd_op.add").empty());
        EXPECT_TRUE(FindOps(*f.imported.program, "pd_op.attention").empty());
    }
}

TEST(TileCompilerFrontendAttentionTest, MaskedCoreRetainsObservedOrUnsupportedIntermediates) {
    for (int kind = 0; kind < 8; ++kind) {
        SCOPED_TRACE(kind);
        MaskedAttentionFixture f(true);
        if (kind < 4) {
            f.imported.outputs.push_back(kind == 0 ? f.score :
                                         kind == 1 ? f.first_add :
                                         kind == 2 ? f.expanded :
                                                     f.probability);
        }
        if (kind == 4) {
            f.last_add->set_attribute("alpha", ::pir::FloatAttribute::get(f.ctx, 2.0f));
        }
        if (kind == 5) {
            f.last_add->operand(2).set_source(f.shift);
        }
        if (kind == 6) {
            f.expanded.defining_op()->set_attribute("shape", f.Shape({ 2, 1, 3, 5, 5 }).at("shape"));
        }
        if (kind == 7) {
            // A second consumer is independently observable without exporting
            // the score itself; this exercises HasOneUse rather than outputs.
            f.imported.outputs.push_back(f.Append("pd_op.relu", { f.first_add }, { 2, 3, 5, 5 }));
            ASSERT_FALSE(f.first_add.HasOneUse());
            ASSERT_EQ(std::find(f.imported.outputs.begin(), f.imported.outputs.end(), f.first_add),
                      f.imported.outputs.end());
        }
        f.Fuse();
        EXPECT_TRUE(FindOps(*f.imported.program, "pd_op.attention").empty());
        EXPECT_TRUE(FindOps(*f.imported.program, "pd_op.swin_attention").empty());
        EXPECT_EQ(FindOps(*f.imported.program, "pd_op.softmax").size(), 1u);
    }
}

TEST(TileCompilerFrontendAttentionTest, MaskedContractAgreesAcrossBuilderConcreteAndSymbolicInference) {
    MaskedAttentionFixture    f;
    ::pir::Builder            builder(f.ctx, f.imported.program->block());
    const ::pir::AttributeMap attrs{
        { "q_num_heads", ::pir::Int64Attribute::get(f.ctx, 3) }
    };
    for (bool masked : { false, true }) {
        auto op = masked ? builder.Build<::paddle::dialect::AttentionOp>(f.q, f.k, f.v, f.mask, attrs) :
                           builder.Build<::paddle::dialect::AttentionOp>(f.q, f.k, f.v, attrs);
        EXPECT_EQ(op.num_operands(), masked ? 4u : 3u);
        EXPECT_EQ(op.result(0).type(), f.v.type());
        const auto concrete = ::paddle::dialect::InferMetaForOp("pd_op.attention", op->operands_source(), attrs);
        ASSERT_EQ(concrete.size(), 1u);
        EXPECT_EQ(concrete[0], f.v.type());
        ::pir::InferSymbolicShapeContext symbolic;
        symbolic.Init({});
        ASSERT_TRUE(::paddle::dialect::RunInferSymbolicShape(op.operation(), &symbolic));
        EXPECT_EQ(symbolic.GetShapeOrDataForValue(op.result(0)).shape().back().dyn_cast<int64_t>(), 11);
        if (!masked) {
            EXPECT_NO_THROW(::cinn::hlir::framework::ValidateWholeOperator(*op.operation()));
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, SwinAttentionContractAgreesAcrossInferencePaths) {
    MaskedAttentionFixture    f(true);
    ::pir::Builder            builder(f.ctx, f.imported.program->block());
    const ::pir::AttributeMap attrs{
        { "q_num_heads", ::pir::Int64Attribute::get(f.ctx, 3) }
    };
    for (const SpineDims dims : {
             SpineDims{},
             SpineDims{ 1 },
             SpineDims{ 5, 5 },
             SpineDims{ 2, 1, 5, 5 }
    }) {
        auto       mask = f.imported.program->block()->AddArg(f.Type(dims));
        const auto op   = builder.Build<::paddle::dialect::SwinAttentionOp>(f.q, f.k, f.v, f.mask, mask, attrs);
        ASSERT_EQ(op.num_operands(), 5u);
        EXPECT_EQ(op->operand_source(3), f.mask);
        EXPECT_EQ(op->operand_source(4), mask);
        EXPECT_EQ(op.result(0).type(), f.v.type());
        auto types = ::paddle::dialect::InferMetaForOp("pd_op.swin_attention", op->operands_source(), attrs);
        ASSERT_EQ(types.size(), 1u);
        EXPECT_EQ(types[0], f.v.type());
        ::pir::InferSymbolicShapeContext symbolic;
        symbolic.Init({});
        ASSERT_TRUE(::paddle::dialect::RunInferSymbolicShape(op.operation(), &symbolic));
        const auto shape = symbolic.GetShapeOrDataForValue(op.result(0)).shape();
        ASSERT_EQ(shape.size(), 4u);
        EXPECT_EQ(shape.back().dyn_cast<int64_t>(), 11);
        const auto * spec = ::cinn::hlir::framework::FindOperatorCallSpec("pd_op.swin_attention");
        ASSERT_NE(spec, nullptr);
        EXPECT_STREQ(spec->func_name, "SwinAttentionForward");
        EXPECT_EQ(spec->min_input_count, 5);
        EXPECT_EQ(spec->max_input_count, 5);
    }
}

TEST(TileCompilerFrontendAttentionTest, MaskedContractRejectsInvalidBroadcastDtypeAndOptionalSlots) {
    for (bool swin : { false, true }) {
        for (int kind = 0; kind < 8; ++kind) {
            SCOPED_TRACE(::testing::Message() << "swin=" << swin << " kind=" << kind);
            MaskedAttentionFixture    f;
            ::pir::Builder            builder(f.ctx, f.imported.program->block());
            const std::string         name = swin ? "pd_op.swin_attention" : "pd_op.attention";
            const ::pir::AttributeMap attrs{
                { "q_num_heads", ::pir::Int64Attribute::get(f.ctx, 3) }
            };
            auto invalid = f.mask;
            if (kind < 4) {
                const SpineDims dims = kind == 0 ? SpineDims{ 2, 4, 5, 5 } :
                                       kind == 1 ? SpineDims{ 1, 2, 1, 5, 5 } :
                                       kind == 2 ? SpineDims{ 0, 5 } :
                                                   SpineDims{ 5, 5 };
                invalid              = f.imported.program->block()->AddArg(
                    kind == 3 ? ::pir::MakeTensorType(f.ctx, ::pir::Float32Type::get(f.ctx), dims) : f.Type(dims));
            }
            if (kind == 4) {
                invalid = {};
            }
            if (kind == 5) {
                f.q.set_type(f.Type({ 2, 5, 21 }));
                f.k.set_type(f.q.type());
                f.v.set_type(f.Type({ 2, 5, 33 }));
            }
            auto inputs = swin ? std::vector<::pir::Value>{ f.q, f.k, f.v, f.mask, invalid } :
                                 std::vector<::pir::Value>{ f.q, f.k, f.v, invalid };
            if (kind == 6) {
                inputs.push_back(f.mask);
            }
            if (kind == 7) {
                if (swin) {
                    inputs.erase(inputs.begin() + 3);
                } else {
                    inputs[0] = {};
                }
            }
            EXPECT_THROW(::paddle::dialect::InferMetaForOp(name, inputs, attrs), std::invalid_argument);
            ::pir::OperationArgument argument(f.ctx, name);
            argument.AddInputs(inputs);
            argument.AddAttributes(attrs);
            EXPECT_THROW(::paddle::dialect::AddPdOutputTypes(argument), std::invalid_argument);
            auto * raw = ::pir::Operation::Create(inputs, attrs, { f.v.type() }, f.ctx->GetRegisteredOpInfo(name));
            f.imported.program->block()->push_back(raw);
            ::pir::InferSymbolicShapeContext symbolic;
            symbolic.Init({});
            EXPECT_THROW(::paddle::dialect::RunInferSymbolicShape(raw, &symbolic), std::invalid_argument);
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, MaskedStage2AcceptsValidAndRejectsMalformedBeforeMutation) {
    for (bool twice : { false, true }) {
        for (bool invalid : { false, true }) {
            MaskedAttentionFixture f(twice);
            f.Fuse();
            const auto ops = FindOps(*f.imported.program, twice ? "pd_op.swin_attention" : "pd_op.attention");
            ASSERT_EQ(ops.size(), 1u);
            if (invalid) {
                ops.front()->set_attribute("q_num_heads", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), 0));
                std::ostringstream before, after;
                f.imported.program->Print(before);
                EXPECT_THROW(::cinn::hlir::framework::RunPassesTargetSpecialization(f.imported, {}),
                             std::invalid_argument);
                f.imported.program->Print(after);
                EXPECT_EQ(before.str(), after.str());
            } else {
                EXPECT_NO_THROW(::cinn::hlir::framework::RunPassesTargetSpecialization(f.imported, {}));
            }
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, NativeHeadMergeNamesOnlyProvedRowAndChannelCoordinates) {
    using Role = ::paddle::dialect::AxisRole;
    for (bool twice : { false, true }) {
        for (const std::string kind : { "matrix", "packed", "wrong_perm", "wrong_shape", "plain_source", "conflict" }) {
            SCOPED_TRACE(kind);
            MaskedAttentionFixture f(twice);
            f.Fuse();
            auto source = f.imported.outputs.front();
            if (kind == "plain_source") {
                source = f.imported.program->block()->AddArg(f.Type({ 2, 3, 5, 11 }));
            }
            const SpineDims permutation = kind == "wrong_perm" ? SpineDims{ 0, 2, 3, 1 } : SpineDims{ 0, 2, 1, 3 };
            std::vector<::pir::Attribute> values;
            for (auto d : permutation) {
                values.push_back(::pir::Int64Attribute::get(f.ctx, d));
            }
            auto       transposed = f.Append("pd_op.transpose",
                                             {
                                           source
            },
                                       kind == "wrong_perm" ? SpineDims{ 2, 5, 11, 3 } : SpineDims{ 2, 5, 3, 11 },
                                             { { "perm", ::pir::ArrayAttribute::get(f.ctx, values) } });
            const auto shape      = kind == "packed"      ? SpineDims{ 2, 5, 33 } :
                                    kind == "wrong_shape" ? SpineDims{ 15, 22 } :
                                                            SpineDims{ 10, 33 };
            auto       merged     = f.Append("pd_op.reshape", { transposed }, shape, f.Shape(shape));
            if (kind == "conflict") {
                ::paddle::dialect::SetReshapeResultRoles(merged.defining_op(), { Role::kBatch, Role::kChannel });
            }
            f.imported.outputs.push_back(transposed);
            f.imported.outputs.push_back(merged);
            const auto outputs = f.imported.outputs;
            f.Fuse();
            const auto roles = ::paddle::dialect::GetReshapeResultRoles(merged.defining_op());
            if (kind == "matrix" || kind == "packed") {
                ASSERT_TRUE(roles);
                EXPECT_EQ(*roles,
                          (kind == "matrix" ? std::vector<Role>{ Role::kSpatial, Role::kChannel } :
                                              std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
            } else if (kind == "conflict") {
                ASSERT_TRUE(roles);
                EXPECT_EQ(*roles, (std::vector<Role>{ Role::kBatch, Role::kChannel }));
            } else {
                EXPECT_FALSE(roles);
            }
            std::ostringstream before, after;
            f.imported.program->Print(before);
            f.Fuse();
            f.imported.program->Print(after);
            EXPECT_EQ(before.str(), after.str());
            EXPECT_EQ(f.imported.outputs, outputs);
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, HighRankMaskViewNeedsVerifiedScoreCoordinateRoles) {
    for (const std::string kind : { "shared", "unanchored", "invalid_shape" }) {
        SCOPED_TRACE(kind);
        MaskedAttentionFixture f(true);
        f.Fuse();
        auto * attention = FindOps(*f.imported.program, "pd_op.swin_attention").front();
        auto   mask_view = attention->operand_source(4);
        f.imported.inputs.erase(std::remove(f.imported.inputs.begin(), f.imported.inputs.end(), f.shift),
                                f.imported.inputs.end());
        f.imported.initializers.push_back(f.shift);
        f.imported.outputs.push_back(mask_view);  // Observable mask is still a full, shared parameter.
        if (kind == "unanchored") {
            f.imported.outputs = { mask_view };
            attention->Erase();
        } else if (kind == "invalid_shape") {
            mask_view.set_type(f.Type({ 2, 1, 5, 4 }));
        }
        if (kind == "invalid_shape") {
            EXPECT_ANY_THROW(::cinn::hlir::framework::RunPassesTargetSpecialization(f.imported, {}));
            continue;
        }
        ASSERT_NO_THROW(::cinn::hlir::framework::RunPassesTargetSpecialization(f.imported, {}));
        if (kind == "unanchored") {
            EXPECT_ANY_THROW(::cinn::dialect::ir::RunAxisRoleAnalysis(f.imported.program.get()));
        } else {
            const auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(f.imported.program.get());
            const auto found = roles.find(mask_view.defining_op());
            ASSERT_NE(found, roles.end());
            using Role = ::paddle::dialect::AxisRole;
            EXPECT_EQ(found->second,
                      (std::vector<Role>{ Role::kBatch, Role::kSingleton, Role::kSpatial, Role::kSpatial }));
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, ValueWidthControlsConcreteAndSymbolicOutputShape) {
    for (bool packed : { false, true }) {
        for (int64_t value_depth : { 3, 11 }) {
            SCOPED_TRACE(::testing::Message() << "packed=" << packed << " Dv=" << value_depth);
            auto graph    = BuildAttentionBlock(ModelPrecision::kF32, 2, packed);
            auto imported = SpineGraphImporter::Import(*graph, BuildAttentionInitializerData(ModelPrecision::kF32));
            RunPassesFrontendCommon(imported);
            auto *     attention = FindOps(*imported.program, "pd_op.attention").at(0);
            auto *     ctx       = attention->ir_context();
            const auto v_shape =
                packed ? std::vector<int64_t>{ 2, 19, 3 * value_depth } : std::vector<int64_t>{ 2, 3, 19, value_depth };
            auto v_type = ::pir::MakeTensorType(ctx, ::pir::Float32Type::get(ctx), v_shape);
            attention->operand_source(2).set_type(v_type);
            EXPECT_THROW(::cinn::hlir::framework::ValidateWholeOperator(*attention), std::invalid_argument)
                << "output may not retain the query width";
            attention->result(0).set_type(v_type);
            ASSERT_NO_THROW(::cinn::hlir::framework::ValidateWholeOperator(*attention));
            const auto inferred = ::paddle::dialect::InferMetaForOp("pd_op.attention", attention->operands_source(),
                                                                    attention->attributes());
            ASSERT_EQ(inferred.size(), 1U);
            EXPECT_EQ(inferred[0], v_type);
            ::pir::InferSymbolicShapeContext symbolic;
            symbolic.Init({});
            ASSERT_TRUE(::paddle::dialect::RunInferSymbolicShape(attention, &symbolic));
            const auto shape = symbolic.GetShapeOrDataForValue(attention->result(0)).shape();
            ASSERT_EQ(shape.size(), v_shape.size());
            for (size_t i = 0; i < shape.size(); ++i) {
                EXPECT_EQ(shape[i].dyn_cast<int64_t>(), v_shape[i]);
            }
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, IndependentValueWidthStillRequiresEqualQueryKeyAndSelfAttentionAxes) {
    for (bool packed : { false, true }) {
        auto graph    = BuildAttentionBlock(ModelPrecision::kF32, 2, packed);
        auto imported = SpineGraphImporter::Import(*graph, BuildAttentionInitializerData(ModelPrecision::kF32));
        RunPassesFrontendCommon(imported);
        auto *     attention = FindOps(*imported.program, "pd_op.attention").at(0);
        auto *     ctx       = attention->ir_context();
        const auto q_type    = attention->operand_source(0).type();
        for (int invalid = 0; invalid < 4; ++invalid) {
            SCOPED_TRACE(::testing::Message() << "packed=" << packed << " invalid=" << invalid);
            auto      shape   = ::pir::ValueDims(attention->operand_source(0));
            const int operand = invalid == 0 ? 1 : 2;
            if (invalid == 0) {
                shape.back() += 3;
            } else if (invalid == 1) {
                shape[0] += 1;
            } else if (invalid == 2) {
                shape[packed ? 1 : 2] += 1;
            } else {
                shape[packed ? 2 : 1] += 1;
            }
            attention->operand_source(operand).set_type(
                ::pir::MakeTensorType(ctx, ::pir::Float32Type::get(ctx), shape));
            // Validate inputs directly: an unchanged output type must not mask
            // accidentally relaxed batch/head/sequence admission.
            EXPECT_THROW(::paddle::dialect::InferMetaForOp("pd_op.attention", attention->operands_source(),
                                                           attention->attributes()),
                         std::invalid_argument);
            attention->operand_source(operand).set_type(q_type);
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, IndependentValueWidthFusesPackedAndHeadedTransposedCores) {
    for (bool packed : { false, true }) {
        for (bool folded : { false, true }) {
            SCOPED_TRACE(::testing::Message() << "packed=" << packed << " folded=" << folded);
            auto graph    = BuildAttentionValueWidthBlock(ModelPrecision::kF16, 5, 11, packed);
            auto imported = SpineGraphImporter::Import(
                *graph, BuildAttentionValueWidthInitializerData(ModelPrecision::kF16, 5, 11));
            auto * ctx = imported.program->module_op().ir_context();
            auto * pv  = FindOps(*imported.program, "pd_op.matmul").back();
            if (folded) {
                auto * transpose = pv->operand_source(1).defining_op();
                pv->operand(1).set_source(transpose->operand_source(0));
                pv->set_attribute("transB", ::pir::BoolAttribute::get(ctx, true));
                transpose->Erase();
            }
            if (!packed) {
                imported.outputs.push_back(pv->result(0));
            }
            if (!packed && folded) {
                // Keep a separately encoded output branch while PV is also
                // exported directly; the headed core owns neither observer.
                auto *     block    = imported.program->block();
                auto *     consumer = pv->result(0).use_begin()->owner();
                const auto scale =
                    imported.quantization_context.RegisterF32(block, &imported.initializers, { 1 }, { 0.125f });
                const auto zp = block->AddArg(::pir::MakeTensorType(ctx, ::pir::Int8Type::get(ctx), { 1 }));
                imported.initializers.push_back(zp);
                imported.quantization_context.initializers.insert(zp);
                imported.quantization_context.data[zp] = { 2 };
                const ::pir::AttributeMap attrs{
                    { "quantize_type", ::pir::StrAttribute::get(ctx, "pertensor") }
                };
                const auto q =
                    ::pir::CreateOpBefore(
                        consumer, *block, "pd_op.quantize_linear", { pv->result(0), scale, zp }, attrs,
                        ::pir::MakeTensorType(ctx, ::pir::Int8Type::get(ctx), ::pir::ValueDims(pv->result(0))))
                        ->result(0);
                const auto dq = ::pir::CreateOpBefore(consumer, *block, "pd_op.dequantize_linear", { q, scale, zp },
                                                      attrs, pv->result(0).type())
                                    ->result(0);
                consumer->operand(0).set_source(dq);
            }
            auto pass = ::pir::CreateAttentionFusionPass();
            pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
            pass->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr,
                                                          &imported.quantization_context);
            ::pir::PassManager pm(ctx);
            pm.AddPass(std::move(pass));
            pm.Run(imported.program.get());
            const auto attention = FindOps(*imported.program, "pd_op.attention");
            ASSERT_EQ(attention.size(), 1U);
            EXPECT_EQ(::pir::ValueDims(attention[0]->operand_source(0)),
                      packed ? (std::vector<int64_t>{ 2, 7, 10 }) : (std::vector<int64_t>{ 2, 2, 7, 5 }));
            EXPECT_EQ(::pir::ValueDims(attention[0]->result(0)),
                      packed ? (std::vector<int64_t>{ 2, 7, 22 }) : (std::vector<int64_t>{ 2, 2, 7, 11 }));
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.matmul").empty());
            EXPECT_EQ(FindOps(*imported.program, "pd_op.split").size(), 1U);
            if (!packed) {
                EXPECT_EQ(imported.outputs.back().defining_op()->name(), "pd_op.transpose");
                EXPECT_EQ(::pir::ValueDims(imported.outputs.back()), (std::vector<int64_t>{ 2, 2, 11, 7 }));
                if (folded) {
                    EXPECT_EQ(FindOps(*imported.program, "pd_op.quantize_linear").size(), 1U);
                    EXPECT_EQ(FindOps(*imported.program, "pd_op.dequantize_linear").size(), 1U);
                }
            }
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, ChannelMajorClosureUsesPackedHeadsWithoutTransposes) {
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        for (bool folded : { false, true }) {
            auto graph = BuildAttentionValueWidthBlock(precision, 5, 11, false);
            auto imported =
                SpineGraphImporter::Import(*graph, BuildAttentionValueWidthInitializerData(precision, 5, 11));
            auto * ctx = imported.program->module_op().ir_context();
            if (folded) {
                auto * pv        = FindOps(*imported.program, "pd_op.matmul").back();
                auto * transpose = pv->operand_source(1).defining_op();
                pv->operand(1).set_source(transpose->operand_source(0));
                pv->set_attribute("transB", ::pir::BoolAttribute::get(ctx, true));
                transpose->Erase();
            }
            auto * split = FindOps(*imported.program, "pd_op.split").at(0);
            if (folded) {
                using Role = ::paddle::dialect::AxisRole;
                ::paddle::dialect::SetReshapeResultRoles(
                    split->operand_source(0).defining_op(),
                    { Role::kBatch, Role::kChannel, Role::kChannel, Role::kSpatial });
                // Independent complete V restorations and exported terminals
                // are legal; only observations of intermediate layouts block.
                ::pir::Operation * view = nullptr;
                for (auto use = split->result(2).use_begin(); use != split->result(2).use_end(); ++use) {
                    if (use->owner()->name() == "pd_op.reshape") {
                        view = use->owner();
                    }
                }
                ASSERT_NE(view, nullptr);
                auto * terminal = view->result(0).use_begin()->owner();
                imported.outputs.push_back(terminal->result(0));
                auto * copy_view =
                    ::pir::Operation::Create(view->operands_source(), view->attributes(), { view->result(0).type() },
                                             ctx->GetRegisteredOpInfo("pd_op.reshape"));
                imported.program->block()->push_back(copy_view);
                auto * copy_terminal = ::pir::Operation::Create({ copy_view->result(0) }, terminal->attributes(),
                                                                { terminal->result(0).type() },
                                                                ctx->GetRegisteredOpInfo("pd_op.transpose"));
                imported.program->block()->push_back(copy_terminal);
                imported.outputs.push_back(copy_terminal->result(0));
            }
            auto pass = ::pir::CreateAttentionFusionPass();
            pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
            pass->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr,
                                                          &imported.quantization_context);
            ::pir::PassManager pm(ctx);
            pm.AddPass(std::move(pass));
            pm.Run(imported.program.get());
            const auto attentions = FindOps(*imported.program, "pd_op.attention");
            ASSERT_EQ(attentions.size(), 1U);
            EXPECT_EQ(::pir::ValueDims(attentions[0]->operand_source(0)), (std::vector<int64_t>{ 2, 7, 10 }));
            EXPECT_EQ(::pir::ValueDims(attentions[0]->result(0)), (std::vector<int64_t>{ 2, 7, 22 }));
            EXPECT_EQ(::pir::IntAttr(attentions[0], "q_num_heads"), 2);
            EXPECT_EQ(::pir::IntAttr(attentions[0], "kv_num_heads"), 2);
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.transpose").empty());
            const auto splits = FindOps(*imported.program, "pd_op.split");
            ASSERT_EQ(splits.size(), 1U);
            EXPECT_EQ(::pir::IntAttr(splits[0], "axis"), 3);
            EXPECT_EQ(::pir::ValueDims(splits[0]->operand_source(0)), (std::vector<int64_t>{ 2, 7, 2, 21 }));
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, QuantizedChannelMajorClosurePreservesEveryExternalBoundary) {
    auto graph = BuildAttentionValueWidthBlock(ModelPrecision::kQdqInt8, 5, 11, false, 2, 3);
    auto imported =
        SpineGraphImporter::Import(*graph, BuildAttentionValueWidthInitializerData(ModelPrecision::kQdqInt8, 5, 11));
    auto *     ctx          = imported.program->module_op().ir_context();
    auto *     pv           = FindOps(*imported.program, "pd_op.matmul").back();
    auto *     value_dq     = pv->operand_source(0).defining_op();
    auto *     shared_q     = value_dq->operand_source(0).defining_op();
    const auto shared_scale = shared_q->operand_source(1), shared_zp = shared_q->operand_source(2);
    // A scalar producer after Split must still dominate its moved V multiply.
    auto *     block = imported.program->block();
    auto       scalar =
        ::pir::CreateOpBefore(pv, *block, "pd_op.dequantize_linear",
                              { shared_zp, value_dq->operand_source(1), value_dq->operand_source(2) },
                              value_dq->attributes(), ::pir::MakeTensorType(ctx, ::pir::Float32Type::get(ctx), { 1 }))
            ->result(0);
    auto scaled = ::pir::CreateOpBefore(pv, *block, "pd_op.multiply", { scalar, pv->operand_source(0) }, {},
                                        pv->operand_source(0).type())
                      ->result(0);
    pv->operand(0).set_source(scaled);
    using Boundary = std::tuple<std::string, ::pir::Value, ::pir::Value, ::pir::Type>;
    std::vector<Boundary> expected;
    for (const char * name : { "pd_op.quantize_linear", "pd_op.dequantize_linear" }) {
        for (auto * op : FindOps(*imported.program, name)) {
            if (imported.quantization_context.Read(op->operand_source(1))[0] != double(0.01f)) {
                expected.emplace_back(name, op->operand_source(1), op->operand_source(2),
                                      ::pir::ValueDtype(op->result(0)));
            }
        }
    }
    for (int iteration = 0; iteration < 2; ++iteration) {
        auto pass = ::pir::CreateAttentionFusionPass();
        pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
        pass->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr, &imported.quantization_context);
        ::pir::PassManager pm(ctx);
        pm.AddPass(std::move(pass));
        pm.Run(imported.program.get());
        const auto attentions = FindOps(*imported.program, "pd_op.attention");
        ASSERT_EQ(attentions.size(), 1U);
        EXPECT_EQ(::pir::ValueDims(attentions[0]->operand_source(0)), (std::vector<int64_t>{ 2, 6, 10 }));
        EXPECT_EQ(::pir::ValueDims(attentions[0]->result(0)), (std::vector<int64_t>{ 2, 6, 22 }));
        EXPECT_EQ(::pir::IntAttr(attentions[0], "kv_num_heads"), 2);
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.transpose").empty());
        auto               remaining     = expected;
        ::pir::Operation * moved_value_q = nullptr;
        for (const char * name : { "pd_op.quantize_linear", "pd_op.dequantize_linear" }) {
            for (auto * op : FindOps(*imported.program, name)) {
                const Boundary boundary{ name, op->operand_source(1), op->operand_source(2),
                                         ::pir::ValueDtype(op->result(0)) };
                auto           found = std::find(remaining.begin(), remaining.end(), boundary);
                ASSERT_NE(found, remaining.end()) << name;
                remaining.erase(found);
                if (op->name() == "pd_op.quantize_linear" && op->operand_source(1) == shared_scale &&
                    op->operand_source(2) == shared_zp) {
                    moved_value_q = op;
                }
            }
        }
        EXPECT_TRUE(remaining.empty());
        ASSERT_NE(moved_value_q, nullptr);
        std::vector<::pir::Value> scales;
        for (auto use = moved_value_q->result(0).use_begin(); use != moved_value_q->result(0).use_end(); ++use) {
            ASSERT_EQ(use->owner()->name(), "pd_op.dequantize_linear");
            scales.push_back(use->owner()->operand_source(1));
        }
        ASSERT_EQ(scales.size(), 2U);
        EXPECT_NE(scales[0], scales[1]);
        std::unordered_map<::pir::Operation *, size_t> order;
        for (auto & op : *imported.program->block()) {
            const auto position = order.size();
            order.emplace(&op, position);
            for (auto operand : op.operands_source()) {
                if (operand && operand.defining_op()) {
                    ASSERT_TRUE(order.count(operand.defining_op()));
                    EXPECT_LT(order.at(operand.defining_op()), position);
                }
            }
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, QuantizedChannelMajorClosureRejectsUnprovedBoundaryUses) {
    for (int invalid = 0; invalid < 8; ++invalid) {
        SCOPED_TRACE(invalid);
        auto graph    = BuildAttentionValueWidthBlock(ModelPrecision::kQdqInt8, 5, 11, false, 2, 3);
        auto imported = SpineGraphImporter::Import(
            *graph, BuildAttentionValueWidthInitializerData(ModelPrecision::kQdqInt8, 5, 11));
        auto *       ctx   = imported.program->module_op().ir_context();
        auto *       pv    = FindOps(*imported.program, "pd_op.matmul").back();
        auto *       dq    = pv->operand_source(0).defining_op();
        auto *       q     = dq->operand_source(0).defining_op();
        auto *       block = imported.program->block();
        ::pir::Value observed;
        if (invalid == 0) {
            observed = q->result(0);  // Shared encoded layouts are externally observable.
        } else if (invalid == 1 || invalid == 2) {
            q->set_attribute("axis", ::pir::Int64Attribute::get(ctx, invalid == 1 ? 3 : -4));
        } else if (invalid == 3) {
            dq->set_attribute("quantize_type", ::pir::StrAttribute::get(ctx, "perchannel"));
        } else if (invalid == 4) {
            const auto runtime_scale = block->AddArg(q->operand_source(1).type());
            q->operand(1).set_source(runtime_scale);
        } else if (invalid == 5) {
            auto * output = pv->result(0).use_begin()->owner();
            output        = output->result(0).use_begin()->owner();
            output        = output->result(0).use_begin()->owner();
            ASSERT_EQ(output->name(), "pd_op.reshape");
            using Role = ::paddle::dialect::AxisRole;
            ::paddle::dialect::SetReshapeResultRoles(output,
                                                     { Role::kBatch, Role::kSpatial, Role::kSpatial, Role::kChannel });
        } else if (invalid == 6) {
            observed = pv->result(0).use_begin()->owner()->result(0);  // Output Q before the restoration.
        } else {
            auto * copy = ::pir::Operation::Create({ q->result(0) }, {}, { q->result(0).type() },
                                                   ctx->GetRegisteredOpInfo("pd_op.copy"));
            block->push_back(copy);  // An unproved consumer cannot join the layout closure.
            imported.outputs.push_back(copy->result(0));
        }
        if (observed) {
            imported.outputs.push_back(observed);
        }
        const auto q_attrs = q->attributes(), dq_attrs = dq->attributes();
        const auto q_params = std::vector<::pir::Value>{ q->operand_source(1), q->operand_source(2) };
        auto       pass     = ::pir::CreateAttentionFusionPass();
        pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
        pass->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr, &imported.quantization_context);
        ::pir::PassManager pm(ctx);
        pm.AddPass(std::move(pass));
        pm.Run(imported.program.get());
        const auto attentions = FindOps(*imported.program, "pd_op.attention");
        ASSERT_EQ(attentions.size(), 1U);
        EXPECT_EQ(::pir::ValueDims(attentions[0]->result(0)), (std::vector<int64_t>{ 2, 2, 6, 11 }));
        EXPECT_FALSE(FindOps(*imported.program, "pd_op.transpose").empty());
        EXPECT_EQ(q->attributes(), q_attrs);
        EXPECT_EQ(dq->attributes(), dq_attrs);
        EXPECT_EQ(q->operand_source(1), q_params[0]);
        EXPECT_EQ(q->operand_source(2), q_params[1]);
        if (observed) {
            EXPECT_EQ(imported.outputs.back(), observed);
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, ChannelMajorClosureRetainsUnprovedAndObservableLayouts) {
    for (int invalid = 0; invalid < 11; ++invalid) {
        SCOPED_TRACE(invalid);
        auto graph = BuildAttentionValueWidthBlock(ModelPrecision::kF16, 5, 11, false);
        auto imported =
            SpineGraphImporter::Import(*graph, BuildAttentionValueWidthInitializerData(ModelPrecision::kF16, 5, 11));
        auto *       ctx   = imported.program->module_op().ir_context();
        auto *       split = FindOps(*imported.program, "pd_op.split").at(0);
        auto *       pv    = FindOps(*imported.program, "pd_op.matmul").back();
        ::pir::Value observed;
        if (invalid < 3) {
            observed = split->result(invalid);
        } else if (invalid == 3) {
            observed = pv->result(0);
        } else if (invalid == 4) {
            observed = FindOps(*imported.program, "pd_op.matmul").front()->operand_source(0);
        } else if (invalid == 5) {
            for (auto use = split->result(2).use_begin(); use != split->result(2).use_end(); ++use) {
                if (use->owner()->name() == "pd_op.reshape") {
                    observed = use->owner()->result(0);
                }
            }
        } else if (invalid == 6) {
            observed = split->operand_source(0).defining_op()->operand_source(0);
        } else if (invalid == 7) {
            split->set_attribute("split", ::pir::ArrayAttribute::get(ctx, { ::pir::Int64Attribute::get(ctx, 4),
                                                                            ::pir::Int64Attribute::get(ctx, 6),
                                                                            ::pir::Int64Attribute::get(ctx, 11) }));
        } else if (invalid == 8) {
            auto * transpose = split->operand_source(0).defining_op()->operand_source(0).defining_op();
            transpose->set_attribute(
                "perm", ::pir::ArrayAttribute::get(
                            ctx, { ::pir::Int64Attribute::get(ctx, 0), ::pir::Int64Attribute::get(ctx, 3),
                                   ::pir::Int64Attribute::get(ctx, 2), ::pir::Int64Attribute::get(ctx, 1) }));
        } else if (invalid == 9) {
            auto * reshape = pv->result(0).use_begin()->owner();
            reshape->set_attribute(
                "shape", ::pir::ArrayAttribute::get(
                             ctx, { ::pir::Int64Attribute::get(ctx, 1), ::pir::Int64Attribute::get(ctx, 44),
                                    ::pir::Int64Attribute::get(ctx, 1), ::pir::Int64Attribute::get(ctx, 7) }));
            reshape->result(0).set_type(::pir::MakeTensorType(ctx, ::pir::Float16Type::get(ctx), { 1, 44, 1, 7 }));
        } else {
            using Role = ::paddle::dialect::AxisRole;
            ::paddle::dialect::SetReshapeResultRoles(split->operand_source(0).defining_op(),
                                                     { Role::kBatch, Role::kBatch, Role::kChannel, Role::kSpatial });
        }
        if (observed) {
            imported.outputs.push_back(observed);
        }
        auto pass = ::pir::CreateAttentionFusionPass();
        pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
        pass->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr, &imported.quantization_context);
        ::pir::PassManager pm(ctx);
        pm.AddPass(std::move(pass));
        pm.Run(imported.program.get());
        const auto attentions = FindOps(*imported.program, "pd_op.attention");
        ASSERT_EQ(attentions.size(), 1U);
        EXPECT_EQ(::pir::ValueDims(attentions[0]->result(0)), (std::vector<int64_t>{ 2, 2, 7, 11 }));
        EXPECT_FALSE(FindOps(*imported.program, "pd_op.transpose").empty());
        if (observed && invalid != 3) {
            EXPECT_EQ(imported.outputs.back(), observed);
        }
        if (invalid == 3) {
            EXPECT_EQ(::pir::ValueDims(imported.outputs.back()), (std::vector<int64_t>{ 2, 2, 11, 7 }));
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, KeyValueHeadCountDefaultsAndExplicitContract) {
    auto graph    = BuildAttentionBlock(ModelPrecision::kF32, 2, true);
    auto imported = SpineGraphImporter::Import(*graph, BuildAttentionInitializerData(ModelPrecision::kF32));
    RunPassesFrontendCommon(imported);
    auto * attention = FindOps(*imported.program, "pd_op.attention").at(0);
    auto * ctx       = attention->ir_context();
    EXPECT_NO_THROW(::cinn::hlir::framework::ValidateWholeOperator(*attention));
    attention->set_attribute("kv_num_heads", attention->attribute("q_num_heads"));
    EXPECT_NO_THROW(::cinn::hlir::framework::ValidateWholeOperator(*attention));
    for (int64_t invalid : { 0, -1, 1 }) {
        attention->set_attribute("kv_num_heads", ::pir::Int64Attribute::get(ctx, invalid));
        EXPECT_THROW(::cinn::hlir::framework::ValidateWholeOperator(*attention), std::invalid_argument);
    }
    attention->set_attribute("kv_num_heads", ::pir::FloatAttribute::get(ctx, 3.0f));
    EXPECT_THROW(::cinn::hlir::framework::ValidateWholeOperator(*attention), std::invalid_argument);
    attention->set_attribute("kv_num_heads", attention->attribute("q_num_heads"));
    attention->erase_attribute("q_num_heads");
    EXPECT_THROW(::cinn::hlir::framework::ValidateWholeOperator(*attention), std::invalid_argument);
}

TEST(TileCompilerFrontendAttentionTest, HeadMergeRolesRequirePreservedBatchChannelAndSequenceBoundaries) {
    using Role = ::paddle::dialect::AxisRole;
    for (int variant = 0; variant < 4; ++variant) {
        SCOPED_TRACE(variant);
        auto graph = BuildAttentionValueWidthBlock(ModelPrecision::kF16, 5, 11, false);
        auto imported =
            SpineGraphImporter::Import(*graph, BuildAttentionValueWidthInitializerData(ModelPrecision::kF16, 5, 11));
        auto * ctx = imported.program->module_op().ir_context();
        auto * pv  = FindOps(*imported.program, "pd_op.matmul").back();
        imported.outputs.push_back(pv->result(0));  // Exercise headed fallback, not closed packed restoration.
        auto * view = pv->result(0).use_begin()->owner();
        ASSERT_EQ(view->name(), "pd_op.reshape");
        if (variant == 1 || variant == 2) {
            const SpineDims shape =
                variant == 1 ? std::vector<int64_t>{ 1, 44, 1, 7 } : std::vector<int64_t>{ 2, 154, 1, 1 };
            std::vector<::pir::Attribute> attrs;
            for (auto d : shape) {
                attrs.push_back(::pir::Int64Attribute::get(ctx, d));
            }
            view->set_attribute("shape", ::pir::ArrayAttribute::get(ctx, attrs));
            view->result(0).set_type(::pir::MakeTensorType(ctx, ::pir::Float16Type::get(ctx), shape));
        } else if (variant == 3) {
            ::paddle::dialect::SetReshapeResultRoles(view,
                                                     { Role::kBatch, Role::kSpatial, Role::kSpatial, Role::kChannel });
        }
        auto pass = ::pir::CreateAttentionFusionPass();
        pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
        pass->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr, &imported.quantization_context);
        ::pir::PassManager pm(ctx);
        pm.AddPass(std::move(pass));
        pm.Run(imported.program.get());
        const auto roles = ::paddle::dialect::GetReshapeResultRoles(view);
        if (variant == 0) {
            ASSERT_TRUE(roles);
            EXPECT_EQ(*roles, (std::vector<Role>{ Role::kBatch, Role::kChannel, Role::kSpatial, Role::kSpatial }));
        } else if (variant < 3) {
            EXPECT_FALSE(roles);
        } else {
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.attention").empty());
            ASSERT_TRUE(roles);
            EXPECT_EQ(*roles, (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kSpatial, Role::kChannel }));
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, TransposedOutputPreservesSharedSplitValueAndQdqBoundaries) {
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16, ModelPrecision::kQdqInt8 }) {
        SCOPED_TRACE(int(precision));
        auto graph    = BuildTransposedAttentionBlock(precision);
        auto imported = SpineGraphImporter::Import(*graph, BuildTransposedAttentionInitializerData(precision));
        for (int iteration = 0; iteration < 2; ++iteration) {
            auto pass = ::pir::CreateAttentionFusionPass();
            pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
            pass->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr,
                                                          &imported.quantization_context);
            ::pir::PassManager pm(imported.program->module_op().ir_context());
            pm.AddPass(std::move(pass));
            pm.Run(imported.program.get());
            auto attention = FindOps(*imported.program, "pd_op.attention");
            ASSERT_EQ(attention.size(), 1U);
            EXPECT_EQ(::pir::ValueDims(attention[0]->result(0)), (std::vector<int64_t>{ 2, 7, 6 }));
            EXPECT_EQ(attention[0]->attribute("qk_scale").dyn_cast<::pir::FloatAttribute>().data(), 0.25f);
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.matmul").empty());
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.softmax").empty());
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.transpose").empty());
            EXPECT_EQ(FindOps(*imported.program, "pd_op.split").size(), 1U);
            auto residual = FindOps(*imported.program, "pd_op.add");
            ASSERT_EQ(residual.size(), 1U);
            EXPECT_EQ(::pir::ValueDims(residual[0]->operand_source(1)), (std::vector<int64_t>{ 2, 7, 6 }));
            if (precision == ModelPrecision::kQdqInt8) {
                // Three source pairs, three replayed input pairs and one output
                // pair remain; only internal score/probability pairs disappear.
                EXPECT_EQ(FindOps(*imported.program, "pd_op.quantize_linear").size(), 7U);
                EXPECT_EQ(FindOps(*imported.program, "pd_op.dequantize_linear").size(), 8U);
            }
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, TransposedOutputRejectsUnprovedOrObservableIntermediates) {
    for (int invalid = 0; invalid < 8; ++invalid) {
        SCOPED_TRACE(invalid);
        const auto precision = (invalid == 4 || invalid == 7) ? ModelPrecision::kQdqInt8 : ModelPrecision::kF32;
        auto       graph     = BuildTransposedAttentionBlock(precision);
        auto       imported  = SpineGraphImporter::Import(*graph, BuildTransposedAttentionInitializerData(precision));
        auto *     ctx       = imported.program->module_op().ir_context();
        auto *     softmax   = FindOps(*imported.program, "pd_op.softmax").at(0);
        if (invalid == 0) {
            auto * pt = FindOps(*imported.program, "pd_op.transpose").at(3);
            pt->set_attribute("perm",
                              ::pir::ArrayAttribute::get(
                                  ctx, { ::pir::Int64Attribute::get(ctx, 0), ::pir::Int64Attribute::get(ctx, 1),
                                         ::pir::Int64Attribute::get(ctx, 2), ::pir::Int64Attribute::get(ctx, 3) }));
        } else if (invalid == 1) {
            softmax->set_attribute("axis", ::pir::Int32Attribute::get(ctx, 2));
        } else if (invalid == 2) {
            imported.outputs.push_back(softmax->result(0));
        } else if (invalid == 3) {
            imported.outputs.push_back(FindOps(*imported.program, "pd_op.matmul").at(0)->result(0));
        } else if (invalid == 4) {
            // A score pair with distinct encodings cannot be discarded.
            auto * dq          = softmax->operand_source(0).defining_op();
            auto   replacement = imported.quantization_context.RegisterF32(imported.program->block(),
                                                                           &imported.initializers, { 1 }, { 0.125f });
            dq->operand(1).set_source(replacement);
        } else if (invalid == 5) {
            FindOps(*imported.program, "pd_op.matmul")
                .back()
                ->set_attribute("alpha", ::pir::FloatAttribute::get(ctx, 0.5f));
        } else {
            auto * multiply    = FindOps(*imported.program, "pd_op.multiply").at(0);
            auto   replacement = multiply->operand_source(0);
            if (invalid == 6) {
                replacement = ::pir::CreateOpBefore(multiply, *imported.program->block(), "pd_op.divide",
                                                    multiply->operands_source(), multiply->attributes(),
                                                    multiply->result(0).type())
                                  ->result(0);
            }
            multiply->result(0).ReplaceAllUsesWith(replacement);
            multiply->Erase();
        }
        const auto old_outputs = imported.outputs;
        auto       pass        = ::pir::CreateAttentionFusionPass();
        pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
        pass->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr, &imported.quantization_context);
        ::pir::PassManager pm(ctx);
        pm.AddPass(std::move(pass));
        pm.Run(imported.program.get());
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.attention").empty());
        EXPECT_EQ(FindOps(*imported.program, "pd_op.matmul").size(), 2U);
        EXPECT_EQ(FindOps(*imported.program, "pd_op.transpose").size(), 5U);
        EXPECT_EQ(imported.outputs, old_outputs);
    }
}

TEST(TileCompilerFrontendAttentionTest, FoldedProbabilityTransposeUpdatesGraphOutput) {
    auto   graph    = BuildTransposedAttentionBlock(ModelPrecision::kF32);
    auto   imported = SpineGraphImporter::Import(*graph, BuildTransposedAttentionInitializerData(ModelPrecision::kF32));
    auto * ctx      = imported.program->module_op().ir_context();
    FindOps(*imported.program, "pd_op.softmax").at(0)->set_attribute("axis", ::pir::Int32Attribute::get(ctx, 3));
    auto   transposes = FindOps(*imported.program, "pd_op.transpose");
    auto * pv         = FindOps(*imported.program, "pd_op.matmul").back();
    pv->operand(1).set_source(transposes[3]->operand_source(0));
    pv->set_attribute("transB", ::pir::BoolAttribute::get(ctx, true));
    transposes[3]->Erase();
    imported.outputs.push_back(transposes[4]->result(0));
    auto pass = ::pir::CreateAttentionFusionPass();
    pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
    pass->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr, &imported.quantization_context);
    ::pir::PassManager pm(ctx);
    pm.AddPass(std::move(pass));
    pm.Run(imported.program.get());
    ASSERT_EQ(FindOps(*imported.program, "pd_op.attention").size(), 1U);
    EXPECT_EQ(imported.outputs.back().defining_op()->name(), "pd_op.reshape");
    EXPECT_EQ(::pir::ValueDims(imported.outputs.back()), (std::vector<int64_t>{ 2, 7, 2, 3 }));
}

TEST(TileCompilerFrontendAttentionTest, LegacyQdqPackedAndCoreRetainTheirPriorityAndLayout) {
    for (bool packed : { false, true }) {
        SCOPED_TRACE(packed);
        auto       graph    = BuildAttentionBlock(ModelPrecision::kF32, 2, packed);
        auto       imported = SpineGraphImporter::Import(*graph, BuildAttentionInitializerData(ModelPrecision::kF32));
        auto *     ctx      = imported.program->module_op().ir_context();
        auto *     block    = imported.program->block();
        const auto scale = imported.quantization_context.RegisterF32(block, &imported.initializers, { 1 }, { 0.0625f });
        auto       zp    = block->AddArg(::pir::MakeTensorType(ctx, ::pir::Int8Type::get(ctx), { 1 }));
        imported.quantization_context.initializers.insert(zp);
        imported.quantization_context.data[zp] = { 2 };
        imported.initializers.push_back(zp);
        auto * softmax = FindOps(*imported.program, "pd_op.softmax").at(0);
        auto * pv      = FindOps(*imported.program, "pd_op.matmul").back();
        for (auto * consumer : { softmax, pv }) {
            auto                      source = consumer->operand_source(0);
            const ::pir::AttributeMap attrs{
                { "quantize_type", ::pir::StrAttribute::get(ctx, "pertensor") }
            };
            auto q =
                ::pir::CreateOpBefore(consumer, *block, "pd_op.quantize_linear", { source, scale, zp }, attrs,
                                      ::pir::MakeTensorType(ctx, ::pir::Int8Type::get(ctx), ::pir::ValueDims(source)))
                    ->result(0);
            auto dq = ::pir::CreateOpBefore(consumer, *block, "pd_op.dequantize_linear", { q, scale, zp }, attrs,
                                            source.type())
                          ->result(0);
            consumer->operand(0).set_source(dq);
        }
        auto pass = ::pir::CreateAttentionFusionPass();
        pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
        pass->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr, &imported.quantization_context);
        ::pir::PassManager pm(ctx);
        pm.AddPass(std::move(pass));
        pm.Run(imported.program.get());
        auto attention = FindOps(*imported.program, "pd_op.attention");
        ASSERT_EQ(attention.size(), 1U);
        EXPECT_EQ(::pir::ValueDims(attention[0]->result(0)),
                  packed ? (std::vector<int64_t>{ 2, 19, 15 }) : (std::vector<int64_t>{ 2, 3, 19, 5 }));
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.softmax").empty());
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.quantize_linear").empty());
    }
}

TEST(TileCompilerFrontendAttentionTest, HeadLayoutsFuseWithoutMaterializedTransposes) {
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        for (int layout = 0; layout < 3; ++layout) {
            SCOPED_TRACE(::testing::Message() << int(precision) << " layout=" << layout);
            auto graph    = BuildAttentionBlock(precision, layout == 2 ? 1 : 2, layout != 0, layout == 2, true);
            auto imported = SpineGraphImporter::Import(*graph, BuildAttentionInitializerData(precision));
            RunPassesFrontendCommon(imported);
            const auto attention = FindOps(*imported.program, "pd_op.attention");
            ASSERT_EQ(attention.size(), 1U);
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.transpose").empty());
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.softmax").empty());
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.matmul").empty());
            EXPECT_EQ(attention[0]->attribute("q_num_heads").dyn_cast<::pir::Int64Attribute>().data(), 3);
            for (const auto & item : std::vector<std::pair<std::string, float>>{
                     { "q_scale",  0.125f },
                     { "k_scale",  -0.75f },
                     { "v_scale",  1.25f  },
                     { "qk_scale", -0.5f  }
            }) {
                ASSERT_TRUE(attention[0]->attribute(item.first));
                EXPECT_EQ(attention[0]->attribute(item.first).dyn_cast<::pir::FloatAttribute>().data(), item.second);
            }
            EXPECT_FALSE(attention[0]->attribute("scale"));
            EXPECT_FALSE(attention[0]->attribute("scale_stage"));
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.multiply").empty());
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.divide").empty());
            const auto shape = ::pir::ValueDims(attention[0]->operand_source(0));
            EXPECT_EQ(shape, layout == 0 ? std::vector<int64_t>({ 2, 3, 19, 5 }) :
                                           std::vector<int64_t>({ layout == 2 ? 1 : 2, 19, 15 }));
            EXPECT_EQ(::pir::ValueDims(attention[0]->result(0)), shape)
                << "the fused op retains canonical rank even when the exporter flattens its output";
            EXPECT_EQ(::pir::ValueDims(imported.outputs[0]), layout == 2 ? std::vector<int64_t>({ 19, 15 }) : shape);
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, FlattenedExporterViewsKeepCanonicalBatchesAndScales) {
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        auto       graph    = BuildAttentionBlock(precision, 2, true, false, true, true);
        auto       imported = SpineGraphImporter::Import(*graph, BuildAttentionInitializerData(precision));
        // A shared, observable scalar view is a read-only compile-time source;
        // it need not be private like the arithmetic that attention absorbs.
        const auto squeezes = FindOps(*imported.program, "pd_op.squeeze");
        ASSERT_EQ(squeezes.size(), 1U);
        imported.outputs.push_back(squeezes[0]->result(0));
        for (int iteration = 0; iteration < 2; ++iteration) {
            RunPassesFrontendCommon(imported);
            const auto attention = FindOps(*imported.program, "pd_op.attention");
            ASSERT_EQ(attention.size(), 1U);
            EXPECT_EQ(::pir::ValueDims(attention[0]->result(0)), (std::vector<int64_t>{ 2, 19, 15 }));
            for (size_t i = 0; i < 3; ++i) {
                EXPECT_EQ(::pir::ValueDims(attention[0]->operand_source(i)), (std::vector<int64_t>{ 2, 19, 15 }));
                using Role = ::paddle::dialect::AxisRole;
                const auto roles =
                    ::paddle::dialect::GetReshapeResultRoles(attention[0]->operand_source(i).defining_op());
                ASSERT_TRUE(roles.has_value());
                EXPECT_EQ(*roles, (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
            }
            EXPECT_EQ(attention[0]->attribute("q_num_heads").dyn_cast<::pir::Int64Attribute>().data(), 3);
            EXPECT_EQ(attention[0]->attribute("q_scale").dyn_cast<::pir::FloatAttribute>().data(), 0.125f);
            EXPECT_EQ(attention[0]->attribute("k_scale").dyn_cast<::pir::FloatAttribute>().data(), -0.75f);
            EXPECT_EQ(attention[0]->attribute("v_scale").dyn_cast<::pir::FloatAttribute>().data(), 1.25f);
            EXPECT_EQ(attention[0]->attribute("qk_scale").dyn_cast<::pir::FloatAttribute>().data(), -0.5f);
            EXPECT_EQ(::pir::ValueDims(imported.outputs[0]), (std::vector<int64_t>{ 38, 15 }));
            using Role              = ::paddle::dialect::AxisRole;
            const auto output_roles = ::paddle::dialect::GetReshapeResultRoles(imported.outputs[0].defining_op());
            ASSERT_TRUE(output_roles.has_value());
            EXPECT_EQ(*output_roles, (std::vector<Role>{ Role::kSpatial, Role::kChannel }));
            EXPECT_EQ(::pir::ValueDims(imported.outputs[1]), (std::vector<int64_t>{ 1 }));
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.transpose").empty());
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.matmul").empty());
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.softmax").empty());
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.multiply").empty());
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.divide").empty());
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, ScalarViewsRequireConstantPayloadAndValidatedGeometry) {
    for (int invalid = 0; invalid < 6; ++invalid) {
        SCOPED_TRACE(invalid);
        auto   graph    = BuildAttentionBlock(ModelPrecision::kF16, 2, true, false, true, true);
        auto   imported = SpineGraphImporter::Import(*graph, BuildAttentionInitializerData(ModelPrecision::kF16));
        auto * squeeze  = FindOps(*imported.program, "pd_op.squeeze").at(0);
        auto * divide   = FindOps(*imported.program, "pd_op.divide").at(0);
        auto * view     = divide->operand_source(1).defining_op();
        auto   scalar   = squeeze->operand_source(0);
        auto * ctx      = imported.program->module_op().ir_context();
        if (invalid == 0) {
            imported.quantization_context.initializers.erase(scalar);
        } else if (invalid == 1) {
            imported.quantization_context.data[scalar].push_back(0);
        } else if (invalid == 2) {
            squeeze->set_attribute("axis", ::pir::ArrayAttribute::get(ctx, { ::pir::Int64Attribute::get(ctx, 0),
                                                                             ::pir::Int64Attribute::get(ctx, 0),
                                                                             ::pir::Int64Attribute::get(ctx, 2) }));
        } else if (invalid == 3) {
            view->set_attribute("shape", ::pir::ArrayAttribute::get(ctx, { ::pir::Int64Attribute::get(ctx, 2) }));
        } else if (invalid == 4) {
            auto dynamic_shape =
                imported.program->block()->AddArg(::pir::MakeTensorType(ctx, ::pir::Int64Type::get(ctx), { 1 }));
            auto * dynamic_view =
                ::pir::CreateOpBefore(view, *imported.program->block(), "pd_op.reshape",
                                      { view->operand_source(0), dynamic_shape }, {}, view->result(0).type());
            divide->operand(1).set_source(dynamic_view->result(0));
        } else {
            scalar.set_type(::pir::MakeTensorType(ctx, ::pir::Float16Type::get(ctx), { 2, 1, 1, 1 }));
            imported.quantization_context.data[scalar].resize(4);
        }
        auto pass = ::pir::CreateAttentionFusionPass();
        pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
        pass->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr, &imported.quantization_context);
        ::pir::PassManager manager(ctx);
        manager.AddPass(std::move(pass));
        manager.Run(imported.program.get());
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.attention").empty());
        EXPECT_EQ(FindOps(*imported.program, "pd_op.divide").size(), 1U);
    }
}

TEST(TileCompilerFrontendAttentionTest, SplitHeadScalingKeepsRoundingAndObservableValues) {
    for (bool observable : { false, true }) {
        auto   graph    = BuildAttentionBlock(ModelPrecision::kF16, 2, true, false, true, true);
        auto   imported = SpineGraphImporter::Import(*graph, BuildAttentionInitializerData(ModelPrecision::kF16));
        auto * softmax  = FindOps(*imported.program, "pd_op.softmax").at(0);
        auto * qk       = softmax->operand_source(0).defining_op()->operand_source(0).defining_op();
        ASSERT_EQ(qk->name(), "pd_op.matmul");
        auto * transpose   = qk->operand_source(1).defining_op();
        auto * first_scale = transpose->operand_source(0).defining_op();
        ASSERT_EQ(first_scale->name(), "pd_op.multiply");
        if (observable) {
            imported.outputs.push_back(first_scale->result(0));
        } else {
            // Multiplications on both sides of a byte permutation still round
            // twice in FP16; a single k_scale cannot represent their product.
            auto * second = ::pir::CreateOpBefore(qk, *imported.program->block(), "pd_op.multiply",
                                                  { transpose->result(0), first_scale->operand_source(1) },
                                                  first_scale->attributes(), transpose->result(0).type());
            qk->operand(1).set_source(second->result(0));
        }
        RunPassesFrontendCommon(imported);
        const auto fused = FindOps(*imported.program, "pd_op.attention");
        ASSERT_EQ(fused.size(), 1u);
        const auto multiplies = FindOps(*imported.program, "pd_op.multiply");
        EXPECT_NE(std::find(multiplies.begin(), multiplies.end(), first_scale), multiplies.end())
            << "the first FP16 rounding stage must remain outside native Attention";
        const float factor = fused[0]->attribute<::pir::FloatAttribute>("k_scale").data();
        EXPECT_FLOAT_EQ(factor, observable ? 1.0f : -0.75f);
        if (observable) {
            EXPECT_EQ(imported.outputs.back(), first_scale->result(0));
        }
    }
}

TEST(TileCompilerFrontendAttentionTest, ObservableProbabilityRemainsOutsideFusion) {
    auto graph    = BuildAttentionBlock(ModelPrecision::kF32, 2, true);
    auto imported = SpineGraphImporter::Import(*graph, BuildAttentionInitializerData(ModelPrecision::kF32));
    auto softmax  = FindOps(*imported.program, "pd_op.softmax");
    ASSERT_EQ(softmax.size(), 1U);
    imported.outputs.push_back(softmax[0]->result(0));
    RunPassesFrontendCommon(imported);
    EXPECT_TRUE(FindOps(*imported.program, "pd_op.attention").empty());
    EXPECT_EQ(FindOps(*imported.program, "pd_op.softmax").size(), 1U);
}

TEST(TileCompilerFrontendAttentionTest, UnsafeDivisorPreservesOriginalDivision) {
    // 3 has a rounded reciprocal; 2^-24 has a reciprocal that overflows FP16.
    // Neither division can be replaced with a same-dtype multiply scalar.
    for (float value : { 3.0f, std::ldexp(1.0f, -24) }) {
        SCOPED_TRACE(value);
        auto           graph    = BuildAttentionBlock(ModelPrecision::kF16, 2, true);
        auto           payloads = BuildAttentionInitializerData(ModelPrecision::kF16);
        const uint16_t divisor  = Ort::Float16_t(value).val;
        std::memcpy(payloads.at("divisor").data(), &divisor, sizeof(divisor));
        auto imported = SpineGraphImporter::Import(*graph, payloads);
        RunPassesFrontendCommon(imported);
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.attention").empty());
        EXPECT_EQ(FindOps(*imported.program, "pd_op.divide").size(), 1U)
            << "multiplying by a narrowed reciprocal does not preserve FP16 Div";
    }
}

TEST(TileCompilerFrontendAttentionTest, ScoreScalingRetainsItsRoundingStage) {
    auto graph     = BuildAttentionBlock(ModelPrecision::kF16, 2, true);
    auto imported  = SpineGraphImporter::Import(*graph, BuildAttentionInitializerData(ModelPrecision::kF16));
    auto divides   = FindOps(*imported.program, "pd_op.divide");
    auto softmaxes = FindOps(*imported.program, "pd_op.softmax");
    ASSERT_EQ(divides.size(), 1U);
    ASSERT_EQ(softmaxes.size(), 1U);
    auto * divide  = divides[0];
    auto * softmax = softmaxes[0];
    auto * qk      = softmax->operand_source(0).defining_op();
    ASSERT_EQ(qk->name(), "pd_op.matmul");
    // A minimal SSA variation of the shared fixture puts the SAME division
    // after QK, making a moved scale or missing GEMM rounding boundary observable.
    qk->operand(0).set_source(divide->operand_source(0));
    divide->operand(0).set_source(qk->result(0));
    divide->result(0).set_type(qk->result(0).type());
    softmax->operand(0).set_source(divide->result(0));
    divide->MoveTo(imported.program->block(), *softmax);
    RunPassesFrontendCommon(imported);
    const auto attention = FindOps(*imported.program, "pd_op.attention");
    ASSERT_EQ(attention.size(), 1U);
    ASSERT_TRUE(attention[0]->attribute("qk_scale"));
    EXPECT_EQ(attention[0]->attribute("qk_scale").dyn_cast<::pir::FloatAttribute>().data(), 0.125f);
    ASSERT_TRUE(attention[0]->attribute("q_scale"));
    EXPECT_EQ(attention[0]->attribute("q_scale").dyn_cast<::pir::FloatAttribute>().data(), 1.0f);
    EXPECT_TRUE(FindOps(*imported.program, "pd_op.divide").empty());
}

TEST(TileCompilerFrontendAttentionTest, MatmulAlphaCannotDisappearInsideAttention) {
    auto       graph    = BuildAttentionBlock(ModelPrecision::kF32, 2, true);
    auto       imported = SpineGraphImporter::Import(*graph, BuildAttentionInitializerData(ModelPrecision::kF32));
    const auto softmax  = FindOps(*imported.program, "pd_op.softmax");
    ASSERT_EQ(softmax.size(), 1U);
    auto * qk = softmax[0]->operand_source(0).defining_op();
    ASSERT_EQ(qk->name(), "pd_op.matmul");
    qk->set_attribute("alpha", ::pir::FloatAttribute::get(qk->ir_context(), 2.0f));
    RunPassesFrontendCommon(imported);
    EXPECT_TRUE(FindOps(*imported.program, "pd_op.attention").empty())
        << "Gemm alpha is independent of the explicit Q scaling stage";
}

TEST(TileCompilerFrontendAttentionTest, WholeOperatorRejectsUnnormalizedOrInconsistentSchema) {
    auto graph    = BuildAttentionBlock(ModelPrecision::kF32, 2, true);
    auto imported = SpineGraphImporter::Import(*graph, BuildAttentionInitializerData(ModelPrecision::kF32));
    RunPassesFrontendCommon(imported);
    const auto attention = FindOps(*imported.program, "pd_op.attention");
    ASSERT_EQ(attention.size(), 1U);
    auto * op       = attention[0];
    auto * ctx      = op->ir_context();
    namespace whole = ::cinn::hlir::framework;
    ASSERT_NO_THROW(whole::ValidateWholeOperator(*op));
    const std::vector<std::pair<std::string, ::pir::Attribute>> invalid{
        { "mask",        ::pir::BoolAttribute::get(ctx,  true)                                    },
        { "q_num_heads", ::pir::Int64Attribute::get(ctx, 4)                                       },
        { "q_num_heads", ::pir::Int64Attribute::get(ctx, 0)                                       },
        { "q_scale",     ::pir::Int64Attribute::get(ctx, 1)                                       },
        { "k_scale",     ::pir::FloatAttribute::get(ctx, std::numeric_limits<float>::infinity())  },
        { "v_scale",     ::pir::FloatAttribute::get(ctx, std::numeric_limits<float>::quiet_NaN()) },
        { "qk_scale",    ::pir::StrAttribute::get(ctx,   "1.0")                                   },
        { "scale",       ::pir::FloatAttribute::get(ctx, 1.0f)                                    },
        { "scale_stage", ::pir::StrAttribute::get(ctx,   "query")                                 }
    };
    for (const auto & item : invalid) {
        SCOPED_TRACE(item.first);
        const auto original = op->attribute(item.first);
        op->set_attribute(item.first, item.second);
        EXPECT_THROW(whole::ValidateWholeOperator(*op), std::invalid_argument);
        if (original) {
            op->set_attribute(item.first, original);
        } else {
            op->erase_attribute(item.first);
        }
    }
    for (const char * name : { "q_scale", "k_scale", "v_scale", "qk_scale" }) {
        op->erase_attribute(name);
    }
    EXPECT_NO_THROW(whole::ValidateWholeOperator(*op)) << "omitted scales are exactly one";
    const auto heads = op->attribute("q_num_heads");
    op->erase_attribute("q_num_heads");
    EXPECT_THROW(whole::ValidateWholeOperator(*op), std::invalid_argument);
    op->set_attribute("q_num_heads", heads);
    auto       key      = op->operand_source(1);
    const auto key_type = key.type();
    key.set_type(::pir::DenseTensorType::get(ctx, ::pir::Float32Type::get(ctx),
                                             ::common::make_ddim(std::vector<int64_t>{ 2, 19, 18 })));
    EXPECT_THROW(whole::ValidateWholeOperator(*op), std::invalid_argument);
    key.set_type(key_type);
}

TEST(TileCompilerFrontendAttentionTest, FloatAttributesRoundTripAndExcludeCompilerMetadata) {
    auto graph    = BuildAttentionBlock(ModelPrecision::kF32, 2, true);
    auto imported = SpineGraphImporter::Import(*graph, BuildAttentionInitializerData(ModelPrecision::kF32));
    RunPassesFrontendCommon(imported);
    const auto attention = FindOps(*imported.program, "pd_op.attention");
    ASSERT_EQ(attention.size(), 1U);
    auto * op       = attention[0];
    auto * ctx      = op->ir_context();
    namespace whole = ::cinn::hlir::framework;
    // InferShape creates this metadata after fusion; it is accepted by the
    // compiler schema but must never reach the strict contrib attribute parser.
    op->set_attribute("sym_shape_str", ::pir::StrAttribute::get(ctx, "[2,19,15]"));
    op->set_attribute("spine.test_metadata", ::pir::StrAttribute::get(ctx, "compiler-only"));
    for (const std::string name : { "q_scale", "k_scale", "v_scale", "qk_scale" }) {
        for (float scale : { std::nextafter(1.0f, 2.0f), std::numeric_limits<float>::denorm_min(),
                             -std::numeric_limits<float>::max() }) {
            op->set_attribute(name, ::pir::FloatAttribute::get(ctx, scale));
            ASSERT_NO_THROW(whole::ValidateWholeOperator(*op));
            const auto text = whole::SerializeOperatorAttributes(*op);
            EXPECT_EQ(text.find("sym_shape_str"), std::string::npos);
            EXPECT_EQ(text.find("spine."), std::string::npos);
            const auto begin = text.find(name + "=");
            ASSERT_NE(begin, std::string::npos);
            const auto         value_begin = begin + name.size() + 1;
            const auto         end         = text.find(';', begin);
            std::istringstream number(text.substr(value_begin, end - value_begin));
            number.imbue(std::locale::classic());
            double parsed = 0;
            ASSERT_TRUE(bool(number >> parsed));
            EXPECT_EQ(static_cast<float>(parsed), scale);
            EXPECT_EQ(text, whole::SerializeOperatorAttributes(*op));
        }
        op->set_attribute(name, ::pir::FloatAttribute::get(ctx, std::numeric_limits<float>::quiet_NaN()));
        EXPECT_THROW(whole::ValidateWholeOperator(*op), std::invalid_argument);
        EXPECT_THROW(whole::SerializeOperatorAttributes(*op), std::invalid_argument);
        op->erase_attribute(name);
    }
}

// Opt-in through TILE_COMPILER_TEST_DUMP_IR; a plain run writes nothing.
void DumpProgram(const ::pir::Program & program, const std::string & name, const std::string & phase) {
    if (!test_helpers::TileCompilerTestDumpIr()) {
        return;
    }
    const auto artifact = "tile_compiler_frontend_" + name + "_" + phase + ".pir";
    const auto path     = std::filesystem::path(
        ::spacemit::utils::ResolveSpacemitEpDumpPath((std::filesystem::path(".dump") / artifact).string(), artifact));
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream out(path);
    ASSERT_TRUE(out.is_open()) << path;
    program.Print(out);
}

void ExpectTensor(::pir::Value value, const ::spacemit::framework::SpineTensor & tensor) {
    const auto type = value.type().dyn_cast<::pir::DenseTensorType>();
    ASSERT_TRUE(type);
    EXPECT_EQ(::common::vectorize(type.dims()), tensor.Dim());
    if (tensor.Type() == ::spacemit::core::dtype::kFloat16) {
        EXPECT_TRUE(type.dtype().isa<::pir::Float16Type>());
    } else if (tensor.Type() == ::spacemit::core::dtype::kInt8) {
        EXPECT_TRUE(type.dtype().isa<::pir::Int8Type>());
    } else {
        EXPECT_EQ(tensor.Type(), ::spacemit::core::dtype::kFloat32);
        EXPECT_TRUE(type.dtype().isa<::pir::Float32Type>());
    }
}

void ExpectBoundaries(const SpineGraphImportResult & imported, const ::spacemit::framework::SpineGraph & graph) {
    const auto inputs  = graph.GetGraphInputs();
    const auto outputs = graph.GetGraphOutputs();
    ASSERT_EQ(imported.inputs.size(), inputs.size());
    ASSERT_EQ(imported.outputs.size(), outputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        ExpectTensor(imported.inputs[i], *inputs[i]);
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        ASSERT_TRUE(imported.outputs[i]);
        ExpectTensor(imported.outputs[i], *outputs[i]);
    }
}

void ExpectInt8(::pir::Value value) {
    ASSERT_TRUE(value);
    EXPECT_TRUE(value.type().dyn_cast<::pir::DenseTensorType>().dtype().isa<::pir::Int8Type>());
}

class TileCompilerFrontendTest : public ::testing::TestWithParam<ModelPrecision> {
  protected:
    void CheckBlock(std::unique_ptr<::spacemit::framework::SpineGraph> (*build)(ModelPrecision),
                    bool has_se           = false,
                    bool has_split_concat = false) {
        auto graph = build(GetParam());
        ASSERT_NE(graph, nullptr);
        const bool quantized = GetParam() == ModelPrecision::kQdqInt8;
        auto       imported =
            SpineGraphImporter::Import(*graph, quantized ? BuildQdqModelInitializerData(*graph) :
                                                           std::unordered_map<std::string, std::vector<uint8_t>>{});
        ASSERT_NE(imported.program, nullptr);
        ExpectBoundaries(imported, *graph);
        DumpProgram(*imported.program, graph->Name(), "imported");
        const auto input_conv_count = FindOps(*imported.program, "pd_op.conv2d").size();
        ASSERT_GT(input_conv_count, 0u);
        if (quantized) {
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.relu").empty())
                << "QDQ fixtures express activation ranges through their encodings";
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.clip").empty())
                << "QDQ fixtures must reach transparent split/concat without a floating activation";
            ASSERT_FALSE(FindOps(*imported.program, "pd_op.quantize_linear").empty());
            for (auto * op : FindOps(*imported.program, "pd_op.quantize_linear")) {
                ExpectInt8(op->result(0));
            }
            for (auto * op : FindOps(*imported.program, "pd_op.dequantize_linear")) {
                ExpectInt8(op->operand_source(0));
                EXPECT_TRUE(op->result(0).type().dyn_cast<::pir::DenseTensorType>().dtype().isa<::pir::Float32Type>());
            }
        }

        RunPassesFrontendCommon(imported);
        DumpProgram(*imported.program, graph->Name(), "optimized");
        ExpectBoundaries(imported, *graph);
        const auto convs = FindOps(*imported.program, "pd_op.conv2d");
        ASSERT_EQ(convs.size(), input_conv_count - (has_se ? 2u : 0u));
        for (auto * conv : convs) {
            ASSERT_EQ(conv->num_operands(), 9u);
            EXPECT_EQ(conv->attribute("precision").dyn_cast<::pir::StrAttribute>().AsString(),
                      quantized ? "int8" : "float");
            if (quantized) {
                ExpectInt8(conv->operand_source(0));
                ExpectInt8(conv->operand_source(1));
                ExpectInt8(conv->result(0));
                EXPECT_TRUE(conv->operand_source(2)
                                .type()
                                .dyn_cast<::pir::DenseTensorType>()
                                .dtype()
                                .isa<::pir::Float32Type>());
                // Encodings remain real operands on ordinary Conv; weights
                // retain symmetric zp while activations have a nonzero zp.
                for (size_t slot = 3; slot < 9; ++slot) {
                    ASSERT_TRUE(conv->operand_source(slot));
                }
                EXPECT_EQ(imported.quantization_context.Read(conv->operand_source(4)), std::vector<double>{ 3 });
                for (double zp : imported.quantization_context.Read(conv->operand_source(6))) {
                    EXPECT_EQ(zp, 0);
                }
                EXPECT_EQ(imported.quantization_context.Read(conv->operand_source(8)), std::vector<double>{ 3 });
            } else {
                for (size_t slot = 3; slot < 9; ++slot) {
                    EXPECT_FALSE(conv->operand_source(slot));
                }
            }
        }
        if (has_split_concat) {
            EXPECT_FALSE(FindOps(*imported.program, "pd_op.split").empty());
            EXPECT_FALSE(FindOps(*imported.program, "pd_op.concat").empty());
            if (quantized) {
                for (const auto name : { "pd_op.split", "pd_op.concat" }) {
                    for (auto * op : FindOps(*imported.program, name)) {
                        // Equal QDQ encodings make these storage operations:
                        // a surviving float transport would miss the fusion.
                        ExpectInt8(op->operand_source(0));
                        for (size_t i = 0; i < op->num_results(); ++i) {
                            ExpectInt8(op->result(i));
                        }
                    }
                }
            }
        }
        if (has_se) {
            const auto ses = FindOps(*imported.program, "pd_op.se_module");
            EXPECT_EQ(FindOps(*imported.program, "pd_op.swish").size(), 2u);
            EXPECT_EQ(ses.size(), 1u);
            EXPECT_EQ(FindOps(*imported.program, "pd_op.sigmoid").size(), 0u);
            if (quantized) {
                EXPECT_EQ(FindOps(*imported.program, "pd_op.conv2d").size(), 3u);
            }
        }

        // A second run must not add orphan folded constants or move the
        // externally visible outputs to dead values.
        const auto initializer_count = imported.initializers.size();
        RunPassesFrontendCommon(imported);
        EXPECT_EQ(imported.initializers.size(), initializer_count);
        ExpectBoundaries(imported, *graph);
    }
};

TEST_P(TileCompilerFrontendTest, ResNetResidual) {
    CheckBlock(BuildResNetBlock);
}

TEST_P(TileCompilerFrontendTest, ConcatSplitBranches) {
    CheckBlock(BuildConcatSplitBlock, false, true);
}

TEST_P(TileCompilerFrontendTest, MobileNetDepthwise) {
    CheckBlock(BuildMobileNetBlock);
}

TEST(TileCompilerFrontendStructureTest, StemPreservesCompleteInputAdapterAndEncodedPoolBoundary) {
    struct Geometry {
        SpineDims input, conv, pool;
    };

    const std::vector<Geometry> geometries{
        { { 1, 3, 224, 224 }, { 1, 112, 112, 64 }, { 1, 56, 56, 64 } },
        { { 1, 5, 230, 226 }, { 1, 115, 113, 70 }, { 1, 58, 57, 70 } },
    };
    for (auto precision : { ModelPrecision::kF16, ModelPrecision::kQdqInt8 }) {
        for (size_t geometry = 0; geometry < geometries.size(); ++geometry) {
            const auto & shape     = geometries[geometry];
            const bool   quantized = precision == ModelPrecision::kQdqInt8;
            auto         graph     = BuildConvPoolStem(precision, shape.input, shape.conv[3]);
            const auto   name      = graph->Name() + "_geometry_" + std::to_string(geometry);
            SCOPED_TRACE(name);
            auto imported =
                SpineGraphImporter::Import(*graph, quantized ? BuildConvPoolStemInitializerData(*graph) :
                                                               std::unordered_map<std::string, std::vector<uint8_t>>{});
            ASSERT_NE(imported.program, nullptr);
            for (bool optimized : { false, true }) {
                SCOPED_TRACE(optimized ? "optimized" : "imported");
                if (optimized) {
                    RunPassesFrontendCommon(imported);
                }
                DumpProgram(*imported.program, name, optimized ? "optimized" : "imported");
                ExpectBoundaries(imported, *graph);
                ASSERT_EQ(imported.inputs.size(), 1u);
                ASSERT_EQ(imported.outputs.size(), 1u);
                EXPECT_EQ(::pir::ValueDims(imported.inputs[0]), shape.input);
                EXPECT_TRUE(::pir::ValueDtype(imported.inputs[0]).isa<::pir::Float32Type>());
                EXPECT_EQ(::pir::ValueDims(imported.outputs[0]), shape.pool);
                EXPECT_EQ(::pir::ValueDtype(imported.outputs[0]).isa<::pir::Int8Type>(), quantized);
                EXPECT_EQ(::pir::ValueDtype(imported.outputs[0]).isa<::pir::Float16Type>(), !quantized);

                const auto convs      = FindOps(*imported.program, "pd_op.conv2d");
                const auto pools      = FindOps(*imported.program, "pd_op.pool2d_max");
                const auto transposes = FindOps(*imported.program, "pd_op.transpose");
                ASSERT_EQ(convs.size(), 1u);
                ASSERT_EQ(pools.size(), 1u);
                ASSERT_EQ(transposes.size(), 1u);
                auto * conv      = convs.front();
                auto * pool      = pools.front();
                auto * transpose = transposes.front();
                EXPECT_EQ(::pir::ValueDims(conv->result(0)), shape.conv);
                EXPECT_EQ(::pir::ValueDims(pool->result(0)), shape.pool);
                EXPECT_EQ(::pir::IntArrayAttr(transpose, "perm"), (std::vector<int64_t>{ 0, 2, 3, 1 }));
                EXPECT_EQ(::pir::ValueDims(transpose->result(0)),
                          (SpineDims{ shape.input[0], shape.input[2], shape.input[3], shape.input[1] }));
                EXPECT_EQ(::pir::IntArrayAttr(conv, "kernel_shape"), (std::vector<int64_t>{ 7, 7 }));
                EXPECT_EQ(::pir::IntArrayAttr(conv, "pads"), (std::vector<int64_t>{ 3, 3, 3, 3 }));
                EXPECT_EQ(::pir::IntArrayAttr(conv, "dilations"), (std::vector<int64_t>{ 1, 1 }));
                EXPECT_EQ(::pir::IntAttr(conv, "group"), 1);
                EXPECT_EQ(::pir::IntArrayAttr(pool, "kernel_size"), (std::vector<int64_t>{ 3, 3 }));
                EXPECT_EQ(::pir::IntArrayAttr(pool, "paddings"), (std::vector<int64_t>{ 1, 1, 1, 1 }));
                EXPECT_EQ(::pir::IntAttr(pool, "ceil_mode"), 0);
                EXPECT_EQ(pool->name(), "pd_op.pool2d_max");
                ASSERT_EQ(pool->num_operands(), 6U);
                for (auto * op : { conv, pool }) {
                    EXPECT_EQ(::pir::IntArrayAttr(op, "strides"), (std::vector<int64_t>{ 2, 2 }));
                    EXPECT_EQ(op->attribute("data_format").dyn_cast<::pir::StrAttribute>().AsString(), "NHWC");
                }
                EXPECT_EQ(::pir::ValueDims(conv->operand_source(1)),
                          (SpineDims{ shape.conv[3], shape.input[1], 7, 7 }));
                EXPECT_EQ(::pir::ValueDims(conv->operand_source(2)), (SpineDims{ shape.conv[3] }));

                if (!quantized) {
                    const auto casts = FindOps(*imported.program, "pd_op.cast");
                    const auto relus = FindOps(*imported.program, "pd_op.relu");
                    ASSERT_EQ(casts.size(), 1u);
                    ASSERT_EQ(relus.size(), 1u);
                    const auto input_cast = std::find_if(casts.begin(), casts.end(), [&](const auto * op) {
                        return op->operand_source(0) == imported.inputs[0];
                    });
                    ASSERT_NE(input_cast, casts.end());
                    EXPECT_EQ(::pir::ValueDims((*input_cast)->result(0)), shape.input);
                    EXPECT_TRUE(::pir::ValueDtype((*input_cast)->result(0)).isa<::pir::Float16Type>());
                    EXPECT_EQ(transpose->operand_source(0), (*input_cast)->result(0));
                    // Stage2 selects the kernel bias representation later.
                    EXPECT_TRUE(imported.quantization_context.IsInitializer(conv->operand_source(2)));
                    EXPECT_TRUE(::pir::ValueDtype(conv->operand_source(2)).isa<::pir::Float16Type>());
                    EXPECT_EQ(conv->operand_source(0), transpose->result(0));
                    EXPECT_EQ(relus.front()->operand_source(0), conv->result(0));
                    EXPECT_EQ(pool->operand_source(0), relus.front()->result(0));
                    EXPECT_EQ(imported.outputs[0], pool->result(0));
                    continue;
                }

                EXPECT_TRUE(FindOps(*imported.program, "pd_op.relu").empty());
                EXPECT_TRUE(FindOps(*imported.program, "pd_op.clip").empty());
                EXPECT_TRUE(FindOps(*imported.program, "pd_op.cast").empty());
                EXPECT_TRUE(::pir::ValueDtype(conv->operand_source(2)).isa<::pir::Float32Type>());
                EXPECT_TRUE(imported.quantization_context.IsInitializer(conv->operand_source(2)));
                auto * first_q = transpose->operand_source(0).defining_op();
                ASSERT_NE(first_q, nullptr);
                if (!optimized) {
                    ASSERT_EQ(first_q->name(), "pd_op.dequantize_linear");
                    EXPECT_EQ(::pir::ValueDims(first_q->result(0)), shape.input);
                    EXPECT_TRUE(::pir::ValueDtype(first_q->result(0)).isa<::pir::Float32Type>());
                    first_q = first_q->operand_source(0).defining_op();
                }
                ASSERT_NE(first_q, nullptr);
                ASSERT_EQ(first_q->name(), "pd_op.quantize_linear");
                EXPECT_EQ(first_q->operand_source(0), imported.inputs[0]);
                ExpectInt8(first_q->result(0));
                EXPECT_EQ(imported.quantization_context.Read(first_q->operand_source(1)),
                          (std::vector<double>{ 0.125 }));
                EXPECT_EQ(imported.quantization_context.Read(first_q->operand_source(2)), (std::vector<double>{ 3 }));
                if (optimized) {
                    // Per-tensor layout conversion preserves integer storage
                    // and encoding; no intervening dequant/requant is required.
                    ExpectInt8(transpose->result(0));
                    EXPECT_EQ(conv->operand_source(0), transpose->result(0));
                    EXPECT_EQ(imported.quantization_context.Read(conv->operand_source(3)),
                              imported.quantization_context.Read(first_q->operand_source(1)));
                    EXPECT_EQ(imported.quantization_context.Read(conv->operand_source(4)),
                              imported.quantization_context.Read(first_q->operand_source(2)));
                } else {
                    auto * second_dq = conv->operand_source(0).defining_op();
                    ASSERT_NE(second_dq, nullptr);
                    ASSERT_EQ(second_dq->name(), "pd_op.dequantize_linear");
                    auto * second_q = second_dq->operand_source(0).defining_op();
                    ASSERT_NE(second_q, nullptr);
                    ASSERT_EQ(second_q->name(), "pd_op.quantize_linear");
                    EXPECT_EQ(second_q->operand_source(0), transpose->result(0));
                    for (auto * encoding : { second_q, second_dq }) {
                        EXPECT_EQ(imported.quantization_context.Read(encoding->operand_source(1)),
                                  (std::vector<double>{ 0.125 }));
                        EXPECT_EQ(imported.quantization_context.Read(encoding->operand_source(2)),
                                  (std::vector<double>{ 3 }));
                    }
                }
                ::pir::Value weight_scale, weight_zp, output_scale, output_zp;
                if (optimized) {
                    ASSERT_EQ(conv->num_operands(), 9u);
                    ASSERT_EQ(pool->num_operands(), 6u);
                    EXPECT_EQ(conv->attribute("precision").dyn_cast<::pir::StrAttribute>().AsString(), "int8");
                    EXPECT_EQ(pool->attribute("precision").dyn_cast<::pir::StrAttribute>().AsString(), "int8");
                    ExpectInt8(conv->operand_source(1));
                    ExpectInt8(conv->result(0));
                    EXPECT_EQ(::pir::IntAttr(conv, "quant_axis_1"), 0);
                    EXPECT_EQ(pool->operand_source(0), conv->result(0));
                    EXPECT_EQ(imported.outputs[0], pool->result(0));
                    weight_scale = conv->operand_source(5);
                    weight_zp    = conv->operand_source(6);
                    output_scale = pool->operand_source(4);
                    output_zp    = pool->operand_source(5);
                    EXPECT_EQ(imported.quantization_context.Read(conv->operand_source(7)),
                              imported.quantization_context.Read(pool->operand_source(2)));
                    EXPECT_EQ(imported.quantization_context.Read(pool->operand_source(2)),
                              imported.quantization_context.Read(output_scale));
                    EXPECT_EQ(imported.quantization_context.Read(conv->operand_source(8)),
                              (std::vector<double>{ -128 }));
                    EXPECT_EQ(imported.quantization_context.Read(pool->operand_source(3)),
                              (std::vector<double>{ -128 }));
                } else {
                    auto * pool_dq = pool->operand_source(0).defining_op();
                    ASSERT_NE(pool_dq, nullptr);
                    ASSERT_EQ(pool_dq->name(), "pd_op.dequantize_linear");
                    auto * conv_q = pool_dq->operand_source(0).defining_op();
                    ASSERT_NE(conv_q, nullptr);
                    ASSERT_EQ(conv_q->name(), "pd_op.quantize_linear");
                    EXPECT_EQ(conv_q->operand_source(0), conv->result(0));
                    auto * weight_dq = conv->operand_source(1).defining_op();
                    ASSERT_NE(weight_dq, nullptr);
                    ASSERT_EQ(weight_dq->name(), "pd_op.dequantize_linear");
                    EXPECT_EQ(::pir::IntAttr(weight_dq, "axis"), 0);
                    ExpectInt8(weight_dq->operand_source(0));
                    weight_scale      = weight_dq->operand_source(1);
                    weight_zp         = weight_dq->operand_source(2);
                    auto * terminal_q = imported.outputs[0].defining_op();
                    ASSERT_NE(terminal_q, nullptr);
                    ASSERT_EQ(terminal_q->name(), "pd_op.quantize_linear");
                    EXPECT_EQ(terminal_q->operand_source(0), pool->result(0));
                    output_scale = terminal_q->operand_source(1);
                    output_zp    = terminal_q->operand_source(2);
                }
                EXPECT_EQ(::pir::ValueDims(weight_scale), (SpineDims{ shape.conv[3] }));
                EXPECT_EQ(::pir::ValueDims(weight_zp), (SpineDims{ shape.conv[3] }));
                EXPECT_TRUE(::pir::ValueDtype(weight_scale).isa<::pir::Float32Type>());
                ExpectInt8(weight_zp);
                const auto scales = imported.quantization_context.Read(weight_scale);
                ASSERT_EQ(scales.size(), static_cast<size_t>(shape.conv[3]));
                EXPECT_NE(scales.front(), scales[1]) << "Per-channel encoding must remain nonuniform";
                EXPECT_EQ(imported.quantization_context.Read(weight_zp), std::vector<double>(scales.size(), 0));
                EXPECT_EQ(imported.quantization_context.Read(output_scale), (std::vector<double>{ 0.125 }));
                EXPECT_EQ(imported.quantization_context.Read(output_zp), (std::vector<double>{ -128 }));
            }
        }
    }
}

TEST(TileCompilerFrontendStructureTest, UntiledResidualSharesFixedConvolutionInput) {
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        auto       graph = BuildMobileNetBlock(precision);
        const auto name  = graph->Name() + (precision == ModelPrecision::kF16 ? "_f16" : "_f32");
        SCOPED_TRACE(name);
        auto imported = SpineGraphImporter::Import(*graph);
        RunPassesFrontendCommon(imported);
        ::cinn::hlir::framework::TileCompilerOption option;
        option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
        option.num_threads = 1;
        // The same input feeds Conv's fixed full-IC read and Add's identity
        // read. With a full C tile both origins are zero, so lowering is legal.
        ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
        DumpProgram(*imported.program, name, "untiled_residual_lowered");
        bool shared_group = false;
        for (auto & op : *imported.program->block()) {
            auto dispatch = op.dyn_cast<::paddle::dialect::ParallelDispatchOp>();
            if (!dispatch) {
                continue;
            }
            bool has_conv = false, has_add = false;
            for (auto & member : *dispatch.body()) {
                has_conv |= member.name() == "pd_op.conv2d_im2col_mmt4d";
                has_add |= member.name() == "pd_op.add";
            }
            if (!has_conv || !has_add) {
                continue;
            }
            const auto type = op.result(0).type().dyn_cast<::pir::DenseTensorType>();
            ASSERT_TRUE(type);
            EXPECT_EQ(dispatch.parallel_tile_sizes(), ::common::vectorize<int64_t>(type.dims()));
            shared_group = true;
        }
        EXPECT_TRUE(shared_group) << "Conv and residual Add must exercise a shared untiled group";
    }
}

TEST_P(TileCompilerFrontendTest, EfficientNetSwishAndSe) {
    CheckBlock(BuildEfficientNetBlock, true);
}

TEST(TileCompilerFrontendStructureTest, CompositeQdqAcceptsIndependentEqualInitializers) {
    for (bool duplicate_feature_dq : { false, true }) {
        SCOPED_TRACE(duplicate_feature_dq);
        auto graph =
            BuildEfficientNetBlockQdqVariant(duplicate_feature_dq ? EfficientNetBlockCase::kDuplicatedFeatureDq :
                                                                    EfficientNetBlockCase::kIndependentQdqParameters);
        auto   imported          = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
        size_t independent_pairs = 0;
        for (auto * dq : FindOps(*imported.program, "pd_op.dequantize_linear")) {
            auto * q = dq->operand_source(0).defining_op();
            if (!q || q->name() != "pd_op.quantize_linear") {
                continue;
            }
            for (size_t slot : { 1u, 2u }) {
                ASSERT_NE(q->operand_source(slot), dq->operand_source(slot));
                ASSERT_EQ(q->operand_source(slot).type(), dq->operand_source(slot).type());
                const auto * q_data  = imported.quantization_context.Find(q->operand_source(slot));
                const auto * dq_data = imported.quantization_context.Find(dq->operand_source(slot));
                ASSERT_NE(q_data, nullptr);
                ASSERT_NE(dq_data, nullptr);
                ASSERT_EQ(*q_data, *dq_data);
            }
            ++independent_pairs;
        }
        ASSERT_GT(independent_pairs, 0u);
        // Three Swish feature edges and the SE feature edge must actually fork
        // through distinct DQ operations, not merely distinct parameter names.
        size_t duplicated_branches = 0;
        for (auto * op : FindOps(*imported.program, "pd_op.dequantize_linear")) {
            if (op->num_operands() != 3) {
                continue;
            }
            for (auto * other : FindOps(*imported.program, "pd_op.dequantize_linear")) {
                if (other == op || other->num_operands() != 3 || other->operand_source(0) != op->operand_source(0)) {
                    continue;
                }
                ASSERT_NE(other->result(0), op->result(0));
                EXPECT_TRUE(
                    ::pir::SameDequantizedValue(op->result(0), other->result(0), &imported.quantization_context));
                ++duplicated_branches;
            }
        }
        EXPECT_EQ(duplicated_branches, duplicate_feature_dq ? 8u : 0u);

        DumpProgram(*imported.program, graph->Name(), "imported");
        RunPassesFrontendCommon(imported);
        DumpProgram(*imported.program, graph->Name(), "optimized");
        EXPECT_EQ(FindOps(*imported.program, "pd_op.swish").size(), 2u);
        EXPECT_EQ(FindOps(*imported.program, "pd_op.sigmoid").size(), 0u);
        EXPECT_EQ(FindOps(*imported.program, "pd_op.se_module").size(), 1u);
        EXPECT_EQ(FindOps(*imported.program, "pd_op.conv2d").size(), 3u);
        ExpectBoundaries(imported, *graph);
        const auto initializer_count = imported.initializers.size();
        RunPassesFrontendCommon(imported);
        EXPECT_EQ(imported.initializers.size(), initializer_count);
        ExpectBoundaries(imported, *graph);
    }
}

TEST(TileCompilerFrontendStructureTest, CompositeQdqRequiresProvenEncodingAndAxisEquivalence) {
    for (const std::string variant :
         { "equal", "scale", "zp", "unknown", "dtype", "shape", "axis", "normalized_axis" }) {
        SCOPED_TRACE(variant);
        auto graph      = BuildEfficientNetBlockQdqVariant(EfficientNetBlockCase::kIndependentQdqParameters);
        auto imported   = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
        auto multiplies = FindOps(*imported.program, "pd_op.multiply");
        ASSERT_FALSE(multiplies.empty());
        auto * dq = multiplies.front()->operand_source(1).defining_op();
        ASSERT_EQ(dq->name(), "pd_op.dequantize_linear");
        auto * q = dq->operand_source(0).defining_op();
        ASSERT_EQ(q->name(), "pd_op.quantize_linear");
        auto & constants = imported.quantization_context;
        if (variant == "scale" || variant == "zp") {
            const auto value = dq->operand_source(variant == "scale" ? 1 : 2);
            ASSERT_FALSE(constants.data.at(value).empty());
            constants.data.at(value).front() ^= 1;  // Even one-bit scale differences are observable.
        } else if (variant == "unknown") {
            constants.data.erase(dq->operand_source(1));
        } else if (variant == "dtype" || variant == "shape") {
            auto       value = dq->operand_source(1);
            const auto old   = value.type().dyn_cast<::pir::DenseTensorType>();
            value.set_type(::pir::DenseTensorType::get(
                imported.program->module_op().ir_context(),
                variant == "dtype" ? ::pir::Type(::pir::Float16Type::get(imported.program->module_op().ir_context())) :
                                     old.dtype(),
                variant == "shape" ? ::common::make_ddim(std::vector<int64_t>{ 1, 1 }) : old.dims()));
        } else if (variant == "axis" || variant == "normalized_axis") {
            // Both spatial axes have extent 14. Equal bytes and equal extents
            // still cannot identify two different per-axis encoding maps.
            for (auto * op : { q, dq }) {
                for (size_t slot : { 1u, 2u }) {
                    auto       value = op->operand_source(slot);
                    const auto old   = value.type().dyn_cast<::pir::DenseTensorType>();
                    const auto bytes = constants.data.at(value);
                    value.set_type(::pir::DenseTensorType::get(imported.program->module_op().ir_context(), old.dtype(),
                                                               ::common::make_ddim(std::vector<int64_t>{ 14 })));
                    auto & vector = constants.data.at(value);
                    vector.clear();
                    for (int i = 0; i < 14; ++i) {
                        vector.insert(vector.end(), bytes.begin(), bytes.end());
                    }
                }
            }
            for (auto * op : { q, dq }) {
                op->set_attribute("quantize_type",
                                  ::pir::StrAttribute::get(imported.program->module_op().ir_context(), "perchannel"));
            }
            q->set_attribute("axis", ::pir::Int64Attribute::get(imported.program->module_op().ir_context(), -3));
            dq->set_attribute("axis", ::pir::Int64Attribute::get(imported.program->module_op().ir_context(),
                                                                 variant == "axis" ? 2 : 1));
        }
        std::vector<::pir::Operation *> wrappers;
        const auto                      skipped = ::pir::SkipQdq(dq->result(0), &wrappers, &constants);
        const bool                      matches = variant == "equal" || variant == "normalized_axis";
        EXPECT_EQ(skipped, matches ? q->operand_source(0) : dq->result(0));
        EXPECT_EQ(wrappers.size(), matches ? 2u : 0u);
        // Malformed dtype/shape cases above exercise the matcher guard only.
        if (variant == "dtype" || variant == "shape") {
            continue;
        }
        ::pir::PassManager pm(imported.program->module_op().ir_context());
        auto               pass = ::pir::CreateSwishFusionPass();
        pass->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr, &constants);
        pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
        pm.AddPass(std::move(pass));
        ASSERT_TRUE(pm.Run(imported.program.get()));
        EXPECT_EQ(FindOps(*imported.program, "pd_op.swish").size(), matches ? 3u : 2u);
    }
}

TEST(TileCompilerFrontendStructureTest, CompositeInputsRequireTheSameIntegerProducerAndEncoding) {
    for (const std::string variant :
         { "equal", "independent_equal", "different_input", "scale", "unknown", "dtype", "axis" }) {
        SCOPED_TRACE(variant);
        auto   graph      = BuildEfficientNetBlockQdqVariant(EfficientNetBlockCase::kDuplicatedFeatureDq);
        auto   imported   = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
        auto * context    = imported.program->module_op().ir_context();
        auto   sigmoids   = FindOps(*imported.program, "pd_op.sigmoid");
        auto   multiplies = FindOps(*imported.program, "pd_op.multiply");
        ASSERT_FALSE(sigmoids.empty());
        ASSERT_FALSE(multiplies.empty());
        const auto original   = sigmoids.front()->operand_source(0);
        auto       duplicated = multiplies.front()->operand_source(0);
        ASSERT_NE(original, duplicated);
        auto * dq           = original.defining_op();
        auto * duplicate_dq = duplicated.defining_op();
        ASSERT_EQ(dq->name(), "pd_op.dequantize_linear");
        ASSERT_EQ(duplicate_dq->name(), "pd_op.dequantize_linear");
        ASSERT_EQ(dq->operand_source(0), duplicate_dq->operand_source(0));
        auto & constants = imported.quantization_context;
        if (variant == "different_input") {
            // Same shape and encodings are not proof that two runtime tensors
            // contain the same codes. Keep this new input unknown to the context.
            duplicate_dq->operand(0).set_source(imported.program->block()->AddArg(dq->operand_source(0).type()));
        } else if (variant == "scale" || variant == "unknown" || variant == "independent_equal") {
            const auto scale = imported.program->block()->AddArg(dq->operand_source(1).type());
            if (variant != "unknown") {
                constants.data[scale] = constants.data.at(dq->operand_source(1));
                if (variant == "scale") {
                    constants.data.at(scale).front() ^= 1;
                }
            }
            duplicate_dq->operand(1).set_source(scale);
        } else if (variant == "dtype") {
            const auto type = duplicated.type().dyn_cast<::pir::DenseTensorType>();
            duplicated.set_type(::pir::DenseTensorType::get(context, ::pir::Float16Type::get(context), type.dims()));
        } else if (variant == "axis") {
            for (size_t slot : { 1u, 2u }) {
                const auto value  = dq->operand_source(slot);
                const auto type   = value.type().dyn_cast<::pir::DenseTensorType>();
                const auto vector = imported.program->block()->AddArg(::pir::DenseTensorType::get(
                    context, type.dtype(), ::common::make_ddim(std::vector<int64_t>{ 14 })));
                const auto bytes  = constants.data.at(value);
                for (int i = 0; i < 14; ++i) {
                    constants.data[vector].insert(constants.data[vector].end(), bytes.begin(), bytes.end());
                }
                dq->operand(slot).set_source(vector);
                duplicate_dq->operand(slot).set_source(vector);
            }
            dq->set_attribute("axis", ::pir::Int64Attribute::get(context, 1));
            duplicate_dq->set_attribute("axis", ::pir::Int64Attribute::get(context, 2));
        }
        const bool matches = variant == "equal" || variant == "independent_equal";
        EXPECT_EQ(::pir::SameDequantizedValue(original, duplicated, &constants), matches);
        if (variant == "dtype") {
            continue;  // Deliberately malformed consumer dtype tests only the proof guard.
        }
        ::pir::PassManager pm(context);
        auto               pass = ::pir::CreateSwishFusionPass();
        pass->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr, &constants);
        pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
        pm.AddPass(std::move(pass));
        ASSERT_TRUE(pm.Run(imported.program.get()));
        EXPECT_EQ(FindOps(*imported.program, "pd_op.swish").size(), matches ? 3u : 2u);
    }
}

TEST(TileCompilerFrontendStructureTest, CompositeQdqPreservesObservedInternalSigmoid) {
    auto graph    = BuildEfficientNetBlockQdqVariant(EfficientNetBlockCase::kDuplicatedFeatureDq);
    auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
    auto sigmoids = FindOps(*imported.program, "pd_op.sigmoid");
    ASSERT_FALSE(sigmoids.empty());
    const auto observed         = sigmoids.front()->result(0);
    const auto observed_feature = sigmoids.front()->operand_source(0);
    imported.outputs.push_back(observed_feature);
    imported.outputs.push_back(observed);
    ::pir::PassManager pm(imported.program->module_op().ir_context());
    auto               pass = ::pir::CreateSwishFusionPass();
    pass->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr, &imported.quantization_context);
    pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
    pm.AddPass(std::move(pass));
    ASSERT_TRUE(pm.Run(imported.program.get()));
    EXPECT_EQ(FindOps(*imported.program, "pd_op.swish").size(), 3u);
    EXPECT_EQ(imported.outputs.back(), observed);
    EXPECT_EQ(imported.outputs[imported.outputs.size() - 2], observed_feature);
    ASSERT_NE(observed_feature.defining_op(), nullptr);
    EXPECT_EQ(observed_feature.defining_op()->GetParent(), imported.program->block());
    ASSERT_NE(observed.defining_op(), nullptr);
    EXPECT_EQ(observed.defining_op()->GetParent(), imported.program->block());
}

void RunCompositePass(SpineGraphImportResult & imported, std::unique_ptr<::pir::Pass> pass) {
    ::pir::PassManager pm(imported.program->module_op().ir_context());
    pass->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr, &imported.quantization_context);
    pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
    pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kQuantizationInitializersAttr, &imported.initializers);
    pm.AddPass(std::move(pass));
    ASSERT_TRUE(pm.Run(imported.program.get()));
}

// Direct PIR keeps the arithmetic and external observations visible to the
// fusion pass, independently of importer or later canonicalization behavior.
struct LayerNormFusionFixture {
    SpineGraphImportResult    imported;
    ::pir::Value              x, gamma, beta, terminal;
    std::vector<::pir::Value> intermediates;

    explicit LayerNormFusionFixture(bool transpose          = false,
                                    bool reversed_pow       = false,
                                    bool terminal_output    = false,
                                    bool runtime_parameters = true) {
        auto * ctx = ::pir::IrContext::Instance();
        ::paddle::dialect::RegisterOperatorDialect();
        imported.program = std::make_unique<::pir::Program>(ctx);
        auto *     block = imported.program->block();
        const auto dtype = ::pir::Float32Type::get(ctx);
        const auto type  = [&](const SpineDims & dims) {
            return ::pir::MakeTensorType(ctx, dtype, dims);
        };
        const auto append = [&](const std::string & name, const std::vector<::pir::Value> & operands,
                                const SpineDims & dims, const ::pir::AttributeMap & attrs = {}) {
            auto * op = ::pir::Operation::Create(operands, attrs, { type(dims) }, ctx->GetRegisteredOpInfo(name));
            block->push_back(op);
            return op->result(0);
        };
        const SpineDims input_shape{ 2, 3, 4 };
        const SpineDims pivot_shape = transpose ? std::vector<int64_t>{ 3, 2, 4 } : input_shape;
        x                           = block->AddArg(type(input_shape));
        const auto gamma_input      = block->AddArg(type({ 4 }));
        const auto beta_input       = block->AddArg(type({ 4 }));
        const auto exponent = imported.quantization_context.RegisterF32(block, &imported.initializers, { 1 }, { 2 });
        const auto epsilon  = imported.quantization_context.RegisterF32(block, &imported.initializers, {}, { 1e-5f });
        const ::pir::AttributeMap reduction{
            { "axes",     ::pir::ArrayAttribute::get(ctx, { ::pir::Int64Attribute::get(ctx, -1) }) },
            { "keepdims", ::pir::Int64Attribute::get(ctx, 1)                                       }
        };
        const auto mean     = append("pd_op.mean", { x }, { 2, 3, 1 }, reduction);
        const auto centered = append("pd_op.subtract", { x, mean }, input_shape);
        intermediates       = { mean, centered };
        auto pivot          = centered;
        if (transpose) {
            pivot = append("pd_op.transpose",
                           {
                               centered
            },
                           pivot_shape,
                           { { "perm", ::pir::ArrayAttribute::get(ctx, { ::pir::Int64Attribute::get(ctx, 1),
                                                                         ::pir::Int64Attribute::get(ctx, 0),
                                                                         ::pir::Int64Attribute::get(ctx, 2) }) } });
            intermediates.push_back(pivot);
        }
        const auto square = append(
            "pd_op.pow",
            reversed_pow ? std::vector<::pir::Value>{ exponent, pivot } : std::vector<::pir::Value>{ pivot, exponent },
            pivot_shape);
        auto reduced_shape    = pivot_shape;
        reduced_shape.back()  = 1;
        const auto variance   = append("pd_op.mean", { square }, reduced_shape, reduction);
        const auto stabilized = append("pd_op.add", { variance, epsilon }, reduced_shape);
        const auto root       = append("pd_op.sqrt", { stabilized }, reduced_shape);
        const auto normalized = append("pd_op.divide", { pivot, root }, pivot_shape);
        // Both retained parameters are runtime results defined after mean1.
        gamma                 = runtime_parameters ? append("pd_op.relu", { gamma_input }, { 4 }) : gamma_input;
        const auto scaled     = append("pd_op.multiply", { normalized, gamma }, pivot_shape);
        beta                  = runtime_parameters ? append("pd_op.relu", { beta_input }, { 4 }) : beta_input;
        terminal              = append("pd_op.add", { scaled, beta }, pivot_shape);
        intermediates.insert(intermediates.end(), { square, variance, stabilized, root, normalized, scaled });
        imported.outputs = { terminal_output ? terminal : append("pd_op.relu", { terminal }, pivot_shape) };
    }

    void Run() { RunCompositePass(imported, ::pir::CreateLayerNormFusionPass()); }

    void ExpectTopologicalOrder() {
        std::vector<::pir::Operation *> seen;
        for (auto & op : *imported.program->block()) {
            for (uint32_t slot = 0; slot < op.num_operands(); ++slot) {
                auto * producer = op.operand_source(slot).defining_op();
                if (producer != nullptr) {
                    EXPECT_NE(std::find(seen.begin(), seen.end(), producer), seen.end())
                        << op.name() << " must follow runtime producer " << producer->name();
                }
            }
            seen.push_back(&op);
        }
    }
};

TEST(TileCompilerLayerNormFusionTest, ReversedPowRemainsUnfused) {
    LayerNormFusionFixture fixture(false, true, false, false);
    fixture.Run();
    EXPECT_TRUE(FindOps(*fixture.imported.program, "pd_op.layer_norm").empty())
        << "Pow(2, centered) is not the centered square used by LayerNorm";
    EXPECT_EQ(FindOps(*fixture.imported.program, "pd_op.pow").size(), 1u);
    fixture.ExpectTopologicalOrder();
}

TEST(TileCompilerLayerNormFusionTest, RuntimeParametersDominateFusedOperation) {
    for (const bool transpose : { false, true }) {
        SCOPED_TRACE(transpose);
        LayerNormFusionFixture fixture(transpose);
        fixture.Run();
        const auto fused = FindOps(*fixture.imported.program, "pd_op.layer_norm");
        ASSERT_EQ(fused.size(), 1u);
        EXPECT_EQ(fused.front()->operand_source(0), fixture.x);
        EXPECT_EQ(fused.front()->operand_source(1), fixture.gamma);
        EXPECT_EQ(fused.front()->operand_source(2), fixture.beta);
        EXPECT_TRUE(FindOps(*fixture.imported.program, "pd_op.mean").empty());
        EXPECT_TRUE(FindOps(*fixture.imported.program, "pd_op.pow").empty());
        EXPECT_EQ(FindOps(*fixture.imported.program, "pd_op.transpose").size(), transpose ? 1u : 0u);
        fixture.ExpectTopologicalOrder();
    }
}

TEST(TileCompilerLayerNormFusionTest, TerminalGraphOutputIsReplaced) {
    for (const bool transpose : { false, true }) {
        SCOPED_TRACE(transpose);
        LayerNormFusionFixture fixture(transpose, false, true);
        const auto             output_type = fixture.terminal.type();
        fixture.Run();
        const auto fused = FindOps(*fixture.imported.program, "pd_op.layer_norm");
        ASSERT_EQ(fused.size(), 1u);
        ASSERT_EQ(fixture.imported.outputs.size(), 1u);
        const auto output = fixture.imported.outputs.front();
        EXPECT_EQ(output.type(), output_type);
        ASSERT_NE(output.defining_op(), nullptr);
        EXPECT_EQ(output.defining_op()->name(), transpose ? "pd_op.transpose" : "pd_op.layer_norm");
        if (transpose) {
            EXPECT_EQ(output.defining_op()->operand_source(0), fused.front()->result(0));
            EXPECT_EQ(::pir::IntArrayAttr(output.defining_op(), "perm"), (std::vector<int64_t>{ 1, 0, 2 }));
        }
        fixture.ExpectTopologicalOrder();
    }
}

TEST(TileCompilerLayerNormFusionTest, ObservedIntermediatePreventsErasure) {
    // Export each internal value separately, including the optional view.
    // The final Add remains unobserved so it cannot mask the private-value guard.
    for (size_t observed_index = 0; observed_index < 9; ++observed_index) {
        SCOPED_TRACE(observed_index);
        LayerNormFusionFixture fixture(true);
        ASSERT_EQ(fixture.intermediates.size(), 9u);
        const auto observed = fixture.intermediates[observed_index];
        fixture.imported.outputs.push_back(observed);
        fixture.Run();
        ASSERT_TRUE(FindOps(*fixture.imported.program, "pd_op.layer_norm").empty());
        EXPECT_EQ(fixture.imported.outputs.back(), observed);
        EXPECT_EQ(observed.defining_op()->GetParent(), fixture.imported.program->block());
        fixture.ExpectTopologicalOrder();
    }
}

// Alter imported encodings rather than building a second model family: this
// exercises the actual concat/split fixture and its independent initializers.
TEST(TileCompilerFrontendStructureTest, ConcatRetargetsOnlyExclusiveComputeEncodings) {
    for (const std::string variant :
         { "direct", "integer", "shared_dq", "integer_output", "real_output", "invalid_later_q" }) {
        SCOPED_TRACE(variant);
        auto        graph       = BuildConcatSplitBlock(ModelPrecision::kQdqInt8);
        auto        imported    = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
        auto *      concat      = FindOps(*imported.program, "pd_op.concat").front();
        auto *      dq          = concat->operand_source(1).defining_op();
        auto *      q           = dq->operand_source(0).defining_op();
        const auto  old_real    = q->operand_source(0);
        const auto  old_integer = q->result(0);
        const float scale       = 0.25f;
        for (auto * boundary : { q, dq }) {
            auto & bytes = imported.quantization_context.data.at(boundary->operand_source(1));
            std::memcpy(bytes.data(), &scale, sizeof(scale));
        }
        if (variant == "shared_dq") {
            imported.outputs.push_back(dq->result(0));
        } else if (variant == "integer_output") {
            imported.outputs.push_back(old_integer);
        } else if (variant == "real_output") {
            imported.outputs.push_back(old_real);
        }
        if (variant == "integer") {
            RunCompositePass(imported, ::pir::CreateQdqFusionPass());
        }
        const auto constants      = imported.quantization_context.data;
        concat                    = FindOps(*imported.program, "pd_op.concat").front();
        const auto original_input = concat->operand_source(1);
        auto *     output_q       = concat->result(0).use_begin()->owner();
        const auto target_scale   = output_q->operand_source(1);
        const auto target_zp      = output_q->operand_source(2);
        if (variant == "invalid_later_q") {
            auto * later_dq = concat->operand_source(2).defining_op();
            auto * later_q  = later_dq->operand_source(0).defining_op();
            auto & context  = imported.quantization_context;
            later_dq->operand(1).set_source(
                context.RegisterF32(imported.program->block(), &imported.initializers, { 1 }, { 0.25f }));
            later_q->operand(1).set_source(
                context.RegisterF32(imported.program->block(), &imported.initializers, { 1 }, { -0.25f }));
            std::ostringstream before, after;
            imported.program->Print(before);
            EXPECT_THROW(RunCompositePass(imported, ::pir::CreateQdqLegalizePass()), std::invalid_argument);
            imported.program->Print(after);
            EXPECT_EQ(before.str(), after.str()) << "validate every branch before committing any replacement";
            continue;
        }
        RunCompositePass(imported, ::pir::CreateQdqLegalizePass());
        concat                = FindOps(*imported.program, "pd_op.concat").front();
        auto *     aligned_dq = concat->operand_source(1).defining_op();
        auto *     producer   = aligned_dq->operand_source(0).defining_op();
        const bool exclusive  = variant == "direct" || variant == "integer";
        if (exclusive) {
            // The compute output chooses the concat encoding directly; an
            // extra Q of the old DQ would retain the expensive conversion.
            EXPECT_EQ(producer->name(), variant == "direct" ? "pd_op.quantize_linear" : "pd_op.conv2d");
            EXPECT_EQ(producer->operand_source(producer->num_operands() - 2), target_scale);
            EXPECT_EQ(producer->operand_source(producer->num_operands() - 1), target_zp);
            if (variant == "direct") {
                EXPECT_EQ(producer->operand_source(0), old_real);
            }
        } else {
            EXPECT_EQ(producer->name(), "pd_op.quantize_linear");
            EXPECT_EQ(producer->operand_source(0), original_input)
                << "observed intermediate encodings must keep their conversion";
        }
        EXPECT_EQ(imported.quantization_context.data, constants) << "shared initializer payloads are immutable";
        std::ostringstream once, twice;
        imported.program->Print(once);
        RunCompositePass(imported, ::pir::CreateQdqLegalizePass());
        imported.program->Print(twice);
        EXPECT_EQ(once.str(), twice.str());
    }
}

TEST(TileCompilerFrontendStructureTest, QdqTransportLegalizesOnlyMismatchedEdgesBeforeFusion) {
    auto       graph     = BuildConcatSplitBlock(ModelPrecision::kQdqInt8);
    auto       imported  = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
    auto *     block     = imported.program->block();
    auto *     ctx       = imported.program->module_op().ir_context();
    auto *     concat    = FindOps(*imported.program, "pd_op.concat").front();
    auto *     split     = FindOps(*imported.program, "pd_op.split").front();
    auto &     data      = imported.quantization_context.data;
    const auto set_scale = [&](::pir::Value value, float scale) {
        auto & bytes = data.at(value);
        ASSERT_EQ(bytes.size(), sizeof(scale));
        std::memcpy(bytes.data(), &scale, sizeof(scale));
    };

    // The sections tensor is a structural operand, never a quantized input.
    const auto                 sections = block->AddArg(::pir::MakeTensorType(ctx, ::pir::Int64Type::get(ctx), { 3 }));
    const std::vector<int64_t> section_sizes{ 32, 32, 32 };
    data[sections].resize(section_sizes.size() * sizeof(int64_t));
    std::memcpy(data[sections].data(), section_sizes.data(), data[sections].size());
    imported.initializers.push_back(sections);
    imported.quantization_context.initializers.insert(sections);
    auto * split_with_sections = ::pir::Operation::Create(
        { split->operand_source(0), sections }, split->attributes(),
        { split->result(0).type(), split->result(1).type(), split->result(2).type() }, split->info());
    block->insert(::pir::Block::Iterator(*split), split_with_sections);
    for (size_t i = 0; i < split->num_results(); ++i) {
        split->result(i).ReplaceAllUsesWith(split_with_sections->result(i));
    }
    block->erase(::pir::Block::Iterator(*split));
    split = split_with_sections;

    std::vector<::pir::Value> original_inputs;
    for (size_t i = 0; i < concat->num_operands(); ++i) {
        original_inputs.push_back(concat->operand_source(i));
    }
    auto * concat_q = concat->result(0).use_begin()->owner();
    auto * split_dq = split->operand_source(0).defining_op();
    auto * split_q  = split->result(1).use_begin()->owner();
    ASSERT_EQ(concat_q->name(), "pd_op.quantize_linear");
    ASSERT_EQ(split_q->name(), "pd_op.quantize_linear");
    set_scale(original_inputs[0].defining_op()->operand_source(1), 0.25f);
    data.at(original_inputs[1].defining_op()->operand_source(2)) = { 4 };
    set_scale(split_q->operand_source(1), 0.0625f);
    // The third concat branch uses distinct SSA parameters with equal typed
    // payloads. It must not acquire a redundant QDQ wrapper.
    ASSERT_NE(original_inputs[2].defining_op()->operand_source(1), concat_q->operand_source(1));
    const auto canonical_scale = concat_q->operand_source(1);
    const auto canonical_zp    = concat_q->operand_source(2);
    const auto split_scale     = split_dq->operand_source(1);
    const auto split_zp        = split_dq->operand_source(2);
    const auto target_scale    = split_q->operand_source(1);
    const auto target_zp       = split_q->operand_source(2);
    // Inputs may be externally observed; only the concat input edges change.
    imported.outputs.push_back(original_inputs[1]);
    imported.outputs.push_back(original_inputs[0]);
    imported.outputs.push_back(split->result(2));
    const auto q_count  = FindOps(*imported.program, "pd_op.quantize_linear").size();
    const auto dq_count = FindOps(*imported.program, "pd_op.dequantize_linear").size();
    RunCompositePass(imported, ::pir::CreateQdqLegalizePass());
    concat = FindOps(*imported.program, "pd_op.concat").front();
    EXPECT_EQ(FindOps(*imported.program, "pd_op.quantize_linear").size(), q_count + 3);
    EXPECT_EQ(FindOps(*imported.program, "pd_op.dequantize_linear").size(), dq_count + 3);
    for (size_t i = 0; i < 2; ++i) {
        auto * dq = concat->operand_source(i).defining_op();
        ASSERT_EQ(dq->name(), "pd_op.dequantize_linear");
        auto * q = dq->operand_source(0).defining_op();
        ASSERT_EQ(q->name(), "pd_op.quantize_linear");
        EXPECT_EQ(q->operand_source(0), original_inputs[i]);
        EXPECT_EQ(q->operand_source(1), canonical_scale);
        EXPECT_EQ(q->operand_source(2), canonical_zp);
        EXPECT_EQ(dq->operand_source(1), canonical_scale);
        EXPECT_EQ(dq->operand_source(2), canonical_zp);
    }
    EXPECT_EQ(concat->operand_source(2), original_inputs[2]);
    auto * aligned_dq = split_q->operand_source(0).defining_op();
    ASSERT_EQ(aligned_dq->name(), "pd_op.dequantize_linear");
    auto * aligned_q = aligned_dq->operand_source(0).defining_op();
    ASSERT_EQ(aligned_q->name(), "pd_op.quantize_linear");
    EXPECT_EQ(aligned_q->operand_source(0), split->result(1));
    EXPECT_EQ(aligned_q->operand_source(1), split_scale);
    EXPECT_EQ(aligned_q->operand_source(2), split_zp);
    EXPECT_EQ(split_q->operand_source(1), target_scale);
    EXPECT_EQ(split_q->operand_source(2), target_zp);
    std::ostringstream once;
    imported.program->Print(once);
    RunCompositePass(imported, ::pir::CreateQdqLegalizePass());
    std::ostringstream twice;
    imported.program->Print(twice);
    EXPECT_EQ(twice.str(), once.str()) << "legalization must reach a fixed point";

    RunCompositePass(imported, ::pir::CreateQdqPropagatePass());
    RunCompositePass(imported, ::pir::CreateQdqFusionPass());
    concat = FindOps(*imported.program, "pd_op.concat").front();
    split  = FindOps(*imported.program, "pd_op.split").front();
    ExpectInt8(concat->result(0));
    for (size_t i = 0; i < concat->num_operands(); ++i) {
        ExpectInt8(concat->operand_source(i));
    }
    ExpectInt8(split->operand_source(0));
    ASSERT_EQ(split->num_operands(), 2u);
    EXPECT_EQ(split->operand_source(1), sections);
    for (size_t i = 0; i < split->num_results(); ++i) {
        ExpectInt8(split->result(i));
    }
    EXPECT_EQ(imported.outputs[imported.outputs.size() - 2], original_inputs[0]);
    const auto observed_split = imported.outputs.back();
    EXPECT_TRUE(::pir::ValueDtype(observed_split).isa<::pir::Float32Type>());
    ASSERT_EQ(observed_split.defining_op()->name(), "pd_op.dequantize_linear");
    EXPECT_EQ(observed_split.defining_op()->operand_source(0), split->result(2));
    // A different requested output encoding is a real requantization, and the
    // pass now absorbs the explicit DQ -> Q pair that carried it into one
    // operator holding the complete map (input pair first, then the requested
    // output pair). split_q is erased by that rewrite.
    auto       requantizes = FindOps(*imported.program, "pd_op.requantize_linear");
    const auto matched     = std::find_if(requantizes.begin(), requantizes.end(), [&](::pir::Operation * candidate) {
        return candidate->operand_source(0) == split->result(1);
    });
    ASSERT_NE(matched, requantizes.end());
    EXPECT_EQ((*matched)->operand_source(1), split_scale);
    EXPECT_EQ((*matched)->operand_source(2), split_zp);
    EXPECT_EQ((*matched)->operand_source(3), target_scale);
    EXPECT_EQ((*matched)->operand_source(4), target_zp);
}

TEST(TileCompilerFrontendStructureTest, QdqTransportRefusesUnprovedOrObservableEncodingChanges) {
    for (const std::string variant : { "float_output", "float_fanout", "conflicting_output", "unknown", "negative",
                                       "overflow", "underflow", "rank2_scalar" }) {
        SCOPED_TRACE(variant);
        auto        graph           = BuildConcatSplitBlock(ModelPrecision::kQdqInt8);
        auto        imported        = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
        auto *      concat          = FindOps(*imported.program, "pd_op.concat").front();
        auto *      split           = FindOps(*imported.program, "pd_op.split").front();
        auto *      q               = concat->result(0).use_begin()->owner();
        auto &      data            = imported.quantization_context.data;
        const float different_scale = 0.25f;
        auto &      input_scale     = data.at(concat->operand_source(0).defining_op()->operand_source(1));
        std::memcpy(input_scale.data(), &different_scale, sizeof(different_scale));
        if (variant == "float_output") {
            imported.outputs.push_back(concat->result(0));
        } else if (variant == "float_fanout") {
            auto * side = ::pir::CreateOpBefore(q, *imported.program->block(), "pd_op.add",
                                                { concat->result(0), concat->result(0) }, {}, concat->result(0).type());
            imported.outputs.push_back(side->result(0));
        } else if (variant == "conflicting_output") {
            const auto dq   = concat->operand_source(0).defining_op();
            auto *     side = ::pir::CreateOpBefore(q, *imported.program->block(), "pd_op.quantize_linear",
                                                    { concat->result(0), dq->operand_source(1), dq->operand_source(2) },
                                                    q->attributes(), q->result(0).type());
            imported.outputs.push_back(side->result(0));
        } else if (variant == "rank2_scalar") {
            // A one-element payload is not sufficient proof of scalar shape.
            // Reject it before the legalization fixed point can reinsert QDQ.
            auto * ctx = imported.program->module_op().ir_context();
            auto * dq  = split->operand_source(0).defining_op();
            for (auto * boundary : { q, dq }) {
                for (size_t slot : { 1u, 2u }) {
                    auto value = boundary->operand_source(slot);
                    value.set_type(::pir::MakeTensorType(ctx, ::pir::ValueDtype(value), { 1, 1 }));
                }
            }
        } else {
            // Neither transport direction may manufacture identity QDQ when
            // the canonical encoding cannot prove a finite int8 round trip.
            const auto split_scale = split->operand_source(0).defining_op()->operand_source(1);
            for (auto value : { q->operand_source(1), split_scale }) {
                if (variant == "unknown") {
                    data.erase(value);
                } else {
                    const float scale = variant == "negative" ? -0.125f :
                                        variant == "overflow" ? std::numeric_limits<float>::max() :
                                                                std::numeric_limits<float>::denorm_min();
                    auto &      bytes = data.at(value);
                    std::memcpy(bytes.data(), &scale, sizeof(scale));
                }
            }
        }
        std::ostringstream before;
        imported.program->Print(before);
        const auto outputs          = imported.outputs;
        const auto initializers     = imported.initializers;
        const auto constants        = data;
        bool       rejected_invalid = false;
        try {
            RunCompositePass(imported, ::pir::CreateQdqLegalizePass());
        } catch (const std::invalid_argument &) {
            rejected_invalid = true;
        }
        EXPECT_EQ(rejected_invalid, variant == "negative");
        std::ostringstream after;
        imported.program->Print(after);
        EXPECT_EQ(after.str(), before.str()) << "a refused legalization must leave the complete graph unchanged";
        EXPECT_EQ(imported.outputs, outputs);
        EXPECT_EQ(imported.initializers, initializers);
        EXPECT_EQ(data, constants);
    }
}

TEST(TileCompilerFrontendSETest, IndependentActivationsMatchImportedSpatialMean) {
    for (const std::string activation0 : { "relu", "swish", "sigmoid" }) {
        for (const std::string activation1 : { "relu", "swish", "sigmoid" }) {
            SCOPED_TRACE(activation0 + "/" + activation1);
            auto graph    = BuildSeActivationBlock(ModelPrecision::kF32, activation0, activation1);
            auto imported = SpineGraphImporter::Import(*graph);
            RunPassesFrontendCommon(imported);
            const auto ses = FindOps(*imported.program, "pd_op.se_module");
            ASSERT_EQ(ses.size(), 1u);
            EXPECT_EQ(ses[0]->attribute("activation0").dyn_cast<::pir::StrAttribute>().AsString(), activation0);
            EXPECT_EQ(ses[0]->attribute("activation1").dyn_cast<::pir::StrAttribute>().AsString(), activation1);
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.mean").empty());
        }
    }
}

TEST(TileCompilerFrontendSETest, WeightLayoutDependsOnTargetNotCompiledArtifacts) {
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        for (uint32_t inventory : { uint32_t{ 0 }, std::numeric_limits<uint32_t>::max() }) {
            SCOPED_TRACE(::testing::Message() << "precision=" << int(precision) << " inventory=" << inventory);
            auto graph    = BuildSeActivationBlock(precision, "relu", "sigmoid");
            auto imported = SpineGraphImporter::Import(*graph);
            RunPassesFrontendCommon(imported);
            auto target                = ::cinn::common::MakeSpacemiTTarget(spert::default_backend());
            target.kernel_capabilities = inventory;
            const auto caps            = ::cinn::hlir::framework::MakeTargetCapabilities(target);
            RunCompositePass(imported, ::cinn::dialect::ir::CreateOpSpecializationPass(target));
            const auto packs = FindOps(*imported.program, "pd_op.conv2d_mmt4d_pack_weight");
            ASSERT_EQ(packs.size(), 2u);
            const bool fp16 = precision == ModelPrecision::kF16;
            for (auto * pack : packs) {
                EXPECT_EQ(pack->attribute<::pir::Int64Attribute>("nb").data(), fp16 ? 32 : 16);
                EXPECT_EQ(pack->attribute<::pir::Int64Attribute>("kb").data(), 8);
                EXPECT_EQ(pack->attribute<::pir::BoolAttribute>("perm_inner").data(),
                          !fp16 || !caps.HasIme2() || caps.VlenBits() != 1024);
            }
        }
    }
}

TEST(TileCompilerFrontendSETest, LegacyDefaultsRejectMalformedActivationAttributes) {
    auto graph    = BuildSeActivationBlock(ModelPrecision::kF32, "swish", "sigmoid", false);
    auto imported = SpineGraphImporter::Import(*graph);
    RunPassesFrontendCommon(imported);
    const auto ops = FindOps(*imported.program, "pd_op.se_module");
    ASSERT_EQ(ops.size(), 1u);
    auto   se  = ops[0]->dyn_cast<::paddle::dialect::SEModuleOp>();
    auto * ctx = ops[0]->ir_context();
    ops[0]->erase_attribute("activation0");
    ops[0]->erase_attribute("activation1");
    EXPECT_EQ(se.activation0(), "swish");
    EXPECT_EQ(se.activation1(), "sigmoid");
    for (const char * name : { "activation0", "activation1" }) {
        for (const auto attr : { ::pir::Attribute(::pir::StrAttribute::get(ctx, "tanh")),
                                 ::pir::Attribute(::pir::Int64Attribute::get(ctx, 1)) }) {
            ops[0]->set_attribute(name, attr);
            if (std::string(name) == "activation0") {
                EXPECT_ANY_THROW(se.activation0());
            } else {
                EXPECT_ANY_THROW(se.activation1());
            }
            ops[0]->erase_attribute(name);
        }
    }
}

TEST(TileCompilerFrontendSETest, SpatialMeanRejectsNonSpatialOrMalformedReductions) {
    for (const std::string variant :
         { "negative_reversed", "channel", "batch", "duplicate", "out_of_range", "drop_rank", "axes_type",
           "axis_element_type", "axis_conflict", "keepdim_conflict", "keepdims_type" }) {
        SCOPED_TRACE(variant);
        auto       graph    = BuildSeActivationBlock(ModelPrecision::kF32, "relu", "sigmoid");
        auto       imported = SpineGraphImporter::Import(*graph);
        auto *     mean     = FindOps(*imported.program, "pd_op.mean").at(0);
        auto *     ctx      = mean->ir_context();
        const auto array    = [&](int64_t a, int64_t b) {
            return ::pir::ArrayAttribute::get(
                ctx, { ::pir::Int64Attribute::get(ctx, a), ::pir::Int64Attribute::get(ctx, b) });
        };
        if (variant == "negative_reversed") {
            mean->set_attribute("axes", array(-2, -3));
            mean->set_attribute("axis", array(2, 1));
        } else if (variant == "channel") {
            mean->set_attribute("axes", array(2, 3));
        } else if (variant == "batch") {
            mean->set_attribute("axes", array(0, 1));
        } else if (variant == "duplicate") {
            mean->set_attribute("axes", array(1, 1));
        } else if (variant == "out_of_range") {
            mean->set_attribute("axes", array(-7, 2));
        } else if (variant == "drop_rank") {
            mean->set_attribute("keepdims", ::pir::Int64Attribute::get(ctx, 0));
        } else if (variant == "axes_type") {
            mean->set_attribute("axes", ::pir::Int64Attribute::get(ctx, 1));
        } else if (variant == "axis_element_type") {
            mean->set_attribute("axes", ::pir::ArrayAttribute::get(ctx, { ::pir::StrAttribute::get(ctx, "1"),
                                                                          ::pir::Int64Attribute::get(ctx, 2) }));
        } else if (variant == "axis_conflict") {
            mean->set_attribute("axis", array(2, 3));
        } else if (variant == "keepdim_conflict") {
            mean->set_attribute("keepdim", ::pir::BoolAttribute::get(ctx, false));
        } else {
            mean->set_attribute("keepdims", ::pir::StrAttribute::get(ctx, "true"));
        }
        std::ostringstream before;
        imported.program->Print(before);
        RunCompositePass(imported, ::pir::CreateSEModuleFusionPass());
        if (variant == "negative_reversed") {
            EXPECT_EQ(FindOps(*imported.program, "pd_op.se_module").size(), 1u);
        } else {
            std::ostringstream after;
            imported.program->Print(after);
            EXPECT_EQ(before.str(), after.str());
        }
    }
}

TEST(TileCompilerFrontendSETest, EncodingsAndParameterizedActivationsRemainObservable) {
    for (const std::string variant : { "conv0_slot", "conv1_slot", "mul_slot", "internal_qdq", "swish_alpha",
                                       "swish_precision", "unknown_activation", "stride", "pads", "group_type" }) {
        SCOPED_TRACE(variant);
        auto graph    = BuildSeActivationBlock(ModelPrecision::kF32, "swish", "sigmoid");
        auto imported = SpineGraphImporter::Import(*graph);
        RunCompositePass(imported, ::pir::CreateSwishFusionPass());
        auto       convs      = FindOps(*imported.program, "pd_op.conv2d");
        auto *     activation = FindOps(*imported.program, "pd_op.swish").at(0);
        auto *     ctx        = activation->ir_context();
        auto *     block      = imported.program->block();
        const auto scale = imported.quantization_context.RegisterF32(block, &imported.initializers, { 1 }, { 0.1f });
        if (variant == "conv0_slot") {
            convs[0]->operand(3).set_source(scale);
        } else if (variant == "conv1_slot") {
            convs[1]->operand(3).set_source(scale);
        } else if (variant == "mul_slot") {
            FindOps(*imported.program, "pd_op.multiply").at(0)->operand(2).set_source(scale);
        } else if (variant == "swish_alpha") {
            activation->set_attribute("alpha", ::pir::FloatAttribute::get(ctx, 2.f));
        } else if (variant == "swish_precision") {
            activation->set_attribute("precision_mode", ::pir::Int64Attribute::get(ctx, 1));
        } else if (variant == "unknown_activation") {
            auto * other = ::pir::CreateOpBefore(activation, *block, "pd_op.tanh", { activation->operand_source(0) },
                                                 {}, activation->result(0).type());
            activation->result(0).ReplaceAllUsesWith(other->result(0));
            activation->Erase();
        } else if (variant == "stride" || variant == "pads") {
            const auto values = variant == "stride" ? std::vector<int64_t>{ 2, 1 } : std::vector<int64_t>{ 1, 0, 0, 0 };
            std::vector<::pir::Attribute> attrs;
            for (auto v : values) {
                attrs.push_back(::pir::Int64Attribute::get(ctx, v));
            }
            convs[0]->set_attribute(variant == "stride" ? "strides" : "pads", ::pir::ArrayAttribute::get(ctx, attrs));
        } else if (variant == "group_type") {
            convs[0]->set_attribute("group", ::pir::StrAttribute::get(ctx, "1"));
        } else {
            const auto value     = activation->operand_source(0);
            const auto real_type = value.type().dyn_cast<::pir::DenseTensorType>();
            const auto int_type  = ::pir::MakeTensorType(ctx, ::pir::Int8Type::get(ctx), ::pir::ValueDims(value));
            const auto zp        = block->AddArg(::pir::MakeTensorType(ctx, ::pir::Int8Type::get(ctx), { 1 }));
            auto *     q =
                ::pir::CreateOpBefore(activation, *block, "pd_op.quantize_linear", { value, scale, zp }, {}, int_type);
            auto * dq = ::pir::CreateOpBefore(activation, *block, "pd_op.dequantize_linear",
                                              { q->result(0), scale, zp }, {}, real_type);
            activation->operand(0).set_source(dq->result(0));
        }
        std::ostringstream before;
        imported.program->Print(before);
        RunCompositePass(imported, ::pir::CreateSEModuleFusionPass());
        std::ostringstream after;
        imported.program->Print(after);
        EXPECT_EQ(before.str(), after.str());
    }
}

TEST(TileCompilerFrontendSETest, ConvAndPoolEpiloguesRemainInTheOriginalChain) {
    for (const std::string variant : { "fc0_clip", "fc1_relu", "pool_relu", "params_only", "malformed" }) {
        SCOPED_TRACE(variant);
        auto   graph    = BuildSeActivationBlock(ModelPrecision::kF32, "relu", "sigmoid", false);
        auto   imported = SpineGraphImporter::Import(*graph);
        auto   convs    = FindOps(*imported.program, "pd_op.conv2d");
        auto * op       = variant == "pool_relu" ? FindOps(*imported.program, "pd_op.poolnd_global_avg").at(0) :
                                                   convs[variant == "fc1_relu" ? 1 : 0];
        auto * ctx      = op->ir_context();
        if (variant == "malformed") {
            op->set_attribute("activation", ::pir::Int64Attribute::get(ctx, 1));
        } else if (variant != "params_only") {
            op->set_attribute("activation", ::pir::StrAttribute::get(ctx, variant == "fc0_clip" ? "Clip" : "Relu"));
        }
        if (variant == "fc0_clip" || variant == "params_only") {
            op->set_attribute("activation_params",
                              ::pir::ArrayAttribute::get(ctx, { ::pir::FloatAttribute::get(ctx, -0.5f),
                                                                ::pir::FloatAttribute::get(ctx, 0.5f) }));
        }
        std::ostringstream before;
        imported.program->Print(before);
        RunCompositePass(imported, ::pir::CreateSEModuleFusionPass());
        std::ostringstream after;
        imported.program->Print(after);
        EXPECT_EQ(before.str(), after.str());
    }
}

TEST(TileCompilerFrontendSETest, LiveIntermediateAndCommutedMultiplyKeepTheirOutputs) {
    auto       graph    = BuildSeActivationBlock(ModelPrecision::kF32, "relu", "sigmoid");
    auto       imported = SpineGraphImporter::Import(*graph);
    auto *     relu     = FindOps(*imported.program, "pd_op.relu").at(0);
    const auto observed = relu->result(0);
    imported.outputs.push_back(observed);
    auto *     mul = FindOps(*imported.program, "pd_op.multiply").at(0);
    const auto x = mul->operand_source(0), gate = mul->operand_source(1);
    mul->operand(0).set_source(gate);
    mul->operand(1).set_source(x);
    RunCompositePass(imported, ::pir::CreateSEModuleFusionPass());
    ASSERT_EQ(FindOps(*imported.program, "pd_op.se_module").size(), 1u);
    EXPECT_EQ(imported.outputs.back(), observed);
    EXPECT_EQ(observed.defining_op(), relu);
    EXPECT_EQ(relu->GetParent(), imported.program->block());
}

TEST(TileCompilerFrontendStructureTest, QuantizedSePromotesValidCandidatesAndPreservesRejectedGraphs) {
    for (const std::string variant : { "valid", "unknown_gate", "unknown_output", "mismatched_output", "unknown_weight",
                                       "mul_output", "fanout", "invalid_output" }) {
        SCOPED_TRACE(variant);
        auto graph    = BuildEfficientNetBlockQdqVariant(EfficientNetBlockCase::kDuplicatedFeatureDq);
        auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
        RunCompositePass(imported, ::pir::CreateSwishFusionPass());
        auto multiplies = FindOps(*imported.program, "pd_op.multiply");
        ASSERT_EQ(multiplies.size(), 1u);
        auto * mul = multiplies.front();
        ASSERT_EQ(mul->result(0).use_count(), 1u);
        auto * q = mul->result(0).use_begin()->owner();
        ASSERT_EQ(q->name(), "pd_op.quantize_linear");
        auto & constants = imported.quantization_context;
        if (variant == "unknown_gate") {
            auto * dq = mul->operand_source(0).defining_op();
            ASSERT_EQ(dq->name(), "pd_op.dequantize_linear");
            auto * gate_q = dq->operand_source(0).defining_op();
            ASSERT_EQ(gate_q->name(), "pd_op.quantize_linear");
            // Same SSA still proves the wrapper uses one encoding, but cannot
            // supply the scalar payload the int8 binder requires.
            dq->operand(1).set_source(gate_q->operand_source(1));
            constants.data.erase(gate_q->operand_source(1));
        } else if (variant == "unknown_output") {
            constants.data.erase(q->operand_source(1));
        } else if (variant == "mismatched_output") {
            auto * dq = q->result(0).use_begin()->owner();
            ASSERT_EQ(dq->name(), "pd_op.dequantize_linear");
            ASSERT_NE(dq->operand_source(1), q->operand_source(1));
            constants.data.at(dq->operand_source(1)).front() ^= 1;
        } else if (variant == "unknown_weight") {
            // FC2 immediately precedes the final sigmoid, across its QDQ.
            auto *                          gate_dq = mul->operand_source(0).defining_op();
            std::vector<::pir::Operation *> wrappers;
            auto * sigmoid = ::pir::SkipQdq(gate_dq->result(0), &wrappers, &constants).defining_op();
            ASSERT_EQ(sigmoid->name(), "pd_op.sigmoid");
            auto * fc2 = ::pir::SkipQdq(sigmoid->operand_source(0), &wrappers, &constants).defining_op();
            ASSERT_EQ(fc2->name(), "pd_op.conv2d");
            auto * weight_dq = fc2->operand_source(1).defining_op();
            ASSERT_EQ(weight_dq->name(), "pd_op.dequantize_linear");
            constants.data.erase(weight_dq->operand_source(0));
        } else if (variant == "mul_output") {
            imported.outputs.push_back(mul->result(0));
        } else if (variant == "fanout") {
            auto * side = ::pir::CreateOpBefore(q, *imported.program->block(), "pd_op.add",
                                                { mul->result(0), mul->result(0) }, {}, mul->result(0).type());
            ASSERT_NE(side, nullptr);
            imported.outputs.push_back(side->result(0));
        } else if (variant == "invalid_output") {
            const float negative = -0.125f;
            auto &      bytes    = constants.data.at(q->operand_source(1));
            ASSERT_EQ(bytes.size(), sizeof(negative));
            std::memcpy(bytes.data(), &negative, sizeof(negative));
        }
        std::ostringstream before;
        imported.program->Print(before);
        const auto outputs          = imported.outputs;
        const auto initializers     = imported.initializers;
        const auto data             = constants.data;
        const auto membership       = constants.initializers;
        bool       rejected_invalid = false;
        try {
            RunCompositePass(imported, ::pir::CreateSEModuleFusionPass());
        } catch (const std::invalid_argument &) {
            rejected_invalid = true;
        }
        if (variant == "valid") {
            EXPECT_FALSE(rejected_invalid);
            const auto ses = FindOps(*imported.program, "pd_op.se_module");
            ASSERT_EQ(ses.size(), 1u);
            EXPECT_EQ(ses.front()->attribute("precision").dyn_cast<::pir::StrAttribute>().AsString(), "int8");
            continue;
        }
        EXPECT_EQ(rejected_invalid, variant == "invalid_output");
        std::ostringstream after;
        imported.program->Print(after);
        EXPECT_EQ(after.str(), before.str()) << "a rejected transient SE must preserve the complete original chain";
        EXPECT_EQ(imported.outputs, outputs);
        EXPECT_EQ(imported.initializers, initializers);
        EXPECT_EQ(constants.data, data);
        EXPECT_EQ(constants.initializers, membership);
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.se_module").empty());
        const auto surviving_qs = FindOps(*imported.program, "pd_op.quantize_linear");
        ASSERT_NE(std::find(surviving_qs.begin(), surviving_qs.end(), q), surviving_qs.end());
        EXPECT_EQ(q->operand_source(0), mul->result(0));
        DumpProgram(*imported.program, graph->Name() + "_" + variant, "se_rejected");
    }
}

TEST(TileCompilerFrontendStructureTest, QuantizedSeRejectsPartialEncodingsAndAcceptsCompleteDirectCandidates) {
    // Internal-only QDQ and either weight DQ must not fall through as floating SE.
    for (const std::string variant : { "internal", "weight0", "weight1", "binder" }) {
        SCOPED_TRACE(variant);
        const bool direct   = variant == "binder";
        auto       graph    = BuildEfficientNetBlock(direct ? ModelPrecision::kQdqInt8 : ModelPrecision::kF32);
        auto       imported = SpineGraphImporter::Import(
            *graph, direct ? BuildQdqModelInitializerData(*graph) : decltype(BuildQdqModelInitializerData(*graph)){});
        RunCompositePass(imported, ::pir::CreateSwishFusionPass());
        auto convs = FindOps(*imported.program, "pd_op.conv2d");
        ASSERT_EQ(convs.size(), 5u);
        auto *             block     = imported.program->block();
        auto *             ctx       = imported.program->module_op().ir_context();
        auto &             constants = imported.quantization_context;
        ::pir::Operation * q         = nullptr;
        if (direct) {
            auto * mul = FindOps(*imported.program, "pd_op.multiply").front();
            q          = mul->result(0).use_begin()->owner();
            std::vector<::pir::Value> operands(11);
            operands[0]    = mul->operand_source(1);
            operands[1]    = convs[2]->operand_source(1);
            operands[2]    = convs[2]->operand_source(2);
            operands[3]    = convs[3]->operand_source(1);
            operands[4]    = convs[3]->operand_source(2);
            auto * gate_dq = mul->operand_source(0).defining_op();
            operands[7]    = gate_dq->operand_source(1);
            operands[8]    = gate_dq->operand_source(2);
            ::pir::AttributeMap attrs;
            attrs["data_format"] = ::pir::StrAttribute::get(ctx, "NHWC");
            attrs["c0"]          = ::pir::Int64Attribute::get(ctx, 24);
            attrs["c1"]          = ::pir::Int64Attribute::get(ctx, 96);
            auto * se = ::pir::CreateOpBefore(q, *block, "pd_op.se_module", operands, attrs, mul->result(0).type());
            q->operand(0).set_source(se->result(0));
        } else {
            auto *       consumer = convs[variant == "weight1" ? 3 : 2];
            const size_t slot     = variant == "internal" ? 0 : 1;
            const auto   value    = consumer->operand_source(slot);
            const auto   type     = value.type().dyn_cast<::pir::DenseTensorType>();
            const auto   int_type = ::pir::DenseTensorType::get(ctx, ::pir::Int8Type::get(ctx), type.dims());
            const auto   scale    = constants.RegisterF32(block, &imported.initializers, { 1 }, { 0.125f });
            const auto   zp       = block->AddArg(::pir::DenseTensorType::get(ctx, ::pir::Int8Type::get(ctx),
                                                                              ::common::make_ddim(std::vector<int64_t>{ 1 })));
            constants.data[zp]    = { 3 };
            constants.initializers.insert(zp);
            imported.initializers.push_back(zp);
            ::pir::AttributeMap attrs;
            attrs["quantize_type"] = ::pir::StrAttribute::get(ctx, "pertensor");
            ::pir::Value encoded;
            if (variant == "internal") {
                encoded = ::pir::CreateOpBefore(consumer, *block, "pd_op.quantize_linear", { value, scale, zp }, attrs,
                                                int_type)
                              ->result(0);
            } else {
                encoded = block->AddArg(int_type);
                constants.initializers.insert(encoded);
                imported.initializers.push_back(encoded);
                constants.data[encoded].resize(
                    static_cast<size_t>(type.dims()[0] * type.dims()[1] * type.dims()[2] * type.dims()[3]), 0);
            }
            auto * dq = ::pir::CreateOpBefore(consumer, *block, "pd_op.dequantize_linear", { encoded, scale, zp },
                                              attrs, value.type());
            consumer->operand(slot).set_source(dq->result(0));
        }
        std::ostringstream before;
        imported.program->Print(before);
        const auto outputs      = imported.outputs;
        const auto initializers = imported.initializers;
        const auto bytes        = constants.data;
        const auto membership   = constants.initializers;
        if (direct) {
            bool committed = false;
            EXPECT_TRUE(::pir::TryFuseQdq(q, *block, &imported.outputs, constants, &imported.initializers, &committed));
            EXPECT_TRUE(committed);
            continue;
        } else {
            RunCompositePass(imported, ::pir::CreateSEModuleFusionPass());
        }
        std::ostringstream after;
        imported.program->Print(after);
        EXPECT_EQ(after.str(), before.str());
        EXPECT_EQ(imported.outputs, outputs);
        EXPECT_EQ(imported.initializers, initializers);
        EXPECT_EQ(constants.data, bytes);
        EXPECT_EQ(constants.initializers, membership);
    }
}

TEST(TileCompilerFrontendStructureTest, QuantizedSePreservesObservedQAndInternalOutputs) {
    auto graph    = BuildEfficientNetBlockQdqVariant(EfficientNetBlockCase::kDuplicatedFeatureDq);
    auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
    RunCompositePass(imported, ::pir::CreateSwishFusionPass());
    auto multiplies = FindOps(*imported.program, "pd_op.multiply");
    ASSERT_EQ(multiplies.size(), 1u);
    auto * mul = multiplies.front();
    auto * q   = mul->result(0).use_begin()->owner();
    ASSERT_EQ(q->name(), "pd_op.quantize_linear");
    std::vector<::pir::Operation *> wrappers;
    const auto sigmoid = ::pir::SkipQdq(mul->operand_source(0), &wrappers, &imported.quantization_context);
    ASSERT_EQ(sigmoid.defining_op()->name(), "pd_op.sigmoid");
    const auto feature = mul->operand_source(1);
    imported.outputs.push_back(sigmoid);
    imported.outputs.push_back(feature);
    imported.outputs.push_back(q->result(0));
    RunCompositePass(imported, ::pir::CreateSEModuleFusionPass());
    const auto ses = FindOps(*imported.program, "pd_op.se_module");
    ASSERT_EQ(ses.size(), 1u);
    EXPECT_EQ(imported.outputs.back(), ses.front()->result(0));
    EXPECT_EQ(imported.outputs[imported.outputs.size() - 2], feature);
    EXPECT_EQ(imported.outputs[imported.outputs.size() - 3], sigmoid);
    const auto sigmoids = FindOps(*imported.program, "pd_op.sigmoid");
    EXPECT_NE(std::find(sigmoids.begin(), sigmoids.end(), sigmoid.defining_op()), sigmoids.end());
    const auto dqs = FindOps(*imported.program, "pd_op.dequantize_linear");
    EXPECT_NE(std::find(dqs.begin(), dqs.end(), feature.defining_op()), dqs.end());
    DumpProgram(*imported.program, graph->Name(), "se_observed_outputs");
}

TEST(TileCompilerFrontendStructureTest, RuntimeBiasesRemainForwardInputsAndConstantDqStillFolds) {
    for (bool runtime : { false, true }) {
        SCOPED_TRACE(runtime ? "runtime_dense_bias" : "constant_dq_bias");
        auto graph    = BuildQdqInputTransposeHead(runtime ? QdqInputTransposeCase::kRuntimeBias :
                                                             QdqInputTransposeCase::kQuantizedBias);
        auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
        auto convs    = FindOps(*imported.program, "pd_op.conv2d");
        ASSERT_EQ(convs.size(), 1u);
        const auto          original = convs.front()->operand_source(2);
        std::vector<double> expected;
        if (!runtime) {
            auto * dq = original.defining_op();
            ASSERT_EQ(dq->name(), "pd_op.dequantize_linear");
            auto values = imported.quantization_context.Read(dq->operand_source(0));
            auto scales = imported.quantization_context.Read(dq->operand_source(1));
            auto zps    = imported.quantization_context.Read(dq->operand_source(2));
            for (size_t i = 0; i < values.size(); ++i) {
                expected.push_back(static_cast<float>((values[i] - zps[i]) * scales[i]));
            }
        }
        RunPassesFrontendCommon(imported);
        convs = FindOps(*imported.program, "pd_op.conv2d");
        ASSERT_EQ(convs.size(), 1u);
        EXPECT_EQ(convs.front()->attribute("precision").dyn_cast<::pir::StrAttribute>().AsString(), "int8");
        const auto bias = convs.front()->operand_source(2);
        if (runtime) {
            EXPECT_EQ(bias, original);
            EXPECT_FALSE(imported.quantization_context.IsInitializer(bias));
            EXPECT_EQ(imported.quantization_context.Find(bias), nullptr);
        } else {
            EXPECT_NE(bias, original);
            EXPECT_TRUE(imported.quantization_context.IsInitializer(bias));
            EXPECT_EQ(imported.quantization_context.Read(bias), expected);
        }
    }
    for (size_t arity : { 2u, 4u }) {
        SCOPED_TRACE("explicit_bias_dq_arity=" + std::to_string(arity));
        auto graph    = BuildQdqInputTransposeHead(QdqInputTransposeCase::kQuantizedBias);
        auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
        auto convs    = FindOps(*imported.program, "pd_op.conv2d");
        ASSERT_EQ(convs.size(), 1u);
        auto * conv        = convs.front();
        auto * original_dq = conv->operand_source(2).defining_op();
        ASSERT_EQ(original_dq->name(), "pd_op.dequantize_linear");
        std::vector<::pir::Value> operands{ original_dq->operand_source(0), original_dq->operand_source(1) };
        while (operands.size() < arity) {
            operands.push_back(original_dq->operand_source(2));
        }
        // These arities are not valid explicit PIR DQ. Bypass construction
        // verification only to exercise the single-op binder's rejection; do
        // not run a pass manager/lower or broaden the imported DQ contract.
        auto * malformed = ::pir::Operation::Create(
            operands, original_dq->attributes(), { original_dq->result(0).type() },
            original_dq->ir_context()->GetRegisteredOpInfo("pd_op.dequantize_linear"), 0, {}, false);
        imported.program->block()->insert(::pir::Block::Iterator(*conv), malformed);
        conv->operand(2).set_source(malformed->result(0));
        auto * q = conv->result(0).use_begin()->owner();
        ASSERT_EQ(q->name(), "pd_op.quantize_linear");
        const auto initializers   = imported.initializers;
        const auto data           = imported.quantization_context.data;
        bool       commit_started = true;
        ASSERT_FALSE(::pir::TryFuseQdq(q, *imported.program->block(), &imported.outputs, imported.quantization_context,
                                       &imported.initializers, &commit_started));
        EXPECT_FALSE(commit_started);
        EXPECT_EQ(q->operand_source(0), conv->result(0));
        EXPECT_EQ(conv->operand_source(2), malformed->result(0));
        EXPECT_EQ(imported.initializers, initializers);
        EXPECT_EQ(imported.quantization_context.data, data);
    }
    auto graph    = BuildEfficientNetBlockQdqVariant(EfficientNetBlockCase::kRuntimeBias);
    auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
    ASSERT_EQ(imported.inputs.size(), 6u);
    const auto original_inputs = imported.inputs;
    RunPassesFrontendCommon(imported);
    EXPECT_TRUE(FindOps(*imported.program, "pd_op.se_module").empty());
    const auto convs = FindOps(*imported.program, "pd_op.conv2d");
    ASSERT_EQ(convs.size(), 5u);  // Both SE FCs retain the ordinary runtime bias contract.
    EXPECT_EQ(convs[2]->operand_source(2), original_inputs[3]);
    EXPECT_EQ(convs[3]->operand_source(2), original_inputs[4]);
    for (auto * conv : convs) {
        EXPECT_EQ(conv->attribute("precision").dyn_cast<::pir::StrAttribute>().AsString(), "int8");
    }
    for (size_t i = 1; i < original_inputs.size(); ++i) {
        EXPECT_FALSE(imported.quantization_context.IsInitializer(original_inputs[i]));
        EXPECT_EQ(imported.quantization_context.Find(original_inputs[i]), nullptr);
    }
    ::cinn::hlir::framework::TileCompilerOption option;
    option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
    auto lowered  = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
    ::cinn::backends::SpineEmitCHostConfig config;
    config.region_id = 1;
    config.grid_size = option.num_threads;
    SpineArchInfoDef arch{ .value = 0 };
    SpineCoreInfo::GetSpineCoreArchInfo(
        arch, SpineCoreArchID(spert::backend_info(option.target.backend_handle()).core_arch_id));
    config.arch                             = arch.value;
    config.input_tensor_count               = imported.inputs.size();
    config.initializer_tensor_count         = imported.initializers.size();
    config.output_tensor_count              = imported.outputs.size();
    const auto                      request = ::cinn::backends::BuildSpineEmitCRequest(lowered, config);
    ::cinn::backends::CodeGenCSpine codegen(option.target);
    const auto                      unit = codegen.CompileSpine(lowered.module, request);
    const auto forward_pos               = unit.forward_source.find("extern \"C\" int SpineTileCompilerForward_");
    ASSERT_NE(forward_pos, std::string::npos);
    const auto forward = unit.forward_source.substr(forward_pos);
    // Ordinary integer FC bias preparation remains in Forward; there is no SE half cast.
    EXPECT_EQ(forward.find("spe_cast<float, _spe_fp16_>"), std::string::npos);
    for (size_t i = 1; i < original_inputs.size(); ++i) {
        const auto binding = std::find_if(lowered.argument_bindings.begin(), lowered.argument_bindings.end(),
                                          [&](const auto & value) { return value.value == original_inputs[i]; });
        ASSERT_NE(binding, lowered.argument_bindings.end());
        EXPECT_EQ(binding->role, ::cinn::hlir::framework::TileCompilerArgumentRole::kInput);
    }
    DumpProgram(*imported.program, graph->Name(), "runtime_bias_lowered");
}

INSTANTIATE_TEST_SUITE_P(Precisions,
                         TileCompilerFrontendTest,
                         ::testing::Values(ModelPrecision::kF32, ModelPrecision::kF16, ModelPrecision::kQdqInt8),
                         [](const ::testing::TestParamInfo<ModelPrecision> & info) {
                             switch (info.param) {
                                 case ModelPrecision::kF32:
                                     return "F32";
                                 case ModelPrecision::kF16:
                                     return "F16";
                                 case ModelPrecision::kQdqInt8:
                                     return "QdqInt8";
                             }
                             return "Unknown";
                         });

TEST(TileCompilerFrontendStructureTest, TransposeAndElementwisePreserveBoundaryShape) {
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        const auto suffix = precision == ModelPrecision::kF16 ? "_f16" : "_f32";
        for (const auto scenario :
             { ViewCase::kSingleAxisTranspose, ViewCase::kAdjacentAxisTranspose, ViewCase::kCopyOnlyPermute }) {
            SCOPED_TRACE(static_cast<int>(scenario));
            auto       graph    = BuildViewBlock(precision, scenario);
            auto       imported = SpineGraphImporter::Import(*graph, BuildViewBlockInitializerData(*graph));
            const auto name     = graph->Name() + suffix;
            ExpectBoundaries(imported, *graph);
            DumpProgram(*imported.program, name, "imported");
            RunPassesFrontendCommon(imported);
            DumpProgram(*imported.program, name, "optimized");
            ExpectBoundaries(imported, *graph);
        }
        auto       graph    = BuildElementwiseBlock(precision);
        auto       imported = SpineGraphImporter::Import(*graph);
        const auto name     = graph->Name() + suffix;
        SCOPED_TRACE(name);
        ExpectBoundaries(imported, *graph);
        DumpProgram(*imported.program, name, "imported");
        RunPassesFrontendCommon(imported);
        DumpProgram(*imported.program, name, "optimized");
        ExpectBoundaries(imported, *graph);
    }
}

std::vector<::spacemit::framework::SpineNode *> FindSpineOps(const ::spacemit::framework::SpineGraph & graph,
                                                             const std::string &                       op) {
    std::vector<::spacemit::framework::SpineNode *> result;
    for (auto * node : graph.GetSpineNodes()) {
        if (node->OpType() == op) {
            result.push_back(node);
        }
    }
    return result;
}

// The installed ORT headers expose ISink, but not its internal stream sinks.

class TileCompilerBackendOptimizationTest : public ::testing::Test {
  protected:
    void Check(QdqInputTransposeCase variant,
               bool                  tile,
               bool                  expect_expand,
               float                 transpose_scale = 0.125f,
               int8_t                transpose_zp    = 3) {
        auto graph    = BuildQdqInputTransposeHead(variant);
        auto payloads = BuildQdqModelInitializerData(*graph);
        std::memcpy(payloads.at("transposed_scale").data(), &transpose_scale, sizeof(transpose_scale));
        std::memcpy(payloads.at("transposed_zp").data(), &transpose_zp, sizeof(transpose_zp));

        // The production transformer reads original ONNX constants while
        // mutating a separate SpineGraph whose layout was already normalized.
        // Preserve exactly that separation instead of testing bare partition.
        ONNX_NAMESPACE::ModelProto proto;
        proto.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
        proto.add_opset_import()->set_version(13);
        graph->ToProto(*proto.mutable_graph());
        for (const auto * tensor : graph->GetGraphInitializers()) {
            auto * initializer = proto.mutable_graph()->add_initializer();
            initializer->set_name(tensor->Name());
            initializer->set_data_type(tensor->Type() == ::spacemit::core::dtype::kInt8 ?
                                           ONNX_NAMESPACE::TensorProto_DataType_INT8 :
                                           ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
            for (auto dim : tensor->Dim()) {
                initializer->add_dims(dim);
            }
            const auto & bytes = payloads.at(tensor->Name());
            initializer->set_raw_data(bytes.data(), bytes.size());
        }
        const auto dump_phase = [&](const std::string & phase) {
            if (!test_helpers::TileCompilerTestDumpIr()) {
                return;
            }
            const auto artifact = "tile_compiler_backend_" + std::to_string(static_cast<int>(variant)) +
                                  (tile ? "_tile" : "_default") + "_" + std::to_string(transpose_scale) + "_" +
                                  std::to_string(transpose_zp) + "_" + phase + ".onnx";
            const auto path = std::filesystem::path(::spacemit::utils::ResolveSpacemitEpDumpPath(
                (std::filesystem::path(".dump") / artifact).string(), artifact));
            if (path.has_parent_path()) {
                std::filesystem::create_directories(path.parent_path());
            }
            auto snapshot = proto;
            snapshot.clear_graph();
            graph->ToProto(*snapshot.mutable_graph());
            for (const auto & initializer : proto.graph().initializer()) {
                *snapshot.mutable_graph()->add_initializer() = initializer;
            }
            std::ofstream stream(path, std::ios::binary);
            ASSERT_TRUE(snapshot.SerializeToOstream(&stream) && stream.good()) << path;
        };
        dump_phase("original");
        SpineGraphTestBuilder model(proto);
        graph->Source() = model.Graph().Source();
        for (const auto & [name, initializer] : model.Graph().Initializers()) {
            graph->CopyInitializerFrom(model.Graph(), name);
        }
        SpineArchInfoDef arch{ .value = 0 };
        arch.fields.core_arch_id = SpineCoreArchID::CoreArchA100;
        // This layout/quantization fixture requires no backend shared memory.
        ::spacemit::optimizer::SpineGraphTransformer transformer(false, true, 0, {}, arch, 0);

        const auto                                    original_inputs  = graph->GetGraphInputs();
        const auto                                    original_outputs = graph->GetGraphOutputs();
        std::vector<std::pair<SpineDims, DLDataType>> boundaries;
        for (const auto * tensor : original_inputs) {
            boundaries.emplace_back(tensor->Dim(), tensor->Type());
        }
        for (const auto * tensor : original_outputs) {
            boundaries.emplace_back(tensor->Dim(), tensor->Type());
        }
        if (!tile) {
            transformer.Apply(*graph);
        }
        dump_phase("transformed");
        // Production bypasses this transformer when TileCompiler is enabled.
        // Default performs its layout expansion before backend partitioning.
        ASSERT_EQ(FindSpineOps(*graph, expect_expand ? "TransposeExpand" : "Transpose").size(), 1u);
        ASSERT_EQ(FindSpineOps(*graph, expect_expand ? "ConvExpand" : "Conv").size(), 1u);

        ::spacemit::backend::DefaultImplBackend              default_backend;
        ::spacemit::backend::TileCompilerBackend             tile_backend;
        std::vector<::spacemit::backend::SpineImplBackend *> backends{ &default_backend };
        if (tile) {
            backends.push_back(&tile_backend);
        }
        ::spacemit::backend::SpineGraphBackendPartitioner(backends).Apply(*graph);
        dump_phase("backend");
        std::string error;
        ASSERT_TRUE(graph->Validate(&error)) << error;

        const ::spacemit::framework::SpineGraph * semantic_graph = graph.get();
        if (tile) {
            ASSERT_EQ(graph->GetSpineNodes().size(), 1u);
            auto * region = graph->GetSpineNodes().front();
            ASSERT_EQ(region->OpType(), "CINN") << "Tile must select the ordinary semantic graph before expansion";
            semantic_graph = static_cast<const ::spacemit::framework::SpineGraph *>(region->GetGraphHandle());
            ASSERT_NE(semantic_graph, nullptr);
        }
        ASSERT_EQ(FindSpineOps(*semantic_graph, "TransposeExpand").size(), expect_expand ? 1u : 0u);
        ASSERT_EQ(FindSpineOps(*semantic_graph, "ConvExpand").size(), expect_expand ? 1u : 0u);
        const auto transposes = FindSpineOps(*semantic_graph, expect_expand ? "TransposeExpand" : "Transpose");
        const auto convs      = FindSpineOps(*semantic_graph, expect_expand ? "ConvExpand" : "Conv");
        ASSERT_EQ(transposes.size(), 1u);
        ASSERT_EQ(convs.size(), 1u);
        if (expect_expand) {
            // Prevent a blanket-disable fix from passing: Default must retain
            // the legal integer kernel and its relocated padding contract.
            EXPECT_EQ(transposes.front()->Input(0).GetProducer().GetNode()->Input(0).Type(),
                      ::spacemit::core::dtype::kInt8);
            EXPECT_EQ(transposes.front()->Attributes().at("channel_align").i(), 4);
            EXPECT_EQ(transposes.front()->Attributes().at("pads").ints_size(), 4);
            EXPECT_EQ(convs.front()->Attributes().count("pads"), 0u);
        } else {
            EXPECT_EQ(transposes.front()->Attributes().count("channel_align"), 0u);
            EXPECT_EQ(transposes.front()->Attributes().count("pads"), 0u);
            ASSERT_EQ(convs.front()->Attributes().at("pads").ints_size(), 4);
            for (auto pad : convs.front()->Attributes().at("pads").ints()) {
                EXPECT_EQ(pad, 1);
            }
        }
        // Neither the implementation rewrite nor CINN extraction can change
        // declared boundary dtype/shape to hide a FLOAT-to-INT8 ABI mismatch.
        ASSERT_EQ(graph->GetGraphInputs().size(), original_inputs.size());
        ASSERT_EQ(graph->GetGraphOutputs().size(), original_outputs.size());
        size_t index = 0;
        for (auto * tensor : graph->GetGraphInputs()) {
            EXPECT_EQ(tensor->Dim(), boundaries[index].first);
            EXPECT_EQ(tensor->Type(), boundaries[index++].second);
        }
        for (auto * tensor : graph->GetGraphOutputs()) {
            EXPECT_EQ(tensor->Dim(), boundaries[index].first);
            EXPECT_EQ(tensor->Type(), boundaries[index++].second);
        }
    }
};

// One matrix over the same fixture: who owns the layout expansion, and which
// observable boundaries survive that decision.
TEST_F(TileCompilerBackendOptimizationTest, LayoutOwnershipAndObservedBoundaries) {
    // Default owns the legal quantized expansion and keeps its integer kernel.
    Check(QdqInputTransposeCase::kQuantizedInput, false, true);
    Check(QdqInputTransposeCase::kQuantizedBias, false, true);
    // Missing kernel_shape must read OIHW's final two dimensions. With IC=3,
    // the incorrect [IC, KH] fallback misidentifies 3x5 as an eligible 3x3.
    for (auto variant :
         { QdqInputTransposeCase::kImplicitSquareKernel, QdqInputTransposeCase::kImplicitNonSquareKernel }) {
        SCOPED_TRACE(static_cast<int>(variant));
        Check(variant, false, variant == QdqInputTransposeCase::kImplicitSquareKernel);
    }
    // Tile takes the ordinary semantic graph before any expansion.
    Check(QdqInputTransposeCase::kQuantizedInput, true, false);
    Check(QdqInputTransposeCase::kFloatInput, true, false);
    // Distinct encodings, side consumers, observed intermediates and runtime
    // biases all survive the Tile rewrite unchanged.
    for (auto variant : { QdqInputTransposeCase::kFloatInput, QdqInputTransposeCase::kSideConsumer,
                          QdqInputTransposeCase::kIntermediateOutput, QdqInputTransposeCase::kRuntimeBias }) {
        SCOPED_TRACE(static_cast<int>(variant));
        Check(variant, true, false);
    }
    Check(QdqInputTransposeCase::kQuantizedInput, true, false, 0.25f);
    Check(QdqInputTransposeCase::kQuantizedInput, true, false, 0.125f, 4);
}

TEST(TileCompilerFrontendPreparationTest, ConstantDequantizedWeightsStayWithTheirInitPack) {
    for (auto storage : { ::spacemit::core::dtype::kInt8, ::spacemit::core::dtype::kInt32 }) {
        for (auto real : { ::spacemit::core::dtype::kFloat32, ::spacemit::core::dtype::kFloat16 }) {
            SCOPED_TRACE(static_cast<int>(storage));
            SCOPED_TRACE(static_cast<int>(real));
            auto graph    = BuildDequantizedWeightConv(storage, real);
            auto imported = SpineGraphImporter::Import(*graph);
            if (real == ::spacemit::core::dtype::kFloat16) {
                // Direct PIR clients may request fp16 DQ with f32 encoding.
                // Exercise normalization independently of the ONNX fixture's
                // explicit DQ-f32 -> Cast-fp16 sequence.
                const auto casts = FindOps(*imported.program, "pd_op.cast");
                ASSERT_EQ(casts.size(), 1u);
                auto * cast = casts.front();
                auto   dq   = cast->operand_source(0);
                dq.set_type(cast->result(0).type());
                cast->result(0).ReplaceAllUsesWith(dq);
                cast->Erase();
            }
            ::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {});
            DumpProgram(*imported.program,
                        "constant_dq_" + std::to_string(static_cast<int>(storage)) +
                            (real == ::spacemit::core::dtype::kFloat32 ? "_f32" : "_f16"),
                        "stage2");
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.dequantize_linear").empty());
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.conv2d_mmt4d_pack_weight").empty());
            const auto inits = FindOps(*imported.program, "pd_op.module_init");
            ASSERT_EQ(inits.size(), 1U);
            ::pir::Operation * dequantize = nullptr;
            ::pir::Operation * pack       = nullptr;
            for (auto & op : *inits.front()->dyn_cast<::paddle::dialect::ModuleInitOp>().body()) {
                if (op.name() == "pd_op.dequantize_linear") {
                    dequantize = &op;
                }
                if (op.name() == "pd_op.conv2d_mmt4d_pack_weight") {
                    pack = &op;
                }
            }
            ASSERT_NE(dequantize, nullptr);
            ASSERT_NE(pack, nullptr);
            EXPECT_TRUE(
                dequantize->result(0).type().dyn_cast<::pir::DenseTensorType>().dtype().isa<::pir::Float32Type>());
            EXPECT_TRUE(dequantize->operand_source(1)
                            .type()
                            .dyn_cast<::pir::DenseTensorType>()
                            .dtype()
                            .isa<::pir::Float32Type>());
            EXPECT_EQ(dequantize->operand_source(0).type().dyn_cast<::pir::DenseTensorType>().dtype(),
                      dequantize->operand_source(2).type().dyn_cast<::pir::DenseTensorType>().dtype());
            if (real == ::spacemit::core::dtype::kFloat16) {
                // DQ keeps f32 scale; the normal Cast owns the final fp16 rounding.
                auto * cast = pack->operand_source(0).defining_op();
                ASSERT_NE(cast, nullptr);
                EXPECT_EQ(cast->name(), "pd_op.cast");
                EXPECT_EQ(cast->operand_source(0), dequantize->result(0));
                EXPECT_TRUE(
                    cast->result(0).type().dyn_cast<::pir::DenseTensorType>().dtype().isa<::pir::Float16Type>());
            } else {
                EXPECT_EQ(pack->operand_source(0), dequantize->result(0));
            }
            const auto convs = FindOps(*imported.program, "pd_op.conv2d_im2col_mmt4d");
            ASSERT_EQ(convs.size(), 1U);
            EXPECT_EQ(convs.front()->attribute("precision").dyn_cast<::pir::StrAttribute>().AsString(), "float");
            ExpectBoundaries(imported, *graph);
        }
    }
}

TEST(TileCompilerFrontendPreparationTest, ExplicitActivationRetainsFloatQdqAndPreparedWeights) {
    for (auto variant : { QdqInputTransposeCase::kQuantizedInput, QdqInputTransposeCase::kActivationEmpty,
                          QdqInputTransposeCase::kActivationNone, QdqInputTransposeCase::kPreMinmaxParams,
                          QdqInputTransposeCase::kActivationClip, QdqInputTransposeCase::kActivationMalformed }) {
        const auto name = "qdq_activation_" + std::to_string(static_cast<int>(variant));
        SCOPED_TRACE(name);
        auto graph    = BuildQdqInputTransposeHead(variant);
        auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
        RunPassesFrontendCommon(imported);
        DumpProgram(*imported.program, name, "optimized");
        const bool real_activation =
            variant == QdqInputTransposeCase::kActivationClip || variant == QdqInputTransposeCase::kActivationMalformed;
        const auto convs = FindOps(*imported.program, "pd_op.conv2d");
        ASSERT_EQ(convs.size(), 1u);
        auto * conv = convs.front();
        EXPECT_EQ(conv->attribute("precision").dyn_cast<::pir::StrAttribute>().AsString(),
                  real_activation ? "float" : "int8");
        if (!real_activation) {
            ExpectInt8(conv->operand_source(0));
            ExpectInt8(conv->operand_source(1));
            ExpectInt8(conv->result(0));
        } else {
            EXPECT_TRUE(conv->result(0).type().dyn_cast<::pir::DenseTensorType>().dtype().isa<::pir::Float32Type>());
            ASSERT_NE(conv->operand_source(0).defining_op(), nullptr);
            EXPECT_EQ(conv->operand_source(0).defining_op()->name(), "pd_op.dequantize_linear");
            ASSERT_EQ(conv->result(0).use_count(), 1u);
            EXPECT_EQ(conv->result(0).use_begin()->owner()->name(), "pd_op.quantize_linear");
        }
        ExpectBoundaries(imported, *graph);
        const auto initializer_count = imported.initializers.size();
        RunPassesFrontendCommon(imported);
        EXPECT_EQ(imported.initializers.size(), initializer_count) << "rejected fusion must not accumulate constants";

        // A malformed attribute only exercises conservative fusion rejection.
        // Clip is executable: its exact bounds must reach the float epilogue,
        // while constant weight DQ and pack stay together in module_init.
        if (variant != QdqInputTransposeCase::kActivationClip) {
            continue;
        }
        ::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {});
        DumpProgram(*imported.program, name, "stage2");
        auto       specialized = FindOps(*imported.program, "pd_op.conv2d_im2col_mmt4d");
        const auto direct      = FindOps(*imported.program, "pd_op.conv2d_direct");
        specialized.insert(specialized.end(), direct.begin(), direct.end());
        ASSERT_EQ(specialized.size(), 1u);
        EXPECT_EQ(specialized.front()->attribute("precision").dyn_cast<::pir::StrAttribute>().AsString(), "float");
        const auto inits = FindOps(*imported.program, "pd_op.module_init");
        ASSERT_EQ(inits.size(), 1u);
        bool found_pack = false;
        for (const auto & op : *inits.front()->dyn_cast<::paddle::dialect::ModuleInitOp>().body()) {
            if (op.name() == "pd_op.conv2d_mmt4d_pack_weight" || op.name() == "pd_op.conv2d_direct_pack_weight") {
                found_pack = true;
                ASSERT_NE(op.operand_source(0).defining_op(), nullptr);
                EXPECT_EQ(op.operand_source(0).defining_op()->name(), "pd_op.dequantize_linear");
            }
        }
        EXPECT_TRUE(found_pack);
        for (size_t slot : { 3u, 4u }) {
            auto value = specialized.front()->operand_source(slot);
            ASSERT_TRUE(value);
            auto * producer = value.defining_op();
            ASSERT_NE(producer, nullptr);
            if (producer->name() == "pd_op.module_init") {
                for (size_t i = 0; i < producer->num_results(); ++i) {
                    if (producer->result(i) == value) {
                        value = producer->dyn_cast<::paddle::dialect::ModuleInitOp>().body()->back().operand_source(i);
                        break;
                    }
                }
            }
            ASSERT_NE(value.defining_op(), nullptr);
            const auto bound = ::paddle::dialect::ReadAssignValueSplat(value);
            ASSERT_TRUE(bound);
            EXPECT_EQ(bound->to<double>(), slot == 3 ? 0.0 : 0.5);
        }
        ExpectBoundaries(imported, *graph);
    }
}

TEST(TileCompilerFrontendPreparationTest, DepthwiseChannelBlocksUseOnePackAndComputePolicy) {
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16, ModelPrecision::kQdqInt8 }) {
        for (int64_t channels : { 32, 48, 49, 64, 65 }) {
            SCOPED_TRACE(::testing::Message() << static_cast<int>(precision) << "/" << channels);
            auto       graph    = BuildMobileNetV2DwConvSized(precision, 9, channels);
            const auto data     = precision == ModelPrecision::kQdqInt8 ?
                                      BuildQdqModelInitializerData(*graph) :
                                      std::unordered_map<std::string, std::vector<uint8_t>>{};
            auto       imported = SpineGraphImporter::Import(*graph, data);
            RunPassesFrontendCommon(imported);
            ::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {});
            DumpProgram(
                *imported.program,
                "depthwise_channels_" + std::to_string(channels) + "_" + std::to_string(static_cast<int>(precision)),
                "stage2");
            const int64_t nb  = channels <= 48 ? 32 : 64;
            const auto    dws = FindOps(*imported.program, "pd_op.conv2d_dw");
            ASSERT_EQ(dws.size(), 1U);
            EXPECT_EQ(dws.front()->attribute("nb").dyn_cast<::pir::Int64Attribute>().data(), nb);
            const auto packed = dws.front()->operand_source(1).type().dyn_cast<::pir::DenseTensorType>();
            EXPECT_EQ(::common::vectorize(packed.dims()), (std::vector<int64_t>{ (channels + nb - 1) / nb, 3, 3, nb }));
            if (precision == ModelPrecision::kQdqInt8) {
                const auto colsum = dws.front()->operand_source(7).type().dyn_cast<::pir::DenseTensorType>();
                EXPECT_EQ(::common::vectorize(colsum.dims()), (std::vector<int64_t>{ (channels + nb - 1) / nb, nb }));
            }
        }
    }
}

TEST(TileCompilerFrontendPreparationTest, QuantizedAlgorithmsUseOnePreparedColScale) {
    for (auto build : { BuildResNetHead, BuildResNetBlock, BuildMobileNetBlock }) {
        auto graph    = build(ModelPrecision::kQdqInt8);
        auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
        RunPassesFrontendCommon(imported);
        ::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {});
        DumpProgram(*imported.program, graph->Name(), "col_scale_stage2");
        const auto inits = FindOps(*imported.program, "pd_op.module_init");
        ASSERT_EQ(inits.size(), 1U);
        auto   init       = inits.front()->dyn_cast<::paddle::dialect::ModuleInitOp>();
        auto & yield      = init.body()->back();
        size_t algorithms = 0, col_scales = 0;
        for (auto & member : *init.body()) {
            if (auto scale = member.dyn_cast<::paddle::dialect::ColScaleOp>()) {
                ++col_scales;
                EXPECT_EQ(scale->num_operands(), 3U);
                const auto type = scale.result(0).type().dyn_cast<::pir::DenseTensorType>();
                EXPECT_EQ(::common::vectorize(type.dims()), (std::vector<int64_t>{ scale.channels() }));
            }
        }
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.col_scale").empty());
        for (auto & algorithm : *imported.program->block()) {
            if (algorithm.name() != "pd_op.conv2d_im2col_mmt4d" && algorithm.name() != "pd_op.conv2d_direct" &&
                algorithm.name() != "pd_op.conv2d_dw") {
                continue;
            }
            ++algorithms;
            for (int operand : { 2, 6 }) {
                const auto prepared_value = algorithm.operand_source(operand);
                ASSERT_EQ(prepared_value.defining_op(), init.operation());
                bool matched = false;
                for (uint32_t slot = 0; slot < init->num_results(); ++slot) {
                    if (init.result(slot) != prepared_value) {
                        continue;
                    }
                    const auto prepared = yield.operand_source(slot).defining_op();
                    ASSERT_NE(prepared, nullptr);
                    EXPECT_EQ(prepared->name(), "pd_op.col_scale") << "bias and scale share preparation";
                    matched = true;
                }
                EXPECT_TRUE(matched);
            }
        }
        EXPECT_GT(algorithms, 0U);
        EXPECT_GT(col_scales, 0U);
    }
}

TEST(TileCompilerFrontendPreparationTest, ImplicitBiasZeroPointStaysInsideTheRegionAndInit) {
    for (auto variant :
         { QdqInputTransposeCase::kImplicitBiasZeroPoint, QdqInputTransposeCase::kImplicitPerTensorBiasZeroPoint }) {
        SCOPED_TRACE(static_cast<int>(variant));
        auto                                     graph    = BuildQdqInputTransposeHead(variant);
        const auto                               payloads = BuildQdqModelInitializerData(*graph);
        ::spacemit::backend::DefaultImplBackend  default_backend;
        ::spacemit::backend::TileCompilerBackend tile_backend;
        for (const auto * dq : FindSpineOps(*graph, "DequantizeLinear")) {
            ASSERT_TRUE(tile_backend.Support(*dq)) << dq->Name();
        }
        ::spacemit::backend::SpineGraphBackendPartitioner({ &default_backend, &tile_backend }).Apply(*graph);
        ASSERT_EQ(graph->GetSpineNodes().size(), 1U) << "constant bias DQ must not become an external runtime input";
        const auto * region = graph->GetSpineNodes().front();
        ASSERT_EQ(region->OpType(), "CINN");
        const auto * body = static_cast<const ::spacemit::framework::SpineGraph *>(region->GetGraphHandle());
        ASSERT_NE(body, nullptr);
        auto imported = SpineGraphImporter::Import(*body, payloads);
        ASSERT_EQ(imported.inputs.size(), 1U);
        ASSERT_EQ(imported.initializers.size(), body->GetGraphInitializers().size() + 1);
        const auto   conv = FindOps(*imported.program, "pd_op.conv2d").front();
        const auto * dq   = conv->operand_source(2).defining_op();
        ASSERT_NE(dq, nullptr);
        ASSERT_EQ(dq->num_operands(), 3U);
        EXPECT_TRUE(imported.quantization_context.IsInitializer(dq->operand_source(2)));
        const auto scales = imported.quantization_context.Read(dq->operand_source(1));
        EXPECT_EQ(imported.quantization_context.Read(dq->operand_source(2)), std::vector<double>(scales.size(), 0));
        const auto          raw = imported.quantization_context.Read(dq->operand_source(0));
        std::vector<double> expected;
        for (size_t i = 0; i < raw.size(); ++i) {
            expected.push_back(static_cast<float>(raw[i] * scales[scales.size() == 1 ? 0 : i]));
        }
        RunPassesFrontendCommon(imported);
        const auto folded = FindOps(*imported.program, "pd_op.conv2d").front()->operand_source(2);
        EXPECT_TRUE(imported.quantization_context.IsInitializer(folded));
        EXPECT_EQ(imported.quantization_context.Read(folded), expected);
        ::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {});
        DumpProgram(*imported.program, "implicit_bias_zp_" + std::to_string(static_cast<int>(variant)), "stage2");
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.divide").empty());
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.col_scale").empty());
        // This head is exactly the expanded-convolution shape (int8, NHWC, 3x3
        // s2 d1 g1, symmetric pads, a direct [0,2,3,1] transpose, three input
        // channels), so the specialization selects the EXPANDED algorithm
        // rather than the direct one. The bias preparation below is the same
        // fact the test is about.
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.permute_expand_single_axis").size() == 1U);
        auto algorithms = FindOps(*imported.program, "pd_op.conv2d_expand_im2col_mmt4d");
        ASSERT_EQ(algorithms.size(), 1U);
        const auto bias = algorithms.front()->operand_source(2);
        const auto init = bias.defining_op()->dyn_cast<::paddle::dialect::ModuleInitOp>();
        ASSERT_TRUE(init);
        bool found_bias = false;
        for (uint32_t slot = 0; slot < init->num_results(); ++slot) {
            if (init.result(slot) != bias) {
                continue;
            }
            const auto * prepared = init.body()->back().operand_source(slot).defining_op();
            ASSERT_NE(prepared, nullptr);
            EXPECT_EQ(prepared->name(), "pd_op.col_scale");
            const auto one = ::paddle::dialect::ReadAssignValueSplat(prepared->operand_source(0));
            ASSERT_TRUE(one);
            EXPECT_EQ(one->to<double>(), 1.0);
            found_bias = true;
        }
        EXPECT_TRUE(found_bias);
    }
}

TEST(TileCompilerHpAdmissionTest, QuantizedScalesGateOrdinaryAndExpandedKernelsTogether) {
    for (bool expanded : { false, true }) {
        const int64_t                             logical_k = expanded ? 27 : 100;
        const float                               lower     = 0x1p-8f;
        const float                               upper     = 65504.f / (127.f * 127.f * logical_k);
        const std::vector<std::pair<float, bool>> cases{
            { lower, true },
            { std::nextafter(lower, 0.f), false },
            { upper, true },
            { std::nextafter(upper, std::numeric_limits<float>::infinity()), false },
            { expanded ? 0.125f : 0.03125f, true }
        };
        for (const auto & [scale, hp] : cases) {
            SCOPED_TRACE(::testing::Message() << "expanded=" << expanded << " scale=" << scale);
            auto graph    = expanded ? BuildExpandHead(3, 3, { 1, 1, 1, 1 }) :
                                       BuildGroupedConv(ModelPrecision::kQdqInt8, { 8, 4, 4, 5, 1, 2, 7, 7, 1 });
            auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
            RunPassesFrontendCommon(imported);
            auto convs = FindOps(*imported.program, "pd_op.conv2d");
            ASSERT_EQ(convs.size(), 1U);
            auto * conv    = convs.front();
            auto & context = imported.quantization_context;
            for (int slot : { 3, 5, 7 }) {
                const auto value = conv->operand_source(slot);
                const auto count = context.Read(value).size();
                ASSERT_GT(count, 0U);
                std::vector<float> values(count, slot == 5 ? 0.015625f : 1.f);
                if (slot == 5) {
                    ASSERT_GT(count, 1U);
                    values.back() = scale;  // One channel vetoes the whole op.
                }
                auto & bytes = context.data.at(value);
                ASSERT_EQ(bytes.size(), values.size() * sizeof(float));
                std::memcpy(bytes.data(), values.data(), bytes.size());
            }
            ::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {});
            const auto algorithms =
                FindOps(*imported.program, expanded ? "pd_op.conv2d_expand_im2col_mmt4d" : "pd_op.conv2d_im2col_mmt4d");
            ASSERT_EQ(algorithms.size(), 1U);
            EXPECT_EQ(algorithms.front()->attribute("mb").dyn_cast<::pir::Int64Attribute>().data(), hp ? 32 : 16);
            EXPECT_EQ(algorithms.front()->attribute("epilogue").dyn_cast<::pir::Int64Attribute>().data(),
                      hp ? 224 : 140);
            const auto bias = algorithms.front()->operand_source(2);
            const auto init = bias.defining_op()->dyn_cast<::paddle::dialect::ModuleInitOp>();
            ASSERT_TRUE(init);
            bool found_preparation = false;
            for (uint32_t slot = 0; slot < init->num_results(); ++slot) {
                if (init.result(slot) != bias) {
                    continue;
                }
                const auto * prepared = init.body()->back().operand_source(slot).defining_op();
                ASSERT_NE(prepared, nullptr);
                EXPECT_EQ(prepared->name(), hp ? "pd_op.colsum_colscale_hp" : "pd_op.col_scale");
                found_preparation = true;
            }
            EXPECT_TRUE(found_preparation);
        }
    }
}

TEST(TileCompilerHpAdmissionTest, InvalidNumericalProofIsRejected) {
    EXPECT_FALSE(::spacemit::utils::IsInt8HpRequantScaleSafe(0.015625f, 0));
    EXPECT_FALSE(::spacemit::utils::IsInt8HpRequantScaleSafe(0.015625f, -1));
    const volatile float max  = std::numeric_limits<float>::max();
    const volatile float tiny = std::numeric_limits<float>::min();
    for (float scale :
         { std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), max * 2.f, tiny * tiny }) {
        EXPECT_FALSE(::spacemit::utils::IsInt8HpRequantScaleSafe(scale, 27));
    }
}

TEST(TileCompilerHpAdmissionTest, MissingScaleProofCannotSelectHalfPrecision) {
    auto graph    = BuildExpandHead(3, 3, { 1, 1, 1, 1 });
    auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
    RunPassesFrontendCommon(imported);
    const auto convs = FindOps(*imported.program, "pd_op.conv2d");
    ASSERT_EQ(convs.size(), 1U);
    ::cinn::hlir::framework::TileCompilerOption option;
    const auto                                  caps = ::cinn::hlir::framework::MakeTargetCapabilities(option.target);
    const auto tile = ::cinn::hlir::framework::DecideInnerTileMMT4D(caps, convs.front());
    EXPECT_FALSE(tile.hp_epilogue);
    EXPECT_EQ(tile.mb, 16);
    // Current specialization does not support runtime quantization parameters;
    // declining HP must not silently make an unknown encoding executable.
    imported.quantization_context.data.erase(convs.front()->operand_source(5));
    EXPECT_ANY_THROW(::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {}));
}

// The expanded algorithm exists only for the kernel shapes the IME2 fused pack
// instantiates, so the three square kernels must select it and the reduction
// domain handed to the algorithm op must be the EXPANDED kernel width -- that
// is what makes the fused pack's K match the zero-extended weight pack.
TEST(TileCompilerExpandSpecializationTest, SquareKernelsSelectTheExpandedPair) {
    for (const int64_t kernel : { int64_t{ 3 }, int64_t{ 6 }, int64_t{ 7 } }) {
        SCOPED_TRACE(kernel);
        auto graph    = BuildExpandHead(kernel, /*channels=*/3, { 1, 1, 1, 1 });
        auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
        RunPassesFrontendCommon(imported);

        // The algorithm choice is a Stage2 specialization, not a frontend
        // optimization: it needs the passes that own the algorithm ops.
        ::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {});
        const auto producers = FindOps(*imported.program, "pd_op.permute_expand_single_axis");
        ASSERT_EQ(producers.size(), 1U);
        const auto convs = FindOps(*imported.program, "pd_op.conv2d_expand_im2col_mmt4d");
        ASSERT_EQ(convs.size(), 1U);
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.conv2d").empty());
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.transpose").empty());

        // The producer's W padding absorbs the extra columns the expanded
        // kernel reads, so the last window ends exactly at the padded end:
        // padded_w == (OW - 1) * sw + kw_expand.
        const auto producer = producers.front()->dyn_cast<::paddle::dialect::PermuteExpandSingleAxisOp>();
        ASSERT_TRUE(producer);
        const auto pads       = producer.paddings();
        const auto permute_ty = producer.result(0).type().dyn_cast<::pir::DenseTensorType>();
        ASSERT_TRUE(permute_ty);
        const auto permute_shape = ::common::vectorize<int64_t>(permute_ty.dims());
        ASSERT_EQ(permute_shape.size(), 4U);
        EXPECT_EQ(permute_shape[3], 4) << "the channel axis must be aligned for the fused pack";

        const auto conv = convs.front()->dyn_cast<::paddle::dialect::Conv2dExpandIm2colMmt4dOp>();
        ASSERT_TRUE(conv);
        const int64_t kw_expand = kernel == 3 ? 4 : 8;
        EXPECT_EQ(conv.kernel_size(), (std::vector<int64_t>{ kernel, kw_expand }));
        EXPECT_EQ(conv.paddings(), std::vector<int64_t>(4, 0));
        EXPECT_EQ(conv.data_format(), "NHWC");
        EXPECT_EQ(pads.size(), 4U);
        // Independent derivation from the UNPADDED input: the true output width
        // comes from the original kernel and padding, and the producer must be
        // wide enough that the last EXPANDED window ends at its end.
        const int64_t ow_true = (16 + 1 + 1 - kernel) / 2 + 1;
        EXPECT_EQ(permute_shape[2], (ow_true - 1) * 2 + kw_expand);
        // Symmetric vertical padding, left inset unchanged.
        EXPECT_EQ(pads[0], pads[2]);
        EXPECT_EQ(pads[1], pads[0]);
    }
}

// Everything the fused pack has no instantiation for keeps the existing
// specialization: a non-square kernel, a channel count past the alignment, and
// asymmetric padding (which the runtime cannot derive from the result shape).
TEST(TileCompilerExpandSpecializationTest, UnsupportedGeometryKeepsTheGeneralPath) {
    struct Case {
        const char *     name;
        int64_t          kernel;
        int64_t          channels;
        std::vector<int> pads;
    };

    const std::vector<Case> cases{
        { "square_5",                5, 3, { 1, 1, 1, 1 } },
        { "channels_past_alignment", 3, 8, { 1, 1, 1, 1 } },
        { "asymmetric_pads",         3, 3, { 0, 1, 0, 1 } },
    };
    for (const auto & test_case : cases) {
        SCOPED_TRACE(test_case.name);
        auto graph    = BuildExpandHead(test_case.kernel, test_case.channels, test_case.pads);
        auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
        ::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {});
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.permute_expand_single_axis").empty());
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.conv2d_expand_im2col_mmt4d").empty());
    }
}

TEST(TileCompilerFrontendPreparationTest, ColScaleHoistsOnlyWhenEveryInputIsConstant) {
    for (bool broadcast : { false, true }) {
        for (int runtime_slot : { -1, 0, 1, 2 }) {
            SCOPED_TRACE(::testing::Message() << broadcast << "/" << runtime_slot);
            // Derive scale operands from a shared model fixture, then isolate
            // the internal preparation op to exercise each input's ownership.
            auto graph    = BuildResNetHead(ModelPrecision::kQdqInt8);
            auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
            RunPassesFrontendCommon(imported);
            const auto convs = FindOps(*imported.program, "pd_op.conv2d");
            ASSERT_FALSE(convs.empty());
            auto *                    conv = convs.front();
            std::vector<::pir::Value> scales{ conv->operand_source(3), conv->operand_source(5),
                                              conv->operand_source(7) };
            const auto                weight_type = scales[1].type().dyn_cast<::pir::DenseTensorType>();
            const int64_t             channels    = weight_type.dims()[0];
            if (broadcast) {
                scales[1] = scales[0];
            }
            auto *         block = imported.program->block();
            ::pir::Builder builder(imported.program->module_op().ir_context(), block);
            auto col_scale   = builder.Build<::paddle::dialect::ColScaleOp>(scales[0], scales[1], scales[2], channels);
            imported.outputs = { col_scale.result(0) };
            std::vector<::pir::Operation *> old_ops;
            for (auto & op : *block) {
                if (&op != col_scale.operation()) {
                    old_ops.push_back(&op);
                }
            }
            for (auto it = old_ops.rbegin(); it != old_ops.rend(); ++it) {
                (*it)->Erase();
            }
            imported.inputs.clear();
            imported.initializers.clear();
            for (const auto scale : scales) {
                if (runtime_slot >= 0 && scale == scales[runtime_slot]) {
                    if (imported.inputs.empty()) {
                        imported.inputs.push_back(scale);
                    }
                } else if (std::find(imported.initializers.begin(), imported.initializers.end(), scale) ==
                           imported.initializers.end()) {
                    imported.initializers.push_back(scale);
                }
            }
            ::cinn::hlir::framework::TileCompilerOption option;
            option.target =
                ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
            option.num_threads = 4;
            const auto lowered = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
            DumpProgram(*imported.program,
                        "col_scale_" + std::to_string(broadcast) + "_" + std::to_string(runtime_slot), "lowered");
            size_t calls = 0;
            for (const auto & function : lowered.module.functions()) {
                const auto teller = [](const ::cinn::ir::Expr * value) {
                    const auto * call = value->As<::cinn::ir::Call>();
                    return call && call->name == "spe_col_scale";
                };
                const auto nodes = function->body_block.defined() ?
                                       ::cinn::ir::ir_utils::CollectIRNodes(function->body_block, teller) :
                                       ::cinn::ir::ir_utils::CollectIRNodes(function->body, teller);
                for (const auto & node : nodes) {
                    ++calls;
                    EXPECT_EQ(function->name == "spine_init", runtime_slot < 0);
                    const auto * call = node.As<::cinn::ir::Call>();
                    EXPECT_EQ(call->read_args.size(), 6U);
                    EXPECT_EQ(std::get<std::string>(call->attrs.at("spe.name_space")), "spekernel_ext");
                    EXPECT_EQ(call->read_args[4].as_int64(), channels);
                    EXPECT_EQ(call->read_args[5].as_int64(), broadcast ? 1 : channels);
                }
            }
            EXPECT_EQ(calls, 1U);
        }
    }
}

// Four contracts on one family of detection-head blocks: the SPPF pool's
// configured window blocking, the bias-free projection reaching
// specialization, the middle-axis Softmax column blocking, and the
// axis-role-driven stride constants.
TEST(TileCompilerFrontendDetectionTest, DetectionHeadReachesSpecializationAndCodegen) {
    {
        // MaxPoolWindowBlockingMatchesExportedKernels
        for (const auto dtype : { ::spacemit::core::dtype::kFloat16, ::spacemit::core::dtype::kFloat32 }) {
            auto graph    = BuildYoloV8SppfPool(dtype);
            auto imported = SpineGraphImporter::Import(*graph);
            ::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {});
            const auto pools = FindOps(*imported.program, "pd_op.pool2d_max");
            ASSERT_EQ(pools.size(), 1U);
            // The VLEN-based FP16 NB64 choice cannot name the SPPF k5s1 export.
            EXPECT_EQ(pools[0]->attribute("nb").dyn_cast<::pir::Int64Attribute>().data(), 32);
        }
    }
    {
        // BiasFreeDetectionProjectionReachesSpecialization
        auto graph    = BuildYoloV8DetectionSplit(true);
        auto imported = SpineGraphImporter::Import(*graph);
        ::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {});
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.conv2d").empty());
        const auto convs = FindOps(*imported.program, "pd_op.conv2d_im2col_mmt4d");
        ASSERT_EQ(convs.size(), 1U);
        const auto bias = convs.front()->operand_source(2);
        ASSERT_TRUE(bias);
        const auto epilogue = ::pir::IntAttr(convs.front(), "epilogue");
        const bool hp       = (epilogue & ::paddle::dialect::SpineEpilogue::kHpAddBias) != 0;
        EXPECT_EQ((epilogue & ::paddle::dialect::SpineEpilogue::kAddBias) != 0, !hp);
        EXPECT_EQ(::pir::ValueDtype(bias).isa<::pir::Float16Type>(), hp);
        EXPECT_EQ(::pir::ValueDtype(bias).isa<::pir::Float32Type>(), !hp);
        // Even a bias-free projection owns an explicit real-domain zero bias.
        // HP changes its final kernel storage only after the F32 value exists.
        ASSERT_NE(bias.defining_op(), nullptr);
        const auto init = bias.defining_op()->dyn_cast<::paddle::dialect::ModuleInitOp>();
        ASSERT_TRUE(init);
        ::pir::Value prepared_bias;
        for (uint32_t i = 0; i < init.num_results(); ++i) {
            if (init.result(i) == bias) {
                prepared_bias = init.body()->back().operand_source(i);
            }
        }
        ASSERT_TRUE(prepared_bias);
        if (hp) {
            auto * cast = prepared_bias.defining_op();
            ASSERT_NE(cast, nullptr);
            ASSERT_EQ(cast->name(), "pd_op.cast");
            prepared_bias = cast->operand_source(0);
        }
        EXPECT_TRUE(::pir::ValueDtype(prepared_bias).isa<::pir::Float32Type>());
        const auto fill = ::paddle::dialect::ReadAssignValueSplat(prepared_bias);
        ASSERT_TRUE(fill);
        EXPECT_EQ(fill->to<double>(), 0.0);
        DumpProgram(*imported.program, "yolov8_bias_free_projection", "stage2");
    }
    {
        // DetectionHeadMiddleAxisSoftmaxLowers
        auto                                        graph    = BuildYoloV8DetectionSplit(true);
        auto                                        imported = SpineGraphImporter::Import(*graph);
        ::cinn::hlir::framework::TileCompilerOption option;
        option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
        auto       lowered   = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
        bool       found     = false;
        const auto tcm_bytes = spert::backend_info(option.target.backend_handle()).shared_mem_size;
        for (const auto & group : lowered.bufferization.groups()) {
            for (const auto * op : group.compute_ops) {
                if (op->name() != "pd_op.softmax") {
                    continue;
                }
                found              = true;
                const auto columns = op->attribute("column_tile").dyn_cast<::pir::Int64Attribute>().data();
                EXPECT_GT(columns, 1) << "batch independent distributions instead of serial scalar columns";
                EXPECT_LT(columns, 8400) << "bound workspace independently of the feature plane";
                EXPECT_LE(columns * 17 * sizeof(float), tcm_bytes);
            }
        }
        EXPECT_TRUE(found);
    }
    {
        // DetectionStrideConstantsFollowDataAxisRoles
        auto                                        graph    = BuildYoloV8Decode();
        auto                                        imported = SpineGraphImporter::Import(*graph);
        ::cinn::hlir::framework::TileCompilerOption option;
        option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
        EXPECT_NO_THROW(::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option));
    }
}

namespace {

std::string StringAttribute(::pir::Operation * op, const char * key) {
    auto attr = op->attribute(key);
    if (!attr) {
        return std::string();
    }
    auto value = attr.dyn_cast<::pir::StrAttribute>();
    return value ? value.AsString() : std::string();
}

::pir::Attribute PermAttribute(::pir::IrContext * context, std::vector<int64_t> perm) {
    std::vector<::pir::Attribute> elements;
    elements.reserve(perm.size());
    for (const int64_t axis : perm) {
        elements.push_back(::pir::Int64Attribute::get(context, axis));
    }
    return ::pir::ArrayAttribute::get(context, elements);
}

::pir::Operation * ProducerNamed(::pir::Value value, const char * name) {
    auto * op = value.defining_op();
    return op != nullptr && op->name() == name ? op : nullptr;
}

// The layout pass is implemented but not enabled in the shipped pipeline (its
// measured effect on K3 is negative; see doc/tile_compiler/operator_call.md), so
// these cases drive it explicitly. Running it after the structure passes matches
// where it used to sit in that pipeline: the decoder exists, and the QDQ passes
// have already collapsed the round trips it used to carry across the reshape.
void OptimizeWithLayoutPass(SpineGraphImportResult & imported) {
    ::pir::PassManager pm(imported.program->module_op().ir_context());
    const auto         bind = [&](std::unique_ptr<::pir::Pass> pass) {
        pass->SetNotOwned<std::vector<::pir::Value>>(pir::kGraphOutputsAttr, &imported.outputs);
        pass->SetNotOwned<::pir::QuantizationContext>(pir::kQuantizationContextAttr, &imported.quantization_context);
        pass->SetNotOwned<std::vector<::pir::Value>>(pir::kQuantizationInitializersAttr, &imported.initializers);
        return pass;
    };
    pm.AddPass(bind(pir::CreateYoloDecodeFusionPass()));
    pm.AddPass(bind(pir::CreateYoloDecodeTransposeEliminationPass()));
    pm.Run(imported.program.get());
    // Then the rest of the pipeline, unchanged: its QDQ passes fold the
    // requantization round trips the rewrite deliberately left in place.
    RunPassesFrontendStructure(imported.program.get(), imported.outputs, &imported.quantization_context,
                               &imported.initializers);
}

// The branch reshapes the fixture's DFL body does not own. The fixture's
// flattening reshape is channel-major ([N, C, F]) and the pass moves it to
// [N, F, C], so either position identifies a branch.
std::vector<::pir::Operation *> BranchReshapes(::pir::Program & program) {
    std::vector<::pir::Operation *> result;
    for (auto * op : FindOps(program, "pd_op.reshape")) {
        const auto dims = ::pir::ValueDims(op->result(0));
        if (dims.size() == 3 && dims[0] == 2 && (dims[1] == 19 || dims[2] == 19)) {
            result.push_back(op);
        }
    }
    return result;
}

}  // namespace

// The EP's layout transform restores NCHW in front of every detector branch's
// flattening reshape. Those bytes are already the decoder's position-major raw:
// reshaping straight to [N, F, C] and joining on the position axis reads the
// same memory, so the transpose is a data movement with nothing to move. Only
// the decoder has to be told, which is what its data_format says.
TEST(TileCompilerFrontendYoloDecodeLayoutTest, RestoreTransposeBecomesPositionMajorRaw) {
    for (const auto precision : { ModelPrecision::kF16, ModelPrecision::kF32, ModelPrecision::kQdqInt8 }) {
        SCOPED_TRACE(static_cast<int>(precision));
        const bool                                            quantized = precision == ModelPrecision::kQdqInt8;
        auto                                                  graph     = BuildYoloDecodeTransposeBlock(precision, 3);
        std::unordered_map<std::string, std::vector<uint8_t>> payloads  = BuildYoloDecodeShapeData();
        if (quantized) {
            // The branches' per-tensor dequantization parameters; the decode
            // itself runs on the dequantized f32 values.
            for (const auto & name : { "scale0", "scale1", "scale2" }) {
                const float one   = 1.0f;
                auto &      bytes = payloads[name];
                bytes.resize(sizeof(float));
                std::memcpy(bytes.data(), &one, sizeof(float));
            }
            for (const auto & name : { "zp0", "zp1", "zp2" }) {
                payloads[name] = { 0 };
            }
        }
        auto imported = SpineGraphImporter::Import(*graph, payloads);
        // The production frontend runs the structure passes on the imported
        // graph directly; the symbolic-shape round of `Optimize` would tag every
        // op and is not part of this path.
        OptimizeWithLayoutPass(imported);
        DumpProgram(*imported.program, "yolo_decode_position_major", "frontend");

        EXPECT_TRUE(FindOps(*imported.program, "pd_op.transpose").empty())
            << "every restore transpose in front of the decoder must be gone";

        const auto decodes = FindOps(*imported.program, "pd_op.yolo_decode");
        ASSERT_EQ(decodes.size(), 1U);
        auto * decode = decodes.front();
        EXPECT_EQ(StringAttribute(decode, "data_format"), "NWC");
        EXPECT_EQ(StringAttribute(decode, "out_format"), "NCW")
            << "the decoder's own output stays channel-major; only its raw moved";
        EXPECT_EQ(::pir::ValueDims(decode->operand_source(0)), (std::vector<int64_t>{ 2, 7, 19 }));
        EXPECT_EQ(::pir::ValueDims(decode->result(0)), (std::vector<int64_t>{ 2, 7, 7 }));
        ASSERT_EQ(imported.outputs.size(), 1U);
        EXPECT_EQ(::pir::ValueDims(imported.outputs.front()), (std::vector<int64_t>{ 2, 7, 7 }));

        // The branches join on the position axis now, so each of them is a
        // whole-row section of the raw instead of a column range of every row.
        ::pir::Operation * join = ProducerNamed(decode->operand_source(0), "pd_op.concat");
        if (join == nullptr && quantized) {
            // Equal per-tensor encodings let the QDQ passes collapse the branch
            // dequantizations onto the joined raw. That is a different rewrite of
            // the same already-position-major chain, not a different chain.
            auto * dequantize = ProducerNamed(decode->operand_source(0), "pd_op.dequantize_linear");
            ASSERT_NE(dequantize, nullptr) << "the quantized raw is dequantized before the decoder";
            join = ProducerNamed(dequantize->operand_source(0), "pd_op.concat");
        }
        ASSERT_NE(join, nullptr) << "the fixture's branches are joined before the decoder";
        EXPECT_EQ(::pir::IntAttr(join, "axis"), 1);
        EXPECT_EQ(::pir::ValueDims(join->result(0)), (std::vector<int64_t>{ 2, 7, 19 }));

        std::vector<std::vector<int64_t>> branch_shapes;
        for (uint32_t i = 0; i < join->num_operands(); ++i) {
            auto * value = join->operand_source(i).defining_op();
            ASSERT_NE(value, nullptr);
            if (value->name() == "pd_op.dequantize_linear") {
                value = value->operand_source(0).defining_op();
                ASSERT_NE(value, nullptr);
            }
            EXPECT_EQ(value->name(), "pd_op.reshape") << "a branch still flattens with a reshape";
            branch_shapes.push_back(::pir::ValueDims(value->result(0)));
        }
        std::sort(branch_shapes.begin(), branch_shapes.end());
        EXPECT_EQ(branch_shapes, (std::vector<std::vector<int64_t>>{
                                     { 2, 2, 19 },
                                     { 2, 2, 19 },
                                     { 2, 3, 19 }
        }));
        EXPECT_EQ(BranchReshapes(*imported.program).size(), 3U);
    }
}

// The rewrite does not need a concat: a single branch is the raw itself.
TEST(TileCompilerFrontendYoloDecodeLayoutTest, SingleBranchWithoutConcatIsRewritten) {
    auto graph    = BuildYoloDecodeTransposeBlock(ModelPrecision::kF32, 1);
    auto imported = SpineGraphImporter::Import(*graph, BuildYoloDecodeShapeData());
    OptimizeWithLayoutPass(imported);

    EXPECT_TRUE(FindOps(*imported.program, "pd_op.transpose").empty());
    const auto decodes = FindOps(*imported.program, "pd_op.yolo_decode");
    ASSERT_EQ(decodes.size(), 1U);
    EXPECT_EQ(StringAttribute(decodes.front(), "data_format"), "NWC");
    EXPECT_EQ(StringAttribute(decodes.front(), "out_format"), "NCW");
    EXPECT_EQ(::pir::ValueDims(decodes.front()->operand_source(0)), (std::vector<int64_t>{ 2, 7, 19 }));
    EXPECT_EQ(::pir::ValueDims(decodes.front()->result(0)), (std::vector<int64_t>{ 2, 7, 7 }));

    const auto branches = BranchReshapes(*imported.program);
    ASSERT_EQ(branches.size(), 1U);
    EXPECT_EQ(branches.front(), ProducerNamed(decodes.front()->operand_source(0), "pd_op.reshape"));
}

// The quantized path keeps its zero-copy shape in the new layout: each branch
// dequantizes straight into its own whole-row section of the join, so the join
// itself never needs a copying pass. Distinct per-branch encodings are what the
// real model has, and they are also what keeps the three writers separate.
// The layout pass is not in the shipped pipeline (see
// doc/tile_compiler/operator_call.md), and this case asserts on the bufferization
// plan that only exists while it is: the plan's derived views come out stale when
// the pass is driven by hand. Enable both together.
TEST(TileCompilerFrontendYoloDecodeLayoutTest, DISABLED_DequantizationsWritePositionMajorConcatSections) {
    namespace framework          = ::cinn::hlir::framework;
    constexpr int64_t          n = 2, g = 4, x = 4, c = 3, f = 7;
    const std::vector<int64_t> widths{ 3, 2, 2 };
    auto                       graph = BuildYoloDecodeTransposeBlock(ModelPrecision::kQdqInt8, 3);
    std::unordered_map<std::string, std::vector<uint8_t>> payloads = BuildYoloDecodeShapeData();
    for (size_t i = 0; i < widths.size(); ++i) {
        const auto  suffix = std::to_string(i);
        const float scale  = 0.5f / static_cast<float>(i + 1);
        auto &      bytes  = payloads["scale" + suffix];
        bytes.resize(sizeof(float));
        std::memcpy(bytes.data(), &scale, sizeof(float));
        payloads["zp" + suffix] = { 0 };
    }
    auto imported = SpineGraphImporter::Import(*graph, payloads);
    OptimizeWithLayoutPass(imported);
    framework::TileCompilerOption option;
    framework::RunPassesTargetSpecialization(imported, option);
    auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
    ::cinn::dialect::ir::RunGroupCluster(imported.program.get(), imported.outputs, option.target, option.num_threads,
                                         roles);
    auto plan = framework::RunSpineBufferization(*imported.program, imported.inputs, imported.initializers,
                                                 imported.outputs, roles);

    const ::pir::Operation *decoder = nullptr, *concat = nullptr;
    for (const auto & group : plan.groups()) {
        for (const auto * op : group.compute_ops) {
            if (op->name() == "pd_op.yolo_decode") {
                decoder = op;
            }
            if (op->name() == "pd_op.concat") {
                concat = op;
            }
        }
    }
    ASSERT_NE(decoder, nullptr);
    ASSERT_NE(concat, nullptr);
    // The decoder reads the join in place, position-major: the channel axis is
    // the innermost one, which is what lets the join stay an alias.
    EXPECT_EQ(plan.ViewId(decoder->operand_source(0)), plan.ViewId(concat->result(0)));
    EXPECT_TRUE(plan.Copies(decoder).empty());
    const auto & joined = plan.View(plan.ViewId(concat->result(0)));
    EXPECT_EQ(joined.shape, (std::vector<int64_t>{ n, f, g * x + c }));
    EXPECT_EQ(joined.strides_elements.back(), 1);
    EXPECT_EQ(joined.strides_elements[1], g * x + c);
    EXPECT_TRUE(plan.Copies(concat).empty()) << "whole-row sections need no copying pass";
    ASSERT_EQ(concat->num_operands(), widths.size());

    // Each branch's writer view IS its section: same buffer, same row pitch as
    // the join, only the start of the row range differs.
    int64_t prefix = 0;
    for (uint32_t i = 0; i < concat->num_operands(); ++i) {
        const auto & section = plan.View(plan.ViewId(concat->operand_source(i)));
        EXPECT_EQ(section.buffer_id, joined.buffer_id);
        EXPECT_EQ(section.strides_elements, joined.strides_elements);
        EXPECT_EQ(section.shape, (std::vector<int64_t>{ n, widths[i], g * x + c }));
        EXPECT_EQ(section.offset_bytes, joined.offset_bytes + prefix * (g * x + c) * sizeof(float));
        prefix += widths[i];
    }
    EXPECT_EQ(prefix, f);
}

// Anything the rewrite cannot prove leaves the graph exactly as imported: the
// transposes are expensive, but a branch that also feeds something else, or an
// exported intermediate, must keep the layout its other readers were compiled
// against.
TEST(TileCompilerFrontendYoloDecodeLayoutTest, UnprovedChainsKeepTheRestoreLayout) {
    const auto layout_of = [](SpineGraphImportResult & imported) {
        const auto decodes = FindOps(*imported.program, "pd_op.yolo_decode");
        return decodes.empty() ? std::string("missing") : StringAttribute(decodes.front(), "data_format");
    };
    {
        // A permutation that is not the channel-last to channel-first restore.
        auto   graph     = BuildYoloDecodeTransposeBlock(ModelPrecision::kF32, 1);
        auto   imported  = SpineGraphImporter::Import(*graph, BuildYoloDecodeShapeData());
        auto * transpose = FindOps(*imported.program, "pd_op.transpose").front();
        transpose->set_attribute("perm", PermAttribute(imported.program->module_op().ir_context(), { 0, 2, 3, 1 }));
        OptimizeWithLayoutPass(imported);
        EXPECT_EQ(FindOps(*imported.program, "pd_op.transpose").size(), 1U);
        EXPECT_EQ(layout_of(imported), "NCW");
    }
    {
        // A second reader keeps the transposed tensor alive.
        auto   graph     = BuildYoloDecodeTransposeBlock(ModelPrecision::kF32, 1);
        auto   imported  = SpineGraphImporter::Import(*graph, BuildYoloDecodeShapeData());
        auto * context   = imported.program->module_op().ir_context();
        auto * transpose = FindOps(*imported.program, "pd_op.transpose").front();
        auto   relu      = context->GetRegisteredOpInfo("pd_op.relu");
        ASSERT_TRUE(relu);
        ::pir::AttributeMap reader_attrs{
            { "precision", ::pir::StrAttribute::get(context, "float") }
        };
        auto * reader =
            ::pir::Operation::Create({ transpose->result(0) }, reader_attrs, { transpose->result(0).type() }, relu);
        imported.program->block()->push_back(reader);
        OptimizeWithLayoutPass(imported);
        EXPECT_EQ(FindOps(*imported.program, "pd_op.transpose").size(), 1U);
        EXPECT_EQ(layout_of(imported), "NCW");
    }
    {
        // The flattened branch is a graph output, so its shape and layout are
        // part of the program's interface.
        auto graph    = BuildYoloDecodeTransposeBlock(ModelPrecision::kF32, 1);
        auto imported = SpineGraphImporter::Import(*graph, BuildYoloDecodeShapeData());
        imported.outputs.push_back(BranchReshapes(*imported.program).front()->result(0));
        OptimizeWithLayoutPass(imported);
        EXPECT_EQ(FindOps(*imported.program, "pd_op.transpose").size(), 1U);
        EXPECT_EQ(layout_of(imported), "NCW");
    }
    {
        // A per-axis encoding's quantized axis would move with the layout, so
        // the branch is not rewritten at all.
        auto graph    = BuildYoloDecodeTransposeBlock(ModelPrecision::kQdqInt8, 3, /*per_axis_scale=*/true);
        auto imported = SpineGraphImporter::Import(*graph, BuildYoloDecodeShapeData());
        OptimizeWithLayoutPass(imported);
        EXPECT_EQ(FindOps(*imported.program, "pd_op.transpose").size(), 3U);
        EXPECT_EQ(layout_of(imported), "NCW");
    }
    {
        // Running the pass over its own output changes nothing: the rewritten
        // decoder already declares the layout the pass would produce.
        auto graph    = BuildYoloDecodeTransposeBlock(ModelPrecision::kF32, 3);
        auto imported = SpineGraphImporter::Import(*graph, BuildYoloDecodeShapeData());
        OptimizeWithLayoutPass(imported);
        const auto first = FindOps(*imported.program, "pd_op.reshape").size();
        OptimizeWithLayoutPass(imported);
        EXPECT_EQ(FindOps(*imported.program, "pd_op.transpose").size(), 0U);
        EXPECT_EQ(FindOps(*imported.program, "pd_op.reshape").size(), first);
        EXPECT_EQ(FindOps(*imported.program, "pd_op.yolo_decode").size(), 1U);
        EXPECT_EQ(layout_of(imported), "NWC");
    }
}

TEST(TileCompilerFrontendConvTransposeTest, AdmissionRequiresConstantWeightsAndConsistentGeometry) {
    ::spacemit::backend::TileCompilerBackend backend;
    auto                                     graph = BuildConvTranspose(ModelPrecision::kF32, {});
    EXPECT_TRUE(backend.Support(*graph->GetSpineNodes().front()));
    ConvTransposeSpec runtime;
    runtime.runtime_weight = true;
    auto dynamic           = BuildConvTranspose(ModelPrecision::kF32, runtime);
    EXPECT_FALSE(backend.Support(*dynamic->GetSpineNodes().front()));
    auto * node = graph->GetSpineNodes().front();
    node->Attributes()["group"].set_i(4);
    EXPECT_FALSE(backend.Support(*node)) << "the IOHW input channels must divide into complete groups";
}

TEST(TileCompilerFrontendConvTransposeTest, ConstantDequantizedWeightsPrepareOnceWithTheirPack) {
    ::spacemit::backend::TileCompilerBackend backend;
    for (const bool scalar : { true, false }) {
        for (const bool implicit_zero : { false, true }) {
            SCOPED_TRACE(scalar);
            SCOPED_TRACE(implicit_zero);
            auto   graph = BuildConvTranspose(ModelPrecision::kQdqInt8, {});
            auto * dq    = graph->GetSpineTensor("w_dq")->GetProducer().GetNode();
            if (scalar) {
                graph->GetSpineTensor("w_scale")->SetDim({ 1 });
                graph->GetSpineTensor("w_zp")->SetDim({ 1 });
                dq->Attributes().erase("axis");
            }
            if (implicit_zero) {
                dq->Inputs().resize(2);
            }
            const auto nodes = FindSpineOps(*graph, "ConvTranspose");
            ASSERT_EQ(nodes.size(), 1U);
            ASSERT_TRUE(backend.Support(*nodes.front()));
            auto imported = SpineGraphImporter::Import(*graph);
            ::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {});
            const auto inits = FindOps(*imported.program, "pd_op.module_init");
            ASSERT_EQ(inits.size(), 1U);
            ::pir::Operation * weight_dq = nullptr;
            ::pir::Operation * pack      = nullptr;
            for (auto & op : *inits.front()->dyn_cast<::paddle::dialect::ModuleInitOp>().body()) {
                if (op.name() == "pd_op.dequantize_linear") {
                    weight_dq = &op;
                }
                if (op.name() == "pd_op.conv2d_transpose_mmt4d_pack_weight") {
                    pack = &op;
                }
            }
            ASSERT_NE(weight_dq, nullptr);
            ASSERT_NE(pack, nullptr);
            EXPECT_EQ(pack->operand_source(0), weight_dq->result(0));
            if (!scalar) {
                EXPECT_EQ(weight_dq->attribute<::pir::Int64Attribute>("axis").data(), 1);
            }
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.conv2d_transpose_mmt4d_pack_weight").empty());
            EXPECT_EQ(FindOps(*imported.program, "pd_op.dequantize_linear").size(), 2U)
                << "activation and output DQ must remain at runtime";
        }
    }
}

TEST(TileCompilerFrontendConvTransposeTest, NativeSymmetricWeightsKeepIntegerPackAndNineOperands) {
    for (bool scalar : { false, true }) {
        SCOPED_TRACE(scalar);
        ConvTransposeSpec spec;
        spec.groups                    = 2;
        spec.input_channels_per_group  = 17;
        spec.output_channels_per_group = 35;
        auto graph                     = BuildConvTranspose(ModelPrecision::kQdqInt8, spec);
        if (scalar) {
            graph->GetSpineTensor("w_scale")->SetDim({ 1 });
            graph->GetSpineTensor("w_zp")->SetDim({ 1 });
            graph->GetSpineTensor("w_dq")->GetProducer().GetNode()->Attributes().erase("axis");
        }
        auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
        RunPassesFrontendCommon(imported);
        const auto generic = FindOps(*imported.program, "pd_op.conv2d_transpose");
        ASSERT_EQ(generic.size(), 1U);
        ASSERT_EQ(generic.front()->num_operands(), 9U);
        EXPECT_EQ(generic.front()->attribute<::pir::StrAttribute>("precision").AsString(), "int8");
        ExpectInt8(generic.front()->result(0));
        ::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {});
        const auto typed = FindOps(*imported.program, "pd_op.conv2d_transpose_mmt4d");
        ASSERT_EQ(typed.size(), 1U);
        ASSERT_EQ(typed.front()->num_operands(), 9U);
        ExpectInt8(typed.front()->operand_source(0));
        ExpectInt8(typed.front()->operand_source(1));
        ExpectInt8(typed.front()->result(0));
        EXPECT_EQ(typed.front()->attribute<::pir::StrAttribute>("matrix_kernel").AsString(), "spe_mmt4d_quantize");
        EXPECT_EQ(
            ::common::vectorize<int64_t>(typed.front()->operand_source(5).type().cast<::pir::DenseTensorType>().dims()),
            (std::vector<int64_t>{ 35 }));
        EXPECT_EQ(
            ::common::vectorize<int64_t>(typed.front()->operand_source(2).type().cast<::pir::DenseTensorType>().dims()),
            (std::vector<int64_t>{ 70 }));
        EXPECT_TRUE(
            typed.front()->operand_source(6).type().cast<::pir::DenseTensorType>().dtype().isa<::pir::Int32Type>());
        const auto inits = FindOps(*imported.program, "pd_op.module_init");
        ASSERT_EQ(inits.size(), 1U);
        size_t packs = 0;
        for (auto & op : *inits.front()->dyn_cast<::paddle::dialect::ModuleInitOp>().body()) {
            EXPECT_NE(op.name(), "pd_op.dequantize_linear");
            if (op.name() != "pd_op.conv2d_transpose_mmt4d_pack_weight") {
                continue;
            }
            ++packs;
            ExpectInt8(op.operand_source(0));
            ExpectInt8(op.result(0));
            EXPECT_EQ(::common::vectorize<int64_t>(op.result(0).type().cast<::pir::DenseTensorType>().dims()),
                      (std::vector<int64_t>{ 2, 9, 2, 2, 32, 16 }));
        }
        EXPECT_EQ(packs, 1U);
    }
}

TEST(TileCompilerFrontendConvTransposeTest, SmallI32WeightCodesKeepFloatingQdqPreparation) {
    auto graph     = BuildConvTranspose(ModelPrecision::kQdqInt8, {});
    auto constants = BuildQdqModelInitializerData(*graph);
    // Small values would satisfy the native L1 proof, but I32 storage remains
    // a supported constant floating-DQ path and must not hit an i8 validator.
    for (const char * name : { "w_q", "w_zp" }) {
        graph->GetSpineTensor(name)->SetType(::spacemit::core::dtype::kInt32);
        const auto           original = constants.at(name);
        std::vector<int32_t> values(original.size());
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = name == std::string("w_q") ? int8_t(original[i]) : 0;
        }
        auto & bytes = constants[name];
        bytes.resize(values.size() * sizeof(int32_t));
        std::memcpy(bytes.data(), values.data(), bytes.size());
    }
    auto imported = SpineGraphImporter::Import(*graph, constants);
    ASSERT_NO_THROW(RunPassesFrontendCommon(imported));
    const auto generic = FindOps(*imported.program, "pd_op.conv2d_transpose");
    ASSERT_EQ(generic.size(), 1U);
    EXPECT_EQ(generic.front()->attribute<::pir::StrAttribute>("precision").AsString(), "float");
    ::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {});
    const auto typed = FindOps(*imported.program, "pd_op.conv2d_transpose_mmt4d");
    ASSERT_EQ(typed.size(), 1U);
    EXPECT_TRUE(
        typed.front()->operand_source(0).type().cast<::pir::DenseTensorType>().dtype().isa<::pir::Float32Type>());
    const auto inits = FindOps(*imported.program, "pd_op.module_init");
    ASSERT_EQ(inits.size(), 1U);
    size_t dequantizes = 0;
    for (auto & op : *inits.front()->dyn_cast<::paddle::dialect::ModuleInitOp>().body()) {
        if (op.name() == "pd_op.dequantize_linear") {
            ++dequantizes;
        }
    }
    EXPECT_EQ(dequantizes, 1U);
}

TEST(TileCompilerFrontendConvTransposeTest, NativeAccumulationBoundUsesOverlapPhase) {
    for (int64_t stride : { 1, 4 }) {
        SCOPED_TRACE(stride);
        ConvTransposeSpec spec;
        spec.batch = spec.height = spec.groups = 1;
        spec.width                             = 5;
        spec.input_channels_per_group          = 20000;
        spec.output_channels_per_group         = 1;
        spec.kernel                            = { 1, 4 };
        spec.strides                           = { 1, stride };
        spec.bias                              = false;
        auto graph                             = BuildConvTranspose(ModelPrecision::kQdqInt8, spec);
        auto constants                         = BuildQdqModelInitializerData(*graph);
        constants["w_q"].assign(20000 * 4, uint8_t(127));
        constants["x_zp"] = { uint8_t(128) };
        auto imported     = SpineGraphImporter::Import(*graph, constants);
        RunPassesFrontendCommon(imported);
        const auto conv = FindOps(*imported.program, "pd_op.conv2d_transpose");
        ASSERT_EQ(conv.size(), 1U);
        EXPECT_EQ(conv.front()->attribute<::pir::StrAttribute>("precision").AsString(), stride == 1 ? "float" : "int8");
    }
}

TEST(TileCompilerFrontendConvTransposeTest, RuntimeDequantizationOperandsCannotBecomePreparedWeights) {
    ::spacemit::backend::TileCompilerBackend backend;
    for (int operand = 0; operand < 3; ++operand) {
        SCOPED_TRACE(operand);
        auto   graph   = BuildConvTranspose(ModelPrecision::kQdqInt8, {});
        auto * dq      = graph->GetSpineTensor("w_dq")->GetProducer().GetNode();
        auto   runtime = std::make_unique<::spacemit::framework::SpineTensor>("runtime_parameter");
        runtime->SetDim(dq->Input(operand).Dim());
        runtime->SetType(dq->Input(operand).Type());
        auto * boundary = runtime.get();
        graph->AddGraphInputs(boundary);
        graph->AddTensor(std::move(runtime));
        dq->Inputs()[operand] = boundary;
        const auto nodes      = FindSpineOps(*graph, "ConvTranspose");
        ASSERT_EQ(nodes.size(), 1U);
        EXPECT_FALSE(backend.Support(*nodes.front()));
        EXPECT_THROW(SpineGraphImporter::Import(*graph), std::invalid_argument);
        // Partition boundaries may carry IsConstant even for runtime inputs.
        // Import must use actual initializer membership, never that flag.
        boundary->SetConstant();
        EXPECT_THROW(SpineGraphImporter::Import(*graph), std::invalid_argument);
    }
    ConvTransposeSpec spec;
    spec.runtime_weight = true;
    auto direct         = BuildConvTranspose(ModelPrecision::kF32, spec);
    direct->GetSpineTensor("w")->SetConstant();
    EXPECT_THROW(SpineGraphImporter::Import(*direct), std::invalid_argument);
}

TEST(TileCompilerFrontendConvTransposeTest, WeightDequantizationMustPreserveShapeAndEncodingAxis) {
    ::spacemit::backend::TileCompilerBackend backend;
    for (const bool wrong_shape : { true, false }) {
        auto   graph = BuildConvTranspose(ModelPrecision::kQdqInt8, {});
        auto * dq    = graph->GetSpineTensor("w_dq")->GetProducer().GetNode();
        if (wrong_shape) {
            auto shape = dq->Input(0).Dim();
            ++shape[0];
            dq->Input(0).SetDim(shape);
        } else {
            dq->Attributes()["axis"].set_i(0);  // OIHW's axis is invalid for these IOHW parameters.
        }
        EXPECT_FALSE(backend.Support(*FindSpineOps(*graph, "ConvTranspose").front()));
        EXPECT_THROW(SpineGraphImporter::Import(*graph), std::invalid_argument);
    }
}

TEST(TileCompilerFrontendConvTransposeTest, InferencePreservesGroupedAsymmetricDilatedOutput) {
    ConvTransposeSpec spec;
    spec.kernel         = { 1, 4 };
    spec.strides        = { 1, 2 };
    spec.dilations      = { 1, 2 };
    spec.pads           = { 0, 1, 0, 2 };
    spec.output_padding = { 0, 1 };
    auto graph          = BuildConvTranspose(ModelPrecision::kF16, spec);
    auto imported       = SpineGraphImporter::Import(*graph);
    auto ops            = FindOps(*imported.program, "pd_op.conv2d_transpose");
    ASSERT_EQ(ops.size(), 1U);
    EXPECT_EQ(ops[0]->num_operands(), 9U);
    ASSERT_TRUE(ops[0]->HasAttribute("weight_format"));
    EXPECT_EQ(ops[0]->attribute("weight_format").dyn_cast<::pir::StrAttribute>().AsString(), "IOHW");
    ASSERT_NO_THROW(RunPassesFrontendCommon(imported));
    EXPECT_EQ(::common::vectorize<int64_t>(imported.outputs[0].type().dyn_cast<::pir::DenseTensorType>().dims()),
              (std::vector<int64_t>{ 2, 3, 13, 10 }));
}

TEST(TileCompilerFrontendConvTransposeTest, OutputDomainOverridesPadsAndPreservesOddPaddingPhase) {
    ::spacemit::backend::TileCompilerBackend backend;
    for (const std::string mode : { "NOTSET", "SAME_UPPER", "SAME_LOWER" }) {
        ConvTransposeSpec spec;
        spec.kernel       = { 4, 4 };
        spec.strides      = { 2, 2 };
        spec.output_shape = { 5, 9 };
        spec.pads         = { 0, 0, 0, 0 };  // output_shape takes precedence.
        spec.auto_pad     = mode;
        auto graph        = BuildConvTranspose(ModelPrecision::kF32, spec);
        ASSERT_TRUE(backend.Support(*graph->GetSpineNodes().front()));
        auto imported = SpineGraphImporter::Import(*graph);
        ASSERT_NO_THROW(RunPassesFrontendCommon(imported));
        auto ops = FindOps(*imported.program, "pd_op.conv2d_transpose");
        ASSERT_EQ(ops.size(), 1U);
        std::vector<int64_t> pads;
        for (auto value : ops[0]->attribute<::pir::ArrayAttribute>("paddings").AsVector()) {
            pads.push_back(value.dyn_cast<::pir::Int64Attribute>().data());
        }
        EXPECT_EQ(pads,
                  (mode == "SAME_UPPER" ? std::vector<int64_t>{ 1, 1, 2, 2 } : std::vector<int64_t>{ 2, 2, 1, 1 }));
        EXPECT_EQ(::common::vectorize<int64_t>(imported.outputs[0].type().dyn_cast<::pir::DenseTensorType>().dims()),
                  (std::vector<int64_t>{ 2, 5, 9, 10 }));
    }
}

TEST(TileCompilerFrontendConvTransposeTest, InvalidMetadataIsRejectedBeforeSpecialization) {
    ::spacemit::backend::TileCompilerBackend backend;
    for (int scenario = 0; scenario < 7; ++scenario) {
        SCOPED_TRACE(scenario);
        auto   graph = BuildConvTranspose(ModelPrecision::kF32, {});
        auto * node  = graph->GetSpineNodes().front();
        switch (scenario) {
            case 0:
                node->Attributes()["strides"].set_ints(0, 0);
                break;
            case 1:
                node->Attributes()["output_padding"].set_ints(0, 3);
                break;
            case 2:
                node->Attributes()["kernel_shape"].set_ints(1, 4);
                break;
            case 3:
                node->Attributes()["pads"].set_ints(0, -1);
                break;
            case 4:
                node->Attributes()["auto_pad"].set_s("SAME_UPPER");
                break;
            case 5:
                node->Attributes()["activation"].set_type(ONNX_NAMESPACE::AttributeProto::INT);
                break;
            case 6:
                node->Attributes()["dilations"].set_ints(0, std::numeric_limits<int64_t>::max());
                break;
        }
        EXPECT_FALSE(backend.Support(*node));
    }
}

TEST(TileCompilerFrontendConvTransposeTest, ExtendedOutputShapeDoesNotIntroduceNegativePadding) {
    ConvTransposeSpec spec;
    spec.output_shape = { 11, 18 };
    spec.pads         = { 1, 2, 1, 2 };
    auto graph        = BuildConvTranspose(ModelPrecision::kF32, spec);
    auto imported     = SpineGraphImporter::Import(*graph);
    auto ops          = FindOps(*imported.program, "pd_op.conv2d_transpose");
    ASSERT_EQ(ops.size(), 1U);
    for (auto value : ops[0]->attribute<::pir::ArrayAttribute>("paddings").AsVector()) {
        EXPECT_EQ(value.dyn_cast<::pir::Int64Attribute>().data(), 0);
    }
}

TEST(TileCompilerFrontendConvTransposeTest, OrtLayoutTransformDomainEstablishesNhwc) {
    ::spacemit::backend::TileCompilerBackend backend;
    auto                                     graph = BuildConvTranspose(ModelPrecision::kF16, {});
    auto *                                   node  = graph->GetSpineNodes().front();
    node->Attributes().erase("data_format");
    // A standard ONNX node with no explicit layout still means NCHW.
    EXPECT_FALSE(backend.Support(*node));
    node->OpDomain() = ::spacemit::framework::kMSInternalNHWCDomain;
    ASSERT_TRUE(backend.Support(*node));
    EXPECT_NO_THROW(SpineGraphImporter::Import(*graph));
}

TEST(TileCompilerFrontendConvTransposeTest, GenericBuilderKeepsBiasAndStaticOutputSize) {
    ConvTransposeSpec spec;
    spec.output_shape       = { 5, 9 };
    auto           graph    = BuildConvTranspose(ModelPrecision::kF32, spec);
    auto           imported = SpineGraphImporter::Import(*graph);
    auto *         source   = FindOps(*imported.program, "pd_op.conv2d_transpose").front();
    ::pir::Builder builder(imported.program->module_op().ir_context(), imported.program->block());
    auto           rebuilt = builder.Build<::paddle::dialect::Conv2dTransposeOp>(
        source->operand_source(0), source->operand_source(1), source->operand_source(2), source->attributes());
    EXPECT_EQ(rebuilt.num_operands(), 9U);
    EXPECT_EQ(rebuilt.operand_source(2), source->operand_source(2));
    EXPECT_TRUE(rebuilt->HasAttribute("output_size"));
    EXPECT_EQ(::common::vectorize<int64_t>(rebuilt.result(0).type().dyn_cast<::pir::DenseTensorType>().dims()),
              (std::vector<int64_t>{ 2, 5, 9, 10 }));
}

TEST(TileCompilerFrontendDepthToSpaceTest, DomainAndDefaultModeRemainExplicit) {
    ::spacemit::backend::TileCompilerBackend backend;
    for (const bool nhwc : { false, true }) {
        auto graph = BuildDepthToSpace(::spacemit::core::dtype::kFloat32, 2, "", nhwc);
        ASSERT_TRUE(backend.Support(*graph->GetSpineNodes().front()));
        auto imported = SpineGraphImporter::Import(*graph);
        auto ops      = FindOps(*imported.program, "pd_op.depth_to_space");
        ASSERT_EQ(ops.size(), 1U);
        EXPECT_EQ(ops.front()->attribute<::pir::StrAttribute>("data_format").AsString(), nhwc ? "NHWC" : "NCHW");
        EXPECT_EQ(ops.front()->attribute<::pir::StrAttribute>("mode").AsString(), "DCR");
        backend.SetEnabled(false);
        EXPECT_FALSE(backend.Support(*graph->GetSpineNodes().front()));
        backend.SetEnabled(true);
    }
}

TEST(TileCompilerFrontendDepthToSpaceTest, RejectsInvalidAttributesBeforeLowering) {
    ::spacemit::backend::TileCompilerBackend backend;
    for (int scenario = 0; scenario < 11; ++scenario) {
        auto   graph = BuildDepthToSpace(::spacemit::core::dtype::kFloat32, 2, "CRD", true);
        auto * node  = graph->GetSpineNodes().front();
        if (scenario == 0) {
            node->Attributes()["mode"].set_s("unknown");
        }
        if (scenario == 1) {
            node->Attributes()["blocksize"].set_i(0);
        }
        if (scenario == 2) {
            node->Attributes()["blocksize"].set_i(3);
        }
        if (scenario == 3) {
            node->Attributes()["blocksize"].set_i(std::numeric_limits<int64_t>::max());
        }
        if (scenario == 4) {
            node->Attributes()["blocksize"].set_type(ONNX_NAMESPACE::AttributeProto::STRING);
        }
        if (scenario == 5) {
            node->OpDomain() = "unsupported.layout";
        }
        if (scenario == 6) {
            node->Input(0).SetDim({ 2, -1, 5, 12 });
        }
        if (scenario == 7) {
            node->Input(0).SetDim({ 2, 3, 5, 13 });
        }
        if (scenario == 8) {
            node->Output(0).SetDim({ 2, 6, 9, 3 });
        }
        if (scenario == 9) {
            node->Input(0).SetType(::spacemit::core::dtype::kInt64);
        }
        if (scenario == 10) {
            node->Input(0).SetDim({ 2, std::numeric_limits<int64_t>::max(), 5, 12 });
        }
        EXPECT_FALSE(backend.Support(*node)) << scenario;
        EXPECT_THROW(SpineGraphImporter::Import(*graph), std::invalid_argument) << scenario;
    }
}

TEST(TileCompilerFrontendResizeTest, LayoutRolesOverrideAmbiguousReshapeDefaults) {
    auto                                                  graph = BuildResizeLayoutAdapterBlock();
    const std::vector<float>                              scales{ 1, 2, 2, 1 };
    std::unordered_map<std::string, std::vector<uint8_t>> data;
    data["scales"].resize(scales.size() * sizeof(float));
    std::memcpy(data["scales"].data(), scales.data(), data["scales"].size());
    auto       imported = SpineGraphImporter::Import(*graph, data);
    // The graph-input NHWC default cannot identify the NCHW layout adapter.
    // Resize's explicit layout, like Conv/Pool, must establish result roles.
    const auto roles    = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
    using Role          = ::paddle::dialect::AxisRole;
    const std::vector<Role> expected{ Role::kBatch, Role::kSpatial, Role::kSpatial, Role::kChannel };
    const auto              resize = FindOps(*imported.program, "pd_op.resize2d");
    const auto              add    = FindOps(*imported.program, "pd_op.add");
    ASSERT_EQ(resize.size(), 1U);
    ASSERT_EQ(add.size(), 1U);
    EXPECT_EQ(roles.at(resize.front()), expected);
    EXPECT_EQ(roles.at(add.front()), expected);
}

TEST(TileCompilerFrontendResizeTest, StaticScalesAreValidatedBeforeRemovingTheOperand) {
    auto graph = BuildResizeSingleOp(ModelPrecision::kF32, ResizeCase::kLinearHalfPixel);
    std::unordered_map<std::string, std::vector<uint8_t>> data;
    const auto                                            set_scales = [&](std::vector<float> scales) {
        data["scales"].resize(scales.size() * sizeof(float));
        std::memcpy(data["scales"].data(), scales.data(), data["scales"].size());
    };
    EXPECT_THROW(SpineGraphImporter::Import(*graph), std::invalid_argument);
    for (const auto & scales : std::vector<std::vector<float>>{
             { 1, 2.5f, 3, 1 },
             { 1, 3, 3, 1 },
             { 1, 2, 3, 2 },
             { 1, 2 }
    }) {
        set_scales(scales);
        EXPECT_THROW(SpineGraphImporter::Import(*graph, data), std::invalid_argument);
    }
    set_scales({ 1, 2, 3, 1 });
    auto       imported = SpineGraphImporter::Import(*graph, data);
    const auto ops      = FindOps(*imported.program, "pd_op.resize2d");
    ASSERT_EQ(ops.size(), 1U);
    EXPECT_EQ(ops.front()->num_operands(), 1U);
    ExpectTensor(ops.front()->result(0), *graph->GetGraphOutputs().front());
    DumpProgram(*imported.program, "resize_static_scales", "import");
}

TEST(TileCompilerFrontendResizeTest, UnsupportedInterpolationIsNotClaimedByTileBackend) {
    ::spacemit::backend::TileCompilerBackend backend;
    for (const auto scenario : { ResizeCase::kUnsupportedInterpolation, ResizeCase::kUnsupportedCoordinate,
                                 ResizeCase::kUnsupportedNearest }) {
        SCOPED_TRACE(static_cast<int>(scenario));
        auto graph = BuildResizeSingleOp(ModelPrecision::kF32, scenario);
        EXPECT_FALSE(backend.Support(*graph->GetSpineNodes().front()));
    }
    auto   graph = BuildResizeSingleOp(ModelPrecision::kF32, ResizeCase::kLinearHalfPixel);
    auto * node  = graph->GetSpineNodes().front();
    ASSERT_TRUE(backend.Support(*node));
    auto & antialias = node->Attributes()["antialias"];
    antialias.set_name("antialias");
    antialias.set_type(ONNX_NAMESPACE::AttributeProto::INT);
    antialias.set_i(1);
    EXPECT_FALSE(backend.Support(*node));
}

// A nearest Resize relocates whole input elements, so it carries the i8 payload
// itself: the input DQ moves after the sampling, the matching output Q is
// absorbed, and the exported image stays native i8. Linear interpolation blends
// neighbouring codes instead of selecting one, so its result is a separate
// rounding of the f32 answer and both boundaries must survive.
TEST(TileCompilerFrontendResizeTest, QdqPayloadTransportsThroughNearestResizeOnly) {
    for (const auto scenario : { ResizeCase::kNearestAsymmetric, ResizeCase::kLinearHalfPixel }) {
        const auto & spec      = DescribeResizeCase(scenario);
        const bool   transport = std::string(spec.mode) == "nearest";
        SCOPED_TRACE(spec.mode);
        auto                     graph = BuildResizeSingleOp(ModelPrecision::kQdqInt8, scenario);
        // The provider covers the encodings; the sampling geometry is the
        // Resize's own constant input and stays the fixture's.
        auto                     data  = BuildQdqModelInitializerData(*graph);
        const std::vector<float> scales{ 1.f, float(spec.h_scale), float(spec.w_scale), 1.f };
        data["scales"].resize(scales.size() * sizeof(float));
        std::memcpy(data["scales"].data(), scales.data(), data["scales"].size());
        auto       imported   = SpineGraphImporter::Import(*graph, data);
        const auto boundaries = FindOps(*imported.program, "pd_op.quantize_linear").size();
        RunCompositePass(imported, ::pir::CreateQdqPropagatePass());
        const auto resizes = FindOps(*imported.program, "pd_op.resize2d");
        ASSERT_EQ(resizes.size(), 1U);
        auto * resize = resizes.front();
        // Sampling geometry never travels through the element type.
        ASSERT_EQ(resize->num_operands(), 1U);
        EXPECT_EQ(resize->attribute("mode").dyn_cast<::pir::StrAttribute>().AsString(), spec.mode);
        EXPECT_EQ(FindOps(*imported.program, "pd_op.quantize_linear").size(), transport ? boundaries - 1 : boundaries);
        if (transport) {
            ExpectInt8(resize->operand_source(0));
            ExpectInt8(resize->result(0));
            ExpectTensor(resize->result(0), *graph->GetGraphOutputs().front());
            // The exported handle follows the absorbed Q onto the resampled
            // image, and the moved DQ still lets real-domain consumers read it.
            ExpectInt8(imported.outputs.front());
            EXPECT_EQ(imported.outputs.front(), resize->result(0));
        } else {
            EXPECT_TRUE(::pir::ValueDtype(resize->operand_source(0)).isa<::pir::Float32Type>());
            EXPECT_TRUE(::pir::ValueDtype(resize->result(0)).isa<::pir::Float32Type>());
            ExpectTensor(imported.outputs.front(), *graph->GetGraphOutputs().front());
            ASSERT_EQ(imported.outputs.front().defining_op()->name(), "pd_op.quantize_linear");
            EXPECT_EQ(imported.outputs.front().defining_op()->operand_source(0), resize->result(0));
        }
        std::ostringstream once;
        imported.program->Print(once);
        RunCompositePass(imported, ::pir::CreateQdqPropagatePass());
        std::ostringstream twice;
        imported.program->Print(twice);
        EXPECT_EQ(twice.str(), once.str()) << "quantization transport must reach a fixed point";
    }
}

TEST(TileCompilerFrontendPreparationTest, RuntimeDequantizationDoesNotBecomeAnInitConstant) {
    auto graph    = BuildDequantizedWeightConv(::spacemit::core::dtype::kInt8, ::spacemit::core::dtype::kFloat32, true);
    auto imported = SpineGraphImporter::Import(*graph);
    ::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {});
    DumpProgram(*imported.program, "runtime_i8_dq", "stage2");
    const auto dequantizes = FindOps(*imported.program, "pd_op.dequantize_linear");
    const auto packs       = FindOps(*imported.program, "pd_op.conv2d_mmt4d_pack_weight");
    ASSERT_EQ(dequantizes.size(), 1U);
    ASSERT_EQ(packs.size(), 1U);
    EXPECT_EQ(packs.front()->operand_source(0), dequantizes.front()->result(0));
    ExpectTensor(imported.outputs.front(), *graph->GetGraphOutputs().front());
}

TEST(TileCompilerFrontendPreparationTest, I32DequantizationRequiresConstantDataAndMatchingZeroPoint) {
    ::spacemit::backend::TileCompilerBackend backend;
    for (const bool runtime : { false, true }) {
        auto graph     = BuildDequantizedWeightConv(::spacemit::core::dtype::kInt32, ::spacemit::core::dtype::kFloat32,
                                                    runtime, !runtime);
        const auto dqs = FindSpineOps(*graph, "DequantizeLinear");
        ASSERT_EQ(dqs.size(), 1u);
        EXPECT_FALSE(backend.Support(*dqs.front()));
        auto imported = SpineGraphImporter::Import(*graph);
        if (runtime) {
            // Shared optimization preserves valid runtime DQ; only TileCompiler
            // consumption restricts the public i32 kernel to initialization.
            EXPECT_NO_THROW(::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {}));
            EXPECT_ANY_THROW(::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, {}));
        } else {
            // Mismatched storage and zero-point dtypes are malformed for every consumer.
            EXPECT_ANY_THROW(::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {}));
        }
    }
}

TEST(TileCompilerFrontendPreparationTest, PreparedOutputsHaveDistinctRuntimeCopies) {
    for (auto variant : { PreparedOutputCase::kCastOnly, PreparedOutputCase::kMixed,
                          PreparedOutputCase::kDirectInitializer, PreparedOutputCase::kDuplicateAlias }) {
        for (auto dtype :
             { ::spacemit::core::dtype::kFloat16, ::spacemit::core::dtype::kFloat32, ::spacemit::core::dtype::kInt8 }) {
            if (dtype == ::spacemit::core::dtype::kInt8 &&
                (variant == PreparedOutputCase::kCastOnly || variant == PreparedOutputCase::kMixed)) {
                continue;
            }
            const auto name = "prepared_output_" + std::to_string(static_cast<int>(variant)) + "_" +
                              ::spacemit::core::DTypeName(dtype);
            SCOPED_TRACE(name);
            auto graph    = BuildPreparedOutputCase(variant, dtype, { 2, 3, 5, 17 });
            auto imported = SpineGraphImporter::Import(*graph);
            RunPassesFrontendCommon(imported);
            if (variant == PreparedOutputCase::kDuplicateAlias) {
                ASSERT_EQ(imported.outputs.size(), 2u);
                ASSERT_EQ(imported.outputs[0], imported.outputs[1]) << "identity views must expose a real output alias";
            } else if (variant == PreparedOutputCase::kDirectInitializer) {
                ASSERT_EQ(imported.outputs.front(), imported.initializers.front());
            }
            for (int round = 0; round < 2; ++round) {
                // The second pass sees an existing init plus new constant-fed
                // output copies. Preparation must still form a single region.
                ::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {});
                DumpProgram(*imported.program, name, "stage2_" + std::to_string(round));
                ASSERT_EQ(FindOps(*imported.program, "pd_op.module_init").size(), 1u);
                ExpectBoundaries(imported, *graph);
                for (size_t i = 0; i < imported.outputs.size(); ++i) {
                    const auto output   = imported.outputs[i];
                    auto *     producer = output.defining_op();
                    ASSERT_NE(producer, nullptr);
                    if (variant == PreparedOutputCase::kMixed && i == 1) {
                        EXPECT_EQ(producer->name(), "pd_op.add");
                    } else {
                        ASSERT_EQ(producer->name(), "pd_op.copy");
                        ASSERT_NE(producer->operand_source(0).defining_op(), nullptr);
                        EXPECT_EQ(producer->operand_source(0).defining_op()->name(), "pd_op.module_init");
                    }
                    for (size_t previous = 0; previous < i; ++previous) {
                        EXPECT_NE(output, imported.outputs[previous]) << "each caller buffer needs its own SSA output";
                    }
                }
            }
        }
    }
    // Corrupt a builder-derived, otherwise valid init boundary: returning an
    // external initializer does not transfer ownership to persistent storage.
    auto graph =
        BuildPreparedOutputCase(PreparedOutputCase::kDirectInitializer, ::spacemit::core::dtype::kFloat16, { 17 });
    auto imported = SpineGraphImporter::Import(*graph);
    RunPassesFrontendCommon(imported);
    ::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {});
    const auto inits = FindOps(*imported.program, "pd_op.module_init");
    ASSERT_EQ(inits.size(), 1u);
    auto * init = inits.front();
    init->dyn_cast<::paddle::dialect::ModuleInitOp>().body()->back().operand(0).set_source(
        imported.initializers.front());
    const auto         outputs_before = imported.outputs;
    std::ostringstream before;
    imported.program->Print(before);
    auto hoist = ::cinn::dialect::ir::CreatePrepackHoistPass(imported.initializers);
    hoist->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
    ::pir::PassManager pm(imported.program->module_op().ir_context());
    pm.AddPass(std::move(hoist));
    try {
        pm.Run(imported.program.get());
        FAIL() << "an init must materialize its yielded values before changing any output handles";
    } catch (const std::exception & error) {
        EXPECT_NE(std::string(error.what()).find("module_init must yield values materialized by its body"),
                  std::string::npos);
    }
    EXPECT_EQ(imported.outputs, outputs_before);
    EXPECT_EQ(FindOps(*imported.program, "pd_op.module_init"), inits);
    std::ostringstream after;
    imported.program->Print(after);
    EXPECT_EQ(after.str(), before.str());
}

TEST(TileCompilerFrontendPreparationTest, MetadataNeverEntersExecutionPlans) {
    namespace framework = ::cinn::hlir::framework;
    auto graph          = BuildFrontendCanonicalLinear(ModelPrecision::kF16);
    auto imported       = SpineGraphImporter::Import(*graph);
    RunPassesFrontendCommon(imported);
    framework::TileCompilerOption option;
    framework::RunPassesTargetSpecialization(imported, option);
    auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
    ::cinn::dialect::ir::RunGroupCluster(imported.program.get(), imported.outputs, option.target, option.num_threads,
                                         roles);
    auto *     ctx        = imported.program->module_op().ir_context();
    const auto inits      = FindOps(*imported.program, "pd_op.module_init");
    const auto dispatches = FindOps(*imported.program, "pd_op.parallel_dispatch");
    ASSERT_EQ(inits.size(), 1U);
    ASSERT_FALSE(dispatches.empty());
    auto *                    init_body = inits.front()->dyn_cast<::paddle::dialect::ModuleInitOp>().body();
    std::vector<::pir::Value> metadata;
    for (auto * block : { init_body, dispatches.front()->dyn_cast<::paddle::dialect::ParallelDispatchOp>().body() }) {
        // Region-local metadata is still an attribute carrier. It must not
        // acquire storage or shift the compute-op / scheduled-op correspondence.
        ::pir::AttributeMap attrs{
            { "value", ::pir::DoubleAttribute::get(ctx, 1.0) }
        };
        const auto dtype = ::pir::Float32Type::get(ctx);
        auto *     op    = ::pir::Operation::Create({}, attrs, { ::pir::MakeTensorType(ctx, dtype, { 1 }) },
                                                    ctx->GetRegisteredOpInfo("pd_op.full"));
        block->insert(block->begin(), op);
        metadata.push_back(op->result(0));
    }
    ::pir::Builder builder(ctx, init_body);
    builder.set_insertion_point(init_body, init_body->begin());
    const auto fill =
        ::paddle::dialect::BuildAssignValue(builder, phi::Scalar(3.0f), { 1 }, ::pir::Float32Type::get(ctx));
    const auto plan = framework::RunSpineBufferization(*imported.program, imported.inputs, imported.initializers,
                                                       imported.outputs, roles);
    for (auto value : metadata) {
        EXPECT_FALSE(plan.Contains(value));
    }
    ASSERT_TRUE(plan.Contains(fill)) << "materialized constants must still execute";
    EXPECT_NE(std::find(plan.init_ops().begin(), plan.init_ops().end(), fill.defining_op()), plan.init_ops().end());
    const framework::SpineValueNames    names(plan, *imported.program);
    framework::SpineGroupLoweringDriver driver(option.target, option.num_threads);
    driver.SetAxisRoleMap(roles);
    const auto lowered = driver.Run(imported.program.get(), plan, names);
    ASSERT_EQ(lowered.groups.size(), plan.groups().size());
    for (size_t i = 0; i < plan.groups().size(); ++i) {
        EXPECT_EQ(lowered.groups[i].tile_ops.size(), plan.groups()[i].compute_ops.size());
    }
    ASSERT_TRUE(lowered.init_func.defined());
    std::ostringstream emitted;
    emitted << lowered.init_func;
    EXPECT_NE(emitted.str().find("spe_fill_n"), std::string::npos);
}

TEST(TileCompilerFrontendPreparationTest, ConcatPreparationIsOneAtomicProducer) {
    namespace ir  = ::cinn::ir;
    auto graph    = BuildFrontendCanonicalLinear(ModelPrecision::kF16);
    auto imported = SpineGraphImporter::Import(*graph);
    RunPassesFrontendCommon(imported);
    for (auto & op : *imported.program->block()) {
        if (op.name() == "pd_op.concat") {
            op.set_attribute("axis", ::pir::Int32Attribute::get(op.ir_context(), 0));
        }
    }
    ::cinn::hlir::framework::TileCompilerOption option;
    option.target  = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
    auto   lowered = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
    // Preparation copies must be frozen by bufferization, before lowering.
    size_t concat_count = 0;
    for (auto * init_op : FindOps(*imported.program, "pd_op.module_init")) {
        for (auto & op : *init_op->dyn_cast<::paddle::dialect::ModuleInitOp>().body()) {
            if (op.name() != "pd_op.concat") {
                continue;
            }
            const auto & copies = lowered.bufferization.Copies(&op);
            ASSERT_EQ(copies.size(), 3U);
            int64_t prefix = 0;
            for (const auto & copy : copies) {
                EXPECT_EQ(copy.destination, lowered.bufferization.ViewId(op.result(0)))
                    << "all sections must retain one complete preparation producer";
                EXPECT_EQ(copy.destination_start, (std::vector<int64_t>{ prefix }));
                prefix += lowered.bufferization.View(copy.source).shape[0];
            }
            auto &     invalid           = const_cast<::cinn::hlir::framework::SpineCopyAction &>(copies.back());
            const auto start             = invalid.destination_start;
            invalid.destination_start[0] = prefix;
            EXPECT_ANY_THROW(lowered.bufferization.Verify());
            invalid.destination_start = start;
            EXPECT_NO_THROW(lowered.bufferization.Verify());
            ++concat_count;
        }
    }
    EXPECT_EQ(concat_count, 1U);
    ::cinn::backends::SpineEmitCHostConfig config;
    config.input_tensor_count       = imported.inputs.size();
    config.initializer_tensor_count = imported.initializers.size();
    config.output_tensor_count      = imported.outputs.size();
    const auto request              = ::cinn::backends::BuildSpineEmitCRequest(lowered, config);
    const auto render               = [&] {
        ::cinn::backends::CodeGenCSpine codegen(option.target);
        return codegen.CompileSpine(lowered.module, request);
    };
    EXPECT_NO_THROW(render());
    ir::LoweredFunc init;
    for (auto func : lowered.module.functions()) {
        if (func->name == "spine_init") {
            init = func;
        }
    }
    ASSERT_TRUE(init.defined());
    const auto original = init->body_block->stmts();
    size_t     index    = 0;
    while (index < original.size() && !original[index].isa<ir::stmt::Schedule>()) {
        ++index;
    }
    ASSERT_LT(index, original.size());
    auto       group = original[index].as<ir::stmt::Schedule>();
    const auto body  = group->body();
    const auto reads = group->read_buffers(), writes = group->write_buffers();
    ASSERT_EQ(body->stmts().size(), 3U);
    const auto reject = [&] {
        EXPECT_ANY_THROW(::cinn::backends::BuildSpineEmitCRequest(lowered, config));
        EXPECT_ANY_THROW(render()) << "EmitC must recheck mutated IR against an earlier valid request";
    };
    group->set_write_buffers({});
    reject();
    group->set_write_buffers(writes);
    group->set_read_buffers({});
    reject();
    group->set_read_buffers(reads);
    group->set_body(ir::stmt::BlockRef({ ir::stmt::Schedule({}, {}, reads, writes, "nested", body) }));
    reject();
    group->set_body(body);
    group->set_iter_vars({ ir::Var("invalid_init_iter", ::cinn::common::Int(32)) });
    group->set_iter_values({ ir::Expr(0) });
    reject();
    group->set_iter_vars({});
    group->set_iter_values({});
    auto duplicate = original;
    duplicate.push_back(original[index]);
    init->body_block->set_stmts(duplicate);
    reject();
    init->body_block->set_stmts(original);
    auto plain   = original;
    plain[index] = ir::stmt::For(ir::Var("ordinary_init_loop", ::cinn::common::Int(32)), ir::Expr(0), ir::Expr(1),
                                 ir::ForType::Serial, ir::DeviceAPI::Host, body);
    init->body_block->set_stmts(plain);
    reject();
    init->body_block->set_stmts(original);
    auto   first_expr = body->stmts()[0].as<ir::stmt::Evaluate>()->value();
    auto * first      = first_expr.As<ir::Call>();
    ASSERT_NE(first, nullptr);
    const auto length       = first->read_args.back();
    const auto output       = first->write_args.front();
    first->read_args.back() = ir::Cast::Make(length.type(), ir::Load::Make(output, { ir::Expr(0) }));
    reject();
    first->read_args.back() = length;
    // Folding the downstream Cast into this producer must not make the
    // unfinished concat value available inside its own completion boundary.
    ASSERT_LT(index + 1, original.size());
    ASSERT_TRUE(original[index + 1].isa<ir::stmt::Evaluate>());
    auto * consumer = original[index + 1].as<ir::stmt::Evaluate>()->value().As<ir::Call>();
    ASSERT_NE(consumer, nullptr);
    auto consumer_output = consumer->write_args.front().as_tensor_ref();
    auto combined_writes = writes;
    combined_writes.push_back(ir::_BufferRange_::Make(
        ir::Expr(consumer_output->buffer),
        { ir::Var(ir::Expr(int64_t(0)), ir::Expr(consumer_output->buffer->numel()), "consumer_range") }));
    auto combined_body = body->stmts();
    combined_body.push_back(original[index + 1]);
    auto combined_top = original;
    combined_top.erase(combined_top.begin() + index + 1);
    group->set_write_buffers(combined_writes);
    group->set_body(ir::stmt::BlockRef(combined_body));
    init->body_block->set_stmts(combined_top);
    reject();
    group->set_write_buffers(writes);
    group->set_body(body);
    init->body_block->set_stmts(original);
    EXPECT_NO_THROW(render());
}

TEST(TileCompilerFrontendPreparationTest, InitCallsMayPassButCannotLoadTheirOutput) {
    namespace ir = ::cinn::ir;
    for (const bool per_axis : { false, true }) {
        SCOPED_TRACE(per_axis ? "per_axis_dq_then_cast" : "initializer_memcpy");
        auto graph    = per_axis ? BuildPreparedDequantize(::spacemit::core::dtype::kFloat16, -1) :
                                   BuildPreparedOutputCase(PreparedOutputCase::kDirectInitializer,
                                                           ::spacemit::core::dtype::kFloat32, { 17 });
        auto imported = SpineGraphImporter::Import(*graph);
        RunPassesFrontendCommon(imported);
        ::cinn::hlir::framework::TileCompilerOption option;
        option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
        auto lowered  = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
        ::cinn::backends::SpineEmitCHostConfig config;
        config.region_id = 1;
        config.grid_size = option.num_threads;
        SpineArchInfoDef arch{ .value = 0 };
        SpineCoreInfo::GetSpineCoreArchInfo(
            arch, static_cast<SpineCoreArchID>(spert::backend_info(option.target.backend_handle()).core_arch_id));
        config.arch                     = arch.value;
        config.input_tensor_count       = imported.inputs.size();
        config.initializer_tensor_count = imported.initializers.size();
        config.output_tensor_count      = imported.outputs.size();

        std::vector<ir::Expr>                          calls;
        bool                                           saw_loop = false;
        std::function<void(const ir::stmt::StmtRef &)> collect  = [&](const ir::stmt::StmtRef & stmt) {
            if (stmt.isa<ir::stmt::For>()) {
                saw_loop = true;
                for (const auto & child : stmt.as<ir::stmt::For>()->body()->stmts()) {
                    collect(child);
                }
            } else if (stmt.isa<ir::stmt::Evaluate>()) {
                calls.push_back(stmt.as<ir::stmt::Evaluate>()->value());
            }
        };
        for (const auto & func : lowered.module.functions()) {
            if (func->name == "spine_init") {
                for (const auto & stmt : func->body_block->stmts()) {
                    collect(stmt);
                }
            }
        }
        ASSERT_FALSE(calls.empty());
        if (per_axis) {
            EXPECT_TRUE(saw_loop) << "exercise the structured init collector, including per-axis preparation";
            ASSERT_GE(calls.size(), 2u) << "the completed DQ feeds a separate fp16 Cast";
        }
        auto * call = calls.front().As<ir::Call>();
        ASSERT_NE(call, nullptr);
        ir::Expr output;
        for (const auto & write : call->write_args) {
            if (write.as_tensor() != nullptr) {
                ASSERT_FALSE(output.defined()) << "init must have a single tensor-valued write";
                output = write;
            }
        }
        ASSERT_TRUE(output.defined());
        ASSERT_NE(output.as_tensor(), nullptr);
        bool   passes_output_pointer = false;
        size_t scalar_index          = call->read_args.size();
        for (size_t i = 0; i < call->read_args.size(); ++i) {
            const auto & argument = call->read_args[i];
            const auto * address  = argument.As<ir::Add>();
            // A destination can be an element-offset pointer. Do not collect
            // arbitrary nested tensors: a Load from this output is illegal.
            passes_output_pointer |=
                argument.as_tensor() == output.as_tensor() ||
                (address && address->a().as_tensor() == output.as_tensor() && address->b().type().is_int());
            if (scalar_index == call->read_args.size() && call->read_args[i].As<ir::IntImm>() != nullptr) {
                scalar_index = i;
            }
        }
        ASSERT_TRUE(passes_output_pointer) << "the public SPE ABI legitimately passes its destination as a read arg";
        ASSERT_LT(scalar_index, call->read_args.size());
        const auto request = ::cinn::backends::BuildSpineEmitCRequest(lowered, config);
        const auto render  = [&](const ::cinn::backends::SpineEmitCRequest & current_request) {
            ::cinn::backends::CodeGenCSpine codegen(option.target);
            return codegen.CompileSpine(lowered.module, current_request);
        };
        EXPECT_NO_THROW(render(request));

        const auto original             = call->read_args[scalar_index];
        const auto expect_uninitialized = [&](const auto & operation) {
            try {
                operation();
                ADD_FAILURE() << "reading the current init destination must fail before source emission";
            } catch (const std::exception & error) {
                EXPECT_NE(std::string(error.what()).find("loads its uninitialized output"), std::string::npos)
                    << error.what();
            }
        };
        for (const bool alias : { false, true }) {
            SCOPED_TRACE(alias ? "same_buffer_alias" : "same_tensor");
            ir::Expr source = output;
            if (alias) {
                const auto * tensor = output.as_tensor();
                auto         other =
                    ir::_Tensor_::Make("init_output_read_alias", tensor->type(), tensor->shape, tensor->domain);
                other->buffer = tensor->buffer;
                source        = other;
            }
            const auto load =
                ir::Load::Make(source, std::vector<ir::Expr>(source.as_tensor()->shape.size(), ir::Expr(0)));
            call->read_args[scalar_index] = ir::Cast::Make(original.type(), load);
            expect_uninitialized([&] { ::cinn::backends::BuildSpineEmitCRequest(lowered, config); });
            // The request predates the mutation: EmitC must inspect the current
            // tree again rather than trusting its previously accepted bindings.
            expect_uninitialized([&] { render(request); });
            call->read_args[scalar_index] = original;
        }
        EXPECT_NO_THROW(render(request));
        if (!per_axis) {
            // The real initializer fixture copies its entire 17-element
            // buffer at offset zero. Perturb only its lowered copy span to
            // exercise the emitter's nonzero element-pointer contract; this
            // is not a new frontend graph or a numerical graph regression.
            ASSERT_EQ(call->name, "spe_memcpy");
            ASSERT_EQ(call->read_args.size(), 3U);
            const auto * source_address = call->read_args[1].As<ir::Add>();
            ASSERT_NE(source_address, nullptr);
            const auto source = source_address->a();
            ASSERT_NE(source.as_tensor(), nullptr);
            ASSERT_EQ(output.as_tensor()->type(), ::cinn::common::Float(32));
            const auto saved        = call->read_args;
            const auto saved_writes = call->write_args;
            ASSERT_EQ(saved_writes.size(), 2U);
            call->write_args[1]        = ir::Expr(int64_t(5 * sizeof(float)));
            call->read_args            = { ir::Add::Make(output, ir::Expr(int64_t(5))),
                                           ir::Add::Make(source, ir::Expr(int64_t(3))), ir::Expr(int64_t(7 * sizeof(float))) };
            const auto shifted_request = ::cinn::backends::BuildSpineEmitCRequest(lowered, config);
            ASSERT_EQ(shifted_request.init_pack_bindings.size(), 1U);
            const auto & binding = shifted_request.init_pack_bindings.front();
            ASSERT_EQ(binding.sources.size(), 1U);
            ASSERT_EQ(binding.sources.front().read_arg_index, 1);
            ASSERT_GE(binding.sources.front().external_index, 0);
            const auto shifted     = render(shifted_request);
            // The Init entry point is one of the three emitted files, so the
            // text the assertions below scan is exactly that file.
            const auto init_source = shifted.init_source;
            const auto destination_pointer =
                "static_cast<float*>(constant_buffer[" + std::to_string(binding.constant_index) + "]) + 5ll";
            const auto source_pointer = "static_cast<float*>(const_cast<void*>(weights[" +
                                        std::to_string(binding.sources.front().external_index) + "])) + 3ll";
            EXPECT_NE(init_source.find(destination_pointer), std::string::npos)
                << "destination offset 5 must advance five floats, not five bytes";
            EXPECT_NE(init_source.find(source_pointer), std::string::npos)
                << "source offset 3 must advance three floats, not three bytes";
            EXPECT_NE(init_source.find(", 28ll)"), std::string::npos)
                << "the memcpy length remains seven floats expressed in bytes";
            call->read_args  = saved;
            call->write_args = saved_writes;
            EXPECT_NO_THROW(render(request));
        }
        if (per_axis) {
            // A completed earlier producer is different from this call's
            // destination. Scalar expressions may legitimately read it.
            auto * consumer = calls.back().As<ir::Call>();
            ASSERT_NE(consumer, nullptr);
            size_t index = 0;
            while (index < consumer->read_args.size() && consumer->read_args[index].As<ir::IntImm>() == nullptr) {
                ++index;
            }
            ASSERT_LT(index, consumer->read_args.size());
            const auto saved = consumer->read_args[index];
            const auto load =
                ir::Load::Make(output, std::vector<ir::Expr>(output.as_tensor()->shape.size(), ir::Expr(0)));
            consumer->read_args[index] = ir::Cast::Make(saved.type(), load);
            EXPECT_NO_THROW({
                const auto updated = ::cinn::backends::BuildSpineEmitCRequest(lowered, config);
                render(updated);
            });
            consumer->read_args[index] = saved;
        }
    }
}

TEST(TileCompilerFrontendPreparationTest, ConstantArenaPreservesLivePacksAndReusesInitTemporaries) {
    namespace framework = ::cinn::hlir::framework;
    for (bool dequantized : { false, true }) {
        SCOPED_TRACE(dequantized);
        auto graph = dequantized ?
                         BuildDequantizedWeightConv(::spacemit::core::dtype::kInt8, ::spacemit::core::dtype::kFloat16) :
                         BuildResNetHead(ModelPrecision::kQdqInt8);
        auto imported =
            SpineGraphImporter::Import(*graph, dequantized ? std::unordered_map<std::string, std::vector<uint8_t>>{} :
                                                             BuildQdqModelInitializerData(*graph));
        RunPassesFrontendCommon(imported);
        framework::TileCompilerOption option;
        option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
        auto         lowered   = framework::TileCompilerLowerWithMetadata(imported, option);
        const auto & plan      = lowered.bufferization;
        const auto & lifetimes = plan.constant_lifetimes();
        ASSERT_GT(lifetimes.size(), 1u);
        const auto terminal = std::max_element(lifetimes.begin(), lifetimes.end(), [](const auto & a, const auto & b) {
                                  return a.death < b.death;
                              })->death;
        bool       reused   = false;
        for (size_t i = 0; i < lifetimes.size(); ++i) {
            for (size_t j = 0; j < i; ++j) {
                const auto & a = lifetimes[i];
                const auto & b = lifetimes[j];
                const bool   overlap =
                    a.offset_bytes < b.offset_bytes + b.size_bytes && b.offset_bytes < a.offset_bytes + a.size_bytes;
                if (a.death == terminal && b.death == terminal) {
                    EXPECT_FALSE(overlap);
                }
                if (overlap) {
                    EXPECT_TRUE(a.death < b.birth || b.death < a.birth);
                    reused = true;
                }
            }
        }
        if (dequantized) {
            EXPECT_TRUE(reused) << "completed DQ storage can back a later packed weight";
        }
        ::cinn::backends::SpineEmitCHostConfig config;
        config.input_tensor_count       = imported.inputs.size();
        config.initializer_tensor_count = imported.initializers.size();
        config.output_tensor_count      = imported.outputs.size();
        const auto request              = ::cinn::backends::BuildSpineEmitCRequest(lowered, config);
        ASSERT_EQ(request.constant_allocation_blocks.size(), 1u);
        const auto & arena = request.constant_allocation_blocks.front();
        EXPECT_EQ(arena.size, plan.constant_arena_bytes());
        EXPECT_EQ(arena.tensors.size(), request.constant_count);
        size_t index = 0;
        for (const auto & view : plan.views()) {
            if (plan.Buffer(view.buffer_id).owner != framework::SpineBufferOwner::kInit) {
                continue;
            }
            ASSERT_LT(index, arena.tensors.size());
            const auto & binding = arena.tensors[index++];
            EXPECT_EQ(binding.offset, view.offset_bytes);
            EXPECT_EQ(binding.size, view.SpanBytes());
        }
        ::cinn::backends::CodeGenCSpine codegen(option.target);
        const auto                      unit       = codegen.CompileSpine(lowered.module, request);
        const auto                      init       = unit.init_source;
        const auto                      table      = init.find("runtime->alloc_with_id_fn(runtime->executor_handle, " +
                                                               std::to_string(::cinn::backends::kConstantPointerTable) + ",");
        const auto                      allocation = init.find("runtime->alloc_with_id_fn(runtime->executor_handle, " +
                                                               std::to_string(::cinn::backends::kConstantArena) + ",");
        ASSERT_NE(table, std::string::npos);
        ASSERT_NE(allocation, std::string::npos);
        EXPECT_LT(table, allocation);
        EXPECT_EQ(init.find("runtime->alloc_with_id_fn(", allocation + 1), std::string::npos)
            << "Prepack calls fill one planned arena; the pointer table is separate runtime overhead";
        auto invalid                                    = request;
        invalid.constant_allocation_blocks.front().size = 0;
        EXPECT_ANY_THROW(codegen.CompileSpine(lowered.module, invalid));
    }
}

TEST(TileCompilerFrontendCodegenTest, ForwardArgumentsResolveSlotsAtUseSites) {
    for (bool instrument : { false, true }) {
        SCOPED_TRACE(instrument ? "instrumented" : "ordinary");
        auto graph    = BuildResNetHead(ModelPrecision::kQdqInt8);
        auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
        RunPassesFrontendCommon(imported);
        ::cinn::hlir::framework::TileCompilerOption option;
        option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
        option.enable_group_dump      = instrument;
        option.enable_group_profiling = instrument;
        auto lowered                  = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
        ASSERT_GT(FindOps(*imported.program, "pd_op.parallel_dispatch").size(), 1u)
            << "the source contract must cover pointers used after earlier groups retire";
        ::cinn::backends::SpineEmitCHostConfig config;
        config.region_id = 1;
        config.grid_size = option.num_threads;
        SpineArchInfoDef arch{ .value = 0 };
        SpineCoreInfo::GetSpineCoreArchInfo(
            arch, static_cast<SpineCoreArchID>(spert::backend_info(option.target.backend_handle()).core_arch_id));
        config.arch                             = arch.value;
        config.input_tensor_count               = imported.inputs.size();
        config.initializer_tensor_count         = imported.initializers.size();
        config.output_tensor_count              = imported.outputs.size();
        config.enable_group_dump                = instrument;
        config.enable_group_profiling           = instrument;
        const auto                      request = ::cinn::backends::BuildSpineEmitCRequest(lowered, config);
        ::cinn::backends::CodeGenCSpine codegen(option.target);
        const auto                      unit    = codegen.CompileSpine(lowered.module, request);
        const auto &                    forward = unit.forward_source;
        const auto                      begin   = forward.find("extern \"C\" int SpineTileCompilerForward_");
        ASSERT_NE(begin, std::string::npos);
        for (const auto & arg : lowered.module.functions().front()->args) {
            if (!arg.is_buffer()) {
                continue;
            }
            auto name = arg.name();
            if (!name.empty() && name.front() == '_') {
                name.erase(name.begin());
            }
            EXPECT_EQ(forward.find("* " + name + " ="), std::string::npos)
                << "inactive groups must not keep eager argument pointers live across the worker";
        }
        const auto sync       = forward.find("ctx->sync()");
        const auto output_use = forward.rfind("((float*)(outputs[0]))");
        ASSERT_NE(sync, std::string::npos);
        ASSERT_NE(output_use, std::string::npos);
        EXPECT_GT(output_use, sync) << "late output accesses must resolve the current caller slot at the use site";
        EXPECT_NE(forward.find("const_cast<void*>(inputs[0])"), std::string::npos);
        EXPECT_NE(forward.find("constant_buffer["), std::string::npos);
        EXPECT_NE(forward.find("[inputs, outputs, constant_buffer, intermediate_buffer"), std::string::npos)
            << "Forward captures two table addresses instead of every tensor pointer";
        EXPECT_NE(forward.find("))[0ll]"), std::string::npos)
            << "scalar quantization loads must index a parenthesized typed slot address";
        EXPECT_NE(forward.find("ctx->shared_buffer().data +"), std::string::npos)
            << "local TCM allocation declarations retain their existing lifetime";
        const auto repeated = codegen.CompileSpine(lowered.module, request);
        // Init is a file of its own now, so "a previous Forward map must not
        // change Init or Prepare rendering" is a comparison of whole units
        // rather than of a prefix of one text.
        EXPECT_EQ(repeated.init_source, unit.init_source) << "a previous Forward map must not change Init rendering";
        EXPECT_EQ(repeated.forward_source.substr(0, begin), unit.forward_source.substr(0, begin))
            << "a previous Forward map must not change Prepare rendering";
        EXPECT_EQ(repeated.header, unit.header);
        if (instrument) {
            continue;
        }

        // Probe the existing indexed IR forms on a tensor from the shared
        // lowered model. Only address spelling changes; vector/index/store
        // rendering remains owned by CodeGenC.
        namespace ir = ::cinn::ir;
        const auto tensors =
            ir::ir_utils::CollectIRNodes(lowered.module.functions().front()->body, [](const ir::Expr * value) {
                const auto * tensor = value->as_tensor();
                return tensor && tensor->buffer.defined() && tensor->buffer->dtype == ::cinn::common::Float(32) &&
                       tensor->buffer->numel() >= 16;
            });
        ASSERT_FALSE(tensors.empty());
        const auto tensor = *tensors.begin();

        class AddressProbe : public ::cinn::backends::CodeGenCSpine {
          public:
            AddressProbe(const ::cinn::common::Target & target, const ir::Expr & tensor) : CodeGenCSpine(target) {
                auto token = tensor.as_tensor()->buffer->name;
                if (!token.empty() && token.front() == '_') {
                    token.erase(token.begin());
                }
                forward_tensor_exprs_.emplace(
                    token, ForwardTensorBinding{ ::cinn::common::Float(32), "((float*)(outputs[0]))" });
            }

            std::string Render(const ir::Expr & expression) {
                str_.clear();
                load_to_offset_.clear();
                store_to_offset_.clear();
                IrPrinter::Visit(expression);
                return str_;
            }

            std::string Render(const ir::stmt::Store & statement) {
                str_.clear();
                store_stmt_to_offset_.clear();
                CodeGenC::VisitStmt(statement);
                return str_;
            }

            void ClearBindings() { forward_tensor_exprs_.clear(); }
        } probe(option.target, tensor);

        const auto index = ir::Expr(int64_t(3));
        EXPECT_EQ(probe.Render(ir::Load::Make(tensor, { index })), "((float*)(outputs[0]))[3ll]");
        for (int stride : { 1, 2 }) {
            const auto ramp = ir::Ramp::Make(index, ir::Expr(stride), 4);
            EXPECT_NE(probe.Render(ir::Load::Make(tensor, { ramp })).find("::Load(((float*)(outputs[0])),"),
                      std::string::npos)
                << "both contiguous vector loads and gathers use the address hook";
        }
        const auto            store = ir::Store::Make(tensor, ir::Expr(1.f), { index });
        const ir::stmt::Store statement(tensor, ir::Expr(1.f), { index });
        EXPECT_EQ(probe.Render(store).find("((float*)(outputs[0]))[3ll] = "), 0u);
        EXPECT_EQ(probe.Render(statement).find("((float*)(outputs[0]))[3ll] = "), 0u);
        auto token = tensor.as_tensor()->buffer->name;
        if (!token.empty() && token.front() == '_') {
            token.erase(token.begin());
        }
        EXPECT_EQ(probe.Render(ir::Expr(ir::Var(token, ::cinn::common::Int(32)))), token);
        EXPECT_ANY_THROW(probe.Render(ir::Expr(ir::Var(token, ::cinn::common::Float(32).PointerOf()))));
        probe.ClearBindings();
        EXPECT_EQ(probe.Render(store).find(tensor.as_tensor()->name + "[3ll] = "), 0u)
            << "map misses retain the base tensor-name spelling";
    }
}

TEST(TileCompilerFrontendViewTest, SlicePlansAliasesAndFixedOutputCopies) {
    namespace framework = ::cinn::hlir::framework;
    // Three plan outcomes, one case each: an alias that keeps the source pitch,
    // a section whose pitch is incompatible and must be materialized, and an
    // exported section, which can never alias a caller port.
    const std::vector<std::pair<ViewCase, bool>> kCases{
        { ViewCase::kStaticSliceAlias,        true  },
        { ViewCase::kStaticSliceMaterialized, false },
        { ViewCase::kStaticSliceExported,     false },
    };
    for (const auto & [scenario, alias] : kCases) {
        SCOPED_TRACE(static_cast<int>(scenario));
        auto graph    = BuildViewBlock(ModelPrecision::kF32, scenario);
        auto imported = SpineGraphImporter::Import(*graph, BuildViewBlockInitializerData(*graph));
        RunPassesFrontendCommon(imported);
        framework::TileCompilerOption         option;
        auto                                  lowered = framework::TileCompilerLowerWithMetadata(imported, option);
        std::vector<const ::pir::Operation *> slices;
        for (const auto & group : lowered.bufferization.groups()) {
            for (const auto * op : group.compute_ops) {
                if (op->name() == "pd_op.slice") {
                    slices.push_back(op);
                }
            }
        }
        ASSERT_EQ(slices.size(), 1U);
        const auto * slice  = slices.front();
        const auto & plan   = lowered.bufferization;
        const auto & input  = plan.View(plan.ViewId(imported.inputs.front()));
        const auto & output = plan.View(plan.ViewId(slice->result(0)));
        const auto   axis   = DescribeViewCase(scenario).axis;
        if (alias) {
            EXPECT_EQ(input.buffer_id, output.buffer_id);
            EXPECT_EQ(output.offset_bytes, input.offset_bytes + input.strides_elements[axis] * 4);
            EXPECT_EQ(input.strides_elements, output.strides_elements);
            EXPECT_TRUE(plan.Copies(slice).empty());
        } else {
            EXPECT_NE(input.buffer_id, output.buffer_id);
            EXPECT_EQ(plan.Copies(slice).size(), 1U);
        }
        DumpProgram(*imported.program, "slice_view_" + std::to_string(static_cast<int>(scenario)), "stage3");
    }
}

TEST(TileCompilerFrontendViewTest, ConcatForwardsOnlyPrivateSliceMaterializations) {
    namespace framework = ::cinn::hlir::framework;
    for (bool shared : { false, true }) {
        SCOPED_TRACE(shared);
        auto graph =
            BuildViewBlock(ModelPrecision::kF16, shared ? ViewCase::kSliceConcatShared : ViewCase::kSliceConcat);
        auto imported = SpineGraphImporter::Import(*graph, BuildViewBlockInitializerData(*graph));
        // Keep Concat at a DDR boundary so this case tests copy forwarding,
        // independently of the group-local TCM Concat optimization.
        imported.outputs.push_back(FindOps(*imported.program, "pd_op.concat").at(0)->result(0));
        RunPassesFrontendCommon(imported);
        framework::TileCompilerOption option;
        framework::RunPassesTargetSpecialization(imported, option);
        auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
        ::cinn::dialect::ir::RunGroupCluster(imported.program.get(), imported.outputs, option.target,
                                             option.num_threads, roles);
        const auto plan = framework::RunSpineBufferization(*imported.program, imported.inputs, imported.initializers,
                                                           imported.outputs, roles);
        const ::pir::Operation * slice        = nullptr;
        const ::pir::Operation * concat       = nullptr;
        size_t                   concat_epoch = 0;
        for (size_t g = 0; g < plan.groups().size(); ++g) {
            for (const auto * op : plan.groups()[g].compute_ops) {
                if (op->name() == "pd_op.slice") {
                    slice = op;
                }
                if (op->name() == "pd_op.concat") {
                    concat       = op;
                    concat_epoch = g;
                }
            }
        }
        ASSERT_NE(slice, nullptr);
        ASSERT_NE(concat, nullptr);
        if (shared) {
            EXPECT_EQ(plan.Copies(slice).size(), 1u)
                << "a second kernel reader still needs a layout-compatible materialization";
        } else {
            EXPECT_TRUE(plan.Copies(slice).empty());
            const auto & input     = plan.View(plan.ViewId(imported.inputs.front()));
            bool         forwarded = false;
            for (const auto & action : plan.Copies(concat)) {
                const auto & source = plan.View(action.source);
                if (source.buffer_id != input.buffer_id) {
                    continue;
                }
                forwarded = true;
                EXPECT_EQ(source.strides_elements, input.strides_elements);
                EXPECT_EQ(source.offset_bytes, input.offset_bytes + input.strides_elements[2] * 2);
                EXPECT_GE(plan.Buffer(source.buffer_id).death, static_cast<int64_t>(concat_epoch));
            }
            EXPECT_TRUE(forwarded) << "concat must read the original strided section, not a dense temporary";
        }
        plan.Verify();
    }
}

TEST(TileCompilerFrontendCodegenTest, CompleteSpatialResidualCanShareOneGroup) {
    for (const auto & shape : {
             std::pair<int, int>{ 80, 32 },
              { 37, 16 }
    }) {
        for (bool escaping : { false, true }) {
            auto graph    = BuildConvSwishResidual(ModelPrecision::kF16, shape.first, shape.second, escaping);
            auto imported = SpineGraphImporter::Import(*graph);
            RunPassesFrontendCommon(imported);
            ::cinn::hlir::framework::TileCompilerOption option;
            option.num_threads = 4;
            option.target =
                ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
            auto   lowered = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
            size_t largest = 0;
            for (const auto & group : lowered.bufferization.groups()) {
                largest = std::max(largest, group.compute_ops.size());
            }
            // A complete residual eliminates the intervening feature traversal.
            // Exporting the first activation needs a DDR boundary: a halo read
            // must never race the neighboring worker's output write.
            if (escaping) {
                EXPECT_LT(largest, 5U);
            } else if (shape.first == 80) {
                EXPECT_EQ(largest, 5U);
            } else {
                EXPECT_GE(largest, 4U);  // Short windows can retain a profitable cut to avoid halo recomputation.
            }
            DumpProgram(*imported.program,
                        "conv_residual_" + std::to_string(shape.first) + "_" + std::to_string(escaping), "stage3");
        }
    }
}

bool HasRvvAddArtifact(const ::cinn::common::Target & target) {
    namespace be = ::cinn::backends;
    SpineArchInfoDef arch{ 0 };
    SpineCoreInfo::GetSpineCoreArchInfo(
        arch, static_cast<SpineCoreArchID>(spert::backend_info(target.backend_handle()).core_arch_id));
    const auto dtype = be::SpeKernelDTypeId("int8_t");
    return be::SelectSpeBinary2DQuantizeNs(arch.value, dtype, dtype, dtype, be::SpeKernelBinaryOpId("pd_op.add"))
               .arch == be::SpeKernelArch::kRvv;
}

TEST(PointwiseExecutionPlanTest, RepeatedDispatchStagesTailChunksWithLiveProducer) {
    namespace framework = ::cinn::hlir::framework;
    namespace ir        = ::cinn::ir;
    auto graph          = BuildQdqResidualSections(32769, 24, true);
    auto imported       = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
    RunPassesFrontendCommon(imported);
    framework::TileCompilerOption option;
    option.num_threads     = 1;
    option.compile_threads = 1;
    option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
    framework::RunPassesTargetSpecialization(imported, option);
    auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
    ::cinn::dialect::ir::RunGroupCluster(imported.program.get(), imported.outputs, option.target, 1, roles);
    auto buffers = framework::RunSpineBufferization(*imported.program, imported.inputs, imported.initializers,
                                                    imported.outputs, roles);
    framework::SpineValueNames          names(buffers, *imported.program);
    framework::SpineGroupLoweringDriver driver(option.target, 1);
    driver.SetAxisRoleMap(roles);
    const auto lowered          = driver.Run(imported.program.get(), buffers, names);
    bool       repeated_staging = false;
    for (size_t i = 0; i < lowered.groups.size(); ++i) {
        const auto calls =
            ir::ir_utils::CollectIRNodes(lowered.groups[i].device_func->body_block, [](const ir::Expr * e) {
                const auto * call = e->As<ir::Call>();
                return call && call->attrs.count("spe.pointwise_row_chunk");
            });
        if (calls.empty()) {
            continue;
        }
        const auto loops =
            buffers.groups()[i].dispatch->attribute("parallel_loop_size").dyn_cast<::pir::Int64Attribute>().data();
        if (loops <= 1) {
            continue;
        }
        repeated_staging = true;
        EXPECT_LE(lowered.groups[i].local_scratch_bytes,
                  spert::backend_info(option.target.backend_handle()).shared_mem_size);
        bool has_tail = false;
        for (const auto & metadata : lowered.groups[i].tile_ops) {
            if (metadata.source_op->name() != "pd_op.add") {
                continue;
            }
            EXPECT_GT(metadata.plan.parallel_loop_size, 1);
            const auto rows = framework::BuildNominalTileShape(metadata.plan)[1];
            for (const auto & value : calls) {
                const auto chunk = std::get<int>(value.As<ir::Call>()->attrs.at("spe.pointwise_row_chunk"));
                has_tail |= rows % chunk != 0;
            }
        }
        EXPECT_TRUE(has_tail);
    }
    EXPECT_EQ(repeated_staging, HasRvvAddArtifact(option.target)) << "only actual RVV calls may be staged";
}

TEST(PointwiseExecutionPlanTest, HoldoutSectionsStageButWideRowsAndBroadcastKeepDirect) {
    for (int scenario = 0; scenario < 3; ++scenario) {
        SCOPED_TRACE(scenario);
        auto graph =
            scenario == 2 ? BuildQdqBinaryBlock("Add", true) : BuildQdqResidualSections(257, scenario == 0 ? 24 : 256);
        auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
        RunPassesFrontendCommon(imported);
        ::cinn::hlir::framework::TileCompilerOption option;
        option.num_threads = 8;
        option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
        const auto lowered  = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
        size_t     selected = 0;
        for (const auto & function : lowered.module.functions()) {
            const auto predicate = [](const ::cinn::ir::Expr * v) {
                const auto * call = v->As<::cinn::ir::Call>();
                return call && call->attrs.count("spe.pointwise_row_chunk");
            };
            selected += function->body_block.defined() ?
                            ::cinn::ir::ir_utils::CollectIRNodes(function->body_block, predicate).size() :
                            ::cinn::ir::ir_utils::CollectIRNodes(function->body, predicate).size();
        }
        EXPECT_EQ(selected > 0, scenario == 0 && HasRvvAddArtifact(option.target));
    }
}

TEST(PointwiseExecutionPlanTest, ResidualSectionUsesContiguousAddWithoutChangingExternalViews) {
    auto graph    = BuildYoloV8Block(ModelPrecision::kQdqInt8);
    auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
    RunPassesFrontendCommon(imported);
    ::cinn::hlir::framework::TileCompilerOption option;
    option.num_threads = 8;
    option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
    const auto lowered = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
    size_t     adds    = 0;
    for (const auto & function : lowered.module.functions()) {
        const auto predicate = [](const ::cinn::ir::Expr * value) {
            const auto * call = value->As<::cinn::ir::Call>();
            return call && call->name == "spe_binary_2d_quantize" &&
                   std::get<std::string>(call->attrs.at("spe.semantic")) == "pd_op.add";
        };
        const auto calls = function->body_block.defined() ?
                               ::cinn::ir::ir_utils::CollectIRNodes(function->body_block, predicate) :
                               ::cinn::ir::ir_utils::CollectIRNodes(function->body, predicate);
        for (const auto & value : calls) {
            const auto * call = value.As<::cinn::ir::Call>();
            ++adds;
            ASSERT_EQ(call->read_args.size(), 19U);
            const auto * rows = call->read_args[9].As<::cinn::ir::IntImm>();
            if (HasRvvAddArtifact(option.target)) {
                ASSERT_NE(rows, nullptr) << "RVV short section rows should be compacted before Add";
                EXPECT_EQ(rows->value, 1);
            } else {
                EXPECT_FALSE(call->attrs.count("spe.pointwise_row_chunk")) << "scalar is outside the measured profile";
            }
        }
    }
    EXPECT_GT(adds, 0U);
    bool strided_section = false;
    for (const auto & view : lowered.bufferization.views()) {
        if (view.shape.size() == 4 && view.shape.back() == 16 && view.strides_elements[2] > 16) {
            strided_section = true;
        }
    }
    EXPECT_TRUE(strided_section) << "local staging must preserve split/concat sharing";
}

TEST(TileCompilerFrontendViewTest, OrdinaryConcatPreservesSoftmaxSuffixStorage) {
    namespace framework = ::cinn::hlir::framework;
    const auto scenario = SectionViewCase::kSoftmaxPrefixReader;
    auto       graph    = BuildViewBlock(ModelPrecision::kF16, scenario);
    auto imported = SpineGraphImporter::Import(*graph, BuildViewBlockInitializerData(ModelPrecision::kF16, scenario));
    RunPassesFrontendCommon(imported);
    framework::TileCompilerOption option;
    framework::RunPassesTargetSpecialization(imported, option);
    auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
    ::cinn::dialect::ir::RunGroupCluster(imported.program.get(), imported.outputs, option.target, option.num_threads,
                                         roles);
    auto plan = framework::RunSpineBufferization(*imported.program, imported.inputs, imported.initializers,
                                                 imported.outputs, roles);
    const ::pir::Operation * concat = nullptr;
    for (const auto & group : plan.groups()) {
        for (const auto * op : group.compute_ops) {
            if (op->name() == "pd_op.concat") {
                concat = op;
            }
        }
    }
    ASSERT_NE(concat, nullptr);
    const auto & prefix = plan.View(plan.ViewId(concat->operand_source(0)));
    const auto & target = plan.View(plan.ViewId(concat->result(0)));
    EXPECT_EQ(prefix.strides_elements.back(), 1);
    EXPECT_EQ(prefix.strides_elements[2], 5);
    EXPECT_EQ(target.strides_elements[2], 37);
    EXPECT_EQ(plan.Copies(concat).size(), 1U) << "ordinary prefix must retain its Softmax-inclusive suffix";
    const auto & root_section = plan.View(plan.ViewId(concat->operand_source(1)));
    EXPECT_EQ(root_section.strides_elements, target.strides_elements) << "independent family redirection remains legal";
}

TEST(TileCompilerFrontendViewTest, SectionInputPolicyPreservesOnlyRequiredSuffixes) {
    auto graph    = BuildSoftmaxSingleOp(ModelPrecision::kF32, { 2, 3, 4 }, -1);
    auto imported = SpineGraphImporter::Import(*graph);
    auto ops      = FindOps(*imported.program, "pd_op.softmax");
    ASSERT_EQ(ops.size(), 1U);
    auto *     op      = ops.front();
    const auto accepts = [&](SpineDims shape, std::vector<int64_t> strides, bool output = false) {
        return ::cinn::hlir::spe::AcceptsSectionStorage(*op, 0, output, ::cinn::common::F32(), shape, strides);
    };
    EXPECT_TRUE(accepts({ 2, 3, 4 }, { 100, 8, 1 }));        // Prefix gaps do not affect a distribution.
    EXPECT_FALSE(accepts({ 2, 3, 4 }, { 100, 8, 2 }));
    EXPECT_TRUE(accepts({ 2, 3, 4 }, { 100, 8, 2 }, true));  // Input policy never excludes outputs.
    auto * context = imported.program->module_op().ir_context();
    op->set_attribute("axis", ::pir::Int64Attribute::get(context, -2));
    EXPECT_TRUE(accepts({ 2, 3, 4 }, { 100, 4, 1 }));
    EXPECT_FALSE(accepts({ 2, 3, 4 }, { 100, 8, 1 }));  // The reduction axis is included.
    op->set_attribute("axis", ::pir::Int32Attribute::get(context, 1));
    EXPECT_TRUE(accepts({ 2, 3, 4 }, { 100, 4, 1 }));
    EXPECT_FALSE(accepts({ 2, 3, 4 }, { 100, 8, 1 }));
    EXPECT_TRUE(accepts({ 2, 1, 4 }, { 100, 99, 1 }));  // Singleton strides do not move addresses.
    EXPECT_FALSE(accepts({ 2, 0, 4 }, { 100, 4, 1 }));
    EXPECT_FALSE(accepts({ 2, std::numeric_limits<int64_t>::max(), 2 }, { 100, 2, 1 }));
    op->set_attribute("axis", ::pir::Int64Attribute::get(context, -4));
    EXPECT_FALSE(accepts({ 2, 3, 4 }, { 12, 4, 1 }));
}

TEST(TileCompilerFrontendViewTest, CompleteSectionFamiliesPreserveSharedReadersAndFallbacks) {
    namespace framework = ::cinn::hlir::framework;
    for (const auto scenario :
         { SectionViewCase::kSplit, SectionViewCase::kSlices, SectionViewCase::kMixed, SectionViewCase::kSideSlice,
           SectionViewCase::kRows, SectionViewCase::kPartial, SectionViewCase::kDuplicate, SectionViewCase::kReordered,
           SectionViewCase::kSeparatedDuplicate, SectionViewCase::kSpatialSide, SectionViewCase::kExportedRoot,
           SectionViewCase::kReshapeSide, SectionViewCase::kTanhReader, SectionViewCase::kSoftmaxReader,
           SectionViewCase::kSoftmaxInnerReader, SectionViewCase::kSoftmaxSingletonReader }) {
        SCOPED_TRACE(static_cast<int>(scenario));
        const bool accepted = scenario == SectionViewCase::kSplit || scenario == SectionViewCase::kSlices ||
                              scenario == SectionViewCase::kMixed || scenario == SectionViewCase::kSideSlice ||
                              scenario == SectionViewCase::kRows || scenario == SectionViewCase::kTanhReader ||
                              scenario == SectionViewCase::kSoftmaxReader ||
                              scenario == SectionViewCase::kSoftmaxSingletonReader;
        auto graph = BuildViewBlock(ModelPrecision::kF16, scenario);
        auto imported =
            SpineGraphImporter::Import(*graph, BuildViewBlockInitializerData(ModelPrecision::kF16, scenario));
        RunPassesFrontendCommon(imported);
        framework::TileCompilerOption option;
        framework::RunPassesTargetSpecialization(imported, option);
        auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
        ::cinn::dialect::ir::RunGroupCluster(imported.program.get(), imported.outputs, option.target,
                                             option.num_threads, roles);
        auto plan = framework::RunSpineBufferization(*imported.program, imported.inputs, imported.initializers,
                                                     imported.outputs, roles);
        const ::pir::Operation * concat = nullptr;
        for (const auto & group : plan.groups()) {
            for (const auto * op : group.compute_ops) {
                if (op->name() == "pd_op.concat") {
                    ASSERT_EQ(concat, nullptr);
                    concat = op;
                }
            }
        }
        ASSERT_NE(concat, nullptr);
        const auto &       output = plan.View(plan.ViewId(concat->result(0)));
        std::ostringstream dump;
        plan.Dump(dump);
        if (accepted) {
            EXPECT_TRUE(plan.Copies(concat).empty()) << dump.str();
            EXPECT_NE(dump.str().find(" accepted"), std::string::npos) << dump.str();
        } else {
            EXPECT_FALSE(plan.Copies(concat).empty()) << "unproved source regions must remain materialized";
            if (scenario == SectionViewCase::kExportedRoot) {
                const auto & fixed = plan.View(plan.ViewId(imported.outputs.back()));
                EXPECT_EQ(plan.Buffer(fixed.buffer_id).owner, framework::SpineBufferOwner::kOutput);
                EXPECT_EQ(fixed.offset_bytes, 0);
                EXPECT_EQ(fixed.strides_elements, (std::vector<int64_t>{ 126, 63, 21, 1 }));
                EXPECT_EQ(dump.str().find(" accepted"), std::string::npos);
            } else {
                EXPECT_NE(dump.str().find(" rejected:"), std::string::npos) << dump.str();
            }
        }
        int64_t prefix = 0;
        for (uint32_t slot = 0; slot < concat->num_operands(); ++slot) {
            const auto & view = plan.View(plan.ViewId(concat->operand_source(slot)));
            // Even a failed family must retain its independent ordinary producers.
            if (accepted || slot == 0 ||
                (scenario == SectionViewCase::kSeparatedDuplicate ? slot + 2 == concat->num_operands() :
                                                                    slot + 1 == concat->num_operands())) {
                EXPECT_EQ(view.strides_elements, output.strides_elements) << dump.str();
                EXPECT_EQ(view.offset_bytes, output.offset_bytes + prefix * view.dtype.bytes());
            }
            prefix += view.shape.back();
        }
        if (accepted) {
            int64_t root_writer = -1, last_reader = -1;
            for (std::size_t g = 0; g < plan.groups().size(); ++g) {
                for (const auto * op : plan.groups()[g].compute_ops) {
                    if (op->name() == "pd_op.add" && plan.Contains(op->result(0))) {
                        const auto & v = plan.View(plan.ViewId(op->result(0)));
                        if (v.shape == plan.View(plan.ViewId(imported.inputs.front())).shape) {
                            root_writer = g;
                        }
                    }
                    for (auto value : op->operands_source()) {
                        if (!plan.Contains(value)) {
                            continue;
                        }
                        const auto & v = plan.View(plan.ViewId(value));
                        if (v.buffer_id == output.buffer_id && v.offset_bytes >= output.offset_bytes &&
                            v.offset_bytes + v.SpanBytes() <= output.offset_bytes + output.SpanBytes()) {
                            last_reader = std::max(last_reader, static_cast<int64_t>(g));
                        }
                    }
                }
            }
            ASSERT_GE(root_writer, 0);
            bool found_lifetime = false;
            for (const auto & life : plan.forward_lifetimes()) {
                if (life.offset_bytes == output.offset_bytes && life.size_bytes >= output.SpanBytes()) {
                    found_lifetime = true;
                    EXPECT_LE(life.birth, root_writer) << "the destination starts at the earlier root writer";
                    EXPECT_GE(life.death, last_reader) << "side readers extend the shared root lifetime";
                }
            }
            EXPECT_TRUE(found_lifetime);
        }
        if (scenario == SectionViewCase::kSideSlice) {
            bool found = false;
            for (const auto & group : plan.groups()) {
                for (const auto * op : group.compute_ops) {
                    if (op->name() != "pd_op.slice") {
                        continue;
                    }
                    const auto & view = plan.View(plan.ViewId(op->result(0)));
                    if (view.shape.back() != 6) {
                        continue;
                    }
                    found = true;
                    EXPECT_EQ(view.strides_elements, output.strides_elements);
                    EXPECT_EQ(view.offset_bytes, output.offset_bytes + (5 + 4) * view.dtype.bytes())
                        << "overlapping read-only side views must follow their source";
                }
            }
            EXPECT_TRUE(found);
        }
        std::ostringstream repeat;
        framework::RunSpineBufferization(*imported.program, imported.inputs, imported.initializers, imported.outputs,
                                         roles)
            .Dump(repeat);
        EXPECT_EQ(dump.str(), repeat.str());
    }
}

TEST(TileCompilerFrontendViewTest, CompetingSectionTargetsRetainOneStableRoot) {
    namespace framework = ::cinn::hlir::framework;
    auto graph          = BuildViewBlock(ModelPrecision::kF16, SectionViewCase::kCompeting);
    auto imported       = SpineGraphImporter::Import(
        *graph, BuildViewBlockInitializerData(ModelPrecision::kF16, SectionViewCase::kCompeting));
    RunPassesFrontendCommon(imported);
    framework::TileCompilerOption option;
    framework::RunPassesTargetSpecialization(imported, option);
    auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
    ::cinn::dialect::ir::RunGroupCluster(imported.program.get(), imported.outputs, option.target, option.num_threads,
                                         roles);
    auto   plan   = framework::RunSpineBufferization(*imported.program, imported.inputs, imported.initializers,
                                                     imported.outputs, roles);
    size_t direct = 0, copied = 0;
    for (const auto & group : plan.groups()) {
        for (const auto * op : group.compute_ops) {
            if (op->name() != "pd_op.concat") {
                continue;
            }
            if (plan.Copies(op).empty()) {
                ++direct;
            } else {
                ++copied;
            }
        }
    }
    std::ostringstream first, second;
    plan.Dump(first);
    framework::RunSpineBufferization(*imported.program, imported.inputs, imported.initializers, imported.outputs, roles)
        .Dump(second);
    EXPECT_EQ(direct, 1U) << first.str();
    EXPECT_EQ(copied, 1U) << first.str();
    EXPECT_NE(first.str().find("competing root destination"), std::string::npos) << first.str();
    EXPECT_EQ(first.str(), second.str());
}

TEST(TileCompilerFrontendViewTest, ExternalAnchorsDetermineProducerAndConsumerViews) {
    namespace framework = ::cinn::hlir::framework;
    using Owner         = framework::SpineBufferOwner;
    for (auto variant : { ViewCase::kOutputConcat, ViewCase::kMixedOutputConcat, ViewCase::kSplitReshape,
                          ViewCase::kSplitConcat, ViewCase::kBatchGap }) {
        SCOPED_TRACE(static_cast<int>(variant));
        auto graph    = BuildViewBlock(ModelPrecision::kF32, variant);
        auto imported = SpineGraphImporter::Import(*graph, {});
        RunPassesFrontendCommon(imported);
        framework::TileCompilerOption option;
        framework::RunPassesTargetSpecialization(imported, option);
        // The external-port adapter runs in the frontend pipeline: record its
        // copies before grouping reparents the ops into parallel_dispatch
        // regions, where the top-level scan below can no longer see them.
        const size_t port_copies = FindOps(*imported.program, "pd_op.copy").size();
        auto         roles       = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
        ::cinn::dialect::ir::RunGroupCluster(imported.program.get(), imported.outputs, option.target,
                                             option.num_threads, roles);
        auto         plan  = framework::RunSpineBufferization(*imported.program, imported.inputs, imported.initializers,
                                                              imported.outputs, roles);
        const auto & input = plan.View(plan.ViewId(imported.inputs.front()));
        const auto & output = plan.View(plan.ViewId(imported.outputs.front()));
        EXPECT_EQ(plan.Buffer(input.buffer_id).owner, Owner::kInput);
        EXPECT_EQ(plan.Buffer(output.buffer_id).owner, Owner::kOutput);
        EXPECT_NE(input.buffer_id, output.buffer_id) << "independent caller ports cannot collapse into one alias";
        size_t copies = 0;
        for (const auto & group : plan.groups()) {
            for (auto * op : group.compute_ops) {
                copies += plan.Copies(op).size();
                if (op->name() == "pd_op.split") {
                    for (auto value : op->results()) {
                        const auto & section = plan.View(plan.ViewId(value));
                        EXPECT_EQ(section.buffer_id, input.buffer_id);
                        EXPECT_EQ(section.strides_elements, input.strides_elements)
                            << "unequal channel sections retain the caller's pixel and batch pitch";
                        if (variant == ViewCase::kBatchGap) {
                            EXPECT_NE(section.strides_elements[0], section.shape[1] * section.strides_elements[1]);
                            EXPECT_EQ(section.strides_elements[1], section.shape[2] * section.strides_elements[2]);
                        }
                    }
                }
                if (op->name() == "pd_op.concat" && variant == ViewCase::kOutputConcat) {
                    for (auto value : op->operands_source()) {
                        const auto & section = plan.View(plan.ViewId(value));
                        EXPECT_EQ(section.buffer_id, output.buffer_id)
                            << "internal producers must write their final caller-owned sections directly";
                        EXPECT_EQ(section.strides_elements, output.strides_elements);
                    }
                }
            }
        }
        if (variant == ViewCase::kOutputConcat || variant == ViewCase::kBatchGap) {
            EXPECT_EQ(copies, 0u);
        } else if (variant == ViewCase::kMixedOutputConcat) {
            // The exported operand is a CALLER PORT: the frontend materializes
            // it with an explicit pd_op.copy, so the concat itself only sees an
            // internal producer and plans no copy action of its own. The write
            // still happens — as an ordinary tileable op instead of a
            // full-window copy frozen inside the atomic concat group.
            EXPECT_EQ(copies, 0u);
        } else {
            EXPECT_GT(copies, 0u) << "fixed external bindings require real writes, even for view-only graphs";
        }
        // Only the caller-port edge is adapted: kOutputConcat and kBatchGap
        // have no external operand (0 copies), kMixedOutputConcat has exactly
        // one, and a split section reached through another view keeps its
        // bufferization copy (kSplitReshape: an input section reshaped).
        EXPECT_EQ(port_copies, variant == ViewCase::kMixedOutputConcat ? 1u : 0u);
        std::ostringstream first, second;
        plan.Dump(first);
        framework::RunSpineBufferization(*imported.program, imported.inputs, imported.initializers, imported.outputs,
                                         roles)
            .Dump(second);
        EXPECT_EQ(first.str(), second.str()) << "view identities and allocation must be deterministic";
        if (variant == ViewCase::kOutputConcat) {
            // A malformed consumer still describes two batches after the
            // caller binding shrinks. Planning must reject, never enlarge it.
            auto       input_value = imported.inputs.front();
            const auto type        = input_value.type().dyn_cast<::pir::DenseTensorType>();
            auto       dims        = ::common::vectorize<int64_t>(type.dims());
            dims[0]                = 1;
            input_value.set_type(::pir::DenseTensorType::get(imported.program->module_op().ir_context(), type.dtype(),
                                                             ::common::make_ddim(dims)));
            try {
                framework::RunSpineBufferization(*imported.program, imported.inputs, imported.initializers,
                                                 imported.outputs, roles);
                ADD_FAILURE() << "a derived view cannot increase caller-owned capacity";
            } catch (const std::exception & error) {
                EXPECT_NE(std::string(error.what()).find("exceeds caller buffer capacity"), std::string::npos);
            }
        }
    }
}

// A caller port cannot be re-laid-out: the graph input belongs to the caller
// and an output port must receive its value at the bound address. Bufferization
// therefore materializes such an edge INSIDE the atomic view group, where the
// copy is pinned to tile 0 while the other workers idle. The frontend must move
// that work onto the edge itself, as an ordinary tileable pd_op.copy, so the
// view op stays a pure alias.
TEST(TileCompilerFrontendViewTest, CallerPortEdgesMaterializeOutsideTheAtomicViews) {
    namespace framework = ::cinn::hlir::framework;
    auto graph          = BuildExternalPortConcatBlock(ModelPrecision::kF32);
    auto imported       = SpineGraphImporter::Import(*graph, {});
    RunPassesFrontendCommon(imported);

    // Two caller-port edges exist in this fixture: the concat's graph-input
    // branch and the exported split section.
    ASSERT_EQ(imported.outputs.size(), 2u);
    const auto copies = FindOps(*imported.program, "pd_op.copy");
    ASSERT_EQ(copies.size(), 2u);

    const auto * concat = FindOps(*imported.program, "pd_op.concat").front();
    ASSERT_EQ(concat->num_operands(), 2u);
    const auto * branch_copy = concat->operand_source(0).defining_op();
    ASSERT_NE(branch_copy, nullptr);
    EXPECT_EQ(branch_copy->name(), "pd_op.copy");
    EXPECT_EQ(branch_copy->operand_source(0), imported.inputs.at(1))
        << "the copy must read the caller's input port, not an internal alias";
    EXPECT_EQ(concat->operand_source(1).defining_op()->name(), "pd_op.add")
        << "an internal producer stays on the concat's own write side";

    // The exported split section keeps the caller's output port through its own
    // copy, so the split itself writes nothing.
    const auto * section_copy = imported.outputs.at(0).defining_op();
    ASSERT_NE(section_copy, nullptr);
    EXPECT_EQ(section_copy->name(), "pd_op.copy");
    const auto * split = section_copy->operand_source(0).defining_op();
    ASSERT_NE(split, nullptr);
    EXPECT_EQ(split->name(), "pd_op.split");
    EXPECT_EQ(split->result(0), section_copy->operand_source(0));
    EXPECT_EQ(imported.outputs.at(1), FindOps(*imported.program, "pd_op.concat").front()->result(0));

    // The adaptation is complete: neither view op needs a bufferization copy
    // action any more, in this invocation or the next one.
    framework::TileCompilerOption option;
    framework::RunPassesTargetSpecialization(imported, option);
    const auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
    ::cinn::dialect::ir::RunGroupCluster(imported.program.get(), imported.outputs, option.target, option.num_threads,
                                         roles);
    const auto plan        = framework::RunSpineBufferization(*imported.program, imported.inputs, imported.initializers,
                                                              imported.outputs, roles);
    size_t     view_copies = 0, other_copies = 0;
    for (const auto & group : plan.groups()) {
        for (auto * op : group.compute_ops) {
            if (op->name() == "pd_op.split" || op->name() == "pd_op.concat") {
                view_copies += plan.Copies(op).size();
            } else {
                other_copies += plan.Copies(op).size();
            }
        }
    }
    EXPECT_EQ(view_copies, 0u) << "a caller port on a caller ported edge is the copy op's job now";
    EXPECT_EQ(other_copies, 0u);
}

TEST(TileCompilerFrontendViewTest, UnusedAtomicResultKeepsEmptyInactiveWorkerOutput) {
    namespace framework = ::cinn::hlir::framework;
    auto graph          = BuildViewBlock(ModelPrecision::kF32, ViewCase::kSplitReshape);
    auto imported       = SpineGraphImporter::Import(*graph, {});
    RunPassesFrontendCommon(imported);
    const auto splits = FindOps(*imported.program, "pd_op.split");
    ASSERT_EQ(splits.size(), 1u);
    ASSERT_EQ(splits.front()->num_results(), 2u);
    ASSERT_FALSE(splits.front()->result(0).use_empty());
    ASSERT_TRUE(splits.front()->result(1).use_empty());

    framework::TileCompilerOption option;
    option.num_threads          = 2;
    // The atomic Split runs on worker zero. Its unused second result still
    // occupies its original slot, but must expose no output on worker one.
    auto         lowered        = framework::TileCompilerLowerWithMetadata(imported, option);
    const auto & buffers        = lowered.bufferization;
    const auto & input          = buffers.View(buffers.ViewId(imported.inputs.front()));
    size_t       split_count    = 0;
    size_t       reshape_copies = 0;
    for (const auto & group : buffers.groups()) {
        for (const auto * op : group.compute_ops) {
            if (op->name() == "pd_op.split") {
                ++split_count;
                ASSERT_EQ(op->num_results(), 2u);
                EXPECT_TRUE(op->result(1).use_empty());
                const auto & right = buffers.View(buffers.ViewId(op->result(1)));
                EXPECT_EQ(right.shape, (std::vector<int64_t>{ 2, 3, 4, 8 }));
                EXPECT_EQ(right.buffer_id, input.buffer_id);
                EXPECT_EQ(right.strides_elements, input.strides_elements);
            }
            if (op->name() == "pd_op.reshape") {
                reshape_copies += buffers.Copies(op).size();
            }
        }
    }
    EXPECT_EQ(split_count, 1u);
    EXPECT_EQ(reshape_copies, 1u)
        << "the live section retains its strided input view and copies into the independent caller output";
}

TEST(TileCompilerFrontendViewTest, ExplicitShapeOperandKeepsAnIndependentBinding) {
    namespace framework = ::cinn::hlir::framework;
    for (auto precision : { ModelPrecision::kF16, ModelPrecision::kF32 }) {
        for (bool shape_operand : { true, false }) {
            const auto name = "view_metadata_" + std::to_string(static_cast<int>(precision)) +
                              (shape_operand ? "_operand" : "_attribute");
            SCOPED_TRACE(name);
            const auto scenario = shape_operand ? ViewCase::kReshapeMetadata : ViewCase::kReshapeMetadataAttribute;
            auto       graph    = BuildViewBlock(precision, scenario);
            auto       imported = SpineGraphImporter::Import(*graph, BuildViewBlockInitializerData(*graph));
            auto       reshapes = FindOps(*imported.program, "pd_op.reshape");
            ASSERT_EQ(reshapes.size(), 1u);
            if (shape_operand) {
                // Import folds immutable shape bytes to an attribute. Restore
                // the other legal PIR form here to exercise its independent
                // metadata binding at the bufferization boundary.
                const auto metadata =
                    std::find(imported.initializer_names.begin(), imported.initializer_names.end(), "target_shape");
                ASSERT_NE(metadata, imported.initializer_names.end());
                const auto index = static_cast<size_t>(metadata - imported.initializer_names.begin());
                auto *     old   = reshapes.front();
                auto       attrs = old->attributes();
                attrs.erase("shape");
                auto * raw = ::pir::CreateOpBefore(old, *imported.program->block(), "pd_op.reshape",
                                                   { old->operand_source(0), imported.initializers.at(index) }, attrs,
                                                   old->result(0).type());
                ::pir::ReplaceValueAndOutputs(old->result(0), raw->result(0), &imported.outputs);
                const auto source = imported.operation_sources.find(old->id());
                if (source != imported.operation_sources.end()) {
                    const auto * node = source->second;
                    imported.operation_sources.erase(source);
                    imported.operation_sources.emplace(raw->id(), node);
                }
                old->Erase();
                reshapes.front() = raw;
            }
            EXPECT_EQ(reshapes.front()->num_operands(), shape_operand ? 2u : 1u)
                << "the storage fixture supplies either an explicit shape operand or a shape attribute";
            // Exercise storage directly, after frontend canonicalization.
            framework::TileCompilerOption option;
            option.target =
                ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
            framework::RunPassesTargetSpecialization(imported, option);
            const auto axis_roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
            ::cinn::dialect::ir::RunGroupCluster(imported.program.get(), imported.outputs, option.target,
                                                 option.num_threads, axis_roles);
            DumpProgram(*imported.program, name, "stage3");
            framework::SpineGroupLoweringDriver driver(option.target, option.num_threads);
            driver.SetAxisRoleMap(axis_roles);
            const auto buffers = framework::RunSpineBufferization(*imported.program, imported.inputs,
                                                                  imported.initializers, imported.outputs, axis_roles);
            const framework::SpineValueNames      names(buffers, *imported.program);
            const auto                            lowered    = driver.Run(imported.program.get(), buffers, names);
            size_t                                view_count = 0;
            ::paddle::dialect::ParallelDispatchOp raw_dispatch;
            const ::pir::Operation *              raw_view = nullptr;
            for (const auto & group : lowered.groups) {
                if (group.tile_ops.size() != 1 || group.tile_ops.front().source_op->name() != "pd_op.reshape") {
                    continue;
                }
                ++view_count;
                ASSERT_TRUE(group.is_zero_copy) << "internal contiguous views must not emit a data copy";
                ASSERT_EQ(group.outputs.size(), 1u);
                auto * view   = group.tile_ops.front().source_op;
                auto   source = view->operand_source(0);
                while (source.defining_op() && source.defining_op()->isa<::paddle::dialect::ExtractTensorOp>()) {
                    source = source.defining_op()->operand_source(0);
                }
                const auto name_of = [&](::pir::Value value) {
                    for (const auto & binding : group.argument_values) {
                        if (binding.second == value) {
                            return binding.first;
                        }
                    }
                    return std::string{};
                };
                ASSERT_FALSE(name_of(source).empty());
                const auto & source_view = buffers.View(buffers.ViewId(source));
                const auto & output_view = buffers.View(buffers.ViewId(group.outputs.front()));
                EXPECT_EQ(output_view.buffer_id, source_view.buffer_id);
                EXPECT_EQ(output_view.offset_bytes, source_view.offset_bytes);
                EXPECT_NE(name_of(group.outputs.front()), name_of(source))
                    << "rank-changing views retain distinct descriptors over the same byte storage";
                const auto output_type = group.outputs.front().type().dyn_cast<::pir::DenseTensorType>();
                if (shape_operand && output_type.dims().size() == 2) {
                    ASSERT_EQ(view->num_operands(), 2u);
                    auto metadata = view->operand_source(1);
                    ASSERT_TRUE(metadata.defining_op()->isa<::paddle::dialect::ExtractTensorOp>());
                    metadata = metadata.defining_op()->operand_source(0);
                    EXPECT_TRUE(metadata.type().dyn_cast<::pir::DenseTensorType>().dtype().isa<::pir::Int64Type>());
                    ASSERT_EQ(group.inputs.size(), 2u);
                    ASSERT_FALSE(name_of(metadata).empty());
                    EXPECT_NE(name_of(source), name_of(metadata)) << "shape bytes cannot own the data alias";
                    raw_view = view;
                    raw_dispatch =
                        group.outputs.front().defining_op()->dyn_cast<::paddle::dialect::ParallelDispatchOp>();
                }
            }
            ASSERT_EQ(view_count, 2u) << "the fixture must exercise a view alias followed by a second view";
            ExpectBoundaries(imported, *graph);
            if (!shape_operand) {
                continue;
            }
            ASSERT_NE(raw_view, nullptr);
            ASSERT_TRUE(raw_dispatch);
            // Validate full storage rather than the region-local tile: an
            // alias must neither reinterpret dtype nor enlarge its source.
            const auto original_type   = raw_dispatch.result(0).type().dyn_cast<::pir::DenseTensorType>();
            const auto expect_rejected = [&](const std::string & diagnostic) {
                try {
                    const auto rejected_buffers = framework::RunSpineBufferization(
                        *imported.program, imported.inputs, imported.initializers, imported.outputs, axis_roles);
                    const framework::SpineValueNames rejected_names(rejected_buffers, *imported.program);
                    driver.Run(imported.program.get(), rejected_buffers, rejected_names);
                    ADD_FAILURE() << "invalid view storage must fail before alias lowering";
                } catch (const std::exception & error) {
                    EXPECT_NE(std::string(error.what()).find(diagnostic), std::string::npos);
                }
            };
            raw_dispatch.result(0).set_type(::pir::DenseTensorType::get(
                imported.program->module_op().ir_context(),
                ::pir::Int8Type::get(imported.program->module_op().ir_context()), original_type.dims()));
            expect_rejected("matching dense element types");
            auto invalid_dims = ::common::vectorize<int64_t>(original_type.dims());
            ++invalid_dims.back();
            raw_dispatch.result(0).set_type(::pir::DenseTensorType::get(
                imported.program->module_op().ir_context(), original_type.dtype(), ::common::make_ddim(invalid_dims)));
            expect_rejected("preserve the full element count");
            raw_dispatch.result(0).set_type(original_type);
            for (auto & op : *raw_dispatch.body()) {
                if (!op.isa<::paddle::dialect::InsertTensorOp>()) {
                    continue;
                }
                const auto original = op.operand_source(2);
                op.operand(2).set_source(raw_view->operand_source(0));
                expect_rejected("no full-output mapping");
                op.operand(2).set_source(original);
            }
        }
    }
}

TEST(TileCompilerFrontendPreparationTest, IndependentOutputsRemainSeparate) {
    namespace framework = ::cinn::hlir::framework;
    for (const auto & lengths : std::vector<std::vector<int64_t>>{
             { 96, 96, 16 },
             { 16, 96, 96 },
             { 113, 47, 19 },
             { 96, 96, 96 },
             { 17, 18 },
             { 18, 17 }
    }) {
        for (int threads : { 1, 2, 4, 8 }) {
            std::string name = "independent_bias_domains";
            for (const auto length : lengths) {
                name += "_" + std::to_string(length);
            }
            name += "_t" + std::to_string(threads);
            SCOPED_TRACE(name);
            auto graph    = BuildIndependentPreparedBiasOutputs(lengths);
            auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
            RunPassesFrontendCommon(imported);
            framework::TileCompilerOption option;
            option.target =
                ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
            option.num_threads = threads;
            framework::RunPassesTargetSpecialization(imported, option);
            const auto roles   = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
            const auto divides = FindOps(*imported.program, "pd_op.divide");
            ASSERT_EQ(divides.size(), lengths.size());
            for (const auto * divide : divides) {
                ASSERT_EQ(roles.at(divide).size(), 1u);
                EXPECT_EQ(roles.at(divide).front(), ::paddle::dialect::AxisRole::kChannel)
                    << "a real Conv bias consumer must propagate channel semantics to preparation";
            }
            ::cinn::dialect::ir::RunGroupCluster(imported.program.get(), imported.outputs, option.target,
                                                 option.num_threads, roles);
            DumpProgram(*imported.program, name, "stage3");
            size_t total_divides = 0;
            for (auto & operation : *imported.program->block()) {
                auto dispatch = operation.dyn_cast<::paddle::dialect::ParallelDispatchOp>();
                if (!dispatch) {
                    continue;
                }
                size_t divide_count = 0;
                for (auto & member : *dispatch.body()) {
                    if (member.name() == "pd_op.divide") {
                        ++divide_count;
                        ++total_divides;
                    }
                }
                EXPECT_LE(divide_count, 1u) << "shared inputs do not connect independent preparation ops";
            }
            EXPECT_EQ(total_divides, lengths.size()) << "every preparation branch must survive grouping";
        }
    }
}

TEST(TileCompilerFrontendPreparationTest, ConnectedOutputsShareOnlyCompatibleTileDomains) {
    namespace framework                  = ::cinn::hlir::framework;
    using Axis                           = std::tuple<size_t, int, int64_t, int64_t, int64_t>;
    bool saw_equal_tiled_group           = false;
    bool saw_heterogeneous_untiled_group = false;
    for (const bool broadcast : { false, true }) {
        const std::vector<int64_t> lengths{ broadcast ? 1 : 96, 96 };
        for (int threads : { 1, 2, 4, 8 }) {
            std::string name = "connected_bias_domains";
            for (const auto length : lengths) {
                name += "_" + std::to_string(length);
            }
            name += "_t" + std::to_string(threads);
            SCOPED_TRACE(name);
            auto graph    = BuildConnectedPreparedBiasOutputs(broadcast);
            auto imported = SpineGraphImporter::Import(*graph, BuildQdqModelInitializerData(*graph));
            RunPassesFrontendCommon(imported);
            framework::TileCompilerOption option;
            option.target =
                ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
            option.num_threads = threads;
            framework::RunPassesTargetSpecialization(imported, option);
            const auto roles   = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
            const auto divides = FindOps(*imported.program, "pd_op.divide");
            ASSERT_EQ(divides.size(), lengths.size());
            for (const auto * divide : divides) {
                ASSERT_EQ(roles.at(divide).size(), 1u);
                EXPECT_EQ(roles.at(divide).front(), ::paddle::dialect::AxisRole::kChannel)
                    << "a real Conv bias consumer must propagate channel semantics to preparation";
            }
            ::cinn::dialect::ir::RunGroupCluster(imported.program.get(), imported.outputs, option.target,
                                                 option.num_threads, roles);
            DumpProgram(*imported.program, name, "stage3");
            size_t total_divides = 0;
            for (auto & operation : *imported.program->block()) {
                auto dispatch = operation.dyn_cast<::paddle::dialect::ParallelDispatchOp>();
                if (!dispatch) {
                    continue;
                }
                std::vector<Axis> anchor_axes;
                SpineDims         anchor_shape;
                size_t            output_count  = 0;
                size_t            divide_count  = 0;
                bool              heterogeneous = false;
                for (auto & member : *dispatch.body()) {
                    if (member.name() == "pd_op.divide") {
                        ++divide_count;
                        ++total_divides;
                    }
                    if (!member.isa<::paddle::dialect::InsertTensorOp>()) {
                        continue;
                    }
                    const auto value = member.operand_source(2);
                    const auto full  = ::common::vectorize<int64_t>(
                        member.operand_source(0).type().dyn_cast<::pir::DenseTensorType>().dims());
                    const auto tile = member.dyn_cast<::paddle::dialect::InsertTensorOp>().sizes();
                    EXPECT_EQ(framework::ReadLogicalShape(value), full);
                    const auto & output_roles = roles.at(value.defining_op());
                    ASSERT_EQ(full.size(), tile.size());
                    ASSERT_EQ(full.size(), output_roles.size());
                    std::vector<Axis> axes;
                    for (size_t axis = 0; axis < full.size(); ++axis) {
                        ASSERT_GT(tile[axis], 0);
                        if (tile[axis] < full[axis]) {
                            axes.emplace_back(axis, static_cast<int>(output_roles[axis]), full[axis], tile[axis],
                                              (full[axis] + tile[axis] - 1) / tile[axis]);
                        }
                    }
                    if (output_count++ == 0) {
                        anchor_axes  = axes;
                        anchor_shape = full;
                    } else {
                        EXPECT_EQ(axes, anchor_axes)
                            << "escaping outputs share one lower tile origin/extent; heterogeneous split domains "
                               "must be rejected before materialization";
                        heterogeneous |= full != anchor_shape;
                    }
                }
                if (divide_count > 1 && output_count > 1) {
                    saw_equal_tiled_group |= !anchor_axes.empty() && !heterogeneous;
                    saw_heterogeneous_untiled_group |= anchor_axes.empty() && heterogeneous;
                }
            }
            EXPECT_EQ(total_divides, lengths.size()) << "every preparation branch must survive grouping";
        }
    }
    EXPECT_TRUE(saw_equal_tiled_group) << "the guard must still admit shared equal tile domains";
    EXPECT_TRUE(saw_heterogeneous_untiled_group)
        << "unsplit outputs may have different full shapes; the rule must not require full-shape equality";
}

TEST(TileCompilerFrontendPreparationTest, PoolChannelTailPreservesFullImageAndInputOrigin) {
    for (const auto precision : { ModelPrecision::kF16, ModelPrecision::kQdqInt8 }) {
        for (const bool global : { false, true }) {
            for (const bool average : { false, true }) {
                const auto name = "pool_channel_" + std::to_string(static_cast<int>(precision)) +
                                  (global ? "_global" : "_window") + (average ? "_avg" : "_max");
                SCOPED_TRACE(name);
                auto graph    = BuildPoolChannelTail(precision, global, average);
                auto imported = SpineGraphImporter::Import(*graph, BuildPoolChannelTailInitializerData(*graph));
                RunPassesFrontendCommon(imported);
                // This fixture's window spans the full image, so import-time
                // local types become global types before QDQ binding.
                const std::string algorithm      = average ? "poolnd_global_avg" : "poolnd_global_max";
                const auto        semantic_pools = FindOps(*imported.program, "pd_op." + algorithm);
                ASSERT_EQ(semantic_pools.size(), 1u);
                ASSERT_EQ(semantic_pools.front()->num_operands(), 5u);
                EXPECT_FALSE(semantic_pools.front()->HasAttribute("nb"));
                for (const bool specialized : { false, true }) {
                    SCOPED_TRACE(::testing::Message() << "specialized=" << specialized);
                    if (specialized) {
                        ::cinn::hlir::framework::RunPassesTargetSpecialization(imported, {});
                    }
                    const auto family = algorithm;
                    const auto pools  = FindOps(*imported.program, "pd_op." + family);
                    ASSERT_EQ(pools.size(), 1u);
                    auto * pool = pools.front();
                    EXPECT_EQ(pool->HasAttribute("nb"), specialized);
                    ASSERT_EQ(pool->num_operands(), 5u);
                    auto * iface       = ::cinn::hlir::framework::GetSpmdParallelInterface(family);
                    namespace geometry = ::cinn::hlir::framework;
                    const auto shapes  = geometry::ReadLogicalShapes(*imported.program);
                    // The one-channel execution tail is separate from the
                    // complete logical result; only H/W are reduction axes.
                    EXPECT_EQ(geometry::ReadLogicalShape(pool->result(0)), (std::vector<int64_t>{ 1, 1, 1, 385 }));
                    const auto descriptor = iface->DescribeTileAccess(*pool, shapes);
                    ASSERT_FALSE(descriptor.legacy);
                    auto tail          = geometry::LogicalDomain({ 1, 1, 1, 1 });
                    tail.axes[3].begin = ::cinn::ir::Expr(int64_t(384));
                    for (const auto & access : descriptor.tensor_reads) {
                        const auto   slot    = access.operand_index;
                        const auto & full    = shapes.at(pool->operand_source(slot));
                        const auto   request = geometry::RequiredInputRegion(access, tail, full);
                        const auto   expected_begin =
                            slot == 0 ? std::vector<int64_t>{ 0, 0, 0, 384 } : std::vector<int64_t>(full.size(), 0);
                        const auto expected_size = slot == 0 ? std::vector<int64_t>{ 1, 3, 3, 1 } : full;
                        ASSERT_EQ(request.axes.size(), expected_size.size());
                        for (size_t axis = 0; axis < request.axes.size(); ++axis) {
                            EXPECT_EQ(geometry::SimplifyTileExpr(request.axes[axis].begin).as_int64(),
                                      expected_begin[axis]);
                            EXPECT_EQ(geometry::SimplifyTileExpr(request.axes[axis].size).as_int64(),
                                      expected_size[axis]);
                        }
                    }
                    // Budget compatibility must use the same logical type,
                    // while keeping non-runtime slots empty and in place.
                    const auto inputs = iface->PropagateInputTiles(
                        {
                            { 0, 0, 0, 384 },
                            { 1, 1, 1, 1   }
                    },
                        *pool);
                    ASSERT_EQ(inputs.size(), pool->num_operands());
                    EXPECT_EQ(inputs[0].start, (std::vector<int64_t>{ 0, 0, 0, 384 }));
                    EXPECT_EQ(inputs[0].size, (std::vector<int64_t>{ 1, 3, 3, 1 }));
                    std::vector<bool> runtime(pool->num_operands(), false);
                    for (const auto & access : descriptor.tensor_reads) {
                        runtime[access.operand_index] = true;
                    }
                    for (size_t slot = 1; slot < inputs.size(); ++slot) {
                        EXPECT_EQ(inputs[slot].empty(), !runtime[slot]);
                        if (runtime[slot]) {
                            EXPECT_EQ(inputs[slot].size, shapes.at(pool->operand_source(slot)));
                            EXPECT_EQ(inputs[slot].start, std::vector<int64_t>(inputs[slot].size.size(), 0));
                        }
                    }
                }
                ::cinn::hlir::framework::TileCompilerOption option;
                option.target =
                    ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
                option.num_threads = 4;
                ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
                DumpProgram(*imported.program, name, "lowered");
                bool tiled_intermediate = false;
                for (auto & op : *imported.program->block()) {
                    auto dispatch = op.dyn_cast<::paddle::dialect::ParallelDispatchOp>();
                    if (!dispatch) {
                        continue;
                    }
                    bool has_pool = false, has_consumer = false;
                    for (auto & member : *dispatch.body()) {
                        has_pool |= member.name() == "pd_op." + algorithm;
                        has_consumer |= member.name() == "pd_op.conv2d_dw";
                    }
                    const auto tile = dispatch.parallel_tile_sizes();
                    tiled_intermediate |= has_pool && has_consumer && tile.size() == 4 && tile[3] > 1 &&
                                          tile[3] < 385 && 385 % tile[3] == 1;
                }
                EXPECT_TRUE(tiled_intermediate)
                    << "pool must be an in-group scratch with nonzero channel origins and a one-channel tail";
            }
        }
    }
}

// This fixture keeps original ONNX initializer bytes separate from the SpineGraph,
// just as production normalization does before backend partitioning.
void CheckEmptySliceConcat(const std::string & kind, int64_t axis) {
    SCOPED_TRACE(::testing::Message() << kind << " axis=" << axis);
    const SpineDims source{ 2, 4, 3 };
    auto            keep_shape = source;
    if (kind == "stale_other_dimension") {
        keep_shape[0] = 1;
    }
    auto empty_shape        = keep_shape;
    empty_shape[axis]       = 0;
    const bool duplicate    = kind == "duplicate";
    const bool all_empty    = kind == "all_empty";
    auto       output_shape = keep_shape;
    output_shape[axis]      = all_empty ? 0 : keep_shape[axis] * (duplicate ? 2 : 1);
    SpineGraphTestBuilder builder("empty_slice_concat");
    builder.AddInput("x", source, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("keep", keep_shape, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("empty", empty_shape, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("y", output_shape, ::spacemit::core::dtype::kFloat32);
    std::vector<std::pair<std::string, int64_t>> values{
        { "starts", -1       },
        { "ends",   -1       },
        { "axes",   axis - 3 },
        { "steps",  1        }
    };
    if (kind == "clamped") {
        values[0].second = INT64_MAX;
        values[1].second = INT64_MAX;
    }
    if (kind == "reverse") {
        values[0].second = -3;
        values[1].second = -1;
        values[3].second = -1;
    }
    if (kind == "stale_zero") {
        values[0].second = 0;
        values[1].second = source[axis];
    }
    if (kind == "zero_step") {
        values[3].second = 0;
    }
    std::vector<std::string> slice_inputs{ "x" };
    for (const auto & [name, value] : values) {
        if (kind == "runtime" && name == "starts") {
            builder.AddInput(name, { 1 }, ::spacemit::core::dtype::kInt64);
        } else {
            builder.AddInitializer(name, { 1 }, ::spacemit::core::dtype::kInt64);
        }
        slice_inputs.push_back(name);
    }
    if (kind == "default_step") {
        slice_inputs.pop_back();
    }
    if (kind == "default_axes") {
        slice_inputs.resize(3);
    }
    auto & slice =
        builder.AddNode("slice", kind == "unknown_producer" ? "Relu" : "Slice",
                        kind == "unknown_producer" ? std::vector<std::string>{ "x" } : slice_inputs, { "empty" });
    auto & concat = builder.AddNode("concat", "Concat",
                                    all_empty ? std::vector<std::string>{ "empty" } :
                                    duplicate ? std::vector<std::string>{ "empty", "keep", "empty", "keep" } :
                                                std::vector<std::string>{ "empty", "keep" },
                                    { "y" });
    concat.AddAttribute("axis", static_cast<int>(axis - 3));
    if (kind == "exported") {
        builder.MarkOutput("empty");
    }
    if (kind == "observed") {
        builder.AddOutput("observer", empty_shape, ::spacemit::core::dtype::kFloat32);
        builder.AddNode("observer", "Relu", { "empty" }, { "observer" });
    }
    if (kind == "bad_output") {
        concat.Output(0).SetDim({ 2, 8, 6 });
    }
    if (kind == "dynamic") {
        slice.Input(0).SetDim({ 2, -1, 3 });
    }
    auto                       graph       = builder.Build();
    const auto                 slice_index = slice.Index();
    const auto                 outputs     = graph->GetGraphOutputs();
    ONNX_NAMESPACE::ModelProto proto;
    proto.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
    proto.add_opset_import()->set_version(13);
    graph->ToProto(*proto.mutable_graph());
    for (const auto & [name, value] : values) {
        if (kind == "runtime" && name == "starts") {
            continue;
        }
        auto * initializer = proto.mutable_graph()->add_initializer();
        initializer->set_name(name);
        initializer->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
        initializer->add_dims(1);
        initializer->add_int64_data(value);
    }
    SpineGraphTestBuilder model(proto);
    graph->Source() = model.Graph().Source();
    for (const auto & [name, initializer] : model.Graph().Initializers()) {
        graph->CopyInitializerFrom(model.Graph(), name);
    }
    ::spacemit::optimizer::SpineGraphTransformer::FoldShapeOpConstantAttrs(*graph);
    ::spacemit::optimizer::SpineGraphTransformer::EliminateEmptyConcatInputs(*graph);
    const bool rewrite = kind == "empty" || kind == "clamped" || kind == "reverse" || kind == "default_step" ||
                         kind == "default_axes" || duplicate || kind == "exported" || kind == "observed";
    EXPECT_EQ(concat.InputCount(), rewrite ? (duplicate ? 2u : 1u) : (all_empty ? 1u : 2u));
    EXPECT_EQ(graph->GetGraphOutputs(), outputs);
    if (rewrite) {
        for (auto * input : concat.Inputs()) {
            EXPECT_EQ(input->Name(), "keep");
        }
    }
    const bool keep_slice = !rewrite || kind == "exported" || kind == "observed";
    EXPECT_EQ(graph->GetSpineNode(slice_index) != nullptr, keep_slice);
    EXPECT_EQ(graph->GetSpineTensor("empty") != nullptr, keep_slice);
    // Removed and shifted operands must leave no dangling or stale-index uses.
    for (auto index : graph->GetSpineNodesInTopologicalOrder()) {
        auto * node = graph->GetSpineNode(index);
        for (size_t slot = 0; slot < node->InputCount(); ++slot) {
            auto * tensor = node->InputPtr(slot);
            if (!tensor) {
                continue;
            }
            EXPECT_EQ(std::count(tensor->GetConsumers().begin(), tensor->GetConsumers().end(),
                                 ::spacemit::framework::SpineNodeArg(node, slot, false)),
                      1);
            for (auto use : tensor->GetConsumers()) {
                ASSERT_NE(use.GetNode(), nullptr);
                ASSERT_LT(use.GetIndex(), use.GetNode()->InputCount());
                EXPECT_EQ(use.GetNode()->InputPtr(use.GetIndex()), tensor);
            }
        }
    }
    if (rewrite && !keep_slice) {
        ::spacemit::backend::TileCompilerBackend          tile;
        ::spacemit::backend::DefaultImplBackend           fallback;
        ::spacemit::backend::SpineGraphBackendPartitioner partitioner({ &tile, &fallback });
        partitioner.Apply(*graph);
        const auto nodes = graph->GetSpineNodesInTopologicalOrder();
        ASSERT_EQ(nodes.size(), 1u);
        EXPECT_EQ(graph->GetSpineNode(nodes[0])->OpType(), "CINN");
    }
}

TEST(TileCompilerFrontendEmptyConcatTest, RemovesDeadSliceAndPreservesOutput) {
    CheckEmptySliceConcat("default_axes", 0);
    for (int64_t axis : { 1, 2 }) {
        for (const std::string kind : { "empty", "clamped", "reverse", "default_step", "duplicate" }) {
            CheckEmptySliceConcat(kind, axis);
        }
    }
}

TEST(TileCompilerFrontendEmptyConcatTest, KeepsObservedOrInvalidGeometry) {
    for (const std::string kind : { "exported", "observed", "all_empty", "stale_zero", "stale_other_dimension",
                                    "runtime", "unknown_producer", "bad_output", "dynamic", "zero_step" }) {
        CheckEmptySliceConcat(kind, 1);
    }
}

}  // namespace
}  // namespace spacemit
}  // namespace onnxruntime
