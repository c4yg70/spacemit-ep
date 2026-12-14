// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "pir_item_fixture.h"
#include "spine_graph_test_builder.h"

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
using operator_impl::OperatorManager;

TEST(DefaultOperatorManager, ImportedSourceIdentifiesTheNodeButPirKindSelectsTheFactory) {
    onnxruntime::spacemit::SpineGraphTestBuilder graph_builder("operator_source");
    graph_builder.AddInput("x", { 3 }, core::dtype::kFloat32);
    graph_builder.AddOutput("y", { 3 }, core::dtype::kFloat32);
    auto & node = graph_builder.AddNode("activation", "Relu", { "x" }, { "y" });
    node.SetSinceVersion(14);
    node.OpDomain()       = "ai.onnx";
    const auto   graph    = graph_builder.Build();
    auto         imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    const auto * op       = imported.outputs.at(0).defining_op();
    ASSERT_NE(op, nullptr);
    const auto item = OperatorManager::CreateOperator(*op);
    EXPECT_EQ(item->Name(), "activation");
    EXPECT_EQ(item->Domain(), "ai.onnx");
    EXPECT_EQ(item->Version(), 14);
    EXPECT_EQ(item->OpType(), "pd_op.relu");
}

TEST(DefaultOperatorManager, UnknownOperationWithoutSourceReportsFullPirName) {
    PirItems ops;
    auto     x = core::MakeTensor(nullptr, core::dtype::kFloat32, 0, nullptr);
    auto     y = core::MakeTensor(nullptr, core::dtype::kBool, 0, nullptr);
    // Registered in the PIR dialect, absent from the Default execution table.
    EXPECT_FALSE(OperatorManager::Has("pd_op.not_equal"));
    try {
        ops.Wire("pd_op.not_equal", { &x, &x }, { &y });
        FAIL() << "Missing Default factory was accepted";
    } catch (const std::invalid_argument & error) {
        EXPECT_NE(std::string(error.what()).find("name=pd_op.not_equal domain= version=0 kind=pd_op.not_equal"),
                  std::string::npos);
    }
}

TEST(DefaultOperatorManager, MalformedAndDuplicateRegistrationsCannotReplaceTheFactory) {
    const operator_impl::OperatorSpec invalid_result{ [](const operator_impl::DispatchInputs &) {
        return std::unique_ptr<operator_impl::ComputeDispatch>{};
    } };
    EXPECT_THROW(OperatorManager::Register("relu", invalid_result), std::invalid_argument);
    EXPECT_THROW(OperatorManager::Register("pd_op.", invalid_result), std::invalid_argument);
    EXPECT_THROW(OperatorManager::Register("pd_op.relu", { nullptr }), std::invalid_argument);
    EXPECT_FALSE(OperatorManager::Register("pd_op.relu", invalid_result));
    PirItems      ops;
    const int64_t n    = 3;
    auto          x    = core::MakeTensor(nullptr, core::dtype::kFloat32, 1, &n);
    auto          y    = x;
    auto          item = ops.Wire("pd_op.relu", { &x }, { &y });
    item->KernelDispatch({});
    EXPECT_EQ(item->DispatchName(), "unary");
}

TEST(DefaultOperatorManager, OnlyMissingAttributesUseDefaults) {
    PirItems                ops;
    auto                    x = core::MakeTensor(nullptr, core::dtype::kFloat32, 0, nullptr);
    auto                    y = x;
    const pir::AttributeMap attrs{
        { "approximate", ops.builder.bool_attr(true)                                                        },
        { "axis",        ops.builder.int32_attr(2)                                                          },
        { "shape",       ops.builder.array_attr({ ops.builder.int64_attr(1), ops.builder.float_attr(2.f) }) }
    };
    auto item = ops.Wire("pd_op.gelu", { &x }, { &y }, {}, attrs);
    EXPECT_EQ(item->GetStringAttribute("approximate"), "tanh");
    EXPECT_EQ(item->GetIntAttribute("axis"), 2);
    EXPECT_EQ(item->GetIntAttribute("absent", -1), -1);
    EXPECT_THROW(item->GetBoolAttribute("axis", false), std::invalid_argument);
    EXPECT_THROW(item->GetIntsAttribute("shape", { 1, 2 }), std::invalid_argument);
}

TEST(DefaultOperatorManager, SpatialRuleRejectsChannelsFirstBeforeKernelSelection) {
    PirItems                ops;
    const int64_t           shape[]{ 1, 2, 3 };
    auto                    x = core::MakeTensor(nullptr, core::dtype::kFloat32, 3, shape);
    auto                    y = x;
    const pir::AttributeMap attrs{
        { "data_format", ops.builder.str_attr("NCW") }
    };
    auto resize = ops.Wire("pd_op.resize1d", { &x }, { &y }, {}, attrs);
    try {
        resize->KernelDispatch({});
        FAIL() << "Resize accepted channels-first storage";
    } catch (const std::runtime_error & error) {
        EXPECT_NE(std::string(error.what()).find("explicit channels-last layout"), std::string::npos);
    }
    auto copy = ops.Wire("pd_op.copy", { &x }, { &y }, {}, attrs);
    EXPECT_NO_THROW(copy->KernelDispatch({}));
}

TEST(DefaultOperatorManager, ClipPrefersEncodingSlotsToIntegerStorage) {
    const int64_t n = 3;
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt64, core::dtype::kInt8 }) {
        SCOPED_TRACE(core::DTypeName(dtype));
        PirItems ops;
        auto     x     = core::MakeTensor(nullptr, dtype, 1, &n);
        auto     y     = x;
        auto     plain = ops.Wire("pd_op.clip", { &x, nullptr, nullptr }, { &y });
        plain->KernelDispatch({});
        EXPECT_EQ(plain->DispatchName(), "clip");
        if (dtype == core::dtype::kInt8) {
            float                   scale = .25f;
            int8_t                  zero  = 0;
            auto                    s     = core::MakeTensor(&scale, core::dtype::kFloat32, 0, nullptr);
            auto                    z     = core::MakeTensor(&zero, dtype, 0, nullptr);
            auto                    q     = x;
            // Encoded Clip has no precision marker here. The output scale in
            // slot 3 alone must distinguish this path from unencoded INT8.
            const pir::AttributeMap attrs{
                { "min", ops.builder.float_attr(-1.f) },
                { "max", ops.builder.float_attr(1.f)  }
            };
            auto encoded = ops.Wire("pd_op.clip", { &x, &s, &z, &s, &z }, { &q }, { 1, 2, 3, 4 }, attrs);
            encoded->KernelDispatch({});
            EXPECT_EQ(encoded->DispatchName(), "unary_int8");
        }
    }
}

TEST(DefaultOperatorManager, PReluDoesNotExpandDataEvenWhenOrdinaryBroadcastSucceeds) {
    PirItems      ops;
    const int64_t one = 1, three = 3;
    auto          x     = core::MakeTensor(nullptr, core::dtype::kFloat32, 1, &one);
    auto          slope = core::MakeTensor(nullptr, core::dtype::kFloat32, 1, &three);
    auto          sum = slope, y = slope;
    auto          add = ops.Wire("pd_op.add", { &x, &slope }, { &sum });
    ASSERT_NO_THROW(add->KernelDispatch({}));
    auto prelu = ops.Wire("pd_op.prelu", { &x, &slope }, { &y });
    EXPECT_THROW(prelu->KernelDispatch({}), std::invalid_argument);
}

TEST(DefaultOperatorManager, AssignValueChecksSplatCountBeforePreparingExactIntegers) {
    PirItems          ops;
    constexpr int64_t literal = (int64_t{ 1 } << 53) + 1;
    const auto        value   = paddle::dialect::BuildAssignValue(ops.builder, phi::Scalar(literal), { 2 },
                                                                  pir::Int64Type::get(ops.builder.ir_context()));
    int64_t           storage[2]{};
    int64_t           count  = 1;
    auto              output = core::MakeTensor(storage, core::dtype::kInt64, 1, &count);
    auto              item   = OperatorManager::CreateOperator(*value.defining_op());
    EXPECT_EQ(item->Name(), "pd_op.assign_value");
    EXPECT_EQ(item->Domain(), "");
    EXPECT_EQ(item->Version(), 0);
    item->GetOutputs() = { &output };
    // A one-element splat payload can be copied into either allocation.
    // The PIR result count still has to agree with the output descriptor.
    EXPECT_THROW(item->Prerun({}), std::runtime_error);
    count = 2;
    item->Prerun({});
    EXPECT_EQ(item->DispatchName(), "assign_value");
    EXPECT_EQ(storage[0], literal);
    EXPECT_EQ(storage[1], literal);
}
}  // namespace
}  // namespace spacemit::test
