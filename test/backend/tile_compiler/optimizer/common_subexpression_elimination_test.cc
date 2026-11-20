// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <array>
#include <vector>

#include <gtest/gtest.h>

#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/common_subexpression_elimination_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/program.h"
#include "paddle/pir/include/pass/pass_manager.h"

namespace spacemit::optimizer_test {
namespace {
class OptimizerCse : public ::testing::Test {
  protected:
    void SetUp() override {
        paddle::dialect::RegisterOperatorDialect();
        builder.SetInsertionPointToBlockEnd(program.block());
    }

    bool RunCse() {
        pir::PassManager manager(ctx);
        manager.AddPass(pir::CreateCommonSubexpressionEliminationPass());
        return manager.Run(&program);
    }

    pir::IrContext * ctx = pir::IrContext::Instance();
    pir::Program     program{ ctx };
    pir::Builder     builder{ ctx };
};
}  // namespace

TEST_F(OptimizerCse, AttributeOrderDoesNotPreventMultiResultReuse) {
    auto *     block        = program.block();
    const auto f32          = pir::Float32Type::get(ctx);
    const auto i8           = pir::Int8Type::get(ctx);
    const auto weight       = block->AddArg(pir::MakeTensorType(ctx, i8, { 1, 1, 4, 16 }));
    const auto bias         = block->AddArg(pir::MakeTensorType(ctx, f32, { 4 }));
    const auto in_scale     = block->AddArg(pir::MakeTensorType(ctx, f32, {}));
    const auto weight_scale = block->AddArg(pir::MakeTensorType(ctx, f32, { 4 }));
    const auto out_scale    = block->AddArg(pir::MakeTensorType(ctx, f32, {}));
    const auto in_zp        = block->AddArg(pir::MakeTensorType(ctx, i8, {}));
    const auto out_zp       = block->AddArg(pir::MakeTensorType(ctx, i8, {}));
    const auto canonical    = builder.Build<paddle::dialect::ColSumColScaleHpOp>(
        weight, bias, in_scale, weight_scale, out_scale, in_zp, out_zp, 4, "nc_kc_nb_kb");
    const std::vector<pir::Type> result_types{ canonical.result(0).type(), canonical.result(1).type() };
    std::vector<pir::Value>      observed = canonical->results();

    // AttributeMap has no iteration-order contract. Exercise both insertion
    // permutations and capacity changes without assuming a particular layout.
    for (const auto & names : {
             std::array{ "channels",      "weight_format" },
             std::array{ "weight_format", "channels"      }
    }) {
        for (const auto capacity : { 0u, 2u, 17u }) {
            pir::AttributeMap attributes;
            attributes.reserve(capacity);
            for (const auto * name : names) {
                attributes.emplace(name, canonical->attribute(name));
            }
            attributes.rehash(capacity);
            auto * duplicate =
                pir::Operation::Create(canonical->operands_source(), attributes, result_types, canonical->info());
            block->push_back(duplicate);
            ASSERT_EQ(duplicate->attributes(), canonical->attributes());
            for (auto result : duplicate->results()) {
                observed.push_back(result);
            }
        }
    }
    const auto observer = builder.Build<pir::CombineOp>(observed);

    ASSERT_TRUE(RunCse());
    ASSERT_EQ(block->size(), 2u);
    EXPECT_EQ(&block->front(), canonical.operation());
    EXPECT_EQ(&block->back(), observer.operation());
    ASSERT_EQ(observer->num_operands(), observed.size());
    // Both HP outputs have the same type; each use must retain its result index.
    for (uint32_t i = 0; i < observer->num_operands(); ++i) {
        EXPECT_EQ(observer->operand_source(i), canonical.result(i % 2)) << "operand " << i;
    }
}

TEST_F(OptimizerCse, DifferentAttributeValuesKeepSameShapeOperationsDistinct) {
    const auto dtype  = pir::Float32Type::get(ctx);
    const auto first  = paddle::dialect::BuildAssignValue(builder, phi::Scalar(1.0f), { 2, 3 }, dtype);
    const auto second = paddle::dialect::BuildAssignValue(builder, phi::Scalar(2.0f), { 2, 3 }, dtype);
    ASSERT_EQ(first.type(), second.type());
    ASSERT_NE(first.defining_op()->attribute("values"), second.defining_op()->attribute("values"));
    auto attributes      = first.defining_op()->attributes();
    attributes["values"] = second.defining_op()->attribute("values");
    ASSERT_EQ(attributes, second.defining_op()->attributes());
    const auto observer = builder.Build<pir::CombineOp>(std::vector<pir::Value>{ first, second });

    ASSERT_TRUE(RunCse());
    ASSERT_EQ(program.block()->size(), 3u);
    EXPECT_EQ(observer->operand_source(0), first);
    EXPECT_EQ(observer->operand_source(1), second);
    EXPECT_NE(observer->operand_source(0), observer->operand_source(1));
}
}  // namespace spacemit::optimizer_test
