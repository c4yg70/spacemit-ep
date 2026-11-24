// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/spe/tile_access_lowering.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/cinn/ir/stmt.h"
#include "paddle/cinn/ir/utils/ir_copy.h"
#include "paddle/cinn/optim/replace_var_with_expr.h"

#include <gtest/gtest.h>

namespace cinn {
namespace {

TEST(TileCompilerOptimizer, ReplacesWorkerInEvaluatedCallOperands) {
    const ir::Var  original_worker("iter", common::Int(64));
    const ir::Var  shared_worker("operator_group_0_worker", common::Int(64));
    const ir::Expr tile_size(int64_t{ 8 });
    const auto     offset = ir::Mul::Make(ir::Expr(original_worker), tile_size);
    const auto     shape  = hlir::spe::MakeSpeArrayPointer({ offset, tile_size });
    auto evaluate = ir::stmt::Evaluate(ir::Call::Make(common::Void(), "kernel", { shape }, {}, ir::CallType::CINN));
    auto body     = ir::stmt::BlockRef({ evaluate });

    optim::ReplaceVarWithExpr(body, original_worker, ir::Expr(shared_worker));

    // The kernel's nested shape computation must use the same worker as
    // the enclosing merged loop after the original loop is removed.
    const auto * call = evaluate->value().As<ir::Call>();
    ASSERT_NE(call, nullptr);
    const auto * array = call->read_args.at(0).As<ir::Call>();
    ASSERT_NE(array, nullptr);
    const auto * product = array->read_args.at(0).As<ir::Mul>();
    ASSERT_NE(product, nullptr);
    ASSERT_TRUE(product->a().as_var());
    EXPECT_EQ(product->a().as_var()->name, shared_worker->name);
    EXPECT_EQ(product->b().as_int64(), 8);
}

TEST(TileCompilerOptimizer, RemapsOrdinalBoundsWithWorkerLoop) {
    const ir::Var  original_worker("iter", common::Int(64));
    const ir::Var  shared_worker("operator_group_0_worker", common::Int(64));
    const ir::Var  ordinal("oh", common::Int(64));
    const ir::Expr zero(int64_t{ 0 }), one(int64_t{ 1 }), workers(int64_t{ 4 });
    const auto     end = ir::Add::Make(ir::Expr(original_worker), one);
    hlir::spe::DeclareTileOutputOrdinal(ir::Expr(ordinal), end, 1);
    const auto original =
        ir::stmt::BlockRef({ ir::stmt::For(ordinal, zero, end, ir::ForType::Serial, ir::DeviceAPI::Host,
                                           ir::stmt::BlockRef({ ir::stmt::Evaluate(ir::Expr(ordinal)) })) });
    auto copied = ir::ir_utils::IRCopy(original);
    optim::ReplaceVarWithExpr(copied, original_worker, ir::Expr(shared_worker));

    // The actual end, the certified declaration and uses of the ordinal
    // must describe the same range after the group is moved to another worker.
    const auto merged = ir::stmt::BlockRef(
        { ir::stmt::For(shared_worker, zero, workers, ir::ForType::Parallel, ir::DeviceAPI::Host, copied) });
    EXPECT_NO_THROW(hlir::spe::VerifyTileLoopBounds(merged));
    ASSERT_TRUE(ordinal->upper_bound.As<ir::Add>());
    ASSERT_TRUE(ordinal->upper_bound.As<ir::Add>()->a().as_var());
    EXPECT_EQ(ordinal->upper_bound.As<ir::Add>()->a().as_var()->name, original_worker->name);
}

}  // namespace
}  // namespace cinn
