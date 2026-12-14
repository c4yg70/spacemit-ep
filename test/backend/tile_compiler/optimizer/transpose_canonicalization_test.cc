// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include <gtest/gtest.h>

#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/remove_redundant_transpose_pass.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/program.h"
#include "paddle/pir/include/pass/pass_manager.h"

namespace spacemit::optimizer_test {

TEST(OptimizerTransposeCanonicalization, ComposesBuilderAndImportedPermutationWidths) {
    paddle::dialect::RegisterOperatorDialect();
    auto *       ctx = pir::IrContext::Instance();
    pir::Program program(ctx);
    pir::Builder builder(ctx, program.block());
    const auto   input  = program.block()->AddArg(pir::MakeTensorType(ctx, pir::Float32Type::get(ctx), { 2, 3, 5 }));
    const auto   first  = builder.Build<paddle::dialect::TransposeOp>(input, std::vector<int64_t>{ 1, 2, 0 });
    const auto   second = builder.Build<paddle::dialect::TransposeOp>(first.result(0), std::vector<int64_t>{ 2, 0, 1 });
    const auto   perm   = first->attribute("perm").dyn_cast<pir::ArrayAttribute>();
    ASSERT_TRUE(perm && perm.at(0).isa<pir::Int32Attribute>());
    second->set_attribute(
        "perm", pir::ArrayAttribute::get(ctx, { pir::Int64Attribute::get(ctx, 2), pir::Int64Attribute::get(ctx, 0),
                                                pir::Int64Attribute::get(ctx, 1) }));

    std::vector<pir::Value> outputs{ second.result(0) };
    pir::PassManager        manager(ctx);
    auto                    pass = pir::CreateRemoveRedundantTransposePass();
    ::pir::PirGraphContext  pass_graph{ outputs };
    pass_graph.Attach(*pass);
    manager.AddPass(std::move(pass));
    ASSERT_TRUE(manager.Run(&program));
    EXPECT_EQ(outputs.front(), input);
    EXPECT_TRUE(program.block()->empty());
}

}  // namespace spacemit::optimizer_test
