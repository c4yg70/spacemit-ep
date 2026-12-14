// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/backends/kernel_abi.h"
#include "paddle/cinn/hlir/spe/pointwise_call.h"
#include "paddle/cinn/hlir/spe/tile_access_lowering.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/cinn/ir/stmt.h"
#include "paddle/cinn/ir/utils/ir_copy.h"
#include "paddle/cinn/optim/replace_var_with_expr.h"

#include <gtest/gtest.h>

namespace cinn {
namespace {

TEST(TileCompilerOptimizer, BinaryCallRoundTripAndRejection) {
    using hlir::spe::Binary2DCall;
    const auto e = [](int64_t n) {
        return ir::Expr(n);
    };

    struct Case {
        const char * kernel;
        const char * semantic;
        const char * dtype;
        size_t       reads;
    };

    for (const auto & test : {
             Case{ "spe_binary_2d",          "pd_op.add",         "float",   13 },
             Case{ "spe_binary_2d_quantize", "pd_op.add",         "int8_t",  19 },
             Case{ "spe_logical_binary_2d",  "pd_op.logical_and", "bool",    13 },
             Case{ "spe_bitwise_binary_2d",  "pd_op.bitwise_and", "int32_t", 13 }
    }) {
        SCOPED_TRACE(test.kernel);
        Binary2DCall spec;
        spec.kernel = test.kernel;
        spec.attrs  = {
            { "spe.name_space", "spekernel_ext" },
            { "spe.semantic",   test.semantic   },
            { "spe.dtype",      test.dtype      }
        };
        const auto type = test.reads == 19                       ? common::Int(8) :
                          spec.kernel == "spe_binary_2d"         ? common::Float(32) :
                          spec.kernel == "spe_logical_binary_2d" ? common::Bool() :
                                                                   common::Int(32);
        for (int i = 0; i < 3; ++i) {
            const auto tensor = hlir::spe::MakeTempTensor("argument" + std::to_string(i), { e(128) }, type);
            spec.addresses[i] = { ir::Expr(tensor), e(4 * (i + 1)), e(32 + 8 * i) };
        }
        spec.inputs[0] = { e(3), e(7) };
        spec.inputs[1] = { e(1), e(7) };
        if (test.reads == 19) {
            spec.parameters = { ir::Expr(.5f), e(1), ir::Expr(.25f), e(2), ir::Expr(.125f), e(3) };
        }
        auto   encoded = spec.Encode();
        auto * call    = encoded.As<ir::Call>();
        ASSERT_NE(call, nullptr);
        ASSERT_EQ(call->read_args.size(), test.reads);
        ASSERT_EQ(call->write_args.size(), 2u);
        const auto * abi = backends::GetKernelAbi("spekernel_ext", test.kernel);
        ASSERT_NE(abi, nullptr);
        EXPECT_EQ(abi->min_reads, test.reads);
        EXPECT_EQ(abi->selector({ 0, 0 }, call).arch, backends::SpeKernelArch::kScalar);
        const auto decoded = Binary2DCall::Decode(*call);
        ASSERT_TRUE(decoded);
        EXPECT_EQ(decoded->kernel, spec.kernel);
        for (int i = 0; i < 3; ++i) {
            EXPECT_EQ(decoded->addresses[i].tensor.get(), spec.addresses[i].tensor.get());
            EXPECT_EQ(decoded->addresses[i].offset_bytes.as_int64(), 4 * (i + 1));
            EXPECT_EQ(decoded->addresses[i].pitch_bytes.as_int64(), 32 + 8 * i);
        }
        EXPECT_EQ(decoded->inputs[0].rows.as_int64(), 3);
        EXPECT_EQ(decoded->inputs[1].rows.as_int64(), 1);
        ASSERT_EQ(decoded->parameters.size(), spec.parameters.size());
        for (size_t i = 0; i < spec.parameters.size(); ++i) {
            EXPECT_EQ(decoded->parameters[i].get(), spec.parameters[i].get());
        }

        call->attrs["spe.name_space"] = std::string("spekernel");
        EXPECT_FALSE(Binary2DCall::Decode(*call));
        call->attrs["spe.name_space"] = std::string("spekernel_ext");
        call->write_args[0]           = spec.addresses[0].tensor;
        EXPECT_FALSE(Binary2DCall::Decode(*call));
        call->write_args[0] = spec.addresses[2].tensor;
        call->write_args[1] = e(0);
        EXPECT_FALSE(Binary2DCall::Decode(*call));
        call->write_args[1] = spec.addresses[2].offset_bytes;
        call->read_args.pop_back();
        EXPECT_FALSE(Binary2DCall::Decode(*call));

        spec.attrs["spe.name_space"] = std::string("spekernel");
        EXPECT_ANY_THROW(spec.Encode());
        spec.attrs["spe.name_space"] = std::string("spekernel_ext");
        spec.parameters.push_back(e(0));
        EXPECT_ANY_THROW(spec.Encode());
        // Same 13 reads as an ordinary binary, different ABI layout.
        spec.parameters.clear();
        spec.kernel = "spe_unary_2d_quantize";
        EXPECT_ANY_THROW(spec.Encode());
    }
}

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
