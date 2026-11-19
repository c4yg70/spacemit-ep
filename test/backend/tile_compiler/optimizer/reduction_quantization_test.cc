// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"

namespace spacemit::optimizer_test {
TEST(OptimizerReductionQuantization, DefaultOwnsIntegerReductionsAndMaxKeepsSeparateRequantization) {
    for (bool native : { false, true }) {
        for (const std::string kind : { "ReduceMean", "ReduceSum", "ReduceMax" }) {
            for (bool same : { false, true }) {
                SpineGraphTestBuilder builder("reduce_encoding");
                InitializerData       data;
                builder.AddInput("x", { 2, 3, 5 }, core::dtype::kInt8);
                builder.AddTensor("dx", { 2, 3, 5 }, core::dtype::kFloat32);
                builder.AddTensor("dy", { 2, 5 }, core::dtype::kFloat32);
                builder.AddOutput("y", { 2, 5 }, core::dtype::kInt8);
                for (const auto name : { "xs", "ys" }) {
                    builder.AddInitializer(name, { 1 }, core::dtype::kFloat32);
                }
                for (const auto name : { "xz", "yz" }) {
                    builder.AddInitializer(name, { 1 }, core::dtype::kInt8);
                }
                data["xs"] = Bytes<float>({ .125f });
                data["xz"] = Bytes<int8_t>({ -7 });
                data["ys"] = Bytes<float>({ same ? .125f : .25f });
                data["yz"] = Bytes<int8_t>({ same ? int8_t(-7) : int8_t(11) });
                builder.AddNode("dq", "DequantizeLinear", { "x", "xs", "xz" }, { "dx" });
                auto & node = builder.AddNode("reduce", kind, { "dx" }, { "dy" });
                node.AddAttribute("axes", SpineDims{ 1 });
                node.AddAttribute("keepdims", 0);
                builder.AddNode("q", "QuantizeLinear", { "dy", "ys", "yz" }, { "y" });
                OptimizedGraph result(builder.Build(), data, native);
                auto           ops = result.Forward(kind == "ReduceMean" ? "pd_op.mean" :
                                                    kind == "ReduceSum"  ? "pd_op.sum" :
                                                                           "pd_op.max");
                ASSERT_EQ(ops.size(), 1u);
                EXPECT_EQ(pir::IntArrayAttr(ops[0], "axis"), (SpineDims{ 1 }));
                EXPECT_FALSE(ops[0]->attribute<pir::BoolAttribute>("keepdim").data());
                EXPECT_EQ(pir::ValueDims(ops[0]->result(0)), (SpineDims{ 2, 5 }));
                EXPECT_EQ(pir::ValueDtype(ops[0]->result(0)).isa<pir::Int8Type>(), native);
                EXPECT_EQ(result.Forward("pd_op.dequantize_linear").size(), native ? 0u : 1u);
                EXPECT_EQ(result.Forward("pd_op.quantize_linear").size(), native ? 0u : 1u);
                EXPECT_EQ(pir::ValueDtype(ops[0]->operand_source(0)).isa<pir::Int8Type>(), native);
                if (native && kind == "ReduceMax") {
                    EXPECT_EQ(ops[0]->num_operands(), 1u);
                    EXPECT_EQ(result.Forward("pd_op.requantize_linear").size(), same ? 0u : 1u);
                } else if (native) {
                    EXPECT_EQ(ops[0]->num_operands(), 5u);
                }
            }
        }
    }
}

}  // namespace spacemit::optimizer_test
