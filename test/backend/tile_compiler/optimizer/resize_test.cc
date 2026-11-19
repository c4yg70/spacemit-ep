// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"

namespace spacemit::optimizer_test {
namespace {
OptimizedGraph ResizeGraph(int rank, const std::string & mode, bool qdq, bool roi = false) {
    SpineDims input(rank + 2, 3), output(rank + 2, 6);
    input.front() = output.front() = 2;
    input.back() = output.back() = 35;
    SpineGraphTestBuilder builder("optimizer_resize");
    const auto            dtype = qdq ? core::dtype::kInt8 : core::dtype::kFloat32;
    builder.AddInput("x", input, dtype);
    builder.AddOutput("y", output, dtype);
    builder.AddInitializer("scales", { rank + 2 }, core::dtype::kFloat32);
    std::vector<float> scales(rank + 2, 2);
    scales.front() = scales.back() = 1;
    InitializerData data{
        { "scales", Bytes(scales) }
    };
    if (roi) {
        builder.AddInitializer("roi", { 2 * (rank + 2) }, core::dtype::kFloat32);
        data.emplace("roi", Bytes<float>(std::vector<float>(2 * (rank + 2), 0.f)));
    }
    if (qdq) {
        builder.AddTensor("decoded", input, core::dtype::kFloat32);
        builder.AddTensor("resized", output, core::dtype::kFloat32);
        builder.AddInitializer("scale", {}, core::dtype::kFloat32);
        builder.AddInitializer("zero", {}, core::dtype::kInt8);
        data.emplace("scale", Bytes<float>({ .125f }));
        data.emplace("zero", Bytes<int8_t>({ 3 }));
        builder.AddNode("decode", "DequantizeLinear", { "x", "scale", "zero" }, { "decoded" });
    }
    auto & node     = builder.AddNode("resize", "Resize", { qdq ? "decoded" : "x", roi ? "roi" : "", "scales" },
                                      { qdq ? "resized" : "y" });
    node.OpDomain() = framework::kMSInternalNHWCDomain;
    node.AddAttribute("mode", mode);
    if (qdq) {
        builder.AddNode("encode", "QuantizeLinear", { "resized", "scale", "zero" }, { "y" });
    }
    return OptimizedGraph(builder.Build(), data);
}
}  // namespace

TEST(OptimizerResize, RankSelectsConcreteChannelsLastSemanticOp) {
    for (int rank : { 1, 2, 3 }) {
        auto optimized = ResizeGraph(rank, "linear", false);
        auto ops       = optimized.Forward("pd_op.resize" + std::to_string(rank) + "d");
        ASSERT_EQ(ops.size(), 1u);
        auto * op = ops.front();
        EXPECT_EQ(op->num_operands(), 1u);
        EXPECT_EQ(op->operand_source(0), optimized.imported.inputs.front());
        EXPECT_EQ(pir::IntArrayAttr(op, "out_shape"), pir::ValueDims(op->result(0)));
        EXPECT_EQ(op->attribute<pir::StrAttribute>("data_format").AsString(), rank == 1 ? "NWC" :
                                                                              rank == 2 ? "NHWC" :
                                                                                          "NDHWC");
        EXPECT_TRUE(optimized.Forward("pd_op.resize").empty());
    }
}

TEST(OptimizerResize, NonCropInterpolationKeepsExistingRoiCompatibility) {
    auto optimized = ResizeGraph(2, "linear", false, true);
    ASSERT_EQ(optimized.Forward("pd_op.resize2d").size(), 1u);
    EXPECT_EQ(optimized.Forward("pd_op.resize2d").front()->num_operands(), 1u);
}

TEST(OptimizerResize, NearestMovesEncodingButLinearRetainsRealDomainInterpolation) {
    for (int rank : { 1, 2, 3 }) {
        for (const std::string mode : { "nearest", "linear" }) {
            SCOPED_TRACE(std::to_string(rank) + mode);
            auto optimized = ResizeGraph(rank, mode, true);
            auto ops       = optimized.Forward("pd_op.resize" + std::to_string(rank) + "d");
            ASSERT_EQ(ops.size(), 1u);
            const auto * op      = ops.front();
            const bool   nearest = mode == "nearest";
            EXPECT_EQ(pir::ValueDtype(op->result(0)).isa<pir::Int8Type>(), nearest);
            EXPECT_EQ(op->operand_source(0) == optimized.imported.inputs.front(), nearest);
            EXPECT_EQ(optimized.Forward("pd_op.quantize_linear").empty(), nearest);
            EXPECT_EQ(optimized.Forward("pd_op.dequantize_linear").empty(), nearest);
        }
    }
}
}  // namespace spacemit::optimizer_test
