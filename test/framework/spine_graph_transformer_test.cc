// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include "optimizer/spine_graph_transformer.h"
#include "spine_graph_test_builder.h"

namespace onnxruntime::spacemit {
namespace {

bool FusesPackedAttention(size_t capacity, const SpineDims & batch_map) {
    using namespace ::spacemit::core::dtype;
    SpineGraphTestBuilder builder("packed_attention");
    const auto            reshape = [&](const std::string & name, int sequence, int heads, int width) {
        builder.AddInput(name, { 2, sequence, heads * width }, kFloat16);
        builder.AddInput(name + "_shape", { 4 }, kInt64);
        builder.AddTensor(name + "4", { 2, sequence, heads, width }, kFloat16);
        builder.AddNode(name + "_reshape", "Reshape", { name, name + "_shape" }, { name + "4" });
    };
    reshape("q", 3, 2, 9);
    reshape("k", 5, 1, 9);
    reshape("v", 5, 1, 7);
    builder.AddTensor("scores", { 2, 2, 3, 5 }, kFloat16);
    builder.AddTensor("p", { 2, 2, 3, 5 }, kFloat16);
    builder.AddTensor("context", { 2, 3, 2, 7 }, kFloat16);
    builder.AddInput("out_shape", { 3 }, kInt64);
    builder.AddOutput("out", { 2, 3, 14 }, kFloat16);
    auto & qk = builder.AddNode("qk", "MultiHeadMatMul", { "q4", "k4" }, { "scores" });
    qk.AddAttribute("transA", SpineDims{ 0, 2, 1, 3 });
    qk.AddAttribute("transB", SpineDims{ 0, 2, 3, 1 });
    qk.AddAttribute("activation", std::string("MulScalar"));
    qk.AddAttribute("activation_params", std::vector<float>{ 0.5f });
    qk.AddAttribute("batch_index_map", batch_map);
    builder.AddNode("softmax", "Softmax", { "scores" }, { "p" }).AddAttribute("axis", -1);
    auto & pv = builder.AddNode("pv", "MultiHeadMatMul", { "p", "v4" }, { "context" });
    pv.AddAttribute("transB", SpineDims{ 0, 2, 1, 3 });
    pv.AddAttribute("transC", SpineDims{ 0, 2, 1, 3 });
    pv.AddAttribute("batch_index_map", batch_map);
    builder.AddNode("output", "Reshape", { "context", "out_shape" }, { "out" });

    auto             graph = builder.Build();
    SpineArchInfoDef arch{ .value = 0 };
    arch.fields.core_arch_id = SpineCoreArchID::CoreArchA100;
    ::spacemit::optimizer::SpineGraphTransformer(false, false, 0, {}, arch, capacity).Apply(*graph);
    const auto nodes = graph->GetSpineNodes();
    return std::any_of(nodes.begin(), nodes.end(), [](const auto * node) { return node->OpType() == "Attention"; });
}

TEST(SpineGraphTransformerTest, PackedAttentionRequiresValidBatchMapAndRoomForOneTile) {
    // A100 FP16 tails require padded K (32x16), V (32x8), aligned scores
    // (16x5) and one shared Q/P/cache buffer sized by Q (16x16).
    constexpr size_t minimum = 1024 + 512 + 192 + 512;
    EXPECT_TRUE(FusesPackedAttention(minimum, { 1, 0 }));
    EXPECT_FALSE(FusesPackedAttention(minimum - 1, { 1, 0 }));
    EXPECT_FALSE(FusesPackedAttention(minimum, { 2, 0 }));
}

}  // namespace
}  // namespace onnxruntime::spacemit
