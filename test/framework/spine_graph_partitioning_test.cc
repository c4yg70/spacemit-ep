// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "framework/spine_graph_partitioning.h"
#include "spine_graph_test_builder.h"

namespace onnxruntime::spacemit {
namespace {

constexpr auto kF32 = ::spacemit::core::dtype::kFloat32;

std::vector<std::vector<size_t>> Partition(::spacemit::framework::SpineGraph & graph,
                                           int                                 score,
                                           bool                                barrier            = false,
                                           bool                                prefer_whole_graph = true) {
    return ::spacemit::framework::GraphPartitioning(
        graph,
        [=](const auto * node, const auto &) {
            return std::make_pair(!(barrier && node->Name() == "barrier"), int64_t(score));
        },
        prefer_whole_graph);
}

std::unique_ptr<::spacemit::framework::SpineGraph> SharedCacheGraph(bool barrier) {
    SpineGraphTestBuilder b("shared_cache");
    b.AddInput("positions", { 2, 3 }, kF32);
    b.AddInput("features", { 2, 3 }, kF32);
    b.AddTensor("cache", { 2, 3 }, kF32);
    b.AddTensor("state0", { 2, 3 }, kF32);
    b.AddNode("cache", "Sin", { "positions" }, { "cache" });
    b.AddNode("start", "Relu", { "features" }, { "state0" });
    std::string prev = "state0";
    for (int i = 0; i < 18; ++i) {
        const auto next = "state" + std::to_string(i + 1);
        i == 17 ? b.AddOutput(next, { 2, 3 }, kF32) : b.AddTensor(next, { 2, 3 }, kF32);
        if (barrier && i == 9) {
            b.AddTensor("blocked", { 2, 3 }, kF32);
            b.AddNode("barrier", "Relu", { prev }, { "blocked" });
            prev = "blocked";
        }
        b.AddNode("join" + std::to_string(i), "Add", { prev, "cache" }, { next });
        prev = next;
    }
    return b.Build();
}

void ExpectAcyclicPartitions(const ::spacemit::framework::SpineGraph & graph,
                             const std::vector<std::vector<size_t>> &  regions) {
    std::map<size_t, int> owner;
    for (size_t p = 0; p < regions.size(); ++p) {
        for (auto idx : regions[p]) {
            owner[idx] = static_cast<int>(p);
        }
    }
    std::map<int, std::set<int>> qadj;
    for (const auto * node : graph.GetSpineNodes()) {
        const int u = owner.count(node->Index()) ? owner[node->Index()] : -static_cast<int>(node->Index()) - 1;
        for (const auto * out : node->GetOutputNodes()) {
            const int v = owner.count(out->Index()) ? owner[out->Index()] : -static_cast<int>(out->Index()) - 1;
            if (u != v) {
                qadj[u].insert(v);
            }
        }
    }
    std::map<int, int>       color;
    std::function<bool(int)> has_cycle = [&](int u) {
        color[u] = 1;
        for (int v : qadj[u]) {
            if (color[v] == 1 || (color[v] == 0 && has_cycle(v))) {
                return true;
            }
        }
        color[u] = 2;
        return false;
    };
    for (const auto & [u, _] : qadj) {
        if (color[u] == 0) {
            EXPECT_FALSE(has_cycle(u));
        }
    }
}

TEST(GraphPartitioningTest, SharedCacheWholeGraphVsFanoutHeuristic) {
    const auto graph   = SharedCacheGraph(false);
    const auto regions = Partition(*graph, 10, /*barrier=*/false, /*prefer_whole_graph=*/true);
    ASSERT_EQ(regions.size(), 1U);
    EXPECT_EQ(regions.front().size(), graph->GetSpineNodes().size());
    EXPECT_EQ(std::set<size_t>(regions.front().begin(), regions.front().end()).size(), regions.front().size());
    EXPECT_EQ(Partition(*graph, 10, /*barrier=*/false, /*prefer_whole_graph=*/false).size(), 2U);
}

TEST(GraphPartitioningTest, UnsupportedBarrierSplitsIntoPartialRegions) {
    const auto graph   = SharedCacheGraph(true);
    const auto regions = Partition(*graph, 10, /*barrier=*/true);
    ASSERT_GT(regions.size(), 1U);
    size_t claimed = 0;
    for (const auto & region : regions) {
        for (auto index : region) {
            EXPECT_NE(graph->GetSpineNode(index)->Name(), "barrier");
            ++claimed;
        }
    }
    EXPECT_EQ(claimed + 1, graph->GetSpineNodes().size());
    ExpectAcyclicPartitions(*graph, regions);
}

TEST(GraphPartitioningTest, ConstantSubgraphsAndUnsupportedConstantPredecessor) {
    // 1. Constant-only subgraph is not claimed.
    {
        SpineGraphTestBuilder b("constant_only");
        b.AddInitializer("x", { 2, 3 }, kF32);
        b.AddOutput("y", { 2, 3 }, kF32);
        b.AddNode("constant_op", "Relu", { "x" }, { "y" });
        EXPECT_TRUE(Partition(*b.Build(), 10).empty());
    }
    // 2. Unsupported constant predecessor stays on ORT regardless of whole-graph mode.
    {
        SpineGraphTestBuilder b("constant_predecessor");
        b.AddInput("x", { 2, 3 }, kF32);
        b.AddInitializer("cond", { 1 }, ::spacemit::core::dtype::kInt32);
        b.AddTensor("branch", { 2, 3 }, kF32);
        b.AddOutput("y", { 2, 3 }, kF32);
        b.AddNode("barrier", "If", { "cond" }, { "branch" });
        b.AddNode("supported", "Add", { "x", "branch" }, { "y" });
        const auto graph = b.Build();
        for (const bool whole : { false, true }) {
            const auto regions = Partition(*graph, 10, /*barrier=*/true, whole);
            ASSERT_EQ(regions.size(), 1U);
            ASSERT_EQ(regions.front().size(), 1U);
            EXPECT_EQ(graph->GetSpineNode(regions.front().front())->Name(), "supported");
        }
    }
}

TEST(GraphPartitioningTest, ScoreThresholdAndWholeGraphAggregation) {
    SpineGraphTestBuilder b("disconnected");
    for (const auto * s : { "0", "1" }) {
        b.AddInput(std::string("x") + s, { 2, 3 }, kF32);
        b.AddOutput(std::string("y") + s, { 2, 3 }, kF32);
        b.AddNode(std::string("branch") + s, "Relu", { std::string("x") + s }, { std::string("y") + s });
    }
    const auto graph = b.Build();
    EXPECT_TRUE(Partition(*graph, 1, false, true).empty());
    EXPECT_TRUE(Partition(*graph, 5, false, false).empty());
    const auto whole = Partition(*graph, 5, false, true);
    ASSERT_EQ(whole.size(), 1U);
    EXPECT_EQ(whole.front().size(), 2U);
}

TEST(GraphPartitioningTest, AttachedConstantsBreakQuotientCycles) {
    for (bool reverse : { false, true }) {
        for (bool low_score : { false, true }) {
            SpineGraphTestBuilder b("crossed_constant_exits");
            b.AddInitializer("x", { 2, 2 }, kF32);
            b.AddInitializer("y", { 2, 2 }, kF32);
            for (const auto * n : { "c1", "c2", "u", "v" }) {
                b.AddTensor(n, { 2, 2 }, kF32);
            }
            b.AddOutput("a", { 2, 2 }, kF32);
            b.AddOutput("b", { 2, 2 }, kF32);
            for (bool first : { reverse, !reverse }) {
                if (first) {
                    b.AddNode("C1", "Relu", { "x" }, { "c1" });
                    b.AddNode("U", "Sin", { "c1" }, { "u" });
                } else {
                    b.AddNode("C2", "Relu", { "y" }, { "c2" });
                    b.AddNode("V", "Sin", { "c2" }, { "v" });
                }
            }
            if (low_score) {
                b.AddTensor("l", { 2, 2 }, kF32);
                b.AddTensor("w", { 2, 2 }, kF32);
                b.AddNode("L", "Relu", { "u" }, { "l" });
                b.AddNode("W", "Sin", { "l" }, { "w" });
            }
            b.AddNode("A", "MatMul", { "c1", "v" }, { "a" });
            b.AddNode("B", "MatMul", { "c2", low_score ? "w" : "u" }, { "b" });
            auto graph = b.Build();
            auto parts = ::spacemit::framework::GraphPartitioning(*graph, [](const auto * node, const auto &) {
                const auto & n = node->Name();
                return std::make_pair(n != "U" && n != "V" && n != "W", int64_t((n == "A" || n == "B") ? 10 : 1));
            });
            // Claiming both constants would close A -> U -> B -> V -> A.
            ASSERT_EQ(parts.size(), 2u);
            ASSERT_EQ(parts[0].size(), 2u);
            ASSERT_EQ(parts[1].size(), 1u);
            ExpectAcyclicPartitions(*graph, parts);
        }
    }
}

TEST(GraphPartitioningTest, DeepChainAndBarrierReconvergenceMergeAcyclically) {
    // 1. Deep (>32-hop) chain with an unsupported side branch merges without depth-cutoff false drops.
    {
        SpineGraphTestBuilder b("deep_side_branch");
        b.AddInput("x", { 2, 3 }, kF32);
        b.AddInput("side", { 2, 3 }, kF32);
        b.AddTensor("a0", { 2, 3 }, kF32);
        b.AddNode("entry", "Relu", { "x" }, { "a0" });
        b.AddOutput("side_out", { 2, 3 }, kF32);
        b.AddNode("side_branch", "Relu", { "a0" }, { "side_out" });
        std::string prev = "a0";
        for (int i = 0; i < 40; ++i) {
            const auto next = "h" + std::to_string(i);
            b.AddTensor(next, { 2, 3 }, kF32);
            b.AddNode("step" + std::to_string(i), "Relu", { prev }, { next });
            prev = next;
        }
        b.AddOutput("y", { 2, 3 }, kF32);
        b.AddNode("join", "Add", { prev, "side" }, { "y" });
        auto       graph   = b.Build();
        const auto regions = ::spacemit::framework::GraphPartitioning(
            *graph,
            [](const auto * n, const auto &) {
                return std::make_pair(n->Name() != "side_branch", int64_t(n->Name() == "entry" ? 10 : 1));
            },
            /*prefer_whole_graph=*/false);
        ASSERT_EQ(regions.size(), 1U);
        EXPECT_EQ(regions.front().size(), graph->GetSpineNodes().size() - 1);
    }

    // 2. Upstream partition feeding a CPU barrier keeps the reconverging downstream chain intact.
    {
        SpineGraphTestBuilder b("cpu_reconvergence");
        b.AddInput("x", { 2, 3 }, kF32);
        b.AddInput("m", { 2, 3 }, kF32);
        for (const auto * n : { "m_prep", "cpu_out", "local_m", "e0", "l0_add", "l1_qk", "l1_add" }) {
            b.AddTensor(n, { 2, 3 }, kF32);
        }
        b.AddOutput("y", { 2, 3 }, kF32);
        b.AddNode("mask_prep", "Relu", { "m" }, { "m_prep" });
        b.AddNode("cpu_not", "Relu", { "m_prep" }, { "cpu_out" });
        b.AddNode("local_mask", "Relu", { "cpu_out" }, { "local_m" });
        b.AddNode("emb", "Relu", { "x" }, { "e0" });
        b.AddNode("l0_add", "Add", { "e0", "m_prep" }, { "l0_add" });
        b.AddNode("l1_qk", "Relu", { "l0_add" }, { "l1_qk" });
        b.AddNode("l1_add", "Add", { "l1_qk", "local_m" }, { "l1_add" });
        b.AddNode("l1_sm", "Relu", { "l1_add" }, { "y" });
        auto       graph   = b.Build();
        const auto regions = ::spacemit::framework::GraphPartitioning(
            *graph,
            [](const auto * n, const auto &) {
                return std::make_pair(n->Name() != "cpu_not",
                                      int64_t((n->Name() == "mask_prep" || n->Name() == "emb") ? 10 : 1));
            },
            /*prefer_whole_graph=*/false);
        ASSERT_EQ(regions.size(), 2U);
        std::map<std::string, size_t> part_of;
        for (size_t p = 0; p < regions.size(); ++p) {
            for (auto idx : regions[p]) {
                part_of[graph->GetSpineNode(idx)->Name()] = p;
            }
        }
        EXPECT_NE(part_of.at("mask_prep"), part_of.at("emb"));
        EXPECT_EQ(part_of.at("emb"), part_of.at("l0_add"));
        EXPECT_EQ(part_of.at("emb"), part_of.at("l1_sm"));
        ExpectAcyclicPartitions(*graph, regions);
    }
}

TEST(GraphPartitioningTest, OutputConsumerAndCpuBoundariesPreserveOwnership) {
    // 1. External Shape node is released unless it has an internal consumer.
    for (bool internal : { false, true }) {
        SpineGraphTestBuilder b("shape_exit");
        b.AddInput("x", { 2, 2 }, kF32);
        b.AddTensor("a", { 2, 2 }, kF32);
        b.AddTensor("shape", { 2 }, ::spacemit::core::dtype::kInt64);
        b.AddOutput("y", { 2 }, ::spacemit::core::dtype::kInt64);
        b.AddNode("producer", "Relu", { "x" }, { "a" });
        auto & shape = b.AddNode("shape", "Shape", { "a" }, { "shape" });
        b.AddNode("barrier", "Identity", { "shape" }, { "y" });
        if (internal) {
            b.AddOutput("z", { 2 }, ::spacemit::core::dtype::kInt64);
            b.AddNode("inside", "Identity", { "shape" }, { "z" });
        }
        auto       graph = b.Build();
        const auto parts = Partition(*graph, 10, /*barrier=*/true, /*prefer_whole_graph=*/false);
        ASSERT_EQ(parts.size(), 1u);
        EXPECT_EQ(std::count(parts[0].begin(), parts[0].end(), shape.Index()), internal ? 1 : 0);
    }

    // 2. Shared constant split across a CPU barrier forces a new partition.
    {
        SpineGraphTestBuilder b("constant_owners");
        b.AddInput("x", { 2 }, kF32);
        b.AddInitializer("c", { 2 }, kF32);
        for (const auto * n : { "first", "second", "constant", "cpu" }) {
            b.AddTensor(n, { 2 }, kF32);
        }
        b.AddOutput("other", { 2 }, kF32);
        b.AddNode("constant", "Relu", { "c" }, { "constant" });
        b.AddNode("first", "Add", { "x", "constant" }, { "first" });
        b.AddNode("second", "Add", { "x", "constant" }, { "second" });
        b.AddNode("cpu", "Add", { "first", "second" }, { "cpu" });
        b.AddNode("other", "Add", { "cpu", "constant" }, { "other" });
        auto       graph = b.Build();
        const auto parts = ::spacemit::framework::GraphPartitioning(
            *graph, [](const auto * n, const auto &) { return std::make_pair(n->Name() != "cpu", int64_t{ 10 }); });
        ASSERT_EQ(parts.size(), 2u);
        std::map<std::string, size_t> owners;
        for (size_t i = 0; i < parts.size(); ++i) {
            for (auto id : parts[i]) {
                owners.emplace(graph->GetSpineNode(id)->Name(), i);
            }
        }
        EXPECT_EQ(owners.at("first"), owners.at("second"));
        EXPECT_NE(owners.at("other"), owners.at("second"));
        EXPECT_EQ(owners.count("cpu"), 0u);
    }
}

TEST(GraphPartitioningTest, SplitPartitionRevalidatesSeveredNeighborDependencies) {
    SpineGraphTestBuilder b("severed_neighbor_dependency");
    b.AddInput("x", { 2, 3 }, kF32);
    b.AddInput("rhs", { 3, 3 }, kF32);
    b.AddInitializer("w_src", { 2, 3 }, kF32);
    for (const auto * n : { "w", "cpu_out", "mid" }) {
        b.AddTensor(n, { 2, 3 }, kF32);
    }
    for (const auto * n : { "y_broken", "y_keep", "y_stable" }) {
        b.AddOutput(n, { 2, 3 }, kF32);
    }
    b.AddNode("prod", "Relu", { "w_src" }, { "w" });
    b.AddNode("barrier", "Relu", { "w" }, { "cpu_out" });
    b.AddNode("mid_op", "Add", { "x", "cpu_out" }, { "mid" });
    b.AddNode("needs_prod", "Add", { "mid", "w" }, { "y_broken" });
    b.AddNode("keep_heavy", "MatMul", { "mid", "rhs" }, { "y_keep" });
    b.AddNode("stable", "MatMul", { "x", "rhs" }, { "y_stable" });

    auto       graph   = b.Build();
    const auto regions = ::spacemit::framework::GraphPartitioning(
        *graph,
        [&](const auto * node, const auto &) {
            if (node->Name() == "barrier") {
                return std::make_pair(false, int64_t{ 0 });
            }
            if (node->Name() == "needs_prod") {
                const auto * prod = node->Input(1).GetProducer().GetNode();
                return std::make_pair(prod && prod->Name() == "prod", int64_t{ 10 });
            }
            return std::make_pair(true, int64_t(node->Name() == "keep_heavy" || node->Name() == "stable" ? 10 : 1));
        },
        /*prefer_whole_graph=*/false);

    ASSERT_EQ(regions.size(), 2U);
    std::set<std::string> claimed;
    for (const auto & region : regions) {
        for (auto idx : region) {
            claimed.insert(graph->GetSpineNode(idx)->Name());
        }
    }
    EXPECT_TRUE(claimed.count("stable"));
    EXPECT_TRUE(claimed.count("keep_heavy"));
    EXPECT_FALSE(claimed.count("needs_prod"));
    EXPECT_FALSE(claimed.count("barrier"));
    ExpectAcyclicPartitions(*graph, regions);
}

}  // namespace
}  // namespace onnxruntime::spacemit
