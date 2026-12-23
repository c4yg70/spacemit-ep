// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <iostream>
#include <set>

#include "backend/spine_executor_factory.h"
#include "framework/spacemit_plugin_registry.h"
#include "framework/spine_graph_partitioning.h"
#include "frontend/spacemit_op_manager.h"
#include "spine_graph_test_builder.h"

namespace onnxruntime::spacemit {
namespace {

TEST(GraphPartitioningTest, SingleDeformConvWithImmutableWeightIsAnIndependentPartition) {
    using namespace ::spacemit::core::dtype;
    for (bool constant : { false, true }) {
        SpineGraphTestBuilder builder("deform");
        builder.AddInput("x", { 1, 3, 5, 6 }, kFloat16);
        builder.AddInput("offset", { 1, 18, 3, 4 }, kFloat16);
        if (constant) {
            builder.AddInitializer("w", { 5, 3, 3, 3 }, kFloat16);
        } else {
            builder.AddInput("w", { 5, 3, 3, 3 }, kFloat16);
        }
        builder.AddOutput("y", { 1, 5, 3, 4 }, kFloat16);
        builder.AddNode("conv", "DeformConv", { "x", "w", "offset" }, { "y" }).SetSinceVersion(22);
        const auto graph      = builder.Build();
        const auto partitions = [&](const SpineOpManager & manager) {
            return ::spacemit::framework::GraphPartitioning(
                *graph, [&](auto * node, const auto & current) { return manager.IsNodeSupported(node, current); });
        };
        EXPECT_EQ(partitions(SpineOpManager({}, {})).size(), constant ? 1u : 0u);
        EXPECT_TRUE(partitions(SpineOpManager({ "DeformConv" }, {})).empty());
    }
}

TEST(GraphPartitioningTest, ConvInfersOmittedKernelShapeFromDequantizedWeights) {
    using namespace ::spacemit::core::dtype;
    SpineGraphTestBuilder builder("conv_implicit_kernel");
    auto &                x = builder.AddInput("x", { 1, 1, 1, 4 }, kFloat32);
    builder.AddInitializer("codes", { 1, 1, 1, 2 }, kInt8);
    builder.AddInitializer("scale", {}, kFloat32);
    builder.AddTensor("weight", { 1, 1, 1, 2 }, kFloat32);
    builder.AddNode("decode", "DequantizeLinear", { "codes", "scale" }, { "weight" });
    auto & y = builder.AddOutput("y", { 1, 1, 1, 3 }, kFloat32);
    for (auto * tensor : { &x, &y }) {
        ONNX_NAMESPACE::TypeProto type;
        auto *                    declared = type.mutable_tensor_type();
        declared->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
        for (auto dim : tensor->Dim()) {
            declared->mutable_shape()->add_dim()->set_dim_value(dim);
        }
        tensor->SetDeclaredType(std::move(type));
    }
    auto &               conv  = builder.AddNode("conv", "Conv", { "x", "weight" }, { "y" });
    auto                 graph = builder.Build();
    const SpineOpManager manager({}, {});
    EXPECT_TRUE(manager.IsNodeSupported(&conv, *graph).first);
}

std::vector<std::vector<size_t>> Partition(::spacemit::framework::SpineGraph & graph,
                                           int                                 score,
                                           bool                                barrier            = false,
                                           bool                                prefer_whole_graph = true) {
    return ::spacemit::framework::GraphPartitioning(
        graph,
        [=](const ::spacemit::framework::SpineNode * node, const ::spacemit::framework::SpineGraph &) {
            return std::make_pair(!(barrier && node->Name() == "barrier"), int64_t(score));
        },
        prefer_whole_graph);
}

std::unique_ptr<::spacemit::framework::SpineGraph> SharedCacheGraph(bool barrier) {
    SpineGraphTestBuilder builder("shared_cache");
    builder.AddInput("positions", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("features", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("cache", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("state0", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("cache", "Sin", { "positions" }, { "cache" });
    builder.AddNode("start", "Relu", { "features" }, { "state0" });
    std::string previous = "state0";
    for (int i = 0; i < 18; ++i) {
        const auto next = "state" + std::to_string(i + 1);
        if (i == 17) {
            builder.AddOutput(next, { 2, 3 }, ::spacemit::core::dtype::kFloat32);
        } else {
            builder.AddTensor(next, { 2, 3 }, ::spacemit::core::dtype::kFloat32);
        }
        if (barrier && i == 9) {
            builder.AddTensor("blocked", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
            builder.AddNode("barrier", "Relu", { previous }, { "blocked" });
            previous = "blocked";
        }
        builder.AddNode("join" + std::to_string(i), "Add", { previous, "cache" }, { next });
        previous = next;
    }
    return builder.Build();
}

TEST(GraphPartitioningTest, UnionPoolAdmissionKeepsBackendPaddingExclusions) {
    using Kind = ::spacemit::backend::SpineImplBackendKind;
    SpineGraphTestBuilder builder("pool_union");
    builder.AddInput("x", { 1, 5, 7, 8 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("y", { 1, 5, 7, 8 }, ::spacemit::core::dtype::kFloat32);
    auto & node     = builder.AddNode("pool", "AveragePool", { "x" }, { "y" });
    node.OpDomain() = ::spacemit::framework::kMSInternalNHWCDomain;
    node.AddAttribute("kernel_shape", ::spacemit::core::SpineDims{ 3, 3 });
    node.AddAttribute("pads", ::spacemit::core::SpineDims{ 1, 1, 1, 1 });
    node.AddAttribute("count_include_pad", 0);
    for (auto * tensor : { node.InputPtr(0), node.OutputPtr(0) }) {
        ONNX_NAMESPACE::TypeProto type;
        auto *                    declared = type.mutable_tensor_type();
        declared->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
        for (const auto dim : tensor->Dim()) {
            declared->mutable_shape()->add_dim()->set_dim_value(dim);
        }
        tensor->SetDeclaredType(std::move(type));
    }
    auto           graph = builder.Build();
    SpineOpManager manager({}, {});
    EXPECT_TRUE(manager.IsNodeSupported(&node, *graph).first);
    EXPECT_NO_THROW(::spacemit::backend::CheckAndLegalizeGraph(Kind::kDefaultImpl, *graph));
    EXPECT_THROW(::spacemit::backend::CheckAndLegalizeGraph(Kind::kTileCompiler, *graph), std::exception);
}

TEST(GraphPartitioningTest, PluginRegistrationCannotClaimAnUnsupportedDomain) {
    class FullOperator final : public ::spacemit::plugin::SpineCustomOperator {
      public:
        void Compile(::spacemit::plugin::SpinePluginContext &) override {}

        void KernelDispatch(::spacemit::plugin::SpinePluginContext &) override {}
    };

    auto &            registry    = ::spacemit::framework::PluginRegistry::Instance();
    const std::string plugin_name = "isolated_plugin";
    auto              registrar   = registry.CreateRegistrar(plugin_name, "1");
    registrar->AddOperator<FullOperator>("Relu", "custom");
    EXPECT_EQ(registrar->Count(), 1U);

    // A registry entry alone cannot supply an executor for a custom domain.
    SpineGraphTestBuilder builder("plugin_admission");
    builder.AddInput("x", { 2 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("y", { 2 }, ::spacemit::core::dtype::kFloat32);
    auto & node                = builder.AddNode("custom_relu", "Relu", { "x" }, { "y" });
    node.OpDomain()            = "custom";
    auto                 graph = builder.Build();
    const SpineOpManager manager({}, {});
    EXPECT_FALSE(manager.IsNodeSupported(&node, *graph).first);
    registry.UnregisterPlugin(plugin_name);
}

TEST(GraphPartitioningTest, LstmCandidateFollowsDefaultSourceContractAndDisabledType) {
    constexpr auto        kF32 = ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder("lstm_admission");
    builder.AddInput("X", { 2, 1, 2 }, kF32);
    builder.AddInitializer("W", { 1, 4, 2 }, kF32);
    builder.AddInitializer("R", { 1, 4, 1 }, kF32);
    builder.AddOutput("Yc", { 1, 1, 1 }, kF32);
    auto & node = builder.AddNode("lstm", "LSTM", { "X", "W", "R" }, { "", "", "Yc" });
    node.SetSinceVersion(14);
    node.AddAttribute("hidden_size", 1);
    const auto           graph = builder.Build();
    const SpineOpManager manager({}, {});
    EXPECT_TRUE(manager.IsNodeSupported(&node, *graph).first);
    const SpineOpManager disabled({ "LSTM" }, {});
    EXPECT_FALSE(disabled.IsNodeSupported(&node, *graph).first);
    node.AddAttribute("direction", std::string("reverse"));
    EXPECT_FALSE(manager.IsNodeSupported(&node, *graph).first);
}

TEST(GraphPartitioningTest, LstmRejectsScaleThatCanOverflowMaterializedFp32Weights) {
    constexpr auto       f32 = ::spacemit::core::dtype::kFloat32;
    constexpr auto       i8  = ::spacemit::core::dtype::kInt8;
    const SpineOpManager manager({}, {});
    for (bool overflow : { false, true }) {
        SpineGraphTestBuilder builder("dynamic_lstm_encoding");
        builder.AddInput("X", { 2, 1, 1 }, f32);
        builder.AddInitializer("W", { 1, 1, 4 }, i8);
        builder.AddInitializer("R", { 1, 1, 4 }, i8);
        builder.AddInitializer("Ws", { 1 }, f32);
        builder.AddInitializer("Wz", { 1 }, i8);
        builder.AddInitializer("Rs", { 1 }, f32);
        builder.AddInitializer("Rz", { 1 }, i8);
        builder.AddOutput("Y", { 2, 1, 1, 1 }, f32);
        auto & node     = builder.AddNode("dq_lstm", "DynamicQuantizeLSTM",
                                          { "X", "W", "R", "", "", "", "", "", "Ws", "Wz", "Rs", "Rz" }, { "Y" });
        node.OpDomain() = ::spacemit::framework::kMSDomain;
        node.SetSinceVersion(1);
        node.AddAttribute("hidden_size", 1);
        auto       graph  = builder.Build();
        const auto attach = [&](const char * name, bool is_float, float value) {
            auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
            data->set_name(name);
            data->add_dims(1);
            if (is_float) {
                data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
                data->add_float_data(value);
            } else {
                data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT8);
                data->add_int32_data(0);
            }
            graph->AddInitializerData(std::move(data), true);
        };
        attach("Ws", true, overflow ? 1e38f : 0.125f);
        attach("Wz", false, 0);
        attach("Rs", true, 0.125f);
        attach("Rz", false, 0);
        EXPECT_EQ(manager.IsNodeSupported(&node, *graph).first, !overflow);
    }
}

TEST(GraphPartitioningTest, FullySupportedSharedCacheRemainsOneRegion) {
    const auto graph   = SharedCacheGraph(false);
    const auto regions = Partition(*graph, 10);
    ASSERT_EQ(regions.size(), 1U);
    EXPECT_EQ(regions.front().size(), graph->GetSpineNodes().size());
    EXPECT_EQ(std::set<size_t>(regions.front().begin(), regions.front().end()).size(), regions.front().size());
}

TEST(GraphPartitioningTest, RuntimePartitioningRetainsFanoutHeuristic) {
    const auto graph = SharedCacheGraph(false);
    EXPECT_EQ(Partition(*graph, 10, false, false).size(), 2U);
}

TEST(GraphPartitioningTest, UnsupportedBarrierKeepsPartialRegions) {
    const auto graph   = SharedCacheGraph(true);
    const auto regions = Partition(*graph, 10, true);
    ASSERT_GT(regions.size(), 1U);
    size_t claimed = 0;
    for (const auto & region : regions) {
        for (auto index : region) {
            EXPECT_NE(graph->GetSpineNode(index)->Name(), "barrier");
            ++claimed;
        }
    }
    EXPECT_EQ(claimed + 1, graph->GetSpineNodes().size());
}

TEST(GraphPartitioningTest, UncheckedConstantBranchIsNotClaimed) {
    SpineGraphTestBuilder builder("unchecked_constant");
    builder.AddInput("x", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("supported", "Relu", { "x" }, { "y" });
    builder.AddInitializer("constant", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("constant_result", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("barrier", "Relu", { "constant" }, { "constant_result" });
    const auto graph   = builder.Build();
    const auto regions = Partition(*graph, 10, true);
    ASSERT_EQ(regions.size(), 1U);
    ASSERT_EQ(regions.front().size(), 1U);
    EXPECT_EQ(graph->GetSpineNode(regions.front().front())->Name(), "supported");
    const auto supported_regions = Partition(*graph, 10);
    ASSERT_EQ(supported_regions.size(), 1U);
    EXPECT_EQ(supported_regions.front().size(), 2U);
}

TEST(GraphPartitioningTest, ConstantOnlyGraphRemainsUnselected) {
    SpineGraphTestBuilder builder("constant_only");
    builder.AddInitializer("x", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("constant_op", "Relu", { "x" }, { "y" });
    EXPECT_TRUE(Partition(*builder.Build(), 10).empty());
}

TEST(GraphPartitioningTest, UnsupportedConstantPredecessorStaysOnOrt) {
    SpineGraphTestBuilder builder("constant_predecessor");
    builder.AddInput("x", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("condition", { 1 }, ::spacemit::core::dtype::kInt32);
    builder.AddTensor("branch", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("barrier", "If", { "condition" }, { "branch" });
    builder.AddNode("supported", "Add", { "x", "branch" }, { "y" });
    const auto graph = builder.Build();
    for (const bool whole : { false, true }) {
        const auto regions = Partition(*graph, 10, true, whole);
        ASSERT_EQ(regions.size(), 1U);
        ASSERT_EQ(regions.front().size(), 1U);
        EXPECT_EQ(graph->GetSpineNode(regions.front().front())->Name(), "supported");
    }
}

TEST(GraphPartitioningTest, WholeGraphAggregatesDisconnectedSupportedScores) {
    SpineGraphTestBuilder builder("disconnected");
    for (const auto suffix : { "0", "1" }) {
        const std::string input  = std::string("x") + suffix;
        const std::string output = std::string("y") + suffix;
        builder.AddInput(input, { 2, 3 }, ::spacemit::core::dtype::kFloat32);
        builder.AddOutput(output, { 2, 3 }, ::spacemit::core::dtype::kFloat32);
        builder.AddNode(std::string("branch") + suffix, "Relu", { input }, { output });
    }
    const auto graph   = builder.Build();
    const auto regions = Partition(*graph, 5);
    ASSERT_EQ(regions.size(), 1U);
    EXPECT_EQ(regions.front().size(), 2U);
    EXPECT_TRUE(Partition(*graph, 5, false, false).empty());
}

TEST(GraphPartitioningTest, LowScoreGraphRetainsAdmissionThreshold) {
    SpineGraphTestBuilder builder("low_score");
    builder.AddInput("x", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("small", "Relu", { "x" }, { "y" });
    EXPECT_TRUE(Partition(*builder.Build(), 1).empty());
}

void ExpectAcyclicPartitions(const ::spacemit::framework::SpineGraph & graph,
                             const std::vector<std::vector<size_t>> &  regions) {
    // Verify strict quotient-graph acyclicity across returned partitions.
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
            if (color[v] == 1) {
                return true;
            }
            if (color[v] == 0 && has_cycle(v)) {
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

TEST(GraphPartitioningTest, AttachedConstantsExposeCrossPartitionExits) {
    constexpr auto f32 = ::spacemit::core::dtype::kFloat32;
    for (bool reverse : { false, true }) {
        for (bool low_score : { false, true }) {
            SCOPED_TRACE(::testing::Message() << reverse << "/" << low_score);
            SpineGraphTestBuilder builder("crossed_constant_exits");
            builder.AddInitializer("x", { 2, 2 }, f32);
            builder.AddInitializer("y", { 2, 2 }, f32);
            for (auto name : { "c1", "c2", "u", "v" }) {
                builder.AddTensor(name, { 2, 2 }, f32);
            }
            builder.AddOutput("a", { 2, 2 }, f32);
            builder.AddOutput("b", { 2, 2 }, f32);
            for (bool first : { reverse, !reverse }) {
                if (first) {
                    builder.AddNode("C1", "Relu", { "x" }, { "c1" });
                    builder.AddNode("U", "Sin", { "c1" }, { "u" });
                } else {
                    builder.AddNode("C2", "Relu", { "y" }, { "c2" });
                    builder.AddNode("V", "Sin", { "c2" }, { "v" });
                }
            }
            if (low_score) {
                // This singleton loses ownership before attaching either constant.
                builder.AddTensor("l", { 2, 2 }, f32);
                builder.AddTensor("w", { 2, 2 }, f32);
                builder.AddNode("L", "Relu", { "u" }, { "l" });
                builder.AddNode("W", "Sin", { "l" }, { "w" });
            }
            builder.AddNode("A", "MatMul", { "c1", "v" }, { "a" });
            builder.AddNode("B", "MatMul", { "c2", low_score ? "w" : "u" }, { "b" });
            auto                 graph = builder.Build();
            const SpineOpManager manager({}, { "U", "V", "W" });
            auto                 parts = ::spacemit::framework::GraphPartitioning(
                *graph, [&](auto * node, const auto & current) { return manager.IsNodeSupported(node, current); });
            // Claiming both constants would close A -> U -> B -> V -> A.
            ASSERT_EQ(parts.size(), 2u);
            ASSERT_EQ(parts[0].size(), 2u);
            ASSERT_EQ(parts[1].size(), 1u);
            const auto & head = graph->GetSpineNode(parts[0].back())->Name();
            ASSERT_TRUE(head == "A" || head == "B");
            EXPECT_EQ(graph->GetSpineNode(parts[0].front())->Name(), head == "A" ? "C1" : "C2");
            EXPECT_EQ(graph->GetSpineNode(parts[1].front())->Name(), head == "A" ? "B" : "A");
            ExpectAcyclicPartitions(*graph, parts);
        }
    }
}

enum class ShapeSharing { kVector, kTensor, kAncestor, kNestedReshape, kLimitedRange };

// The second Gather needs one more level of recursion. Only the shorter
// path can reach the declared extents at the dimension tracing limit.
void AddShapeSelections(SpineGraphTestBuilder & builder, int depth, int64_t extent, ShapeSharing sharing) {
    using namespace ::spacemit::core::dtype;
    builder.AddInput("x", { 2, extent, -1 }, kFloat32);
    std::string last = "x";
    if (sharing == ShapeSharing::kNestedReshape) {
        builder.AddInitializer("dims", { 3 }, kInt64);
        builder.AddTensor("view", { -1, -1, -1 }, kFloat32);
        builder.AddNode("view", "Reshape", { last, "dims" }, { "view" });
        last = "view";
    }
    for (int i = 0; i < depth; ++i) {
        const auto name = "relu" + std::to_string(i);
        builder.AddTensor(name, { -1, -1, -1 }, kFloat32);
        builder.AddNode(name, "Relu", { last }, { name });
        last = name;
    }
    builder.AddInitializer("i", { 1 }, kInt64);
    builder.AddInitializer("j", { 1 }, kInt64);
    const bool first_axis_only = sharing == ShapeSharing::kLimitedRange;
    builder.AddTensor("shape", { first_axis_only ? 1 : 3 }, kInt64);
    auto & shape = builder.AddNode("shape", "Shape", { last }, { "shape" });
    if (first_axis_only) {
        shape.AddAttribute("end", 1);
    }
    builder.AddTensor("a", { 1 }, kInt64);
    builder.AddNode("first", "Gather", { "shape", "i" }, { "a" });
    const bool separate = sharing != ShapeSharing::kVector;
    if (sharing == ShapeSharing::kAncestor) {
        // Sibling producers share the same upstream value but neither
        // their Shape outputs nor their immediate input tensors coincide.
        builder.AddTensor("sibling", { -1, -1, -1 }, kFloat32);
        builder.AddNode("sibling", "Relu", { "relu" + std::to_string(depth - 2) }, { "sibling" });
        last = "sibling";
    }
    if (separate) {
        builder.AddTensor("other", { 3 }, kInt64);
        builder.AddNode("other", "Shape", { last }, { "other" });
    }
    builder.AddTensor("copy", { 3 }, kInt64);
    builder.AddNode("copy", "Identity", { separate ? "other" : "shape" }, { "copy" });
    builder.AddTensor("b", { 1 }, kInt64);
    builder.AddNode("second", "Gather", { "copy", "j" }, { "b" });
}

void SetInt64Vector(::spacemit::framework::SpineGraph & graph, const char * name, const SpineDims & values) {
    auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
    data->set_name(name);
    data->set_data_type(ONNX_NAMESPACE::TensorProto::INT64);
    data->add_dims(values.size());
    for (auto value : values) {
        data->add_int64_data(value);
    }
    graph.AddInitializerData(std::move(data), true);
}

TEST(GraphPartitioningTest, SliceReusesOnlyAxesVisibleInsideThePartition) {
    using namespace ::spacemit::core::dtype;
    const auto check = [](ShapeSharing sharing, bool cut) {
        SCOPED_TRACE(::testing::PrintToString(sharing));
        SCOPED_TRACE(cut);
        const bool            first_axis_only = sharing == ShapeSharing::kLimitedRange;
        SpineGraphTestBuilder builder("shared_slice_bounds");
        // The nested Reshape reads its target at depth 16 on the shorter
        // path. A plain chain instead reaches the dimension limit of 24.
        const bool            nested = sharing == ShapeSharing::kNestedReshape;
        AddShapeSelections(builder, nested ? 13 : 23, 6, sharing);
        builder.AddInput("data", { 8 }, kFloat32);
        builder.AddOutput("y", { -1 }, kFloat32);
        auto & slice = builder.AddNode("slice", "Slice", { "data", "a", "b" }, { "y" });
        slice.SetSinceVersion(13);
        // Force revalidation on an induced graph even without cutting relu0.
        builder.AddOutput("unused", { 8 }, kFloat32);
        builder.AddNode("barrier", "Relu", { "data" }, { "unused" });
        auto graph = builder.Build();
        SetInt64Vector(*graph, "i", { 0 });
        SetInt64Vector(*graph, "j", { 1 });
        if (nested) {
            SetInt64Vector(*graph, "dims", { 2, 6, -1 });
        }
        std::vector<std::string> disabled{ "barrier" };
        if (cut) {
            disabled.push_back("relu0");
        }
        const SpineOpManager manager({}, disabled);
        EXPECT_EQ(manager.IsNodeSupported(&slice, *graph).first, !first_axis_only);
        bool       rechecked = false;
        const auto parts     = ::spacemit::framework::GraphPartitioning(*graph, [&](auto * node, const auto & current) {
            const auto result = manager.IsNodeSupported(node, current);
            if (&current != graph.get() && node->Name() == "slice") {
                rechecked = true;
                EXPECT_EQ(result.first, !cut);
            }
            return result;
        });
        EXPECT_EQ(rechecked, !first_axis_only);
        const bool claimed = std::any_of(parts.begin(), parts.end(), [&](const auto & part) {
            return std::find(part.begin(), part.end(), slice.Index()) != part.end();
        });
        EXPECT_EQ(claimed, !cut && !first_axis_only);
    };
    check(ShapeSharing::kVector, false);
    check(ShapeSharing::kTensor, false);
    check(ShapeSharing::kAncestor, false);
    check(ShapeSharing::kNestedReshape, false);
    check(ShapeSharing::kLimitedRange, false);  // Shape(end=1) gives no evidence about axis 1.
    check(ShapeSharing::kVector, true);         // The subgraph loses the original input extent.
}

TEST(GraphPartitioningTest, DeferredZeroCannotAdmitAnInvalidReshape) {
    using namespace ::spacemit::core::dtype;
    for (bool allowzero : { false, true }) {
        SCOPED_TRACE(allowzero);
        SpineGraphTestBuilder builder("shared_reshape_target");
        // Concat consumes one extra level compared with the Slice case.
        AddShapeSelections(builder, 22, 0, ShapeSharing::kTensor);
        builder.AddInput("data", { -1 }, kFloat32);
        std::vector<std::string> inputs{ "a", "b" };
        if (allowzero) {
            builder.AddInitializer("infer", { 1 }, kInt64);
            inputs.push_back("infer");
        }
        builder.AddTensor("target", { static_cast<int64_t>(inputs.size()) }, kInt64);
        builder.AddNode("concat", "Concat", inputs, { "target" }).AddAttribute("axis", 0);
        builder.AddOutput("y", SpineDims(inputs.size(), -1), kFloat32);
        auto & reshape = builder.AddNode("reshape", "Reshape", { "data", "target" }, { "y" });
        reshape.AddAttribute("allowzero", static_cast<int>(allowzero));
        auto graph = builder.Build();
        SetInt64Vector(*graph, "i", { 0 });
        SetInt64Vector(*graph, "j", { 1 });
        if (allowzero) {
            SetInt64Vector(*graph, "infer", { -1 });
        }
        // [2,0] cannot copy an absent input axis. A literal zero conflicts with -1.
        const SpineOpManager manager({}, {});
        EXPECT_FALSE(manager.IsNodeSupported(&reshape, *graph).first);
        const auto parts = ::spacemit::framework::GraphPartitioning(
            *graph, [&](auto * node, const auto & current) { return manager.IsNodeSupported(node, current); });
        for (const auto & part : parts) {
            EXPECT_EQ(std::count(part.begin(), part.end(), reshape.Index()), 0);
        }
    }
}

TEST(GraphPartitioningTest, ExternalShapeIsReleasedOnlyWithoutInternalConsumers) {
    using namespace ::spacemit::core::dtype;
    for (bool internal : { false, true }) {
        SpineGraphTestBuilder builder("shape_exit");
        builder.AddInput("x", { 2, 2 }, kFloat32);
        builder.AddTensor("a", { 2, 2 }, kFloat32);
        builder.AddTensor("shape", { 2 }, kInt64);
        builder.AddOutput("y", { 2 }, kInt64);
        builder.AddNode("producer", "Relu", { "x" }, { "a" });
        auto & shape = builder.AddNode("shape", "Shape", { "a" }, { "shape" });
        builder.AddNode("barrier", "Identity", { "shape" }, { "y" });
        if (internal) {
            builder.AddOutput("z", { 2 }, kInt64);
            builder.AddNode("inside", "Identity", { "shape" }, { "z" });
        }
        auto       graph = builder.Build();
        const auto parts = Partition(*graph, 10, true, false);
        ASSERT_EQ(parts.size(), 1u);
        EXPECT_EQ(std::count(parts[0].begin(), parts[0].end(), shape.Index()), internal ? 1 : 0);
    }
}

TEST(GraphPartitioningTest, DeepGraphAndSharedMaskMergeAcyclicallyWithoutFalseDrops) {
    constexpr auto f32 = ::spacemit::core::dtype::kFloat32;

    // 1. Deep chain (>32 hops) with an earlier side branch must not suffer a
    //    depth-cutoff false rejection during merging.
    {
        SpineGraphTestBuilder builder("deep_side_branch");
        builder.AddInput("x", { 2, 3 }, f32);
        builder.AddInput("side", { 2, 3 }, f32);
        builder.AddTensor("a0", { 2, 3 }, f32);
        builder.AddNode("entry", "Relu", { "x" }, { "a0" });
        builder.AddOutput("side_out", { 2, 3 }, f32);
        builder.AddNode("side_branch", "Relu", { "a0" }, { "side_out" });
        std::string prev = "a0";
        for (int i = 0; i < 40; ++i) {
            const auto next = "h" + std::to_string(i);
            builder.AddTensor(next, { 2, 3 }, f32);
            builder.AddNode("step" + std::to_string(i), "Relu", { prev }, { next });
            prev = next;
        }
        builder.AddOutput("y", { 2, 3 }, f32);
        builder.AddNode("join", "Add", { prev, "side" }, { "y" });
        auto       graph   = builder.Build();
        const auto regions = ::spacemit::framework::GraphPartitioning(
            *graph,
            [](const ::spacemit::framework::SpineNode * node, const ::spacemit::framework::SpineGraph &) {
                const bool heavy = node->Name() == "entry";
                return std::make_pair(node->Name() != "side_branch", int64_t(heavy ? 10 : 1));
            },
            /*prefer_whole_graph=*/false);
        ASSERT_EQ(regions.size(), 1U);
        EXPECT_EQ(regions.front().size(), graph->GetSpineNodes().size() - 1);
    }

    // 2. A low-fanout shared mask blocked by an unsupported barrier must not
    //    prevent the downstream Add+Softmax from merging with its main producer.
    {
        SpineGraphTestBuilder builder("shared_mask_subset_merge");
        builder.AddInput("x", { 2, 3 }, f32);
        builder.AddInput("m_in", { 2, 3 }, f32);
        builder.AddTensor("mask", { 2, 3 }, f32);
        builder.AddTensor("b_out", { 2, 3 }, f32);
        builder.AddTensor("h0", { 2, 3 }, f32);
        builder.AddTensor("h1", { 2, 3 }, f32);
        builder.AddTensor("h2", { 2, 3 }, f32);
        builder.AddOutput("y", { 2, 3 }, f32);
        builder.AddNode("mask_op", "Relu", { "m_in" }, { "mask" });
        builder.AddNode("barrier", "Relu", { "mask" }, { "b_out" });
        builder.AddNode("layer0", "Add", { "x", "b_out" }, { "h0" });
        builder.AddNode("qk", "MatMul", { "h0", "h0" }, { "h1" });
        builder.AddNode("add_mask", "Add", { "h1", "mask" }, { "h2" });
        builder.AddNode("sm", "Softmax", { "h2" }, { "y" });
        auto       graph   = builder.Build();
        const auto regions = ::spacemit::framework::GraphPartitioning(
            *graph,
            [](const ::spacemit::framework::SpineNode * node, const ::spacemit::framework::SpineGraph &) {
                const bool supported = node->Name() != "barrier";
                const int  score     = (node->Name() == "qk" || node->Name() == "mask_op") ? 10 : 1;
                return std::make_pair(supported, int64_t(score));
            },
            /*prefer_whole_graph=*/false);
        // mask_op stays separate because of mask_op -> barrier -> layer0 -> qk -> add_mask,
        // while layer0, qk, add_mask, and sm all merge cleanly into one acyclic partition.
        ASSERT_EQ(regions.size(), 2U);
        std::set<std::string> claimed;
        for (const auto & region : regions) {
            for (auto idx : region) {
                claimed.insert(graph->GetSpineNode(idx)->Name());
            }
        }
        EXPECT_TRUE(claimed.count("add_mask"));
        EXPECT_TRUE(claimed.count("sm"));
        EXPECT_FALSE(claimed.count("barrier"));
    }

    // 3. A constant-only predecessor shared across two partitions P_early -> P_late
    //    must never attach to P_late and create a quotient cycle P_late -> P_early.
    {
        SpineGraphTestBuilder builder("shared_constant_acyclic");
        builder.AddInput("x", { 2, 3 }, f32);
        builder.AddInput("z", { 2, 3 }, f32);
        builder.AddInitializer("c_in", { 2, 3 }, f32);
        builder.AddTensor("c_out", { 2, 3 }, f32);
        builder.AddTensor("a0", { 2, 3 }, f32);
        builder.AddTensor("b0", { 2, 3 }, f32);
        builder.AddTensor("b1", { 2, 3 }, f32);
        builder.AddOutput("y", { 2, 3 }, f32);
        builder.AddNode("const_node", "Relu", { "c_in" }, { "c_out" });
        builder.AddNode("early_root", "Relu", { "z" }, { "a0" });
        builder.AddNode("mid_barrier", "Relu", { "x" }, { "b0" });
        builder.AddNode("mid_use", "Add", { "b0", "c_out" }, { "b1" });
        builder.AddNode("late_join", "Add", { "a0", "b1" }, { "y" });
        // Also consume c_out directly in early_root's merged late_join partition.
        builder.AddOutput("y2", { 2, 3 }, f32);
        builder.AddNode("late_use", "Add", { "y", "c_out" }, { "y2" });
        auto       graph   = builder.Build();
        const auto regions = ::spacemit::framework::GraphPartitioning(
            *graph,
            [](const ::spacemit::framework::SpineNode * node, const ::spacemit::framework::SpineGraph &) {
                const bool supported = node->Name() != "mid_barrier";
                const int  score     = (node->Name() == "mid_use" || node->Name() == "early_root") ? 10 : 1;
                return std::make_pair(supported, int64_t(score));
            },
            /*prefer_whole_graph=*/false);
        ExpectAcyclicPartitions(*graph, regions);
    }

    // 4. An upstream partition feeding an unsupported CPU barrier must not
    //    swallow a non-CPU-ancestor branch that reconverges with the CPU
    //    barrier's output (keeping downstream attention blocks intact).
    {
        SpineGraphTestBuilder builder("cpu_reconvergence_preserves_chain");
        builder.AddInput("x", { 2, 3 }, f32);
        builder.AddInput("m", { 2, 3 }, f32);
        builder.AddTensor("m_prep", { 2, 3 }, f32);
        builder.AddTensor("cpu_out", { 2, 3 }, f32);
        builder.AddTensor("local_m", { 2, 3 }, f32);
        builder.AddTensor("e0", { 2, 3 }, f32);
        builder.AddTensor("l0_add", { 2, 3 }, f32);
        builder.AddTensor("l1_qk", { 2, 3 }, f32);
        builder.AddTensor("l1_add", { 2, 3 }, f32);
        builder.AddOutput("y", { 2, 3 }, f32);

        builder.AddNode("mask_prep", "Relu", { "m" }, { "m_prep" });
        builder.AddNode("cpu_not", "Relu", { "m_prep" }, { "cpu_out" });
        builder.AddNode("local_mask", "Relu", { "cpu_out" }, { "local_m" });
        builder.AddNode("emb", "Relu", { "x" }, { "e0" });
        builder.AddNode("l0_add_node", "Add", { "e0", "m_prep" }, { "l0_add" });
        builder.AddNode("l1_qk_node", "Relu", { "l0_add" }, { "l1_qk" });
        builder.AddNode("l1_add_node", "Add", { "l1_qk", "local_m" }, { "l1_add" });
        builder.AddNode("l1_sm_node", "Relu", { "l1_add" }, { "y" });

        auto       graph   = builder.Build();
        const auto regions = ::spacemit::framework::GraphPartitioning(
            *graph,
            [](const ::spacemit::framework::SpineNode * node, const ::spacemit::framework::SpineGraph &) {
                const bool supported = node->Name() != "cpu_not";
                const int  score     = (node->Name() == "mask_prep" || node->Name() == "emb") ? 10 : 1;
                return std::make_pair(supported, int64_t(score));
            },
            /*prefer_whole_graph=*/false);
        // mask_prep runs alone before cpu_not; emb, l0_add, l1_qk, l1_add, l1_sm
        // must all land in the SAME downstream partition.
        ASSERT_EQ(regions.size(), 2U);
        std::map<std::string, size_t> part_of;
        for (size_t p = 0; p < regions.size(); ++p) {
            for (auto idx : regions[p]) {
                part_of[graph->GetSpineNode(idx)->Name()] = p;
            }
        }
        EXPECT_NE(part_of.at("mask_prep"), part_of.at("emb"));
        EXPECT_EQ(part_of.at("emb"), part_of.at("l0_add_node"));
        EXPECT_EQ(part_of.at("emb"), part_of.at("l1_qk_node"));
        EXPECT_EQ(part_of.at("emb"), part_of.at("l1_add_node"));
        EXPECT_EQ(part_of.at("emb"), part_of.at("l1_sm_node"));
    }
}

TEST(GraphPartitioningTest, ConstantInputsRespectLastOwnerAndCpuBoundaries) {
    constexpr auto        f32 = ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder("constant_owners");
    builder.AddInput("x", { 2 }, f32);
    builder.AddInitializer("c", { 2 }, f32);
    for (auto name : { "first", "second", "constant", "cpu" }) {
        builder.AddTensor(name, { 2 }, f32);
    }
    builder.AddOutput("other", { 2 }, f32);
    builder.AddNode("constant", "Relu", { "c" }, { "constant" });
    builder.AddNode("first", "Add", { "x", "constant" }, { "first" });
    builder.AddNode("second", "Add", { "x", "constant" }, { "second" });
    builder.AddNode("cpu", "Add", { "first", "second" }, { "cpu" });
    builder.AddNode("other", "Add", { "cpu", "constant" }, { "other" });
    auto       graph = builder.Build();
    const auto parts = ::spacemit::framework::GraphPartitioning(
        *graph, [](const auto * node, const auto &) { return std::make_pair(node->Name() != "cpu", int64_t{ 10 }); });
    // Graph inputs have no producer. A CPU producer must still force a new partition.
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

TEST(GraphPartitioningTest, SplitPartitionExcludesNodesWhoseNeighborDependencyWasSevered) {
    constexpr auto        f32 = ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder("severed_neighbor_dependency");
    builder.AddInput("x", { 2, 3 }, f32);
    builder.AddInput("rhs", { 3, 3 }, f32);
    builder.AddInitializer("w_src", { 2, 3 }, f32);
    builder.AddTensor("w", { 2, 3 }, f32);
    builder.AddTensor("cpu_out", { 2, 3 }, f32);
    builder.AddTensor("mid", { 2, 3 }, f32);
    builder.AddOutput("y_broken", { 2, 3 }, f32);
    builder.AddOutput("y_keep", { 2, 3 }, f32);
    builder.AddOutput("y_stable", { 2, 3 }, f32);

    // prod -> barrier (CPU) -> mid -> {needs_prod(w), keep_heavy} with direct edge prod -> needs_prod.
    // Because barrier sits between prod and mid, prod cannot merge with needs_prod;
    // in the downstream induced subgraph, w has no producer so needs_prod must be excluded.
    builder.AddNode("prod", "Relu", { "w_src" }, { "w" });
    builder.AddNode("barrier", "Relu", { "w" }, { "cpu_out" });
    builder.AddNode("mid_op", "Add", { "x", "cpu_out" }, { "mid" });
    builder.AddNode("needs_prod", "Add", { "mid", "w" }, { "y_broken" });
    builder.AddNode("keep_heavy", "MatMul", { "mid", "rhs" }, { "y_keep" });
    builder.AddNode("stable", "MatMul", { "x", "rhs" }, { "y_stable" });

    auto                       graph = builder.Build();
    std::map<std::string, int> original_calls, subgraph_calls;
    const auto                 regions = ::spacemit::framework::GraphPartitioning(
        *graph,
        [&](const ::spacemit::framework::SpineNode * node, const ::spacemit::framework::SpineGraph & current) {
            ++(&current == graph.get() ? original_calls : subgraph_calls)[node->Name()];
            if (node->Name() == "barrier") {
                return std::make_pair(false, int64_t{ 0 });
            }
            if (node->Name() == "needs_prod") {
                const auto * prod = node->Input(1).GetProducer().GetNode();
                return prod && prod->Name() == "prod" ? std::make_pair(true, int64_t{ 10 }) :
                                                                        std::make_pair(false, int64_t{ 0 });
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
    EXPECT_EQ(original_calls.at("stable"), 1);
    EXPECT_EQ(subgraph_calls.at("stable"), 1);
    EXPECT_EQ(subgraph_calls.at("keep_heavy"), 2);
    EXPECT_TRUE(claimed.count("mid_op"));
    EXPECT_TRUE(claimed.count("keep_heavy"));
    EXPECT_FALSE(claimed.count("needs_prod"));
    EXPECT_FALSE(claimed.count("barrier"));

    // The callback can change on the next capability query, even for the same graph.
    const auto disabled = ::spacemit::framework::GraphPartitioning(*graph, [](const auto * node, const auto &) {
        return std::make_pair(node->Name() != "stable", int64_t{ 10 });
    });
    for (const auto & region : disabled) {
        for (auto id : region) {
            EXPECT_NE(graph->GetSpineNode(id)->Name(), "stable");
        }
    }
}
}  // namespace
}  // namespace onnxruntime::spacemit
