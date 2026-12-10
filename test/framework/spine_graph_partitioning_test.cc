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
    EXPECT_THROW(::spacemit::backend::CheckAndLegalizeGraph(Kind::kDefaultLegacyImpl, *graph), std::exception);
}

TEST(GraphPartitioningTest, FullOperatorPluginKeepsCompileAdmissionWhenItsNameMatchesABuiltin) {
    class FullOperator final : public ::spacemit::plugin::SpineCustomOperator {
      public:
        void Compile(::spacemit::plugin::SpinePluginContext &) override {}

        void KernelDispatch(::spacemit::plugin::SpinePluginContext &) override {}
    };

    auto &            registry    = ::spacemit::framework::PluginRegistry::Instance();
    const std::string plugin_name = "compile_union_plugin";

    struct Cleanup {
        ::spacemit::framework::PluginRegistry & registry;
        const std::string &                     name;

        ~Cleanup() { registry.UnregisterPlugin(name); }
    } cleanup{ registry, plugin_name };

    auto registrar = registry.CreateRegistrar(plugin_name, "1");
    for (const auto * domain : { "review.plugin", "" }) {
        SCOPED_TRACE(domain);
        SpineGraphTestBuilder builder("plugin_union");
        builder.AddInput("x", { 1, 4, 2, 2 }, ::spacemit::core::dtype::kFloat32);
        builder.AddOutput("y", { 1, 1, 4, 4 }, ::spacemit::core::dtype::kFloat32);
        auto & node      = builder.AddNode("plugin_depth_to_space", "DepthToSpace", { "x" }, { "y" });
        node.OpDomain()  = domain;
        auto       graph = builder.Build();
        const auto kind  = ::spacemit::backend::SpineImplBackendKind::kDefaultLegacyImpl;
        EXPECT_THROW(::spacemit::backend::CheckAndLegalizeGraph(kind, *graph), std::exception);
        registrar->AddOperator<FullOperator>("DepthToSpace", domain);
        EXPECT_NO_THROW(::spacemit::backend::CheckAndLegalizeGraph(kind, *graph));
    }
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
}  // namespace
}  // namespace onnxruntime::spacemit
