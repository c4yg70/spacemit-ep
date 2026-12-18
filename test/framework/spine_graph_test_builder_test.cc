// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spine_graph_test_builder.h"
#include "spine_model_test_builder.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <string>
#include <vector>

#include "framework/spine_graph.h"

namespace onnxruntime {
namespace spacemit {

// Test: a 12-node fork/join graph returns all 12 node indices from
// GetSpineNodesInTopologicalOrder().
TEST(SpineGraphTestBuilderTest, TwelveNodeForkJoin) {
    SpineGraphTestBuilder builder("test_fork_join");

    // Inputs
    builder.AddInput("x", { 1, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("y", { 1, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("w", { 32, 32 }, ::spacemit::core::dtype::kFloat32);

    // Intermediate tensors
    builder.AddTensor("t0", { 1, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("t1", { 1, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("t2", { 1, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("t3", { 1, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("t4", { 1, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("t5", { 1, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("t6", { 1, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("t7", { 1, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("t8", { 1, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("t9", { 1, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("t10", { 1, 32 }, ::spacemit::core::dtype::kFloat32);

    // Output
    builder.AddOutput("out", { 1, 32 }, ::spacemit::core::dtype::kFloat32);

    // Nodes (12 total)
    builder.AddNode("N0", "Add", { "x", "y" }, { "t0" });
    builder.AddNode("N1", "Relu", { "t0" }, { "t1" });
    builder.AddNode("N2", "MatMul", { "t1", "w" }, { "t2" });
    builder.AddNode("N3", "Add", { "t2", "y" }, { "t3" });
    builder.AddNode("N4", "Relu", { "t3" }, { "t4" });
    builder.AddNode("N5", "Mul", { "t4", "t0" }, { "t5" });
    builder.AddNode("N6", "Add", { "t5", "t1" }, { "t6" });
    builder.AddNode("N7", "Relu", { "t6" }, { "t7" });
    builder.AddNode("N8", "Mul", { "t7", "y" }, { "t8" });
    builder.AddNode("N9", "Add", { "t8", "t2" }, { "t9" });
    builder.AddNode("N10", "Relu", { "t9" }, { "t10" });
    builder.AddNode("N11", "Add", { "t10", "t4" }, { "out" });

    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);

    auto topo = graph->GetSpineNodesInTopologicalOrder();
    EXPECT_EQ(topo.size(), 12u);

    // Every node should be present exactly once.
    std::set<size_t> seen;
    for (size_t idx : topo) {
        EXPECT_TRUE(seen.insert(idx).second) << "Duplicate node index " << idx;
    }
    EXPECT_EQ(seen.size(), 12u);
}

// Test: every Tensor producer/consumer endpoint points to a node owned by the
// built graph.
TEST(SpineGraphTestBuilderTest, ProducerConsumerEndpoints) {
    SpineGraphTestBuilder builder("test_pc");

    builder.AddInput("a", { 1, 8 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("b", { 1, 8 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("c", { 1, 8 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("d", { 1, 8 }, ::spacemit::core::dtype::kFloat32);

    builder.AddNode("N0", "Add", { "a", "b" }, { "c" });
    builder.AddNode("N1", "Relu", { "c" }, { "d" });

    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);

    // Verify producer of c is N0.
    auto * tensor_c = graph->GetSpineTensor("c");
    ASSERT_NE(tensor_c, nullptr);
    auto & producer_c = tensor_c->GetProducer();
    ASSERT_TRUE(producer_c.Exists());
    EXPECT_EQ(producer_c.GetNode()->Name(), "N0");
    EXPECT_EQ(producer_c.GetIndex(), 0u);
    EXPECT_TRUE(producer_c.IsOutput());

    // Verify consumer of a is N0.
    auto * tensor_a = graph->GetSpineTensor("a");
    ASSERT_NE(tensor_a, nullptr);
    auto & consumers_a = tensor_a->GetConsumers();
    ASSERT_EQ(consumers_a.size(), 1u);
    EXPECT_EQ(consumers_a[0].GetNode()->Name(), "N0");
    EXPECT_EQ(consumers_a[0].GetIndex(), 0u);
    EXPECT_FALSE(consumers_a[0].IsOutput());

    // Verify producer of d is N1.
    auto * tensor_d = graph->GetSpineTensor("d");
    ASSERT_NE(tensor_d, nullptr);
    auto & producer_d = tensor_d->GetProducer();
    ASSERT_TRUE(producer_d.Exists());
    EXPECT_EQ(producer_d.GetNode()->Name(), "N1");

    // Verify consumer of c is N1.
    auto & consumers_c = tensor_c->GetConsumers();
    ASSERT_EQ(consumers_c.size(), 1u);
    EXPECT_EQ(consumers_c[0].GetNode()->Name(), "N1");

    // Verify graph inputs/outputs.
    auto inputs = graph->GetGraphInputs();
    EXPECT_EQ(inputs.size(), 2u);
    auto outputs = graph->GetGraphOutputs();
    EXPECT_EQ(outputs.size(), 1u);
}

// Negative test: a node that references an unknown input tensor is rejected.
TEST(SpineGraphTestBuilderTest, UnknownInputTensorRejected) {
    SpineGraphTestBuilder builder("test_negative");

    builder.AddInput("x", { 1, 8 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("out", { 1, 8 }, ::spacemit::core::dtype::kFloat32);

    // "ghost" does not exist in the graph.
    EXPECT_THROW(builder.AddNode("N0", "Add", { "x", "ghost" }, { "out" }), std::invalid_argument);
}

// Test: initializer is properly marked as constant.
TEST(SpineGraphTestBuilderTest, InitializerIsConstant) {
    SpineGraphTestBuilder builder("test_init");

    builder.AddInput("x", { 1, 8 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("w", { 8, 8 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("y", { 1, 8 }, ::spacemit::core::dtype::kFloat32);

    builder.AddNode("N0", "MatMul", { "x", "w" }, { "y" });

    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);

    auto * w = graph->GetSpineTensor("w");
    ASSERT_NE(w, nullptr);
    EXPECT_TRUE(w->IsConstant());

    auto initializers = graph->GetGraphInitializers();
    EXPECT_EQ(initializers.size(), 1u);
    EXPECT_EQ(initializers[0]->Name(), "w");
}

TEST(SpineGraphTestBuilderTest, InitializerIndexTracksCopyRemovalAndReinsertion) {
    using ::spacemit::framework::SpineGraph;
    using ::spacemit::framework::SpineTensor;
    SpineGraphTestBuilder builder("initializer_membership");
    auto &                a = builder.AddInitializer("a", { 2 }, ::spacemit::core::dtype::kFloat32);
    auto &                b = builder.AddInitializer("b", { 2 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("unused", { 2 }, ::spacemit::core::dtype::kFloat32);
    auto graph = builder.Build();
    graph->AddGraphInitializers(&a);
    graph->GetSpineTensor("unused")->SetConstant();
    EXPECT_FALSE(graph->IsInitializer("unused"));
    a.SetConstant(false);
    EXPECT_TRUE(graph->IsInitializer("a"));
    SpineGraph copy(*graph);
    EXPECT_TRUE(copy.IsInitializer("a"));
    EXPECT_FALSE(copy.EraseTensorIfUnreferenced("a"));
    EXPECT_TRUE(copy.EraseTensorIfUnreferenced("unused"));
    copy.RemoveTensor("a");
    // A registration in the copy must never change a tensor owned by the source.
    EXPECT_THROW(copy.AddGraphInitializers(&a), std::runtime_error);
    EXPECT_FALSE(copy.HasInitializer("a"));
    EXPECT_TRUE(copy.IsInitializer("b"));

    // The new tensor belongs at the end of the copy, independent of the original's order.
    copy.AddTensor(std::make_unique<SpineTensor>("a"));
    copy.AddGraphInitializers(copy.GetSpineTensor("a"));
    EXPECT_TRUE(copy.IsInitializer("a"));
    EXPECT_EQ(copy.GetGraphInitializers(),
              (std::vector<SpineTensor *>{ copy.GetSpineTensor("b"), copy.GetSpineTensor("a") }));
    EXPECT_EQ(graph->GetGraphInitializers(), (std::vector<SpineTensor *>{ &a, &b }));
}

TEST(SpineGraphTestBuilderTest, RejectedDeferredInitializerDoesNotReserveItsName) {
    SpineGraphTestBuilder              builder("deferred_owner");
    auto &                             weight = builder.AddTensor("weight", { 2 }, ::spacemit::core::dtype::kFloat32);
    auto                               graph  = builder.Build();
    ::spacemit::framework::SpineTensor foreign("weight");
    ONNX_NAMESPACE::TensorProto        payload;
    const auto                         read = [&]() {
        return &payload;
    };
    EXPECT_THROW(graph->AddDeferredInitializer(foreign, read), std::runtime_error);
    ASSERT_FALSE(graph->HasInitializer("weight"));
    graph->AddDeferredInitializer(weight, read);
    EXPECT_TRUE(graph->IsInitializer("weight"));
    EXPECT_EQ(graph->GetConstantInitializer("weight"), &payload);
}

// Test: MarkOutput on an existing tensor works.
TEST(SpineGraphTestBuilderTest, MarkOutputOnExistingTensor) {
    SpineGraphTestBuilder builder("test_mark_output");

    builder.AddInput("x", { 1, 8 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("t", { 1, 8 }, ::spacemit::core::dtype::kFloat32);

    builder.AddNode("N0", "Relu", { "x" }, { "t" });
    builder.MarkOutput("t");

    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);

    auto outputs = graph->GetGraphOutputs();
    EXPECT_EQ(outputs.size(), 1u);
    EXPECT_EQ(outputs[0]->Name(), "t");
    EXPECT_TRUE(outputs[0]->IsGraphOutput());
}

// Test: optional empty input is allowed.
TEST(SpineGraphTestBuilderTest, OptionalEmptyInput) {
    SpineGraphTestBuilder builder("test_optional");

    builder.AddInput("x", { 1, 8 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("y", { 1, 8 }, ::spacemit::core::dtype::kFloat32);

    // Empty string means optional/missing input.
    builder.AddNode("N0", "Add", { "x", "" }, { "y" });

    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);

    auto nodes = graph->GetSpineNodes();
    ASSERT_EQ(nodes.size(), 1u);
    EXPECT_EQ(nodes[0]->InputCount(), 2u);
    // The second input should be nullptr.
    EXPECT_EQ(nodes[0]->Inputs()[1], nullptr);
}

TEST(SpineGraphTestBuilderTest, OptionalOutputsPreserveSlotsWithoutMaskingMissingTensors) {
    SpineGraphTestBuilder builder("optional_lstm_outputs");
    builder.AddInput("x", { 1, 1, 2 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("y", { 1, 1, 1, 2 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("cell", { 1, 1, 2 }, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("lstm", "LSTM", { "x" }, { "y", "", "cell" });
    auto   graph = builder.Build();
    auto * node  = graph->GetSpineNodes().front();
    ASSERT_EQ(node->OutputCount(), 3u);
    EXPECT_EQ(node->OutputPtr(1), nullptr);
    std::string error;
    EXPECT_TRUE(graph->Validate(&error)) << error;

    // An omitted optional value must not hide a present but unowned tensor.
    ::spacemit::framework::SpineTensor missing("not_in_graph");
    node->Outputs()[1] = &missing;
    EXPECT_FALSE(graph->Validate(&error));
    EXPECT_NE(error.find("not_in_graph"), std::string::npos);
    node->Outputs()[1] = nullptr;
}

// Test: every preset model block (ResNet / MobileNet / EfficientNet, in f32 /
// f16 / QDQ-int8) builds a topologically sorted graph and is dumped to .dump/
// as an ONNX file for manual inspection.
TEST(SpineModelTestBuilderTest, DumpPresetModelBlocks) {
    std::filesystem::create_directories(".dump");

    using Builder = std::unique_ptr<::spacemit::framework::SpineGraph> (*)(ModelPrecision);

    struct Case {
        const char * family;
        Builder      build;
    };

    const Case cases[] = {
        { "resnet",       &BuildResNetBlock       },
        { "mobilenet",    &BuildMobileNetBlock    },
        { "efficientnet", &BuildEfficientNetBlock },
    };
    const ModelPrecision precisions[] = {
        ModelPrecision::kF32,
        ModelPrecision::kF16,
        ModelPrecision::kQdqInt8,
    };

    for (const auto & c : cases) {
        for (ModelPrecision precision : precisions) {
            auto graph = c.build(precision);
            ASSERT_NE(graph, nullptr);

            // Build() already ran TopoSort; a valid preset must be fully
            // connected so the serialized graph is non-empty.
            ASSERT_FALSE(graph->GetSpineNodes().empty());

            std::string dump_path = ".dump/" + graph->Name() + ".onnx";
            graph->DumpGraph(dump_path);
        }
    }
}

TEST(SpineGraphTestBuilderTest, ReorderGraphPortsRequiresExactPermutation) {
    SpineGraphTestBuilder builder("reorder_ports");
    builder.AddInput("in0", { 1, 4 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("in1", { 1, 4 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("out0", { 1, 4 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("out1", { 1, 4 }, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("n0", "Add", { "in0", "in1" }, { "out0" });
    builder.AddNode("n1", "Relu", { "out0" }, { "out1" });

    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);

    // Non-permutations (wrong size, duplicate, unknown) leave ports unchanged.
    graph->ReorderGraphOutputs({ "out1" });
    graph->ReorderGraphOutputs({ "out1", "out1" });
    graph->ReorderGraphOutputs({ "out1", "missing" });
    ASSERT_EQ(graph->GetGraphOutputs().size(), 2u);
    EXPECT_EQ(graph->GetGraphOutputs()[0]->Name(), "out0");
    EXPECT_EQ(graph->GetGraphOutputs()[1]->Name(), "out1");

    // Exact permutations reorder both inputs and outputs deterministically.
    graph->ReorderGraphInputs({ "in1", "in0" });
    graph->ReorderGraphOutputs({ "out1", "out0" });
    ASSERT_EQ(graph->GetGraphInputs().size(), 2u);
    EXPECT_EQ(graph->GetGraphInputs()[0]->Name(), "in1");
    EXPECT_EQ(graph->GetGraphInputs()[1]->Name(), "in0");
    ASSERT_EQ(graph->GetGraphOutputs().size(), 2u);
    EXPECT_EQ(graph->GetGraphOutputs()[0]->Name(), "out1");
    EXPECT_EQ(graph->GetGraphOutputs()[1]->Name(), "out0");
}

}  // namespace spacemit
}  // namespace onnxruntime
