// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include "backend/spine_executor_factory.h"
#include "backend/tile_compiler/spine_tile_compiler_capability.h"
#include "spine_graph_test_builder.h"

namespace onnxruntime::spacemit {
namespace {
using ::spacemit::backend::CheckAndLegalizeGraph;
using Kind = ::spacemit::backend::SpineImplBackendKind;

TEST(SpineExecutorFactoryTest, TileCompilerMaterializesConstantAxesBeforeChecking) {
    SpineGraphTestBuilder builder("constant_axes");
    builder.AddInput("x", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("axes", { 1 }, ::spacemit::core::dtype::kInt64);
    builder.AddOutput("y", { 1, 3 }, ::spacemit::core::dtype::kFloat32);
    auto & node = builder.AddNode("reduce", "ReduceMean", { "x", "axes" }, { "y" });
    node.SetSinceVersion(18);
    auto graph = builder.Build();
    auto axes  = std::make_shared<ONNX_NAMESPACE::TensorProto>();
    axes->set_name("axes");
    axes->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
    axes->add_dims(1);
    axes->add_int64_data(0);
    graph->AddInitializerData(axes, true);
    // TC cannot accept this input-based form until its immutable axes have
    // been materialized. Default reads the initializer directly.
    EXPECT_FALSE(::spacemit::backend::SpineTileCompilerCapability::Support(node));
    auto source = std::make_unique<::spacemit::framework::SpineGraph>(*graph);
    EXPECT_NO_THROW(CheckAndLegalizeGraph(Kind::kDefaultImpl, *source));
    EXPECT_EQ(source->GetSpineNodes().front()->Attributes().count("axes"), 0U);
    EXPECT_NO_THROW(CheckAndLegalizeGraph(Kind::kTileCompiler, *graph));
    ASSERT_EQ(node.Attributes().count("axes"), 1U);
    ASSERT_EQ(node.Attributes().at("axes").ints_size(), 1);
    EXPECT_EQ(node.Attributes().at("axes").ints(0), 0);
}

TEST(SpineExecutorFactoryTest, ReportsUnsupportedNodeAfterSupportedPrefix) {
    for (const auto kind : { Kind::kDefaultImpl, Kind::kDefaultLegacyImpl, Kind::kTileCompiler }) {
        SCOPED_TRACE(::spacemit::backend::SpineBackendName(kind));
        SpineGraphTestBuilder builder("rejected_graph");
        builder.AddInput("x", { 1, 4, 2, 2 }, ::spacemit::core::dtype::kFloat32);
        builder.AddTensor("mid", { 1, 4, 2, 2 }, ::spacemit::core::dtype::kFloat32);
        builder.AddOutput("y", { 1, 1, 4, 4 }, ::spacemit::core::dtype::kFloat32);
        builder.AddNode("accepted", "Relu", { "x" }, { "mid" });
        builder.AddNode("rejected", "DepthToSpace", { "mid" }, { "y" }).OpDomain() = "invalid.domain";
        auto graph                                                                 = builder.Build();
        try {
            CheckAndLegalizeGraph(kind, *graph);
            FAIL() << "The complete graph must be checked before executor creation";
        } catch (const std::exception & error) {
            const std::string message = error.what();
            EXPECT_NE(message.find(::spacemit::backend::SpineBackendName(kind)), std::string::npos);
            EXPECT_NE(message.find("rejected"), std::string::npos);
            EXPECT_NE(message.find("invalid.domain::DepthToSpace"), std::string::npos);
            EXPECT_NE(message.find("rejected_graph"), std::string::npos);
        }
    }
}

TEST(SpineExecutorFactoryTest, SourceLayoutChecksPreserveGraphMetadata) {
    for (const auto kind : { Kind::kDefaultImpl, Kind::kTileCompiler }) {
        SpineGraphTestBuilder builder("source_layout");
        auto &                input  = builder.AddInput("x", { 1, 8, 5, 7 }, ::spacemit::core::dtype::kFloat32);
        auto &                scales = builder.AddInitializer("scales", { 4 }, ::spacemit::core::dtype::kFloat32);
        auto &                output = builder.AddOutput("y", { 1, 8, 10, 14 }, ::spacemit::core::dtype::kFloat32);
        auto &                node   = builder.AddNode("resize", "Resize", { "x", "", "scales" }, { "y" });
        node.AddAttribute("data_format", std::string("NCHW"));
        auto graph = builder.Build();
        EXPECT_NO_THROW(CheckAndLegalizeGraph(kind, *graph));
        EXPECT_EQ(node.OpDomain(), "");
        EXPECT_EQ(node.Attributes().at("data_format").s(), "NCHW");
        EXPECT_EQ(node.InputPtr(0), &input);
        EXPECT_EQ(node.InputPtr(2), &scales);
        EXPECT_TRUE(graph->IsConstantInitializer(scales.Name()));
        EXPECT_EQ(node.OutputPtr(0), &output);
        EXPECT_EQ(input.Dim(), (SpineDims{ 1, 8, 5, 7 }));
        EXPECT_EQ(output.Dim(), (SpineDims{ 1, 8, 10, 14 }));
    }
}

#ifndef SPACEMIT_EP_BUILD_WITH_SPINE_MLIR
TEST(SpineExecutorFactoryTest, UnavailableMlirFailsWithoutCreatingExecutor) {
    SpineGraphTestBuilder builder("unavailable_mlir");
    auto                  graph = builder.Build();
    EXPECT_THROW(CheckAndLegalizeGraph(Kind::kSpineMLIRCompiler, *graph), std::exception);
}
#endif
}  // namespace
}  // namespace onnxruntime::spacemit
