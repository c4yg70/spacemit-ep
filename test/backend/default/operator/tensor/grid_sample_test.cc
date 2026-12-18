// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "backend/tile_compiler/spine_tile_compiler_capability.h"
#include "operator_test_utils.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
TEST(OperatorGridSample, OnnxDefaultsUseHalfPixelsAndZeroOutsideEachChannel) {
    const Dims   x_shape{ 1, 2, 2, 3 }, grid_shape{ 1, 1, 4, 2 }, y_shape{ 1, 2, 1, 4 };
    GraphBuilder builder("half_pixel");
    builder.AddInput("x", x_shape, core::dtype::kFloat32);
    builder.AddInput("grid", grid_shape, core::dtype::kFloat16);
    builder.AddOutput("y", y_shape, core::dtype::kFloat32);
    builder.AddNode("sample", "GridSample", { "x", "grid" }, { "y" }).SetSinceVersion(20);

    // At (-1,-1) and (1,1) only one corner contributes, with weight 1/4.
    const auto x    = MakeTensor(core::dtype::kFloat32, x_shape, { 4, 8, 12, 16, 20, 24, -4, -8, -12, -16, -20, -24 });
    const auto grid = MakeTensor(core::dtype::kFloat16, grid_shape, { -1, -1, 0, 0, 1, 1, -3, 0 });
    const auto outputs = RunGraph(builder.Build(),
                                  {
                                      { "x",    x    },
                                      { "grid", grid }
    },
                                  {}, 3, "grid_sample");
    ExpectTensorNear(outputs.at("y"), core::dtype::kFloat32, y_shape, { 1, 14, 6, 0, -1, -14, -6, 0 }, 0);
}

TEST(OperatorGridSample, NearestRoundsHalfToEvenOnTheNhwcPixelGrid) {
    const Dims   x_shape{ 2, 1, 5, 2 }, grid_shape{ 2, 1, 6, 2 }, y_shape{ 2, 1, 6, 2 };
    GraphBuilder builder("nearest_even");
    builder.AddInput("x", x_shape, core::dtype::kFloat16);
    builder.AddInput("grid", grid_shape, core::dtype::kFloat32);
    builder.AddOutput("y", y_shape, core::dtype::kFloat16);
    auto & node     = builder.AddNode("sample", "GridSample", { "x", "grid" }, { "y" });
    node.OpDomain() = framework::kMSInternalNHWCDomain;
    node.SetSinceVersion(16);
    node.AddAttribute("mode", std::string("nearest"));
    node.AddAttribute("align_corners", 1);

    // The sampled columns on the first image are -0.5, 0.5, 1.5, 2.5, 3.5, 4.5.
    const auto x    = MakeTensor(core::dtype::kFloat16, x_shape,
                                 { 1, 11, 2, 12, 3, 13, 4, 14, 5, 15, -1, -11, -2, -12, -3, -13, -4, -14, -5, -15 });
    const auto grid = MakeTensor(
        core::dtype::kFloat32, grid_shape,
        { -1.25, 0, -.75, 0, -.25, 0, .25, 0, .75, 0, 1.25, 0, 1.25, 0, .75, 0, .25, 0, -.25, 0, -.75, 0, 1e30, 0 });
    const auto outputs = RunGraph(builder.Build(),
                                  {
                                      { "x",    x    },
                                      { "grid", grid }
    },
                                  {}, 3);
    ExpectTensorNear(outputs.at("y"), core::dtype::kFloat16, y_shape,
                     { 1, 11, 1, 11, 3, 13, 3, 13, 5, 15, 5, 15, -5, -15, -5, -15, -3, -13, -3, -13, -1, -11, 0, 0 },
                     0);
}

TEST(OperatorGridSample, RebindsInputsAndDerivesOutputExtentsFromTheNewGrid) {
    constexpr auto dynamic = core::kSpineDynamicDim;
    const auto     dtype   = core::dtype::kFloat32;
    GraphBuilder   builder("dynamic_grid");
    builder.AddInput("x", { 1, dynamic, dynamic, dynamic }, dtype);
    builder.AddInput("grid", { 1, dynamic, dynamic, 2 }, dtype);
    builder.AddOutput("y", { 1, dynamic, dynamic, dynamic }, dtype);
    auto & node = builder.AddNode("sample", "GridSample", { "x", "grid" }, { "y" });
    node.SetSinceVersion(16);
    node.AddAttribute("mode", std::string("bilinear"));
    node.AddAttribute("align_corners", 1);

    const auto a        = MakeTensor(dtype, { 1, 1, 2, 2 }, { 1, 2, 3, 4 });
    const auto b        = MakeTensor(dtype, { 1, 2, 1, 3 }, { 4, 5, 6, 7, 8, 9 });
    const auto corners  = MakeTensor(dtype, { 1, 1, 2, 2 }, { -1, -1, 1, 1 });
    const auto reversed = MakeTensor(dtype, { 1, 1, 2, 2 }, { 1, 1, -1, -1 });
    const auto column   = MakeTensor(dtype, { 1, 2, 1, 2 }, { 0, 0, -1, -1 });
    const auto outputs  = RunGraphSequence(builder.Build(),
                                           {
                                              { { "x", a }, { "grid", corners }  },
                                              { { "x", a }, { "grid", reversed } },
                                              { { "x", b }, { "grid", column }   },
                                              { { "x", a }, { "grid", corners }  }
    },
                                           {});
    ExpectTensorNear(outputs[0].at("y"), dtype, { 1, 1, 1, 2 }, { 1, 4 }, 0);
    ExpectTensorNear(outputs[1].at("y"), dtype, { 1, 1, 1, 2 }, { 4, 1 }, 0);
    ExpectTensorNear(outputs[2].at("y"), dtype, { 1, 2, 2, 1 }, { 5, 4, 8, 7 }, 0);
    ExpectTensorNear(outputs[3].at("y"), dtype, { 1, 1, 1, 2 }, { 1, 4 }, 0);
}

TEST(OperatorGridSample, BothBackendsRejectUnsupportedSamplingBeforeDispatch) {
    const auto   dtype = core::dtype::kFloat32;
    GraphBuilder builder("admission");
    builder.AddInput("x", { 2, 3, 4, 5 }, dtype);
    auto & grid = builder.AddInput("grid", { 2, 1, 7, 2 }, dtype);
    auto & out  = builder.AddOutput("y", { 2, 3, 1, 7 }, dtype);
    auto & node = builder.AddNode("sample", "GridSample", { "x", "grid" }, { "y" });
    node.SetSinceVersion(20);
    auto       graph = builder.Build();
    const auto check = [&](bool expected) {
        EXPECT_EQ(operator_impl::IsDefaultNodeSupported(node, *graph), expected);
        EXPECT_EQ(backend::SpineTileCompilerCapability::Support(node), expected);
    };
    node.AddAttribute("mode", std::string("linear"));
    check(true);
    node.Attributes().at("mode").set_s("cubic");
    check(false);
    node.Attributes().erase("mode");
    node.AddAttribute("padding_mode", std::string("reflection"));
    check(false);
    node.Attributes().erase("padding_mode");
    node.AddAttribute("align_corners", 2);
    check(false);
    node.Attributes().erase("align_corners");
    grid.SetDim({ 1, 1, 7, 2 });
    check(false);
    grid.SetDim({ 2, 1, 7, 3 });
    check(false);
    grid.SetDim({ 2, 1, 7, 2 });
    grid.SetType(core::dtype::kInt32);
    check(false);
    grid.SetType(dtype);
    out.SetDim({ 2, 3, 4, 5 });
    check(false);
}
}  // namespace
}  // namespace spacemit::test
