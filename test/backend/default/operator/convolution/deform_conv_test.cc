// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/spine_default_capability.h"
#include "backend/tile_compiler/spine_tile_compiler_capability.h"
#include "operator_test_utils.h"
#include "pir_item_fixture.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {

TEST(OperatorDeformConv, FractionalPixelAndZeroPaddingUseTheCurrentBindings) {
    for (const auto dtype : { core::dtype::kFloat16, core::dtype::kFloat32 }) {
        GraphBuilder builder("fractional");
        TensorMap    params;
        const Dims   image{ 2, 1, 2, 2 }, offsets{ 2, 2, 2, 2 };
        builder.AddInput("x", image, dtype);
        builder.AddInput("d", offsets, dtype);
        AddInitializer(builder, params, "w", dtype, { 1, 1, 1, 1 }, { 1 });
        builder.AddOutput("y", image, dtype);
        builder.AddNode("sample", "DeformConv", { "x", "w", "d" }, { "y" }).SetSinceVersion(19);
        // The first sample is at y=-0.5, x=0.25. Clamping, swapping dx/dy
        // or treating the 1x1 kernel as a plain matmul all change its value.
        const TensorMap first{
            { "x", MakeTensor(dtype, image,   { 1, 3, 5, 7, 4, 8, 12, 16 })                            },
            { "d", MakeTensor(dtype, offsets, { -.5, 0, 0, 0, .25, 0, 0, 0, 0, 0, 0, 1, 0, 0, .5, 0 }) }
        };
        const TensorMap second{
            { "x", MakeTensor(dtype, image,   { 2, 4, 6, 8, 3, 5, 7, 9 }) },
            { "d", MakeTensor(dtype, offsets, std::vector<double>(16))    }
        };
        const auto results =
            RunGraphSequence(builder.Build(), { first, second, first }, params, 4, "deform_conv2d_mmt4d");
        for (size_t i : { 0, 2 }) {
            ExpectTensorNear(results[i].at("y"), dtype, image, { .75, 3, 5, 7, 4, 8, 14, 0 }, 0);
        }
        ExpectTensorNear(results[1].at("y"), dtype, image, { 2, 4, 6, 8, 3, 5, 7, 9 }, 0);
    }
}

TEST(OperatorDeformConv, CrossTapKBlockWithDilationStrideAndOutputTail) {
    for (const auto dtype : { core::dtype::kFloat16, core::dtype::kFloat32 }) {
        GraphBuilder builder("cross_tap");
        TensorMap    params;
        const Dims   image{ 1, 9, 1, 5 }, offsets{ 1, 4, 1, 2 }, output{ 1, 33, 1, 2 };
        builder.AddInput("x", image, dtype);
        builder.AddInput("d", offsets, dtype);
        builder.AddOutput("y", output, dtype);
        std::vector<double> input(45), weight(33 * 18), bias(33), expected;
        for (int i = 0; i < 45; ++i) {
            input[i] = i;
        }
        for (int n = 0; n < 33; ++n) {
            // OIHW (c=8, tap=0) and (c=0, tap=1) occupy adjacent K lanes.
            weight[18 * n + 16] = 2;
            weight[18 * n + 1]  = 3;
            bias[n]             = n + .25;
            expected.push_back(2 * 20 + 3 * .75 + bias[n]);
            expected.push_back(2 * 41.5 + 3 * 2.75 + bias[n]);
        }
        AddInitializer(builder, params, "w", dtype, { 33, 9, 1, 2 }, weight);
        AddInitializer(builder, params, "b", dtype, { 33 }, bias);
        auto & node = builder.AddNode("sample", "DeformConv", { "x", "w", "d", "b" }, { "y" });
        node.SetSinceVersion(22);
        node.AddAttribute("strides", Dims{ 1, 2 });
        node.AddAttribute("dilations", Dims{ 1, 2 });
        node.AddAttribute("pads", Dims{ 0, 1, 0, 0 });
        const TensorMap frame{
            { "x", MakeTensor(dtype, image,   input)                              },
            { "d", MakeTensor(dtype, offsets, { 0, 0, .5, .5, 0, 0, -.25, -.25 }) }
        };
        const auto results = RunGraph(builder.Build(), frame, params, 3, "deform_conv2d_mmt4d");
        ExpectTensorNear(results.at("y"), dtype, output, expected, 0);
    }
}

TEST(OperatorDeformConv, AccuracyZeroKeepsFractionalSamplesUntilAfterCancellation) {
    // The first channel interpolates to 1000.25, halfway between two
    // representable FP16 values. Subtracting the next channel exposes when
    // the sample was rounded. The original X is also a graph output.
    for (const auto dtype : { core::dtype::kFloat16, core::dtype::kFloat32 }) {
        for (const auto level : { 0, 1 }) {
            GraphBuilder builder("cancellation");
            TensorMap    params;
            const Dims   image{ 1, 2, 1, 2 }, output{ 1, 1, 1, 2 };
            builder.AddInput("x", image, dtype);
            builder.AddInput("delta", image, dtype);
            AddInitializer(builder, params, "w", dtype, { 1, 2, 1, 1 }, { 1, -1 });
            builder.AddOutput("y", output, dtype);
            builder.AddOutput("saved", image, dtype);
            builder.AddNode("sample", "DeformConv", { "x", "w", "delta" }, { "y" }).SetSinceVersion(22);
            builder.AddNode("copy", "Identity", { "x" }, { "saved" });
            const std::vector<double> x{ 1000, 1000.5, 1000, 1000 };
            const TensorMap           frame{
                          { "x",     MakeTensor(dtype, image, x)                 },
                          { "delta", MakeTensor(dtype, image, { 0, 0, .5, -.5 }) }
            };
            const auto   result   = RunGraph(builder.Build(), frame, params, 2, "deform_conv2d_mmt4d", level);
            const double expected = dtype == core::dtype::kFloat16 && level == 1 ? 0 : .25;
            ExpectTensorNear(result.at("y"), dtype, output, { expected, expected }, 0);
            ExpectTensorNear(result.at("saved"), dtype, image, x, 0);
        }
    }
}

TEST(OperatorDeformConv, DefaultOnlyAdmissionChecksTheSourceContract) {
    const auto   dtype = core::dtype::kFloat32;
    GraphBuilder builder("admission");
    auto &       x      = builder.AddInput("x", { 1, 4, 5, 6 }, dtype);
    auto &       offset = builder.AddInput("d", { 1, 18, 3, 4 }, dtype);
    builder.AddInitializer("w", { 7, 4, 3, 3 }, dtype);
    auto & mask = builder.AddInput("m", { 1, 9, 3, 4 }, dtype);
    auto & y    = builder.AddOutput("y", { 1, 7, 3, 4 }, dtype);
    auto & node = builder.AddNode("deform", "DeformConv", { "x", "w", "d", "", "" }, { "y" });
    node.SetSinceVersion(22);
    const auto graph     = builder.Build();
    const auto supported = [&] {
        return operator_impl::IsDefaultNodeSupported(node, *graph);
    };
    ASSERT_TRUE(supported());
    EXPECT_FALSE(backend::SpineTileCompilerCapability::Support(node));
    node.Inputs()[4] = &mask;
    EXPECT_FALSE(supported());
    node.Inputs()[4] = nullptr;
    node.Inputs()[3] = &mask;
    EXPECT_FALSE(supported());
    node.Inputs()[3] = nullptr;
    node.SetSinceVersion(18);
    EXPECT_FALSE(supported());
    node.SetSinceVersion(19);
    node.OpDomain() = framework::kMSInternalNHWCDomain;
    EXPECT_FALSE(supported());
    node.OpDomain().clear();
    for (const auto key : { "group", "offset_group" }) {
        node.AddAttribute(key, 2);
        EXPECT_FALSE(supported());
        node.Attributes().erase(key);
    }
    node.AddAttribute("kernel_shape", Dims{ 1, 9 });
    EXPECT_FALSE(supported());
    node.Attributes().clear();
    node.AddAttribute("strides", Dims{ 0, 1 });
    EXPECT_FALSE(supported());
    node.Attributes().clear();
    offset.SetDim({ 1, 17, 3, 4 });
    EXPECT_FALSE(supported());
    offset.SetDim({ 1, 18, 3, 4 });
    x.SetDim({ 1, 4, core::kSpineDynamicDim, 6 });
    EXPECT_FALSE(supported());
    x.SetDim({ 1, 4, 5, 6 });
    y.SetDim({ 1, 7, 4, 3 });
    EXPECT_FALSE(supported());
    y.SetDim({ 1, 7, 3, 4 });
    EXPECT_TRUE(supported());
}

TEST(OperatorDeformConv, PitchedBindingsAndExternalScratchPreserveOutputGaps) {
    const auto dtype  = core::dtype::kFloat32;
    int64_t    dims[] = { 1, 2, 2, 1 }, offsets[] = { 1, 2, 2, 2 }, packed[] = { 1, 1, 1, 8, 32 }, channels[] = { 1 };
    int64_t    sx[] = { 20, 6, 2, 1 }, sd[] = { 24, 10, 4, 1 }, sy[] = { 16, 7, 3, 1 };
    float      x[20]{}, delta[24]{}, weight[256]{}, bias[] = { 1 }, y[16];
    x[0]          = 1;
    x[2]          = 3;
    x[6]          = 5;
    x[8]          = 7;
    delta[10 + 1] = .5;
    weight[0]     = 1;
    std::fill_n(y, 16, -111.f);
    auto                    image = core::MakeTensor(x, dtype, 4, dims, sx);
    auto                    d     = core::MakeTensor(delta, dtype, 4, offsets, sd);
    auto                    w     = core::MakeTensor(weight, dtype, 5, packed);
    auto                    b     = core::MakeTensor(bias, dtype, 1, channels);
    auto                    out   = core::MakeTensor(y, dtype, 4, dims, sy);
    PirItems                ops;
    const pir::AttributeMap attrs{
        { "logical_weight_shape", ops.Ints({ 1, 1, 1, 1 })     },
        { "kernel_size",          ops.Ints({ 1, 1 })           },
        { "strides",              ops.Ints({ 1, 1 })           },
        { "dilations",            ops.Ints({ 1, 1 })           },
        { "paddings",             ops.Ints({ 0, 0, 0, 0 })     },
        { "data_format",          ops.builder.str_attr("NHWC") },
        { "mb",                   ops.builder.int64_attr(8)    },
        { "nb",                   ops.builder.int64_attr(32)   },
        { "kb",                   ops.builder.int64_attr(8)    },
        { "perm_inner",           ops.builder.bool_attr(true)  }
    };
    auto item = ops.Wire("pd_op.deform_conv2d_mmt4d", { &image, &w, &d, &b }, { &out }, { 1, 3 }, attrs);
    operator_impl::NativeKernelOptions options;
    item->KernelDispatch(options);
    alignas(64) uint8_t scratch[8 * 8 * 4 + 32 * 4];
    ASSERT_EQ(item->WorkspaceBytes(), sizeof(scratch));
    item->Predict(0, 1, nullptr, scratch);
    for (int i = 0; i < 16; ++i) {
        EXPECT_EQ(y[i], i == 0 ? 2 : i == 3 ? 4 : i == 7 ? 7 : i == 10 ? 8 : -111) << i;
    }
    out.data = x;
    EXPECT_THROW(item->Predict(0, 1, nullptr, scratch), std::exception);
    out.data = y;
    // C=2 would also fit in the single KB block, but the filter was packed for C=1.
    int64_t wrong_channels[]{ 1, 2, 2, 2 };
    image.shape = wrong_channels;
    EXPECT_THROW(item->KernelReDispatch(options), std::exception);
}
}  // namespace
}  // namespace spacemit::test
