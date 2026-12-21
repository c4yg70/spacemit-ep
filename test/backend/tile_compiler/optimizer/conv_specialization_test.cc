// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"
#include "paddle/frontend/passes_infer_shape.h"

namespace spacemit::optimizer_test {
TEST(OptimizerConvSpecialization, ReusedQuantizerScaleFloorParticipatesInDequantFusion) {
    using namespace core::dtype;
    const SpineDims       shape{ 1, 1, 1, 1 };
    SpineGraphTestBuilder builder("input_scale_floor");
    builder.AddInput("x", shape, kFloat32);
    builder.AddTensor("codes", shape, kInt8);
    builder.AddTensor("xs", {}, kFloat32);
    builder.AddTensor("xz", {}, kInt8);
    builder.AddNode("encode", "DynamicQuantizeLinear", { "x" }, { "codes", "xs", "xz" })
        .AddAttribute("dtype", int(ONNX_NAMESPACE::TensorProto_DataType_INT8));
    builder.AddTensor("xr", shape, kFloat32);
    builder.AddNode("decode_x", "DequantizeLinear", { "codes", "xs", "xz" }, { "xr" });
    builder.AddInitializer("w", shape, kInt8);
    builder.AddInitializer("ws", {}, kFloat32);
    builder.AddTensor("wr", shape, kFloat32);
    builder.AddNode("decode_w", "DequantizeLinear", { "w", "ws" }, { "wr" });
    builder.AddOutput("y", shape, kFloat32);
    builder.AddNode("conv", "Conv", { "xr", "wr" }, { "y" }).OpDomain() = framework::kMSInternalNHWCDomain;
    auto graph                                                          = builder.Build();
    auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(
        *graph, {
                    { "w",  Bytes<int8_t>({ 1 })  },
                    { "ws", Bytes<float>({ 2.f }) }
    });
    pir::Value live_scale;
    for (auto & op : *imported.program->block()) {
        if (op.name() == "pd_op.dynamic_quantize_linear") {
            op.set_attribute("min_scale", pir::FloatAttribute::get(op.ir_context(), std::numeric_limits<float>::max()));
            live_scale = op.result(1);
        }
    }
    ASSERT_TRUE(live_scale);
    cinn::tile_compiler::FrontendPassOptions options;
    options.qdq.bindings = { pir::QdqBinding::RealConv };
    cinn::tile_compiler::RunPassesFrontendCommon(imported, options);
    auto * scale_output = imported.outputs.front().defining_op();
    ASSERT_NE(scale_output, nullptr);
    ASSERT_EQ(scale_output->name(), "pd_op.multiply");
    EXPECT_EQ(scale_output->operand_source(1), live_scale);
    // Combining FLT_MAX with the weight scale of 2 produces infinity even for a zero dot.
    auto * conv = scale_output->operand_source(0).defining_op();
    ASSERT_NE(conv, nullptr);
    ASSERT_EQ(conv->name(), "pd_op.conv2d");
    EXPECT_TRUE(pir::ValueDtype(conv->operand_source(0)).isa<pir::Int8Type>());
}

TEST(OptimizerConvSpecialization, DynamicConv2dUsesTheFramesScalarZeroPointForPadding) {
    for (const bool expose_f32 : { false, true }) {
        SCOPED_TRACE(expose_f32);
        SpineGraphTestBuilder builder("dynamic_conv2d_padding");
        builder.AddInput("x", { 1, 2, 2, 3 }, core::dtype::kFloat32);
        builder.AddInitializer("w", { 2, 3, 3, 3 }, core::dtype::kInt8);
        builder.AddInitializer("scale", {}, core::dtype::kFloat32);
        builder.AddTensor("weight", { 2, 3, 3, 3 }, core::dtype::kFloat32);
        builder.AddNode("decode", "DequantizeLinear", { "w", "scale" }, { "weight" });
        builder.AddTensor("real", { 1, 2, 2, 2 }, core::dtype::kFloat32);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "weight" }, { "real" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("pads", SpineDims{ 1, 1, 1, 1 });
        builder.AddOutput("y", { 1, 2, 2, 2 }, core::dtype::kFloat16);
        builder.AddNode("round", "Cast", { "real" }, { "y" })
            .AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16));
        if (expose_f32) {
            builder.MarkOutput("real");
        }
        OptimizedGraph optimized(builder.Build(),
                                 {
                                     { "w", Bytes(std::vector<int8_t>(54, 1)) },
                                     { "scale", Bytes<float>({ .25f }) }
        },
                                 true);

        const auto quantizers = optimized.Forward("pd_op.dynamic_quantize_linear");
        ASSERT_EQ(quantizers.size(), 1u);
        auto algorithms = optimized.Forward("pd_op.conv2d_im2col_mmt4d");
        if (algorithms.empty()) {
            algorithms = optimized.Forward("pd_op.conv2d_direct");
        }
        ASSERT_EQ(algorithms.size(), 1u);
        auto * algorithm = algorithms.front();
        EXPECT_EQ(pir::ValueDtype(algorithm->result(0)).isa<pir::Float32Type>(), expose_f32);
        EXPECT_EQ(pir::ValueDtype(algorithm->result(0)).isa<pir::Float16Type>(), !expose_f32);
        const auto casts       = optimized.Forward("pd_op.cast");
        // The zero point is widened for the per-frame column correction.
        // Only a visible real result requires a separate FP16 rounding cast.
        size_t     corrections = 0, roundings = 0;
        for (auto * cast : casts) {
            if (cast->operand_source(0) == quantizers.front()->result(2)) {
                EXPECT_TRUE(pir::ValueDtype(cast->result(0)).isa<pir::Int32Type>());
                ++corrections;
            } else {
                EXPECT_EQ(cast->operand_source(0), algorithm->result(0));
                EXPECT_TRUE(pir::ValueDtype(cast->result(0)).isa<pir::Float16Type>());
                ++roundings;
            }
        }
        EXPECT_EQ(corrections, 1u);
        EXPECT_EQ(roundings, expose_f32 ? 1u : 0u);
        EXPECT_EQ(algorithm->operand_source(0), quantizers.front()->result(0));
        EXPECT_EQ(algorithm->operand_source(5), quantizers.front()->result(2));
        EXPECT_TRUE(pir::ValueDims(algorithm->operand_source(5)).empty());
    }
}

TEST(OptimizerConvSpecialization, Conv1dGroupedWeightsBecomeOnePrerunPack) {
    SpineGraphTestBuilder builder("optimizer_grouped_conv1d");
    builder.AddInput("x", { 1, 9, 6 }, core::dtype::kFloat32);
    builder.AddInitializer("w", { 10, 3, 3 }, core::dtype::kFloat32);
    builder.AddInitializer("b", { 10 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 1, 7, 10 }, core::dtype::kFloat32);
    builder.AddNode("conv", "Conv", { "x", "w", "b" }, { "y" }).AddAttribute("group", 2);
    OptimizedGraph optimized(builder.Build(), {
                                                  { "w", Bytes(std::vector<float>(90, .25f)) },
                                                  { "b", Bytes(std::vector<float>(10, 1.f))  }
    });
    const auto     convs = optimized.Forward("pd_op.conv1d_im2col_mmt4d");
    ASSERT_EQ(convs.size(), 1u);
    auto * conv = convs.front();
    EXPECT_EQ(conv->attribute<pir::StrAttribute>("data_format").AsString(), "NWC");
    EXPECT_EQ(pir::IntAttr(conv, "group"), 2);
    EXPECT_EQ(pir::IntArrayAttr(conv, "kernel_size"), (SpineDims{ 3 }));
    EXPECT_EQ(pir::IntArrayAttr(conv, "logical_weight_shape"), (SpineDims{ 10, 3, 3 }));
    EXPECT_GT(pir::IntAttr(conv, "mb"), 0);
    EXPECT_GT(pir::IntAttr(conv, "nb"), 0);
    EXPECT_GT(pir::IntAttr(conv, "kb"), 0);
    ASSERT_EQ(optimized.Prepared("pd_op.conv1d_mmt4d_pack_weight").size(), 1u);
    EXPECT_TRUE(OptimizedGraph::OwnedByInit(conv->operand_source(1)));
    EXPECT_TRUE(optimized.Forward("pd_op.conv1d").empty());
    EXPECT_TRUE(optimized.Forward("pd_op.conv1d_mmt4d_pack_weight").empty());
    EXPECT_EQ(optimized.imported.outputs[0], conv->result(0));
    EXPECT_EQ(pir::ValueDims(optimized.imported.outputs[0]), (SpineDims{ 1, 7, 10 }));
    optimized.ExpectInitIndependentOfInputs();
}

TEST(OptimizerConvSpecialization, Conv2dDepthwiseUsesChannelwiseAlgorithmAndPack) {
    const auto caps = DefaultTestCapabilities();
    const auto vlen = caps.VlenBits();
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        const bool fp32 = dtype == core::dtype::kFloat32;
        for (const int channels : { 5, 24, 25, 48, 49, 96, 97, 129 }) {
            SCOPED_TRACE(::testing::Message() << core::DTypeName(dtype) << " channels=" << channels);
            SpineGraphTestBuilder builder("optimizer_depthwise_conv2d");
            builder.AddInput("x", { 1, 7, 7, channels }, dtype);
            builder.AddInitializer("w", { channels, 1, 3, 3 }, dtype);
            builder.AddOutput("y", { 1, 5, 5, channels }, dtype);
            builder.AddNode("conv", "Conv", { "x", "w" }, { "y" }).AddAttribute("group", channels);
            OptimizedGraph optimized(builder.Build(),
                                     {
                                         { "w", std::vector<uint8_t>(channels * 9 * (fp32 ? 4 : 2), 0) }
            });
            const auto     convs = optimized.Forward("pd_op.conv2d_dw");
            const auto     packs = optimized.Prepared("pd_op.conv2d_dw_pack_weight");
            ASSERT_EQ(convs.size(), 1u);
            ASSERT_EQ(packs.size(), 1u);

            const int preferred = channels <= 24 ? 16 : channels <= 48 ? 32 : channels <= 96 ? 64 : 128;
            const int nb        = !caps.HasRvv() ? (channels <= 48 ? 32 : 64) :
                                  vlen == 256    ? std::min(preferred, fp32 ? 16 : 32) :
                                                   std::min(preferred, fp32 ? 64 : 128);
            auto *    conv      = convs.front();
            EXPECT_EQ(pir::IntAttr(conv, "nb"), nb);
            EXPECT_EQ(pir::IntAttr(packs.front(), "nb"), nb);
            EXPECT_EQ(pir::ValueDims(conv->operand_source(1)), (SpineDims{ (channels + nb - 1) / nb, 3, 3, nb }));
            EXPECT_EQ(conv->attribute<pir::StrAttribute>("data_format").AsString(), "NHWC");
            EXPECT_EQ(pir::IntArrayAttr(conv, "logical_weight_shape"), (SpineDims{ channels, 1, 3, 3 }));
            EXPECT_TRUE(OptimizedGraph::OwnedByInit(conv->operand_source(1)));
            EXPECT_TRUE(optimized.Forward("pd_op.conv2d_im2col_mmt4d").empty());
            EXPECT_TRUE(optimized.Forward("pd_op.conv2d_direct").empty());
            EXPECT_TRUE(optimized.Forward("pd_op.conv2d").empty());
            EXPECT_EQ(optimized.imported.outputs[0], conv->result(0));
            EXPECT_EQ(pir::ValueDims(optimized.imported.outputs[0]), (SpineDims{ 1, 5, 5, channels }));
            optimized.ExpectInitIndependentOfInputs();
        }
    }
}

TEST(OptimizerConvSpecialization, Conv2dDilatedDepthwiseUsesChannelwiseAlgorithm) {
    struct DilatedCase {
        int kh, kw, dh, dw, pad_h, pad_w, channels;
    };

    for (const auto & tc : {
             DilatedCase{ 5, 5, 2,  2,  4,  4,  64 },
             DilatedCase{ 3, 3, 6,  6,  6,  6,  64 },
             DilatedCase{ 3, 3, 18, 18, 18, 18, 32 }
    }) {
        SCOPED_TRACE(::testing::Message() << tc.kh << "x" << tc.kw << " d=" << tc.dh << "x" << tc.dw);
        SpineGraphTestBuilder builder("optimizer_dilated_depthwise_conv2d");
        builder.AddInput("x", { 1, 16, 16, tc.channels }, core::dtype::kFloat16);
        builder.AddInitializer("w", { tc.channels, 1, tc.kh, tc.kw }, core::dtype::kFloat16);
        builder.AddOutput("y", { 1, 16, 16, tc.channels }, core::dtype::kFloat16);
        auto & node = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        node.AddAttribute("group", tc.channels);
        node.AddAttribute("kernel_shape", std::vector<int64_t>{ tc.kh, tc.kw });
        node.AddAttribute("strides", std::vector<int64_t>{ 1, 1 });
        node.AddAttribute("dilations", std::vector<int64_t>{ tc.dh, tc.dw });
        node.AddAttribute("pads", std::vector<int64_t>{ tc.pad_h, tc.pad_w, tc.pad_h, tc.pad_w });
        OptimizedGraph optimized(builder.Build(),
                                 {
                                     { "w", std::vector<uint8_t>(tc.channels * tc.kh * tc.kw * 2, 0) }
        });
        const auto     convs = optimized.Forward("pd_op.conv2d_dw");
        const auto     packs = optimized.Prepared("pd_op.conv2d_dw_pack_weight");
        ASSERT_EQ(convs.size(), 1u);
        ASSERT_EQ(packs.size(), 1u);
        EXPECT_EQ(pir::IntArrayAttr(convs.front(), "dilations"), (SpineDims{ tc.dh, tc.dw }));
        EXPECT_TRUE(optimized.Forward("pd_op.conv2d_im2col_mmt4d").empty());
        EXPECT_EQ(pir::ValueDims(optimized.imported.outputs[0]), (SpineDims{ 1, 16, 16, tc.channels }));
        optimized.ExpectInitIndependentOfInputs();
    }
}

TEST(OptimizerConvSpecialization, Conv1dDepthwiseSpecializesToConv2dDwWithRankViews) {
    constexpr auto dynamic = core::kSpineDynamicDim;
    const auto     caps    = DefaultTestCapabilities();
    const auto     vlen    = caps.VlenBits();
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt8 }) {
        SCOPED_TRACE(core::DTypeName(dtype));
        const int64_t         channels = 512, kernel = 11, pad_l = 5, pad_r = 5;
        SpineGraphTestBuilder builder("optimizer_depthwise_conv1d");
        InitializerData       data;
        builder.AddInput("x", { dynamic, dynamic, channels }, dtype);
        builder.AddInitializer("w", { channels, 1, kernel }, dtype);
        data["w"]          = std::vector<uint8_t>(channels * kernel * core::DTypeBytes(dtype), 1);
        std::string x_name = "x", w_name = "w", y_name = "y";
        if (dtype == core::dtype::kInt8) {
            for (const auto * name : { "x", "w", "y" }) {
                const std::string p(name);
                builder.AddInitializer(p + "s", { 1 }, core::dtype::kFloat32);
                builder.AddInitializer(p + "z", { 1 }, core::dtype::kInt8);
                data[p + "s"] = Bytes<float>({ .25f });
                data[p + "z"] = Bytes<int8_t>({ 0 });
            }
            builder.AddTensor("xf", { dynamic, dynamic, channels }, core::dtype::kFloat32);
            builder.AddTensor("wf", { channels, 1, kernel }, core::dtype::kFloat32);
            builder.AddTensor("yf", { dynamic, dynamic, channels }, core::dtype::kFloat32);
            builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xf" });
            builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wf" });
            x_name = "xf";
            w_name = "wf";
            y_name = "yf";
        }
        builder.AddOutput("y", { dynamic, dynamic, channels }, dtype);
        auto & conv = builder.AddNode("conv", "Conv", { x_name, w_name }, { y_name });
        conv.AddAttribute("group", static_cast<int>(channels));
        conv.AddAttribute("kernel_shape", std::vector<int64_t>{ kernel });
        conv.AddAttribute("strides", std::vector<int64_t>{ 1 });
        conv.AddAttribute("dilations", std::vector<int64_t>{ 1 });
        conv.AddAttribute("pads", std::vector<int64_t>{ pad_l, pad_r });
        if (dtype == core::dtype::kInt8) {
            builder.AddNode("yq", "QuantizeLinear", { "yf", "ys", "yz" }, { "y" });
        }
        OptimizedGraph optimized(builder.Build(), data, /*default_consumer=*/true);
        const auto     dws   = optimized.Forward("pd_op.conv2d_dw");
        const auto     packs = optimized.Prepared("pd_op.conv2d_dw_pack_weight");
        ASSERT_EQ(dws.size(), 1u);
        ASSERT_EQ(packs.size(), 1u);
        EXPECT_TRUE(optimized.Forward("pd_op.conv1d").empty());
        EXPECT_TRUE(optimized.Forward("pd_op.conv1d_direct").empty());
        EXPECT_TRUE(optimized.Forward("pd_op.conv1d_im2col_mmt4d").empty());
        auto *    dw           = dws.front();
        const int element_bits = dtype == core::dtype::kFloat32 ? 32 : dtype == core::dtype::kFloat16 ? 16 : 8;
        const int nb           = !caps.HasRvv() ? 64 : std::min(128, 2 * static_cast<int>(vlen) / element_bits);
        EXPECT_EQ(pir::IntAttr(dw, "nb"), nb);
        EXPECT_EQ(pir::IntAttr(packs.front(), "nb"), nb);
        EXPECT_EQ(dw->attribute<pir::StrAttribute>("data_format").AsString(), "NHWC");
        EXPECT_EQ(pir::IntArrayAttr(dw, "kernel_size"), (SpineDims{ 1, kernel }));
        EXPECT_EQ(pir::IntArrayAttr(dw, "strides"), (SpineDims{ 1, 1 }));
        EXPECT_EQ(pir::IntArrayAttr(dw, "dilations"), (SpineDims{ 1, 1 }));
        EXPECT_EQ(pir::IntArrayAttr(dw, "paddings"), (SpineDims{ 0, pad_l, 0, pad_r }));
        EXPECT_EQ(pir::IntArrayAttr(dw, "logical_weight_shape"), (SpineDims{ channels, 1, 1, kernel }));
        EXPECT_EQ(pir::ValueDims(dw->operand_source(1)), (SpineDims{ (channels + nb - 1) / nb, 1, kernel, nb }));
        EXPECT_TRUE(OptimizedGraph::OwnedByInit(dw->operand_source(1)));
        auto * unsqueeze = dw->operand_source(0).defining_op();
        ASSERT_NE(unsqueeze, nullptr);
        EXPECT_EQ(unsqueeze->name(), "pd_op.unsqueeze");
        EXPECT_EQ(pir::IntArrayAttr(unsqueeze, "axis"), (SpineDims{ 1 }));
        auto * squeeze = optimized.imported.outputs[0].defining_op();
        ASSERT_NE(squeeze, nullptr);
        EXPECT_EQ(squeeze->name(), "pd_op.squeeze");
        EXPECT_EQ(pir::IntArrayAttr(squeeze, "axis"), (SpineDims{ 1 }));
        EXPECT_EQ(squeeze->operand_source(0), dw->result(0));
        optimized.ExpectInitIndependentOfInputs();

        // Dynamic width redispatch must keep the packed weight and propagate 4D -> 3D extents.
        const auto packed_weight = dw->operand_source(1);
        auto       input         = optimized.imported.inputs.front();
        const auto type          = input.type().cast<pir::DenseTensorType>();
        for (const int64_t width : { 50, 85 }) {
            input.set_type(pir::DenseTensorType::get(dw->ir_context(), type.dtype(),
                                                     ::common::make_ddim(SpineDims{ 1, width, channels }),
                                                     type.data_layout(), type.lod(), type.offset()));
            cinn::tile_compiler::RunPassesInferShape(optimized.imported.program.get());
            EXPECT_EQ(pir::ValueDims(dw->operand_source(0)), (SpineDims{ 1, 1, width, channels }));
            EXPECT_EQ(pir::ValueDims(dw->result(0)), (SpineDims{ 1, 1, width, channels }));
            EXPECT_EQ(pir::ValueDims(optimized.imported.outputs[0]), (SpineDims{ 1, width, channels }));
            EXPECT_EQ(dw->operand_source(1), packed_weight);
        }
    }
}

TEST(OptimizerConvSpecialization, Conv1dDepthwiseRejectsRealOutputInt8AndSingleChannel) {
    // Real-output INT8 depthwise 1D conv must not select Conv2dDwOp (which only supports INT8 REQUANT).
    {
        SpineGraphTestBuilder builder("optimizer_dw_conv1d_real_int8");
        builder.AddInput("x", { 1, 16, 32 }, core::dtype::kFloat32);
        builder.AddInitializer("w", { 32, 1, 5 }, core::dtype::kInt8);
        builder.AddInitializer("ws", { 1 }, core::dtype::kFloat32);
        builder.AddTensor("wf", { 32, 1, 5 }, core::dtype::kFloat32);
        builder.AddNode("wdq", "DequantizeLinear", { "w", "ws" }, { "wf" });
        builder.AddOutput("y", { 1, 16, 32 }, core::dtype::kFloat32);
        auto & conv = builder.AddNode("conv", "Conv", { "x", "wf" }, { "y" });
        conv.AddAttribute("group", 32);
        conv.AddAttribute("pads", std::vector<int64_t>{ 2, 2 });
        OptimizedGraph optimized(builder.Build(),
                                 {
                                     { "w", Bytes(std::vector<int8_t>(32 * 5, 1)) },
                                     { "ws", Bytes<float>({ .25f }) }
        },
                                 /*default_consumer=*/true);
        EXPECT_TRUE(optimized.Forward("pd_op.conv2d_dw").empty());
        EXPECT_EQ(
            optimized.Forward("pd_op.conv1d_direct").size() + optimized.Forward("pd_op.conv1d_im2col_mmt4d").size(),
            1u);
    }
    // group == 1 with single channel is ordinary conv1d, not depthwise.
    {
        SpineGraphTestBuilder builder("optimizer_conv1d_group1_c1");
        builder.AddInput("x", { 1, 16, 1 }, core::dtype::kFloat32);
        builder.AddInitializer("w", { 1, 1, 3 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 1, 16, 1 }, core::dtype::kFloat32);
        auto & conv = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.AddAttribute("group", 1);
        conv.AddAttribute("pads", std::vector<int64_t>{ 1, 1 });
        OptimizedGraph optimized(builder.Build(),
                                 {
                                     { "w", Bytes(std::vector<float>(3, .25f)) }
        },
                                 true);
        EXPECT_TRUE(optimized.Forward("pd_op.conv2d_dw").empty());
        EXPECT_EQ(optimized.Forward("pd_op.conv1d_im2col_mmt4d").size(), 1u);
    }
}

TEST(OptimizerConvSpecialization, Conv3dKeepsSymbolicSpatialExtentsWithFixedReduction) {
    SpineGraphTestBuilder builder("optimizer_symbolic_conv3d");
    constexpr auto        dynamic = core::kSpineDynamicDim;
    builder.AddInput("x", { dynamic, dynamic, dynamic, dynamic, 4 }, core::dtype::kFloat32);
    builder.AddInitializer("w", { 6, 4, 3, 2, 1 }, core::dtype::kFloat32);
    builder.AddInitializer("b", { 6 }, core::dtype::kFloat32);
    builder.AddOutput("y", { dynamic, dynamic, dynamic, dynamic, 6 }, core::dtype::kFloat32);
    builder.AddNode("conv", "Conv", { "x", "w", "b" }, { "y" });
    auto source = builder.Build();
    ASSERT_TRUE(source->GetGraphInputs()[0]->IsDynamic());
    OptimizedGraph optimized(std::move(source), {
                                                    { "w", Bytes(std::vector<float>(144, .25f)) },
                                                    { "b", Bytes(std::vector<float>(6,   .5f))  }
    });
    const auto     convs = optimized.Forward("pd_op.conv3d_im2col_mmt4d");
    ASSERT_EQ(convs.size(), 1u);
    auto * conv = convs.front();
    EXPECT_EQ(conv->attribute<pir::StrAttribute>("data_format").AsString(), "NDHWC");
    EXPECT_EQ(pir::IntArrayAttr(conv, "kernel_size"), (SpineDims{ 3, 2, 1 }));
    EXPECT_EQ(pir::IntArrayAttr(conv, "logical_weight_shape"), (SpineDims{ 6, 4, 3, 2, 1 }));
    ASSERT_EQ(optimized.Prepared("pd_op.conv3d_mmt4d_pack_weight").size(), 1u);
    EXPECT_TRUE(OptimizedGraph::OwnedByInit(conv->operand_source(1)));
    EXPECT_TRUE(optimized.Forward("pd_op.conv3d").empty());
    EXPECT_EQ(optimized.imported.outputs[0], conv->result(0));
    const auto shape = pir::ValueDims(optimized.imported.outputs[0]);
    ASSERT_EQ(shape.size(), 5u);
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_LT(shape[i], 0);
    }
    EXPECT_EQ(shape.back(), 6);
    optimized.ExpectInitIndependentOfInputs();
}

TEST(OptimizerConvSpecialization, ExpandedConvKeepsTargetBlockingAndReductionWidth) {
    for (const int64_t kernel : { 3, 6, 7 }) {
        SCOPED_TRACE(kernel);
        const int64_t         pad           = kernel == 6 ? 0 : (kernel - 1) / 2;
        const int64_t         output_extent = (16 + 2 * pad - kernel) / 2 + 1;
        SpineGraphTestBuilder builder("optimizer_expanded_conv_target");
        InitializerData       data;
        builder.AddInput("x", { 1, 3, 16, 16 }, core::dtype::kInt8);
        builder.AddInitializer("w", { 17, 3, kernel, kernel }, core::dtype::kInt8);
        data["w"] = Bytes(std::vector<int8_t>(17 * 3 * kernel * kernel, 1));
        for (const auto * name : { "x", "w", "y" }) {
            const auto prefix = std::string(name);
            builder.AddInitializer(prefix + "s", {}, core::dtype::kFloat32);
            builder.AddInitializer(prefix + "z", {}, core::dtype::kInt8);
            data[prefix + "s"] = Bytes<float>({ .125f });
            data[prefix + "z"] = Bytes<int8_t>({ 0 });
        }
        builder.AddTensor("decoded", { 1, 3, 16, 16 }, core::dtype::kFloat32);
        builder.AddTensor("nhwc", { 1, 16, 16, 3 }, core::dtype::kFloat32);
        builder.AddTensor("weight", { 17, 3, kernel, kernel }, core::dtype::kFloat32);
        builder.AddTensor("real", { 1, output_extent, output_extent, 17 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 1, output_extent, output_extent, 17 }, core::dtype::kInt8);
        builder.AddNode("decode", "DequantizeLinear", { "x", "xs", "xz" }, { "decoded" });
        builder.AddNode("layout", "Transpose", { "decoded" }, { "nhwc" })
            .AddAttribute("perm", std::vector<int>{ 0, 2, 3, 1 });
        builder.AddNode("weight_decode", "DequantizeLinear", { "w", "ws", "wz" }, { "weight" });
        auto & conv     = builder.AddNode("conv", "Conv", { "nhwc", "weight" }, { "real" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", std::vector<int64_t>{ kernel, kernel });
        conv.AddAttribute("pads", std::vector<int64_t>{ pad, pad, pad, pad });
        conv.AddAttribute("strides", std::vector<int>{ 2, 2 });
        builder.AddNode("encode", "QuantizeLinear", { "real", "ys", "yz" }, { "y" });
        OptimizedGraph optimized(builder.Build(), data);
        const auto     convs = optimized.Forward("pd_op.conv2d_expand_im2col_mmt4d");
        ASSERT_EQ(convs.size(), 1u);
        auto *        op     = convs.front();
        const auto    caps   = DefaultTestCapabilities();
        const bool    narrow = caps.VlenBits() == 256;
        const bool    hp     = (pir::IntAttr(op, "epilogue") & paddle::dialect::SpineEpilogue::kHpAddBias) != 0;
        const int64_t mb = narrow ? 8 : hp ? 32 : 16, nb = narrow ? 16 : 32, kb = narrow ? 8 : 16;
        // Legacy selection uses the target's MMT4D block even for expansion.
        EXPECT_EQ(pir::IntAttr(op, "mb"), mb);
        EXPECT_EQ(pir::IntAttr(op, "nb"), nb);
        EXPECT_EQ(pir::IntAttr(op, "kb"), kb);
        const int64_t width_alignment = kb / 4;
        const int64_t width           = (kernel + width_alignment - 1) / width_alignment * width_alignment;
        EXPECT_EQ(pir::IntArrayAttr(op, "kernel_size"), (SpineDims{ kernel, width }));
        const auto packs = optimized.Prepared("pd_op.conv2d_mmt4d_pack_weight");
        ASSERT_EQ(packs.size(), 1u);
        EXPECT_EQ(pir::IntAttr(packs.front(), "nb"), nb);
        EXPECT_EQ(pir::IntAttr(packs.front(), "kb"), kb);
        EXPECT_EQ(pir::IntAttr(packs.front(), "kw_expand"), width);
        optimized.ExpectInitIndependentOfInputs();
        if (kernel == 6) {
            const auto permutes = optimized.Forward("pd_op.permute_expand_single_axis");
            ASSERT_EQ(permutes.size(), 1u);
            auto       input = optimized.imported.inputs.front();
            const auto type  = input.type().cast<pir::DenseTensorType>();
            for (const int64_t input_width : { 16, 17, 16 }) {
                SCOPED_TRACE(input_width);
                input.set_type(pir::DenseTensorType::get(op->ir_context(), type.dtype(),
                                                         ::common::make_ddim(SpineDims{ 1, 3, 16, input_width }),
                                                         type.data_layout(), type.lod(), type.offset()));
                cinn::tile_compiler::RunPassesInferShape(optimized.imported.program.get());
                // A stride tail is unused input, not permission to crop it via negative padding.
                const auto pads = pir::IntArrayAttr(permutes.front(), "paddings");
                EXPECT_GE(pads[3], 0);
                EXPECT_EQ(pir::ValueDims(op->result(0)), (SpineDims{ 1, output_extent, output_extent, 17 }));
                EXPECT_EQ(pir::IntAttr(op, "kb"), kb);
                EXPECT_EQ(optimized.Prepared("pd_op.conv2d_mmt4d_pack_weight").front(), packs.front());
            }
        }
    }
}

TEST(OptimizerConvSpecialization, SingleOutputPointwiseUsesDefaultOnlyReductionTuple) {
    constexpr auto dynamic = core::kSpineDynamicDim;
    for (int rank : { 1, 2, 3 }) {
        for (bool default_consumer : { false, true }) {
            SCOPED_TRACE(::testing::Message() << rank << " default=" << default_consumer);
            const int64_t channels = rank == 1 ? 3 : rank == 2 ? 5 : 17;
            SpineDims     input(rank + 2, dynamic), output(rank + 2, dynamic), weight(rank + 2, 1);
            input.back()  = channels;
            output.back() = 1;
            weight[1]     = channels;
            SpineGraphTestBuilder builder("optimizer_single_output_pointwise");
            builder.AddInput("x", input, core::dtype::kFloat32);
            builder.AddInitializer("w", weight, core::dtype::kFloat32);
            builder.AddOutput("y", output, core::dtype::kFloat32);
            auto & conv     = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            OptimizedGraph optimized(builder.Build(),
                                     {
                                         { "w", Bytes(std::vector<float>(channels, .25f)) }
            },
                                     default_consumer);
            const auto     prefix = "pd_op.conv" + std::to_string(rank) + "d";
            const auto     convs  = optimized.Forward(prefix + "_im2col_mmt4d");
            ASSERT_EQ(convs.size(), 1u);
            auto * algorithm = convs.front();
            EXPECT_EQ(pir::IntAttr(algorithm, "nb") == 1, default_consumer);
            if (!default_consumer) {
                continue;
            }
            EXPECT_EQ(pir::IntAttr(algorithm, "mb"), 1);
            EXPECT_EQ(pir::IntAttr(algorithm, "kb"), 1);
            EXPECT_FALSE(algorithm->attribute<pir::BoolAttribute>("perm_inner").data());
            EXPECT_EQ(pir::IntArrayAttr(algorithm, "logical_weight_shape"), weight);
            EXPECT_EQ(pir::ValueDims(algorithm->operand_source(1)), (SpineDims{ 1, 1, channels, 1, 1 }));
            EXPECT_TRUE(OptimizedGraph::OwnedByInit(algorithm->operand_source(1)));
            const auto packs = optimized.Prepared(prefix + "_mmt4d_pack_weight");
            ASSERT_EQ(packs.size(), 1u);
            const auto packed_weight = algorithm->operand_source(1);
            auto       current       = optimized.imported.inputs.front();
            const auto type          = current.type().cast<pir::DenseTensorType>();
            for (int64_t extent : { 2, 7, 3 }) {
                SpineDims concrete(rank + 2, extent);
                concrete[0]     = 2;
                concrete.back() = channels;
                current.set_type(pir::DenseTensorType::get(algorithm->ir_context(), type.dtype(),
                                                           ::common::make_ddim(concrete), type.data_layout(),
                                                           type.lod(), type.offset()));
                cinn::tile_compiler::RunPassesInferShape(optimized.imported.program.get());
                concrete.back() = 1;
                EXPECT_EQ(pir::ValueDims(algorithm->result(0)), concrete);
                EXPECT_EQ(algorithm->operand_source(1), packed_weight);
                EXPECT_EQ(optimized.Prepared(prefix + "_mmt4d_pack_weight").front(), packs.front());
            }
            optimized.ExpectInitIndependentOfInputs();
        }
    }
}

TEST(OptimizerConvSpecialization, ReductionTupleRejectsIneligibleNeighboringConvolutions) {
    for (const std::string kind : { "nonpointwise", "stride", "padding", "grouped", "fp16", "runtime_weight" }) {
        SCOPED_TRACE(kind);
        const auto            dtype  = kind == "fp16" ? core::dtype::kFloat16 : core::dtype::kFloat32;
        const int64_t         kernel = kind == "nonpointwise" ? 3 : 1;
        const int64_t         group  = kind == "grouped" ? 2 : 1;
        const int64_t         oc     = group == 2 ? 2 : 1;
        const int64_t         pad    = kind == "padding" ? 1 : 0;
        const int64_t         stride = kind == "stride" ? 2 : 1;
        const int64_t         extent = (7 + 2 * pad - kernel) / stride + 1;
        SpineGraphTestBuilder builder("optimizer_pointwise_neighbors");
        builder.AddInput("x", { 1, 7, 7, 6 }, dtype);
        const SpineDims shape{ oc, 6 / group, kernel, kernel };
        if (kind == "runtime_weight") {
            builder.AddInput("w", shape, dtype);
        } else {
            builder.AddInitializer("w", shape, dtype);
        }
        builder.AddOutput("y", { 1, extent, extent, oc }, dtype);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", static_cast<int>(group));
        conv.AddAttribute("strides", std::vector<int64_t>{ stride, stride });
        conv.AddAttribute("pads", std::vector<int64_t>{ pad, pad, pad, pad });
        InitializerData data;
        if (kind != "runtime_weight") {
            const auto count = oc * (6 / group) * kernel * kernel;
            data["w"]        = dtype == core::dtype::kFloat16 ? Bytes(std::vector<uint16_t>(count, 0x3400)) :
                                                                Bytes(std::vector<float>(count, .25f));
        }
        OptimizedGraph optimized(builder.Build(), data, true);
        const auto     algorithms = optimized.Forward("pd_op.conv2d_im2col_mmt4d");
        ASSERT_EQ(algorithms.size(), 1u);
        auto * output = optimized.imported.outputs.at(0).defining_op();
        EXPECT_EQ(output, algorithms.front());
        EXPECT_NE(pir::IntAttr(output, "nb"), 1);
    }
}

TEST(OptimizerConvSpecialization, ReductionRejectsConflictingExplicitPaddingAliasInSymbolicPir) {
    constexpr auto        dynamic = core::kSpineDynamicDim;
    SpineGraphTestBuilder builder("optimizer_pointwise_padding_alias");
    builder.AddInput("x", { 1, dynamic, dynamic, 5 }, core::dtype::kFloat32);
    builder.AddInitializer("w", { 1, 5, 1, 1 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 1, dynamic, dynamic, 1 }, core::dtype::kFloat32);
    auto & conv     = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    auto graph      = builder.Build();
    auto imported   = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(
        *graph, {
                    { "w", Bytes(std::vector<float>(5, .25f)) }
    });
    cinn::tile_compiler::RunPassesFrontendCommon(imported);
    for (auto & op : *imported.program->block()) {
        if (op.name() != "pd_op.conv2d") {
            continue;
        }
        std::vector<pir::Attribute> values(4, pir::Int64Attribute::get(op.ir_context(), 1));
        op.set_attribute("paddings", pir::ArrayAttribute::get(op.ir_context(), values));
    }
    cinn::hlir::framework::TargetSpecializationOptions specialization_options;
    specialization_options.algorithms.fp32_conv_reduction = true;
    cinn::hlir::framework::RunPassesTargetSpecialization(imported, DefaultTestTarget(), specialization_options);
    size_t algorithms = 0;
    for (auto & op : *imported.program->block()) {
        if (op.name() == "pd_op.conv2d_im2col_mmt4d") {
            ++algorithms;
            EXPECT_NE(pir::IntAttr(&op, "nb"), 1);
        }
    }
    EXPECT_EQ(algorithms, 1u);
}

TEST(OptimizerConvSpecialization, Conv2dGroupedDepthwiseSpecializesAllDtypesAndMultipliers) {
    constexpr auto dynamic = core::kSpineDynamicDim;
    const auto     caps    = DefaultTestCapabilities();
    const auto     vlen    = caps.VlenBits();
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt8 }) {
        const int element_bits = dtype == core::dtype::kFloat32 ? 32 : dtype == core::dtype::kFloat16 ? 16 : 8;
        const int max_nb       = !caps.HasRvv() ? (element_bits == 32 ? 32 : 64) :
                                                  static_cast<int>(cinn::backends::GdwChannelCapacity(vlen, element_bits));
        for (const int64_t mult : { int64_t(2), int64_t(4) }) {
            for (const int64_t cin : { int64_t(16), int64_t(24), int64_t(25), int64_t(35), int64_t(64), int64_t(96) }) {
                const int64_t cout = cin * mult;
                SCOPED_TRACE(::testing::Message() << core::DTypeName(dtype) << " M=" << mult << " cin=" << cin);
                SpineGraphTestBuilder builder("optimizer_gdw_conv2d");
                InitializerData       data;
                builder.AddInput("x", { 1, dynamic, dynamic, cin }, dtype);
                builder.AddInitializer("w", { cout, 1, 7, 7 }, dtype);
                data["w"]          = std::vector<uint8_t>(cout * 49 * core::DTypeBytes(dtype), 1);
                std::string x_name = "x", w_name = "w", y_name = "y";
                if (dtype == core::dtype::kInt8) {
                    for (const auto * name : { "x", "w", "y" }) {
                        const std::string p(name);
                        builder.AddInitializer(p + "s", { 1 }, core::dtype::kFloat32);
                        builder.AddInitializer(p + "z", { 1 }, core::dtype::kInt8);
                        data[p + "s"] = Bytes<float>({ .25f });
                        data[p + "z"] = Bytes<int8_t>({ p == "x" ? int8_t(3) : int8_t(0) });
                    }
                    builder.AddTensor("xf", { 1, dynamic, dynamic, cin }, core::dtype::kFloat32);
                    builder.AddTensor("wf", { cout, 1, 7, 7 }, core::dtype::kFloat32);
                    builder.AddTensor("yf", { 1, dynamic, dynamic, cout }, core::dtype::kFloat32);
                    builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xf" });
                    builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wf" });
                    x_name = "xf";
                    w_name = "wf";
                    y_name = "yf";
                }
                builder.AddOutput("y", { 1, dynamic, dynamic, cout }, dtype);
                auto & conv     = builder.AddNode("conv", "Conv", { x_name, w_name }, { y_name });
                conv.OpDomain() = framework::kMSInternalNHWCDomain;
                conv.AddAttribute("group", static_cast<int>(cin));
                conv.AddAttribute("kernel_shape", std::vector<int64_t>{ 7, 7 });
                conv.AddAttribute("strides", std::vector<int64_t>{ 2, 2 });
                conv.AddAttribute("pads", std::vector<int64_t>{ 3, 3, 3, 3 });
                if (dtype == core::dtype::kInt8) {
                    builder.AddNode("yq", "QuantizeLinear", { "yf", "ys", "yz" }, { "y" });
                }
                OptimizedGraph optimized(builder.Build(), data, /*default_consumer=*/false);
                const auto     gdws  = optimized.Forward("pd_op.conv2d_gdw");
                const auto     packs = optimized.Prepared("pd_op.conv2d_gdw_pack_weight");
                ASSERT_EQ(gdws.size(), 1u);
                ASSERT_EQ(packs.size(), 1u);
                EXPECT_TRUE(optimized.Forward("pd_op.conv2d").empty());
                EXPECT_TRUE(optimized.Forward("pd_op.conv2d_dw").empty());
                EXPECT_TRUE(optimized.Forward("pd_op.conv2d_im2col_mmt4d").empty());
                EXPECT_TRUE(optimized.Forward("pd_op.conv2d_direct").empty());

                const int preferred = cin <= 24 ? 16 : cin <= 48 ? 32 : 64;
                const int nb        = std::min(preferred, max_nb);
                if (dtype == core::dtype::kFloat32) {
                    EXPECT_LE(nb, 32);
                }
                const int64_t nc  = (cin + nb - 1) / nb;
                auto *        gdw = gdws.front();
                EXPECT_EQ(pir::IntAttr(gdw, "nb"), nb);
                EXPECT_EQ(pir::IntAttr(gdw, "multiplier"), mult);
                EXPECT_EQ(pir::IntAttr(packs.front(), "nb"), nb);
                EXPECT_EQ(pir::IntAttr(packs.front(), "multiplier"), mult);
                EXPECT_EQ(pir::IntArrayAttr(gdw, "logical_weight_shape"), (SpineDims{ cout, 1, 7, 7 }));
                EXPECT_EQ(pir::ValueDims(gdw->operand_source(1)), (SpineDims{ nc, 7, 7, mult, nb }));
                EXPECT_TRUE(OptimizedGraph::OwnedByInit(gdw->operand_source(1)));
                if (dtype == core::dtype::kInt8) {
                    const auto colsums = optimized.Prepared("pd_op.col_sum");
                    ASSERT_EQ(colsums.size(), 1u);
                    EXPECT_EQ(colsums.front()->attribute<pir::StrAttribute>("weight_format").AsString(),
                              "nc_kh_kw_m_nb");
                    EXPECT_EQ(pir::ValueDims(gdw->operand_source(7)), (SpineDims{ nc, mult * nb }));
                }
                optimized.ExpectInitIndependentOfInputs();

                // Verify dynamic H/W shape inference preserves packed weight & computes exact output dims.
                auto       input = optimized.imported.inputs.front();
                const auto type  = input.type().cast<pir::DenseTensorType>();
                for (const int64_t hw : { int64_t(16), int64_t(33) }) {
                    input.set_type(pir::DenseTensorType::get(gdw->ir_context(), type.dtype(),
                                                             ::common::make_ddim(SpineDims{ 1, hw, hw, cin }),
                                                             type.data_layout(), type.lod(), type.offset()));
                    cinn::tile_compiler::RunPassesInferShape(optimized.imported.program.get());
                    const int64_t oh = (hw + 6 - 7) / 2 + 1;
                    EXPECT_EQ(pir::ValueDims(gdw->result(0)), (SpineDims{ 1, oh, oh, cout }));
                }
            }
        }
    }
}

TEST(OptimizerConvSpecialization, Conv1dGroupedDepthwiseSpecializesToConv2dGdwWithRankViews) {
    constexpr auto dynamic = core::kSpineDynamicDim;
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt8 }) {
        for (const int64_t mult : { int64_t(2), int64_t(4) }) {
            SCOPED_TRACE(::testing::Message() << core::DTypeName(dtype) << " M=" << mult);
            const int64_t         cin = 48, cout = cin * mult, kernel = 7, pad_l = 3, pad_r = 3;
            SpineGraphTestBuilder builder("optimizer_gdw_conv1d");
            InitializerData       data;
            builder.AddInput("x", { dynamic, dynamic, cin }, dtype);
            builder.AddInitializer("w", { cout, 1, kernel }, dtype);
            data["w"]          = std::vector<uint8_t>(cout * kernel * core::DTypeBytes(dtype), 1);
            std::string x_name = "x", w_name = "w", y_name = "y";
            if (dtype == core::dtype::kInt8) {
                for (const auto * name : { "x", "w", "y" }) {
                    const std::string p(name);
                    builder.AddInitializer(p + "s", { 1 }, core::dtype::kFloat32);
                    builder.AddInitializer(p + "z", { 1 }, core::dtype::kInt8);
                    data[p + "s"] = Bytes<float>({ .25f });
                    data[p + "z"] = Bytes<int8_t>({ 0 });
                }
                builder.AddTensor("xf", { dynamic, dynamic, cin }, core::dtype::kFloat32);
                builder.AddTensor("wf", { cout, 1, kernel }, core::dtype::kFloat32);
                builder.AddTensor("yf", { dynamic, dynamic, cout }, core::dtype::kFloat32);
                builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xf" });
                builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wf" });
                x_name = "xf";
                w_name = "wf";
                y_name = "yf";
            }
            builder.AddOutput("y", { dynamic, dynamic, cout }, dtype);
            auto & conv = builder.AddNode("conv", "Conv", { x_name, w_name }, { y_name });
            conv.AddAttribute("group", static_cast<int>(cin));
            conv.AddAttribute("kernel_shape", std::vector<int64_t>{ kernel });
            conv.AddAttribute("strides", std::vector<int64_t>{ 2 });
            conv.AddAttribute("dilations", std::vector<int64_t>{ 1 });
            conv.AddAttribute("pads", std::vector<int64_t>{ pad_l, pad_r });
            if (dtype == core::dtype::kInt8) {
                builder.AddNode("yq", "QuantizeLinear", { "yf", "ys", "yz" }, { "y" });
            }
            OptimizedGraph optimized(builder.Build(), data, /*default_consumer=*/true);
            const auto     gdws  = optimized.Forward("pd_op.conv2d_gdw");
            const auto     packs = optimized.Prepared("pd_op.conv2d_gdw_pack_weight");
            ASSERT_EQ(gdws.size(), 1u);
            ASSERT_EQ(packs.size(), 1u);
            EXPECT_TRUE(optimized.Forward("pd_op.conv1d").empty());
            EXPECT_TRUE(optimized.Forward("pd_op.conv1d_im2col_mmt4d").empty());

            auto *        gdw = gdws.front();
            const int64_t nb  = pir::IntAttr(gdw, "nb");
            const int64_t nc  = (cin + nb - 1) / nb;
            EXPECT_EQ(pir::IntAttr(gdw, "multiplier"), mult);
            EXPECT_EQ(pir::IntArrayAttr(gdw, "kernel_size"), (SpineDims{ 1, kernel }));
            EXPECT_EQ(pir::IntArrayAttr(gdw, "strides"), (SpineDims{ 1, 2 }));
            EXPECT_EQ(pir::IntArrayAttr(gdw, "paddings"), (SpineDims{ 0, pad_l, 0, pad_r }));
            EXPECT_EQ(pir::IntArrayAttr(gdw, "logical_weight_shape"), (SpineDims{ cout, 1, 1, kernel }));
            EXPECT_EQ(pir::ValueDims(gdw->operand_source(1)), (SpineDims{ nc, 1, kernel, mult, nb }));
            auto * unsqueeze = gdw->operand_source(0).defining_op();
            ASSERT_NE(unsqueeze, nullptr);
            EXPECT_EQ(unsqueeze->name(), "pd_op.unsqueeze");
            EXPECT_EQ(pir::IntArrayAttr(unsqueeze, "axis"), (SpineDims{ 1 }));
            auto * squeeze = optimized.imported.outputs[0].defining_op();
            ASSERT_NE(squeeze, nullptr);
            EXPECT_EQ(squeeze->name(), "pd_op.squeeze");
            EXPECT_EQ(pir::IntArrayAttr(squeeze, "axis"), (SpineDims{ 1 }));
            EXPECT_EQ(squeeze->operand_source(0), gdw->result(0));
            optimized.ExpectInitIndependentOfInputs();

            auto       input = optimized.imported.inputs.front();
            const auto type  = input.type().cast<pir::DenseTensorType>();
            for (const int64_t width : { int64_t(21), int64_t(64) }) {
                input.set_type(pir::DenseTensorType::get(gdw->ir_context(), type.dtype(),
                                                         ::common::make_ddim(SpineDims{ 1, width, cin }),
                                                         type.data_layout(), type.lod(), type.offset()));
                cinn::tile_compiler::RunPassesInferShape(optimized.imported.program.get());
                const int64_t ow = (width + pad_l + pad_r - kernel) / 2 + 1;
                EXPECT_EQ(pir::ValueDims(gdw->result(0)), (SpineDims{ 1, 1, ow, cout }));
                EXPECT_EQ(pir::ValueDims(optimized.imported.outputs[0]), (SpineDims{ 1, ow, cout }));
            }
        }
    }
}

TEST(OptimizerConvSpecialization, ConvGroupedDepthwiseRejectsIneligibleCases) {
    // 1. Unsupported multipliers M in {3, 5, 8} stay on MMT4D/Direct.
    for (const int64_t mult : { int64_t(3), int64_t(5), int64_t(8) }) {
        SCOPED_TRACE(mult);
        const int64_t         cin = 16, cout = cin * mult;
        SpineGraphTestBuilder builder("optimizer_gdw_bad_mult");
        builder.AddInput("x", { 1, 8, 8, cin }, core::dtype::kFloat16);
        builder.AddInitializer("w", { cout, 1, 3, 3 }, core::dtype::kFloat16);
        builder.AddOutput("y", { 1, 8, 8, cout }, core::dtype::kFloat16);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", static_cast<int>(cin));
        conv.AddAttribute("pads", std::vector<int64_t>{ 1, 1, 1, 1 });
        OptimizedGraph optimized(builder.Build(), {
                                                      { "w", std::vector<uint8_t>(cout * 9 * 2, 0) }
        });
        EXPECT_TRUE(optimized.Forward("pd_op.conv2d_gdw").empty());
        EXPECT_EQ(
            optimized.Forward("pd_op.conv2d_im2col_mmt4d").size() + optimized.Forward("pd_op.conv2d_direct").size(),
            1u);
    }
    // 2. group == 1 with C_in = 1, C_out = 2 is standard conv, not GDW.
    {
        SpineGraphTestBuilder builder("optimizer_gdw_group1");
        builder.AddInput("x", { 1, 8, 8, 1 }, core::dtype::kFloat32);
        builder.AddInitializer("w", { 2, 1, 3, 3 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 1, 8, 8, 2 }, core::dtype::kFloat32);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", 1);
        conv.AddAttribute("pads", std::vector<int64_t>{ 1, 1, 1, 1 });
        OptimizedGraph optimized(builder.Build(), {
                                                      { "w", Bytes(std::vector<float>(18, .25f)) }
        });
        EXPECT_TRUE(optimized.Forward("pd_op.conv2d_gdw").empty());
        EXPECT_EQ(
            optimized.Forward("pd_op.conv2d_im2col_mmt4d").size() + optimized.Forward("pd_op.conv2d_direct").size(),
            1u);
    }
    // 3. weight.shape[1] > 1 (ordinary grouped conv with ICg = 2) must not select GDW.
    {
        SpineGraphTestBuilder builder("optimizer_gdw_icg2");
        builder.AddInput("x", { 1, 8, 8, 8 }, core::dtype::kFloat32);
        builder.AddInitializer("w", { 16, 2, 3, 3 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 1, 8, 8, 16 }, core::dtype::kFloat32);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", 4);
        conv.AddAttribute("pads", std::vector<int64_t>{ 1, 1, 1, 1 });
        OptimizedGraph optimized(builder.Build(), {
                                                      { "w", Bytes(std::vector<float>(16 * 2 * 9, .25f)) }
        });
        EXPECT_TRUE(optimized.Forward("pd_op.conv2d_gdw").empty());
        EXPECT_EQ(
            optimized.Forward("pd_op.conv2d_im2col_mmt4d").size() + optimized.Forward("pd_op.conv2d_direct").size(),
            1u);
    }
    // 4. Real-output INT8 (dynamic weight-only AND static DQ(x)+DQ(w)->f32) must not select GDW (2D and 1D).
    {
        SpineGraphTestBuilder builder("optimizer_gdw_real_int8_2d");
        builder.AddInput("x", { 1, 8, 8, 16 }, core::dtype::kFloat32);
        builder.AddInitializer("w", { 32, 1, 3, 3 }, core::dtype::kInt8);
        builder.AddInitializer("ws", { 1 }, core::dtype::kFloat32);
        builder.AddTensor("wf", { 32, 1, 3, 3 }, core::dtype::kFloat32);
        builder.AddNode("wdq", "DequantizeLinear", { "w", "ws" }, { "wf" });
        builder.AddOutput("y", { 1, 8, 8, 32 }, core::dtype::kFloat32);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "wf" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", 16);
        conv.AddAttribute("pads", std::vector<int64_t>{ 1, 1, 1, 1 });
        OptimizedGraph optimized(builder.Build(),
                                 {
                                     { "w", Bytes(std::vector<int8_t>(32 * 9, 1)) },
                                     { "ws", Bytes<float>({ .25f }) }
        },
                                 /*default_consumer=*/true);
        EXPECT_TRUE(optimized.Forward("pd_op.conv2d_gdw").empty());
        EXPECT_EQ(
            optimized.Forward("pd_op.conv2d_im2col_mmt4d").size() + optimized.Forward("pd_op.conv2d_direct").size(),
            1u);
    }
    {
        SpineGraphTestBuilder builder("optimizer_gdw_static_real_int8_2d");
        builder.AddInput("x", { 1, 8, 8, 16 }, core::dtype::kInt8);
        builder.AddInitializer("xs", { 1 }, core::dtype::kFloat32);
        builder.AddInitializer("xz", { 1 }, core::dtype::kInt8);
        builder.AddTensor("xf", { 1, 8, 8, 16 }, core::dtype::kFloat32);
        builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xf" });
        builder.AddInitializer("w", { 32, 1, 3, 3 }, core::dtype::kInt8);
        builder.AddInitializer("ws", { 1 }, core::dtype::kFloat32);
        builder.AddInitializer("wz", { 1 }, core::dtype::kInt8);
        builder.AddTensor("wf", { 32, 1, 3, 3 }, core::dtype::kFloat32);
        builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wf" });
        builder.AddOutput("y", { 1, 8, 8, 32 }, core::dtype::kFloat32);
        auto & conv     = builder.AddNode("conv", "Conv", { "xf", "wf" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", 16);
        conv.AddAttribute("pads", std::vector<int64_t>{ 1, 1, 1, 1 });
        OptimizedGraph optimized(builder.Build(),
                                 {
                                     { "xs", Bytes<float>({ .25f }) },
                                     { "xz", Bytes<int8_t>({ 0 }) },
                                     { "w", Bytes(std::vector<int8_t>(32 * 9, 1)) },
                                     { "ws", Bytes<float>({ .25f }) },
                                     { "wz", Bytes<int8_t>({ 0 }) }
        },
                                 /*default_consumer=*/true);
        EXPECT_TRUE(optimized.Forward("pd_op.conv2d_gdw").empty());
        EXPECT_EQ(
            optimized.Forward("pd_op.conv2d_im2col_mmt4d").size() + optimized.Forward("pd_op.conv2d_direct").size(),
            1u);
    }
    {
        SpineGraphTestBuilder builder("optimizer_gdw_real_int8_1d");
        builder.AddInput("x", { 1, 16, 16 }, core::dtype::kFloat32);
        builder.AddInitializer("w", { 32, 1, 5 }, core::dtype::kInt8);
        builder.AddInitializer("ws", { 1 }, core::dtype::kFloat32);
        builder.AddTensor("wf", { 32, 1, 5 }, core::dtype::kFloat32);
        builder.AddNode("wdq", "DequantizeLinear", { "w", "ws" }, { "wf" });
        builder.AddOutput("y", { 1, 16, 32 }, core::dtype::kFloat32);
        auto & conv = builder.AddNode("conv", "Conv", { "x", "wf" }, { "y" });
        conv.AddAttribute("group", 16);
        conv.AddAttribute("pads", std::vector<int64_t>{ 2, 2 });
        OptimizedGraph optimized(builder.Build(),
                                 {
                                     { "w", Bytes(std::vector<int8_t>(32 * 5, 1)) },
                                     { "ws", Bytes<float>({ .25f }) }
        },
                                 /*default_consumer=*/true);
        EXPECT_TRUE(optimized.Forward("pd_op.conv2d_gdw").empty());
        EXPECT_EQ(
            optimized.Forward("pd_op.conv1d_im2col_mmt4d").size() + optimized.Forward("pd_op.conv1d_direct").size(),
            1u);
    }
    // 5. Negative padding (2D and 1D) and non-NHWC/non-NWC layout in PIR must stay off Conv2dGdwOp.
    for (const bool is_1d : { false, true }) {
        SCOPED_TRACE(is_1d ? "neg_pad_1d" : "neg_pad_2d");
        SpineGraphTestBuilder builder(is_1d ? "optimizer_gdw_neg_pad_1d" : "optimizer_gdw_neg_pad_2d");
        if (is_1d) {
            builder.AddInput("x", { 1, 16, 16 }, core::dtype::kFloat32);
            builder.AddInitializer("w", { 32, 1, 3 }, core::dtype::kFloat32);
            builder.AddOutput("y", { 1, 12, 32 }, core::dtype::kFloat32);
        } else {
            builder.AddInput("x", { 1, 8, 8, 16 }, core::dtype::kFloat32);
            builder.AddInitializer("w", { 32, 1, 3, 3 }, core::dtype::kFloat32);
            builder.AddOutput("y", { 1, 4, 4, 32 }, core::dtype::kFloat32);
        }
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", 16);
        auto graph    = builder.Build();
        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(
            *graph, {
                        { "w", Bytes(std::vector<float>(is_1d ? 32 * 3 : 32 * 9, .25f)) }
        });
        cinn::tile_compiler::RunPassesFrontendCommon(imported);
        for (auto & op : *imported.program->block()) {
            if (op.name() == "pd_op.conv2d" || op.name() == "pd_op.conv1d") {
                std::vector<pir::Attribute> neg(is_1d ? 2 : 4, pir::Int64Attribute::get(op.ir_context(), -1));
                op.set_attribute("pads", pir::ArrayAttribute::get(op.ir_context(), neg));
            }
        }
        cinn::hlir::framework::RunPassesTargetSpecialization(imported, DefaultTestTarget());
        size_t gdw_count = 0, fallback_count = 0;
        for (auto & op : *imported.program->block()) {
            gdw_count += (op.name() == "pd_op.conv2d_gdw");
            fallback_count += (op.name() == "pd_op.conv2d_im2col_mmt4d" || op.name() == "pd_op.conv1d_im2col_mmt4d" ||
                               op.name() == "pd_op.conv2d_direct" || op.name() == "pd_op.conv1d_direct");
        }
        EXPECT_EQ(gdw_count, 0u);
        EXPECT_EQ(fallback_count, 1u);
    }
    // 6. Non-NHWC ("NCHW") and non-NWC ("NCW") data_format in PIR must not select Conv2dGdwOp.
    for (const bool is_1d : { false, true }) {
        SCOPED_TRACE(is_1d ? "ncw_1d" : "nchw_2d");
        SpineGraphTestBuilder builder(is_1d ? "optimizer_gdw_ncw" : "optimizer_gdw_nchw");
        if (is_1d) {
            builder.AddInput("x", { 1, 16, 12 }, core::dtype::kFloat32);
            builder.AddInitializer("w", { 32, 1, 3 }, core::dtype::kFloat32);
            builder.AddOutput("y", { 1, 32, 12 }, core::dtype::kFloat32);
        } else {
            builder.AddInput("x", { 1, 16, 8, 8 }, core::dtype::kFloat32);
            builder.AddInitializer("w", { 32, 1, 3, 3 }, core::dtype::kFloat32);
            builder.AddOutput("y", { 1, 32, 8, 8 }, core::dtype::kFloat32);
        }
        auto & conv = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.AddAttribute("group", 16);
        conv.AddAttribute("pads", is_1d ? std::vector<int64_t>{ 1, 1 } : std::vector<int64_t>{ 1, 1, 1, 1 });
        auto graph    = builder.Build();
        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(
            *graph, {
                        { "w", Bytes(std::vector<float>(is_1d ? 32 * 3 : 32 * 9, .25f)) }
        });
        for (auto & op : *imported.program->block()) {
            if (op.name() == "pd_op.conv2d" || op.name() == "pd_op.conv1d") {
                op.set_attribute("data_format", pir::StrAttribute::get(op.ir_context(), is_1d ? "NCW" : "NCHW"));
            }
        }
        cinn::hlir::framework::RunPassesTargetSpecialization(imported, DefaultTestTarget());
        size_t gdw_count = 0, fallback_count = 0;
        for (auto & op : *imported.program->block()) {
            gdw_count += (op.name() == "pd_op.conv2d_gdw");
            fallback_count += (op.name() == "pd_op.conv2d_im2col_mmt4d" || op.name() == "pd_op.conv1d_im2col_mmt4d" ||
                               op.name() == "pd_op.conv2d_direct" || op.name() == "pd_op.conv1d_direct");
        }
        EXPECT_EQ(gdw_count, 0u);
        EXPECT_EQ(fallback_count, 1u);
    }
    // 7. Dynamic output channel (shape[3] < 0) in PIR must fall back cleanly instead of throwing in Build.
    {
        SpineGraphTestBuilder builder("optimizer_gdw_dyn_oc");
        builder.AddInput("x", { 1, 8, 8, 16 }, core::dtype::kFloat32);
        builder.AddInitializer("w", { 32, 1, 3, 3 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 1, 8, 8, 32 }, core::dtype::kFloat32);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", 16);
        conv.AddAttribute("pads", std::vector<int64_t>{ 1, 1, 1, 1 });
        auto graph    = builder.Build();
        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(
            *graph, {
                        { "w", Bytes(std::vector<float>(32 * 9, .25f)) }
        });
        cinn::tile_compiler::RunPassesFrontendCommon(imported);
        for (auto & op : *imported.program->block()) {
            if (op.name() == "pd_op.conv2d") {
                const auto ot = op.result(0).type().cast<pir::DenseTensorType>();
                op.result(0).set_type(pir::DenseTensorType::get(
                    op.ir_context(), ot.dtype(), ::common::make_ddim(SpineDims{ 1, 8, 8, core::kSpineDynamicDim }),
                    ot.data_layout(), ot.lod(), ot.offset()));
            }
        }
        EXPECT_THROW(cinn::hlir::framework::RunPassesTargetSpecialization(imported, DefaultTestTarget()),
                     std::exception);
        size_t gdw_count = 0;
        for (auto & op : *imported.program->block()) {
            gdw_count += (op.name() == "pd_op.conv2d_gdw");
        }
        EXPECT_EQ(gdw_count, 0u);
    }
}
}  // namespace spacemit::optimizer_test
