// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Preset model builders built on top of SpineGraphTestBuilder. The block
// topologies below mirror exported ResNet50, MobileNetV2 and EfficientNet-B0
// blocks: ResNet uses a 1x1/3x3/1x1 bottleneck, MobileNetV2 uses
// a depthwise-separable inverted residual with relu6 (Clip), and EfficientNet
// uses an MBConv block with a squeeze-and-excitation branch. All activations
// are NHWC ({N,H,W,C}); conv weights keep ONNX's {C_out, C_in/group, kh, kw},
// and conv/pool nodes carry `data_format=NHWC`.

#include "spine_model_test_builder.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "spine_graph_test_builder.h"
#include "spine_graph_test_helpers.h"
#include <onnxruntime_cxx_api.h>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

std::unique_ptr<::spacemit::framework::SpineGraph> BuildBatchSwapGather(const SpineDims & shape) {
    if (shape.empty() || shape.front() != 2 ||
        std::any_of(shape.begin(), shape.end(), [](int64_t extent) { return extent <= 0; })) {
        throw std::invalid_argument("batch swap requires two positive-sized batches");
    }
    SpineGraphTestBuilder builder("batch_swap_gather");
    builder.AddInput("x", shape, ::spacemit::core::dtype::kFloat16);
    builder.AddInitializer("indices", { 2 }, ::spacemit::core::dtype::kInt64);
    builder.AddOutput("y", shape, ::spacemit::core::dtype::kFloat16);
    builder.AddNode("gather", "Gather", { "x", "indices" }, { "y" }).AddAttribute("axis", 0);
    return builder.Build();
}

namespace {

using Dims = SpineDims;

using test_helpers::AddActivationQdq;
using test_helpers::AddConcatNode;
using test_helpers::AddConvNode;
using test_helpers::AddFlattenNode;
using test_helpers::AddGemmNode;
using test_helpers::AddGlobalAveragePoolNode;
using test_helpers::AddPoolNode;
using test_helpers::AddSplitNode;
using test_helpers::AddTransposeNode;
using test_helpers::AddWeightDequantize;

// --- ResNet bottleneck ----------------------------------------------------

std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetBlockBody(ModelPrecision      precision,
                                                                        const std::string & name) {
    SpineGraphTestBuilder builder(name);
    const bool            quantized = precision == ModelPrecision::kQdqInt8;
    const auto            dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;

    // All precisions share the pooled projection bottleneck. Only its final
    // result leaves the graph; the pooled feature feeds both residual paths.
    const Dims input_shape{ 1, 112, 112, 64 };
    const Dims hidden_shape{ 1, input_shape[1] / 2, input_shape[2] / 2, input_shape[3] };
    const Dims output_shape{ 1, hidden_shape[1], hidden_shape[2], 256 };
    builder.AddInput("x", input_shape, dtype);

    const auto weight = [&](const std::string & tensor, const std::string & bias, const Dims & shape) {
        std::string result = tensor;
        if (quantized) {
            result = AddWeightDequantize(builder, tensor, shape, { shape[0] });
        } else {
            builder.AddInitializer(tensor, shape, dtype);
        }
        builder.AddInitializer(bias, { shape[0] }, dtype);
        return result;
    };
    const auto w1 = weight("w1", "b1", { hidden_shape[3], input_shape[3], 1, 1 });
    const auto w2 = weight("w2", "b2", { hidden_shape[3], hidden_shape[3], 3, 3 });
    const auto w3 = weight("w3", "b3", { output_shape[3], hidden_shape[3], 1, 1 });
    const auto ws = weight("w_skip", "b_skip", { output_shape[3], hidden_shape[3], 1, 1 });

    builder.AddTensor("pooled", hidden_shape, dtype);
    builder.AddTensor("c1", hidden_shape, dtype);
    builder.AddTensor("c2", hidden_shape, dtype);
    builder.AddTensor("c3", output_shape, dtype);
    builder.AddTensor("skip", output_shape, dtype);
    builder.AddTensor("a", output_shape, dtype);

    // Synthetic signed QDQ ranges do not imply Relu or numerical equivalence
    // to the float model. Float activation placement remains unchanged.
    const auto activation = [&](const std::string & tensor, const Dims & shape, const std::string & relu = "",
                                const std::string & result = "") {
        if (quantized) {
            return AddActivationQdq(builder, tensor, shape);
        }
        if (relu.empty()) {
            return tensor;
        }
        builder.AddTensor(result, shape, dtype);
        builder.AddNode(relu, "Relu", { tensor }, { result });
        return result;
    };
    const auto x = activation("x", input_shape);
    AddPoolNode(builder, "pool", "MaxPool", { x }, { "pooled" }, { 3, 3 }, { 2, 2 }, { 1, 1, 1, 1 });
    const auto pooled = activation("pooled", hidden_shape);
    AddConvNode(builder, "conv1", { pooled, w1, "b1" }, { "c1" }, { 0, 0, 0, 0 });
    const auto c1 = activation("c1", hidden_shape, "relu1", "r1");
    AddConvNode(builder, "conv2", { c1, w2, "b2" }, { "c2" }, { 1, 1, 1, 1 });
    const auto c2 = activation("c2", hidden_shape, "relu2", "r2");
    AddConvNode(builder, "conv3", { c2, w3, "b3" }, { "c3" }, { 0, 0, 0, 0 });
    const auto c3 = activation("c3", output_shape);
    AddConvNode(builder, "conv_skip", { pooled, ws, "b_skip" }, { "skip" }, { 0, 0, 0, 0 });
    const auto skip = activation("skip", output_shape);
    builder.AddNode("add", "Add", { c3, skip }, { "a" });
    const auto out = activation("a", output_shape, "relu3", "out");
    builder.MarkOutput(out);

    return builder.Build();
}

// --- ResNet head (stem + first bottleneck) ---------------------------------

// The real resnet50 head as the EP sees it: the layout transform inserts the
// NCHW -> NHWC transpose on the 1x3x224x224 input, then the stem
// (Conv7x7 s2 p3 -> Relu -> MaxPool3x3 s2 p1) feeds the first bottleneck block,
// whose channel expansion (64 -> 256) forces a 1x1 downsample shortcut.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetHeadPlain(DLDataType dtype, const std::string & name) {
    SpineGraphTestBuilder builder(name);

    builder.AddInput("x", { 1, 3, 224, 224 }, dtype);
    builder.AddTensor("x_t", { 1, 224, 224, 3 }, dtype);

    builder.AddInitializer("w", { 64, 3, 7, 7 }, dtype);
    builder.AddInitializer("b", { 64 }, dtype);
    builder.AddInitializer("w1", { 64, 64, 1, 1 }, dtype);
    builder.AddInitializer("b1", { 64 }, dtype);
    builder.AddInitializer("w2", { 64, 64, 3, 3 }, dtype);
    builder.AddInitializer("b2", { 64 }, dtype);
    builder.AddInitializer("w3", { 256, 64, 1, 1 }, dtype);
    builder.AddInitializer("b3", { 256 }, dtype);
    builder.AddInitializer("w_skip", { 256, 64, 1, 1 }, dtype);
    builder.AddInitializer("b_skip", { 256 }, dtype);

    builder.AddTensor("conv", { 1, 112, 112, 64 }, dtype);
    builder.AddTensor("relu", { 1, 112, 112, 64 }, dtype);
    builder.AddTensor("pool", { 1, 56, 56, 64 }, dtype);
    builder.AddTensor("c1", { 1, 56, 56, 64 }, dtype);
    builder.AddTensor("r1", { 1, 56, 56, 64 }, dtype);
    builder.AddTensor("c2", { 1, 56, 56, 64 }, dtype);
    builder.AddTensor("r2", { 1, 56, 56, 64 }, dtype);
    builder.AddTensor("c3", { 1, 56, 56, 256 }, dtype);
    builder.AddTensor("skip", { 1, 56, 56, 256 }, dtype);
    builder.AddTensor("a", { 1, 56, 56, 256 }, dtype);
    builder.AddOutput("out", { 1, 56, 56, 256 }, dtype);

    AddTransposeNode(builder, "transpose", { "x" }, { "x_t" }, { 0, 2, 3, 1 });
    AddConvNode(builder, "conv7x7", { "x_t", "w", "b" }, { "conv" }, { 3, 3, 3, 3 }, 1, { 2, 2 });
    builder.AddNode("relu", "Relu", { "conv" }, { "relu" });
    AddPoolNode(builder, "maxpool", "MaxPool", { "relu" }, { "pool" }, { 3, 3 }, { 2, 2 }, { 1, 1, 1, 1 });

    AddConvNode(builder, "conv1", { "pool", "w1", "b1" }, { "c1" }, { 0, 0, 0, 0 });
    builder.AddNode("relu1", "Relu", { "c1" }, { "r1" });
    AddConvNode(builder, "conv2", { "r1", "w2", "b2" }, { "c2" }, { 1, 1, 1, 1 });
    builder.AddNode("relu2", "Relu", { "c2" }, { "r2" });
    AddConvNode(builder, "conv3", { "r2", "w3", "b3" }, { "c3" }, { 0, 0, 0, 0 });
    AddConvNode(builder, "conv_skip", { "pool", "w_skip", "b_skip" }, { "skip" }, { 0, 0, 0, 0 });
    builder.AddNode("add", "Add", { "c3", "skip" }, { "a" });
    builder.AddNode("relu3", "Relu", { "a" }, { "out" });

    return builder.Build();
}

// QDQ topology fixture: every conv/pool output and the residual add are
// wrapped in a QDQ pair. Synthetic signed ranges do not imply Relu. The
// NCHW input is transposed to NHWC on the raw f32 stream before the input QDQ,
// mirroring the layout transform that runs ahead of quantization.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetHeadQdq(const std::string & name) {
    SpineGraphTestBuilder builder(name);

    builder.AddInput("x", { 1, 3, 224, 224 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("x_t", { 1, 224, 224, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("conv", { 1, 112, 112, 64 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("pool", { 1, 56, 56, 64 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("c1", { 1, 56, 56, 64 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("c2", { 1, 56, 56, 64 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("c3", { 1, 56, 56, 256 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("skip", { 1, 56, 56, 256 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("a", { 1, 56, 56, 256 }, ::spacemit::core::dtype::kFloat32);

    AddTransposeNode(builder, "transpose", { "x" }, { "x_t" }, { 0, 2, 3, 1 });
    std::string x_dq = AddActivationQdq(builder, "x_t", { 1, 224, 224, 3 });

    builder.AddInitializer("b", { 64 }, ::spacemit::core::dtype::kFloat32);
    std::string w_dq = AddWeightDequantize(builder, "w", { 64, 3, 7, 7 }, { 64 });
    AddConvNode(builder, "conv7x7", { x_dq, w_dq, "b" }, { "conv" }, { 3, 3, 3, 3 }, 1, { 2, 2 });
    std::string conv_dq = AddActivationQdq(builder, "conv", { 1, 112, 112, 64 });
    AddPoolNode(builder, "maxpool", "MaxPool", { conv_dq }, { "pool" }, { 3, 3 }, { 2, 2 }, { 1, 1, 1, 1 });
    std::string pool_dq = AddActivationQdq(builder, "pool", { 1, 56, 56, 64 });

    builder.AddInitializer("b1", { 64 }, ::spacemit::core::dtype::kFloat32);
    std::string w1_dq = AddWeightDequantize(builder, "w1", { 64, 64, 1, 1 }, { 64 });
    AddConvNode(builder, "conv1", { pool_dq, w1_dq, "b1" }, { "c1" }, { 0, 0, 0, 0 });
    std::string c1_dq = AddActivationQdq(builder, "c1", { 1, 56, 56, 64 });

    builder.AddInitializer("b2", { 64 }, ::spacemit::core::dtype::kFloat32);
    std::string w2_dq = AddWeightDequantize(builder, "w2", { 64, 64, 3, 3 }, { 64 });
    AddConvNode(builder, "conv2", { c1_dq, w2_dq, "b2" }, { "c2" }, { 1, 1, 1, 1 });
    std::string c2_dq = AddActivationQdq(builder, "c2", { 1, 56, 56, 64 });

    builder.AddInitializer("b3", { 256 }, ::spacemit::core::dtype::kFloat32);
    std::string w3_dq = AddWeightDequantize(builder, "w3", { 256, 64, 1, 1 }, { 256 });
    AddConvNode(builder, "conv3", { c2_dq, w3_dq, "b3" }, { "c3" }, { 0, 0, 0, 0 });
    std::string c3_dq = AddActivationQdq(builder, "c3", { 1, 56, 56, 256 });

    builder.AddInitializer("b_skip", { 256 }, ::spacemit::core::dtype::kFloat32);
    std::string w_skip_dq = AddWeightDequantize(builder, "w_skip", { 256, 64, 1, 1 }, { 256 });
    AddConvNode(builder, "conv_skip", { pool_dq, w_skip_dq, "b_skip" }, { "skip" }, { 0, 0, 0, 0 });
    std::string skip_dq = AddActivationQdq(builder, "skip", { 1, 56, 56, 256 });

    builder.AddNode("add", "Add", { c3_dq, skip_dq }, { "a" });
    std::string out = AddActivationQdq(builder, "a", { 1, 56, 56, 256 });
    builder.MarkOutput(out);

    return builder.Build();
}

// --- ResNet stage-2 boundary bottleneck (mid s2) ---------------------------

// resnet50's layer2.0: the FIRST bottleneck of stage 2, entered through an
// add+relu boundary (the two 256x56x56 inputs stand in for the previous
// block's residual sum), with a stride-2 downsample shortcut (256 -> 512,
// 56x56 -> 28x28) because the block changes both channel count and spatial
// resolution.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetMidS2Plain(DLDataType dtype, const std::string & name) {
    SpineGraphTestBuilder builder(name);

    builder.AddInput("x0", { 1, 56, 56, 256 }, dtype);
    builder.AddInput("x1", { 1, 56, 56, 256 }, dtype);
    builder.AddTensor("add0", { 1, 56, 56, 256 }, dtype);
    builder.AddTensor("relu", { 1, 56, 56, 256 }, dtype);

    builder.AddInitializer("w1", { 128, 256, 1, 1 }, dtype);
    builder.AddInitializer("b1", { 128 }, dtype);
    builder.AddInitializer("w2", { 128, 128, 3, 3 }, dtype);
    builder.AddInitializer("b2", { 128 }, dtype);
    builder.AddInitializer("w3", { 512, 128, 1, 1 }, dtype);
    builder.AddInitializer("b3", { 512 }, dtype);
    builder.AddInitializer("w_skip", { 512, 256, 1, 1 }, dtype);
    builder.AddInitializer("b_skip", { 512 }, dtype);

    builder.AddTensor("c1", { 1, 56, 56, 128 }, dtype);
    builder.AddTensor("r1", { 1, 56, 56, 128 }, dtype);
    builder.AddTensor("c2", { 1, 28, 28, 128 }, dtype);
    builder.AddTensor("r2", { 1, 28, 28, 128 }, dtype);
    builder.AddTensor("c3", { 1, 28, 28, 512 }, dtype);
    builder.AddTensor("skip", { 1, 28, 28, 512 }, dtype);
    builder.AddTensor("a", { 1, 28, 28, 512 }, dtype);
    builder.AddOutput("out", { 1, 28, 28, 512 }, dtype);

    builder.AddNode("add0", "Add", { "x0", "x1" }, { "add0" });
    builder.AddNode("relu", "Relu", { "add0" }, { "relu" });

    AddConvNode(builder, "conv1", { "relu", "w1", "b1" }, { "c1" }, { 0, 0, 0, 0 });
    builder.AddNode("relu1", "Relu", { "c1" }, { "r1" });
    AddConvNode(builder, "conv2", { "r1", "w2", "b2" }, { "c2" }, { 1, 1, 1, 1 }, 1, { 2, 2 });
    builder.AddNode("relu2", "Relu", { "c2" }, { "r2" });
    AddConvNode(builder, "conv3", { "r2", "w3", "b3" }, { "c3" }, { 0, 0, 0, 0 });
    AddConvNode(builder, "conv_skip", { "relu", "w_skip", "b_skip" }, { "skip" }, { 0, 0, 0, 0 }, 1, { 2, 2 });
    builder.AddNode("add", "Add", { "c3", "skip" }, { "a" });
    builder.AddNode("relu3", "Relu", { "a" }, { "out" });

    return builder.Build();
}

// QDQ topology fixture with a QDQ pair after every conv/add. The signed
// synthetic quantization parameters do not implicitly implement Relu.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetMidS2Qdq(const std::string & name) {
    SpineGraphTestBuilder builder(name);

    builder.AddInput("x0", { 1, 56, 56, 256 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("x1", { 1, 56, 56, 256 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("add0", { 1, 56, 56, 256 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("c1", { 1, 56, 56, 128 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("c2", { 1, 28, 28, 128 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("c3", { 1, 28, 28, 512 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("skip", { 1, 28, 28, 512 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("a", { 1, 28, 28, 512 }, ::spacemit::core::dtype::kFloat32);

    std::string x0_dq = AddActivationQdq(builder, "x0", { 1, 56, 56, 256 });
    std::string x1_dq = AddActivationQdq(builder, "x1", { 1, 56, 56, 256 });
    builder.AddNode("add0", "Add", { x0_dq, x1_dq }, { "add0" });
    std::string relu_dq = AddActivationQdq(builder, "add0", { 1, 56, 56, 256 });

    builder.AddInitializer("b1", { 128 }, ::spacemit::core::dtype::kFloat32);
    std::string w1_dq = AddWeightDequantize(builder, "w1", { 128, 256, 1, 1 }, { 128 });
    AddConvNode(builder, "conv1", { relu_dq, w1_dq, "b1" }, { "c1" }, { 0, 0, 0, 0 });
    std::string c1_dq = AddActivationQdq(builder, "c1", { 1, 56, 56, 128 });

    builder.AddInitializer("b2", { 128 }, ::spacemit::core::dtype::kFloat32);
    std::string w2_dq = AddWeightDequantize(builder, "w2", { 128, 128, 3, 3 }, { 128 });
    AddConvNode(builder, "conv2", { c1_dq, w2_dq, "b2" }, { "c2" }, { 1, 1, 1, 1 }, 1, { 2, 2 });
    std::string c2_dq = AddActivationQdq(builder, "c2", { 1, 28, 28, 128 });

    builder.AddInitializer("b3", { 512 }, ::spacemit::core::dtype::kFloat32);
    std::string w3_dq = AddWeightDequantize(builder, "w3", { 512, 128, 1, 1 }, { 512 });
    AddConvNode(builder, "conv3", { c2_dq, w3_dq, "b3" }, { "c3" }, { 0, 0, 0, 0 });
    std::string c3_dq = AddActivationQdq(builder, "c3", { 1, 28, 28, 512 });

    builder.AddInitializer("b_skip", { 512 }, ::spacemit::core::dtype::kFloat32);
    std::string w_skip_dq = AddWeightDequantize(builder, "w_skip", { 512, 256, 1, 1 }, { 512 });
    AddConvNode(builder, "conv_skip", { relu_dq, w_skip_dq, "b_skip" }, { "skip" }, { 0, 0, 0, 0 }, 1, { 2, 2 });
    std::string skip_dq = AddActivationQdq(builder, "skip", { 1, 28, 28, 512 });

    builder.AddNode("add", "Add", { c3_dq, skip_dq }, { "a" });
    std::string out = AddActivationQdq(builder, "a", { 1, 28, 28, 512 });
    builder.MarkOutput(out);

    return builder.Build();
}

// --- Production-shape ResNet bottlenecks ---------------------------------

struct ResNetBottleneckSpec {
    const char * name;
    int64_t      input_h;
    int64_t      input_w;
    int64_t      input_channels;
    int64_t      inner_channels;
    int64_t      output_channels;
    int64_t      stride;
    bool         projection_shortcut;
};

constexpr ResNetBottleneckSpec kResNetLayer2IdentitySpec{ "resnet_layer2_identity", 28, 28, 512, 128, 512, 1, false };

Dims BottleneckInputShape(const ResNetBottleneckSpec & spec) {
    return { 1, spec.input_h, spec.input_w, spec.input_channels };
}

Dims BottleneckInnerInputShape(const ResNetBottleneckSpec & spec) {
    return { 1, spec.input_h, spec.input_w, spec.inner_channels };
}

Dims BottleneckInnerOutputShape(const ResNetBottleneckSpec & spec) {
    return { 1, spec.input_h / spec.stride, spec.input_w / spec.stride, spec.inner_channels };
}

Dims BottleneckOutputShape(const ResNetBottleneckSpec & spec) {
    return { 1, spec.input_h / spec.stride, spec.input_w / spec.stride, spec.output_channels };
}

std::unique_ptr<::spacemit::framework::SpineGraph>
BuildProductionResNetBottleneckPlain(DLDataType dtype, const std::string & name, const ResNetBottleneckSpec & spec) {
    SpineGraphTestBuilder builder(name);

    const Dims input_shape        = BottleneckInputShape(spec);
    const Dims inner_input_shape  = BottleneckInnerInputShape(spec);
    const Dims inner_output_shape = BottleneckInnerOutputShape(spec);
    const Dims output_shape       = BottleneckOutputShape(spec);

    builder.AddInput("x0", input_shape, dtype);
    builder.AddInput("x1", input_shape, dtype);
    builder.AddTensor("add0", input_shape, dtype);
    builder.AddTensor("relu", input_shape, dtype);

    builder.AddInitializer("w1", { spec.inner_channels, spec.input_channels, 1, 1 }, dtype);
    builder.AddInitializer("b1", { spec.inner_channels }, dtype);
    builder.AddInitializer("w2", { spec.inner_channels, spec.inner_channels, 3, 3 }, dtype);
    builder.AddInitializer("b2", { spec.inner_channels }, dtype);
    builder.AddInitializer("w3", { spec.output_channels, spec.inner_channels, 1, 1 }, dtype);
    builder.AddInitializer("b3", { spec.output_channels }, dtype);
    if (spec.projection_shortcut) {
        builder.AddInitializer("w_skip", { spec.output_channels, spec.input_channels, 1, 1 }, dtype);
        builder.AddInitializer("b_skip", { spec.output_channels }, dtype);
    }

    builder.AddTensor("c1", inner_input_shape, dtype);
    builder.AddTensor("r1", inner_input_shape, dtype);
    builder.AddTensor("c2", inner_output_shape, dtype);
    builder.AddTensor("r2", inner_output_shape, dtype);
    builder.AddTensor("c3", output_shape, dtype);
    if (spec.projection_shortcut) {
        builder.AddTensor("skip", output_shape, dtype);
    }
    builder.AddTensor("a", output_shape, dtype);
    builder.AddOutput("out", output_shape, dtype);

    builder.AddNode("add0", "Add", { "x0", "x1" }, { "add0" });
    builder.AddNode("relu", "Relu", { "add0" }, { "relu" });
    AddConvNode(builder, "conv1", { "relu", "w1", "b1" }, { "c1" }, { 0, 0, 0, 0 });
    builder.AddNode("relu1", "Relu", { "c1" }, { "r1" });
    AddConvNode(builder, "conv2", { "r1", "w2", "b2" }, { "c2" }, { 1, 1, 1, 1 }, 1, { spec.stride, spec.stride });
    builder.AddNode("relu2", "Relu", { "c2" }, { "r2" });
    AddConvNode(builder, "conv3", { "r2", "w3", "b3" }, { "c3" }, { 0, 0, 0, 0 });

    std::string shortcut = "relu";
    if (spec.projection_shortcut) {
        AddConvNode(builder, "conv_skip", { "relu", "w_skip", "b_skip" }, { "skip" }, { 0, 0, 0, 0 }, 1,
                    { spec.stride, spec.stride });
        shortcut = "skip";
    }
    builder.AddNode("add", "Add", { "c3", shortcut }, { "a" });
    builder.AddNode("relu3", "Relu", { "a" }, { "out" });

    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildProductionResNetBottleneckQdq(
    const std::string &          name,
    const ResNetBottleneckSpec & spec) {
    SpineGraphTestBuilder builder(name);

    const Dims input_shape        = BottleneckInputShape(spec);
    const Dims inner_input_shape  = BottleneckInnerInputShape(spec);
    const Dims inner_output_shape = BottleneckInnerOutputShape(spec);
    const Dims output_shape       = BottleneckOutputShape(spec);

    builder.AddInput("x0", input_shape, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("x1", input_shape, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("add0", input_shape, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("c1", inner_input_shape, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("c2", inner_output_shape, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("c3", output_shape, ::spacemit::core::dtype::kFloat32);
    if (spec.projection_shortcut) {
        builder.AddTensor("skip", output_shape, ::spacemit::core::dtype::kFloat32);
    }
    builder.AddTensor("a", output_shape, ::spacemit::core::dtype::kFloat32);

    const std::string x0_dq = AddActivationQdq(builder, "x0", input_shape);
    const std::string x1_dq = AddActivationQdq(builder, "x1", input_shape);
    builder.AddNode("add0", "Add", { x0_dq, x1_dq }, { "add0" });
    const std::string relu_dq = AddActivationQdq(builder, "add0", input_shape);

    builder.AddInitializer("b1", { spec.inner_channels }, ::spacemit::core::dtype::kFloat32);
    const std::string w1_dq =
        AddWeightDequantize(builder, "w1", { spec.inner_channels, spec.input_channels, 1, 1 }, { spec.inner_channels });
    AddConvNode(builder, "conv1", { relu_dq, w1_dq, "b1" }, { "c1" }, { 0, 0, 0, 0 });
    const std::string c1_dq = AddActivationQdq(builder, "c1", inner_input_shape);

    builder.AddInitializer("b2", { spec.inner_channels }, ::spacemit::core::dtype::kFloat32);
    const std::string w2_dq =
        AddWeightDequantize(builder, "w2", { spec.inner_channels, spec.inner_channels, 3, 3 }, { spec.inner_channels });
    AddConvNode(builder, "conv2", { c1_dq, w2_dq, "b2" }, { "c2" }, { 1, 1, 1, 1 }, 1, { spec.stride, spec.stride });
    const std::string c2_dq = AddActivationQdq(builder, "c2", inner_output_shape);

    builder.AddInitializer("b3", { spec.output_channels }, ::spacemit::core::dtype::kFloat32);
    const std::string w3_dq = AddWeightDequantize(builder, "w3", { spec.output_channels, spec.inner_channels, 1, 1 },
                                                  { spec.output_channels });
    AddConvNode(builder, "conv3", { c2_dq, w3_dq, "b3" }, { "c3" }, { 0, 0, 0, 0 });
    const std::string c3_dq = AddActivationQdq(builder, "c3", output_shape);

    std::string shortcut = relu_dq;
    if (spec.projection_shortcut) {
        builder.AddInitializer("b_skip", { spec.output_channels }, ::spacemit::core::dtype::kFloat32);
        const std::string w_skip_dq = AddWeightDequantize(
            builder, "w_skip", { spec.output_channels, spec.input_channels, 1, 1 }, { spec.output_channels });
        AddConvNode(builder, "conv_skip", { relu_dq, w_skip_dq, "b_skip" }, { "skip" }, { 0, 0, 0, 0 }, 1,
                    { spec.stride, spec.stride });
        shortcut = AddActivationQdq(builder, "skip", output_shape);
    }

    builder.AddNode("add", "Add", { c3_dq, shortcut }, { "a" });
    const std::string out = AddActivationQdq(builder, "a", output_shape);
    builder.MarkOutput(out);

    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildProductionResNetBottleneck(ModelPrecision precision,
                                                                                   const ResNetBottleneckSpec & spec) {
    const std::string base_name(spec.name);
    switch (precision) {
        case ModelPrecision::kF32:
            return BuildProductionResNetBottleneckPlain(::spacemit::core::dtype::kFloat32, base_name + "_f32", spec);
        case ModelPrecision::kF16:
            return BuildProductionResNetBottleneckPlain(::spacemit::core::dtype::kFloat16, base_name + "_f16", spec);
        case ModelPrecision::kQdqInt8:
            return BuildProductionResNetBottleneckQdq(base_name + "_qdq_int8", spec);
    }
    return nullptr;
}

// --- ResNet classifier tail ----------------------------------------------

std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetTailPlain(DLDataType dtype, const std::string & name) {
    SpineGraphTestBuilder builder(name);

    builder.AddInput("x", { 1, 7, 7, 1024 }, dtype);
    builder.AddInitializer("w", { 1000, 1024 }, dtype);
    builder.AddInitializer("b", { 1000 }, dtype);
    builder.AddTensor("pool", { 1, 1, 1, 1024 }, dtype);
    builder.AddTensor("flat", { 1, 1024 }, dtype);
    builder.AddOutput("out", { 1, 1000 }, dtype);

    AddGlobalAveragePoolNode(builder, "global_average_pool", { "x" }, { "pool" });
    AddFlattenNode(builder, "flatten", { "pool" }, { "flat" }, 1);
    AddGemmNode(builder, "gemm", { "flat", "w", "b" }, { "out" }, 1);

    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetTailQdq(const std::string & name) {
    SpineGraphTestBuilder builder(name);

    builder.AddInput("x", { 1, 7, 7, 1024 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("pool", { 1, 1, 1, 1024 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("flat", { 1, 1024 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("gemm", { 1, 1000 }, ::spacemit::core::dtype::kFloat32);

    std::string x_dq = AddActivationQdq(builder, "x", { 1, 7, 7, 1024 });
    AddGlobalAveragePoolNode(builder, "global_average_pool", { x_dq }, { "pool" });
    std::string pool_dq = AddActivationQdq(builder, "pool", { 1, 1, 1, 1024 });
    AddFlattenNode(builder, "flatten", { pool_dq }, { "flat" }, 1);
    std::string flat_dq = AddActivationQdq(builder, "flat", { 1, 1024 });

    builder.AddInitializer("b", { 1000 }, ::spacemit::core::dtype::kFloat32);
    std::string w_dq = AddWeightDequantize(builder, "w", { 1000, 1024 }, { 1000 });
    AddGemmNode(builder, "gemm", { flat_dq, w_dq, "b" }, { "gemm" }, 1);
    std::string out = AddActivationQdq(builder, "gemm", { 1, 1000 });
    builder.MarkOutput(out);

    return builder.Build();
}

// --- Split/branch/concat block -------------------------------------------

std::unique_ptr<::spacemit::framework::SpineGraph> BuildConcatSplitBlockPlain(DLDataType          dtype,
                                                                              const std::string & name) {
    SpineGraphTestBuilder builder(name);

    builder.AddInput("x", { 1, 14, 14, 96 }, dtype);
    builder.AddInitializer("w0", { 96, 96, 1, 1 }, dtype);
    builder.AddInitializer("b0", { 96 }, dtype);
    builder.AddInitializer("w1", { 32, 32, 1, 1 }, dtype);
    builder.AddInitializer("b1", { 32 }, dtype);
    builder.AddInitializer("w2", { 32, 32, 1, 1 }, dtype);
    builder.AddInitializer("b2", { 32 }, dtype);
    builder.AddInitializer("w3", { 32, 32, 1, 1 }, dtype);
    builder.AddInitializer("b3", { 32 }, dtype);
    builder.AddInitializer("w4", { 96, 96, 1, 1 }, dtype);
    builder.AddInitializer("b4", { 96 }, dtype);

    builder.AddTensor("c0", { 1, 14, 14, 96 }, dtype);
    builder.AddTensor("r0", { 1, 14, 14, 96 }, dtype);
    builder.AddTensor("s0", { 1, 14, 14, 32 }, dtype);
    builder.AddTensor("s1", { 1, 14, 14, 32 }, dtype);
    builder.AddTensor("s2", { 1, 14, 14, 32 }, dtype);
    builder.AddTensor("c1", { 1, 14, 14, 32 }, dtype);
    builder.AddTensor("c2", { 1, 14, 14, 32 }, dtype);
    builder.AddTensor("c3", { 1, 14, 14, 32 }, dtype);
    builder.AddTensor("sigmoid", { 1, 14, 14, 32 }, dtype);
    builder.AddTensor("cat", { 1, 14, 14, 96 }, dtype);
    builder.AddOutput("out", { 1, 14, 14, 96 }, dtype);

    AddConvNode(builder, "conv0", { "x", "w0", "b0" }, { "c0" }, { 0, 0, 0, 0 });
    builder.AddNode("relu", "Relu", { "c0" }, { "r0" });
    AddSplitNode(builder, "split", { "r0" }, { "s0", "s1", "s2" }, -1);
    AddConvNode(builder, "conv1", { "s0", "w1", "b1" }, { "c1" }, { 0, 0, 0, 0 });
    AddConvNode(builder, "conv2", { "s1", "w2", "b2" }, { "c2" }, { 0, 0, 0, 0 });
    AddConvNode(builder, "conv3", { "s2", "w3", "b3" }, { "c3" }, { 0, 0, 0, 0 });
    builder.AddNode("sigmoid", "Sigmoid", { "c1" }, { "sigmoid" });
    AddConcatNode(builder, "concat", { "sigmoid", "c2", "c3" }, { "cat" }, -1);
    AddConvNode(builder, "conv4", { "cat", "w4", "b4" }, { "out" }, { 0, 0, 0, 0 });

    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildConcatSplitBlockQdq(const std::string & name) {
    SpineGraphTestBuilder builder(name);

    builder.AddInput("x", { 1, 14, 14, 96 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("c0", { 1, 14, 14, 96 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("s0", { 1, 14, 14, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("s1", { 1, 14, 14, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("s2", { 1, 14, 14, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("c1", { 1, 14, 14, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("c2", { 1, 14, 14, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("c3", { 1, 14, 14, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("sigmoid", { 1, 14, 14, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("cat", { 1, 14, 14, 96 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("out_core", { 1, 14, 14, 96 }, ::spacemit::core::dtype::kFloat32);

    std::string x_dq = AddActivationQdq(builder, "x", { 1, 14, 14, 96 });
    builder.AddInitializer("b0", { 96 }, ::spacemit::core::dtype::kFloat32);
    std::string w0_dq = AddWeightDequantize(builder, "w0", { 96, 96, 1, 1 }, { 96 });
    AddConvNode(builder, "conv0", { x_dq, w0_dq, "b0" }, { "c0" }, { 0, 0, 0, 0 });
    std::string c0_dq = AddActivationQdq(builder, "c0", { 1, 14, 14, 96 });
    // As in the other QDQ fixtures, signed synthetic encodings do not imply
    // the float model's Relu range; no explicit Relu remains in this graph.
    AddSplitNode(builder, "split", { c0_dq }, { "s0", "s1", "s2" }, -1);
    std::string s0_dq = AddActivationQdq(builder, "s0", { 1, 14, 14, 32 });
    std::string s1_dq = AddActivationQdq(builder, "s1", { 1, 14, 14, 32 });
    std::string s2_dq = AddActivationQdq(builder, "s2", { 1, 14, 14, 32 });

    builder.AddInitializer("b1", { 32 }, ::spacemit::core::dtype::kFloat32);
    std::string w1_dq = AddWeightDequantize(builder, "w1", { 32, 32, 1, 1 }, { 32 });
    AddConvNode(builder, "conv1", { s0_dq, w1_dq, "b1" }, { "c1" }, { 0, 0, 0, 0 });
    std::string c1_dq = AddActivationQdq(builder, "c1", { 1, 14, 14, 32 });

    builder.AddInitializer("b2", { 32 }, ::spacemit::core::dtype::kFloat32);
    std::string w2_dq = AddWeightDequantize(builder, "w2", { 32, 32, 1, 1 }, { 32 });
    AddConvNode(builder, "conv2", { s1_dq, w2_dq, "b2" }, { "c2" }, { 0, 0, 0, 0 });
    std::string c2_dq = AddActivationQdq(builder, "c2", { 1, 14, 14, 32 });

    builder.AddInitializer("b3", { 32 }, ::spacemit::core::dtype::kFloat32);
    std::string w3_dq = AddWeightDequantize(builder, "w3", { 32, 32, 1, 1 }, { 32 });
    AddConvNode(builder, "conv3", { s2_dq, w3_dq, "b3" }, { "c3" }, { 0, 0, 0, 0 });
    std::string c3_dq = AddActivationQdq(builder, "c3", { 1, 14, 14, 32 });

    builder.AddNode("sigmoid", "Sigmoid", { c1_dq }, { "sigmoid" });
    std::string sigmoid_dq = AddActivationQdq(builder, "sigmoid", { 1, 14, 14, 32 });
    AddConcatNode(builder, "concat", { sigmoid_dq, c2_dq, c3_dq }, { "cat" }, -1);
    std::string cat_dq = AddActivationQdq(builder, "cat", { 1, 14, 14, 96 });

    builder.AddInitializer("b4", { 96 }, ::spacemit::core::dtype::kFloat32);
    std::string w4_dq = AddWeightDequantize(builder, "w4", { 96, 96, 1, 1 }, { 96 });
    AddConvNode(builder, "conv4", { cat_dq, w4_dq, "b4" }, { "out_core" }, { 0, 0, 0, 0 });
    std::string out = AddActivationQdq(builder, "out_core", { 1, 14, 14, 96 });
    builder.MarkOutput(out);

    return builder.Build();
}

// --- MobileNetV2 inverted residual ----------------------------------------

std::unique_ptr<::spacemit::framework::SpineGraph> BuildMobileNetBlockPlain(DLDataType          dtype,
                                                                            const std::string & name,
                                                                            int64_t             spatial) {
    SpineGraphTestBuilder builder(name);

    builder.AddInput("x", { 1, spatial, spatial, 32 }, dtype);

    builder.AddInitializer("w_expand", { 192, 32, 1, 1 }, dtype);
    builder.AddInitializer("b_expand", { 192 }, dtype);
    builder.AddInitializer("w_dw", { 192, 1, 3, 3 }, dtype);
    builder.AddInitializer("b_dw", { 192 }, dtype);
    builder.AddInitializer("w_project", { 32, 192, 1, 1 }, dtype);
    builder.AddInitializer("b_project", { 32 }, dtype);
    builder.AddInitializer("clip_min", { 1 }, dtype);
    builder.AddInitializer("clip_max", { 1 }, dtype);

    builder.AddTensor("e", { 1, spatial, spatial, 192 }, dtype);
    builder.AddTensor("a1", { 1, spatial, spatial, 192 }, dtype);
    builder.AddTensor("d", { 1, spatial, spatial, 192 }, dtype);
    builder.AddTensor("a2", { 1, spatial, spatial, 192 }, dtype);
    builder.AddTensor("p", { 1, spatial, spatial, 32 }, dtype);

    builder.AddOutput("out", { 1, spatial, spatial, 32 }, dtype);

    AddConvNode(builder, "conv_expand", { "x", "w_expand", "b_expand" }, { "e" }, { 0, 0, 0, 0 });
    builder.AddNode("clip1", "Clip", { "e", "clip_min", "clip_max" }, { "a1" });
    AddConvNode(builder, "conv_dw", { "a1", "w_dw", "b_dw" }, { "d" }, { 1, 1, 1, 1 }, 192);
    builder.AddNode("clip2", "Clip", { "d", "clip_min", "clip_max" }, { "a2" });
    AddConvNode(builder, "conv_project", { "a2", "w_project", "b_project" }, { "p" }, { 0, 0, 0, 0 });
    builder.AddNode("add", "Add", { "p", "x" }, { "out" });

    return builder.Build();
}

// This MobileNetV2 QDQ topology omits explicit activation nodes (no
// Clip nodes remain), so the block reduces to QDQ-wrapped convs. The residual
// add stays in f32 and its output is QDQ-wrapped before the next block.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildMobileNetBlockQdq(const std::string & name, int64_t spatial) {
    SpineGraphTestBuilder builder(name);

    builder.AddInput("x", { 1, spatial, spatial, 32 }, ::spacemit::core::dtype::kFloat32);

    builder.AddTensor("e", { 1, spatial, spatial, 192 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("d", { 1, spatial, spatial, 192 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("p", { 1, spatial, spatial, 32 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("a", { 1, spatial, spatial, 32 }, ::spacemit::core::dtype::kFloat32);

    std::string x_dq = AddActivationQdq(builder, "x", { 1, spatial, spatial, 32 });

    builder.AddInitializer("b_expand", { 192 }, ::spacemit::core::dtype::kFloat32);
    std::string w_expand_dq = AddWeightDequantize(builder, "w_expand", { 192, 32, 1, 1 }, { 192 });
    AddConvNode(builder, "conv_expand", { x_dq, w_expand_dq, "b_expand" }, { "e" }, { 0, 0, 0, 0 });
    std::string e_dq = AddActivationQdq(builder, "e", { 1, spatial, spatial, 192 });

    builder.AddInitializer("b_dw", { 192 }, ::spacemit::core::dtype::kFloat32);
    std::string w_dw_dq = AddWeightDequantize(builder, "w_dw", { 192, 1, 3, 3 }, { 192 });
    AddConvNode(builder, "conv_dw", { e_dq, w_dw_dq, "b_dw" }, { "d" }, { 1, 1, 1, 1 }, 192);
    std::string d_dq = AddActivationQdq(builder, "d", { 1, spatial, spatial, 192 });

    builder.AddInitializer("b_project", { 32 }, ::spacemit::core::dtype::kFloat32);
    std::string w_project_dq = AddWeightDequantize(builder, "w_project", { 32, 192, 1, 1 }, { 32 });
    AddConvNode(builder, "conv_project", { d_dq, w_project_dq, "b_project" }, { "p" }, { 0, 0, 0, 0 });
    std::string p_dq = AddActivationQdq(builder, "p", { 1, spatial, spatial, 32 });

    builder.AddNode("add", "Add", { p_dq, x_dq }, { "a" });
    std::string out = AddActivationQdq(builder, "a", { 1, spatial, spatial, 32 });
    builder.MarkOutput(out);

    return builder.Build();
}

// --- MobileNetV2 depthwise conv in isolation -------------------------------

Dims MobileNetV2SpatialShape(int64_t spatial_size, int64_t channels) {
    return { 1, spatial_size, spatial_size, channels };
}

struct MobileNetV2DwConvSpec {
    const char * name;
    int64_t      spatial_size;  // input H == W
    int64_t      channels;      // dw channels == groups
    int64_t      stride;
};

std::unique_ptr<::spacemit::framework::SpineGraph> BuildMobileNetV2DwConv(ModelPrecision                precision,
                                                                          const MobileNetV2DwConvSpec & spec) {
    const bool quantized = precision == ModelPrecision::kQdqInt8;
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder(std::string(spec.name) + (quantized                                  ? "_qdq" :
                                                            dtype == ::spacemit::core::dtype::kFloat16 ? "_f16" :
                                                                                                         "_f32"));
    const int64_t         out_spatial = (spec.spatial_size + spec.stride - 1) / spec.stride;
    const Dims            input_shape = MobileNetV2SpatialShape(spec.spatial_size, spec.channels);
    const Dims            out_shape   = MobileNetV2SpatialShape(out_spatial, spec.channels);
    builder.AddInput("x", input_shape, dtype);
    const auto  feature = quantized ? AddActivationQdq(builder, "x", input_shape) : "x";
    std::string weight  = "w_dw";
    if (quantized) {
        weight = AddWeightDequantize(builder, weight, { spec.channels, 1, 3, 3 }, { spec.channels });
    } else {
        builder.AddInitializer(weight, { spec.channels, 1, 3, 3 }, dtype);
    }
    builder.AddInitializer("b_dw", { spec.channels }, dtype);
    builder.AddTensor("out", out_shape, dtype);
    AddConvNode(builder, "conv_dw", { feature, weight, "b_dw" }, { "out" }, { 1, 1, 1, 1 },
                static_cast<int>(spec.channels), { static_cast<int>(spec.stride), static_cast<int>(spec.stride) });
    builder.MarkOutput(quantized ? AddActivationQdq(builder, "out", out_shape) : "out");
    return builder.Build();
}

// --- EfficientNet-B0 MBConv with squeeze-and-excitation -------------------

std::unique_ptr<::spacemit::framework::SpineGraph> BuildEfficientNetBlockPlain(DLDataType          dtype,
                                                                               const std::string & name) {
    SpineGraphTestBuilder builder(name);

    builder.AddInput("x", { 1, 14, 14, 16 }, dtype);

    builder.AddInitializer("w_expand", { 96, 16, 1, 1 }, dtype);
    builder.AddInitializer("b_expand", { 96 }, dtype);
    builder.AddInitializer("w_dw", { 96, 1, 3, 3 }, dtype);
    builder.AddInitializer("b_dw", { 96 }, dtype);
    builder.AddInitializer("w_fc1", { 24, 96, 1, 1 }, dtype);
    builder.AddInitializer("b_fc1", { 24 }, dtype);
    builder.AddInitializer("w_fc2", { 96, 24, 1, 1 }, dtype);
    builder.AddInitializer("b_fc2", { 96 }, dtype);
    builder.AddInitializer("w_project", { 16, 96, 1, 1 }, dtype);
    builder.AddInitializer("b_project", { 16 }, dtype);

    builder.AddTensor("e", { 1, 14, 14, 96 }, dtype);
    builder.AddTensor("s1", { 1, 14, 14, 96 }, dtype);
    builder.AddTensor("a1", { 1, 14, 14, 96 }, dtype);
    builder.AddTensor("d", { 1, 14, 14, 96 }, dtype);
    builder.AddTensor("s2", { 1, 14, 14, 96 }, dtype);
    builder.AddTensor("a2", { 1, 14, 14, 96 }, dtype);
    builder.AddTensor("g", { 1, 1, 1, 96 }, dtype);
    builder.AddTensor("f1", { 1, 1, 1, 24 }, dtype);
    builder.AddTensor("s3", { 1, 1, 1, 24 }, dtype);
    builder.AddTensor("a3", { 1, 1, 1, 24 }, dtype);
    builder.AddTensor("f2", { 1, 1, 1, 96 }, dtype);
    builder.AddTensor("s4", { 1, 1, 1, 96 }, dtype);
    builder.AddTensor("scaled", { 1, 14, 14, 96 }, dtype);
    builder.AddTensor("p", { 1, 14, 14, 16 }, dtype);

    builder.AddOutput("out", { 1, 14, 14, 16 }, dtype);

    AddConvNode(builder, "conv_expand", { "x", "w_expand", "b_expand" }, { "e" }, { 0, 0, 0, 0 });
    builder.AddNode("swish1_sigmoid", "Sigmoid", { "e" }, { "s1" });
    builder.AddNode("swish1_mul", "Mul", { "e", "s1" }, { "a1" });
    AddConvNode(builder, "conv_dw", { "a1", "w_dw", "b_dw" }, { "d" }, { 1, 1, 1, 1 }, 96);
    builder.AddNode("swish2_sigmoid", "Sigmoid", { "d" }, { "s2" });
    builder.AddNode("swish2_mul", "Mul", { "d", "s2" }, { "a2" });
    AddGlobalAveragePoolNode(builder, "se_pool", { "a2" }, { "g" });
    AddConvNode(builder, "se_fc1", { "g", "w_fc1", "b_fc1" }, { "f1" }, { 0, 0, 0, 0 });
    builder.AddNode("se_swish_sigmoid", "Sigmoid", { "f1" }, { "s3" });
    builder.AddNode("se_swish_mul", "Mul", { "f1", "s3" }, { "a3" });
    AddConvNode(builder, "se_fc2", { "a3", "w_fc2", "b_fc2" }, { "f2" }, { 0, 0, 0, 0 });
    builder.AddNode("se_scale_sigmoid", "Sigmoid", { "f2" }, { "s4" });
    builder.AddNode("se_scale_mul", "Mul", { "s4", "a2" }, { "scaled" });
    AddConvNode(builder, "conv_project", { "scaled", "w_project", "b_project" }, { "p" }, { 0, 0, 0, 0 });
    builder.AddNode("add", "Add", { "p", "x" }, { "out" });

    return builder.Build();
}

// In the quantized export every activation tensor is quantized, so each
// Sigmoid / Mul (Swish + SE) / GlobalAveragePool output and the residual add
// are wrapped in a QDQ pair just like the convs.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildEfficientNetBlockQdq(const std::string & name,
                                                                             bool independent_parameters = false,
                                                                             bool duplicate_feature_dq   = false,
                                                                             bool runtime_biases         = false) {
    SpineGraphTestBuilder builder(name);
    // Exporters commonly clone equal Q/DQ constants instead of sharing IDs.
    auto                  activation_qdq = [&](const std::string & tensor, Dims shape) {
        if (!independent_parameters) {
            return AddActivationQdq(builder, tensor, shape);
        }
        builder.AddInitializer(tensor + "_scale", { 1 }, ::spacemit::core::dtype::kFloat32);
        builder.AddInitializer(tensor + "_zp", { 1 }, ::spacemit::core::dtype::kInt8);
        builder.AddInitializer(tensor + "_dq_scale", { 1 }, ::spacemit::core::dtype::kFloat32);
        builder.AddInitializer(tensor + "_dq_zp", { 1 }, ::spacemit::core::dtype::kInt8);
        builder.AddTensor(tensor + "_q", shape, ::spacemit::core::dtype::kInt8);
        builder.AddTensor(tensor + "_dq", shape, ::spacemit::core::dtype::kFloat32);
        builder.AddNode("q_" + tensor, "QuantizeLinear", { tensor, tensor + "_scale", tensor + "_zp" },
                                         { tensor + "_q" });
        builder.AddNode("dq_" + tensor, "DequantizeLinear", { tensor + "_q", tensor + "_dq_scale", tensor + "_dq_zp" },
                                         { tensor + "_dq" });
        return tensor + "_dq";
    };

    // EnsureUniqueDQForNodeUnit duplicates the feature DQ for a Mul consumer,
    // while Sigmoid/GAP keeps its own DQ from the same integer producer.
    auto mul_feature = [&](const std::string & tensor, Dims shape) {
        if (!duplicate_feature_dq) {
            return tensor + "_dq";
        }
        const auto parameter_prefix = tensor + (independent_parameters ? "_dq" : "");
        const auto duplicated       = tensor + "_dq_for_mul";
        builder.AddTensor(duplicated, shape, ::spacemit::core::dtype::kFloat32);
        builder.AddNode("dq_for_mul_" + tensor, "DequantizeLinear",
                        { tensor + "_q", parameter_prefix + "_scale", parameter_prefix + "_zp" }, { duplicated });
        return duplicated;
    };

    builder.AddInput("x", { 1, 14, 14, 16 }, ::spacemit::core::dtype::kFloat32);
    const auto add_bias = [&](const std::string & tensor, int64_t channels) {
        if (runtime_biases) {
            builder.AddInput(tensor, { channels }, ::spacemit::core::dtype::kFloat32);
        } else {
            builder.AddInitializer(tensor, { channels }, ::spacemit::core::dtype::kFloat32);
        }
    };

    builder.AddTensor("e", { 1, 14, 14, 96 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("s1", { 1, 14, 14, 96 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("a1", { 1, 14, 14, 96 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("d", { 1, 14, 14, 96 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("s2", { 1, 14, 14, 96 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("a2", { 1, 14, 14, 96 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("g", { 1, 1, 1, 96 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("f1", { 1, 1, 1, 24 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("s3", { 1, 1, 1, 24 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("a3", { 1, 1, 1, 24 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("f2", { 1, 1, 1, 96 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("s4", { 1, 1, 1, 96 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("scaled", { 1, 14, 14, 96 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("p", { 1, 14, 14, 16 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("a", { 1, 14, 14, 16 }, ::spacemit::core::dtype::kFloat32);

    std::string x_dq = activation_qdq("x", { 1, 14, 14, 16 });

    add_bias("b_expand", 96);
    std::string w_expand_dq = AddWeightDequantize(builder, "w_expand", { 96, 16, 1, 1 }, { 96 });
    AddConvNode(builder, "conv_expand", { x_dq, w_expand_dq, "b_expand" }, { "e" }, { 0, 0, 0, 0 });
    std::string e_dq = activation_qdq("e", { 1, 14, 14, 96 });

    builder.AddNode("swish1_sigmoid", "Sigmoid", { e_dq }, { "s1" });
    std::string s1_dq = activation_qdq("s1", { 1, 14, 14, 96 });
    builder.AddNode("swish1_mul", "Mul", { mul_feature("e", { 1, 14, 14, 96 }), s1_dq }, { "a1" });
    std::string a1_dq = activation_qdq("a1", { 1, 14, 14, 96 });

    add_bias("b_dw", 96);
    std::string w_dw_dq = AddWeightDequantize(builder, "w_dw", { 96, 1, 3, 3 }, { 96 });
    AddConvNode(builder, "conv_dw", { a1_dq, w_dw_dq, "b_dw" }, { "d" }, { 1, 1, 1, 1 }, 96);
    std::string d_dq = activation_qdq("d", { 1, 14, 14, 96 });

    builder.AddNode("swish2_sigmoid", "Sigmoid", { d_dq }, { "s2" });
    std::string s2_dq = activation_qdq("s2", { 1, 14, 14, 96 });
    builder.AddNode("swish2_mul", "Mul", { mul_feature("d", { 1, 14, 14, 96 }), s2_dq }, { "a2" });
    std::string a2_dq = activation_qdq("a2", { 1, 14, 14, 96 });

    AddGlobalAveragePoolNode(builder, "se_pool", { a2_dq }, { "g" });
    std::string g_dq = activation_qdq("g", { 1, 1, 1, 96 });

    add_bias("b_fc1", 24);
    std::string w_fc1_dq = AddWeightDequantize(builder, "w_fc1", { 24, 96, 1, 1 }, { 24 });
    AddConvNode(builder, "se_fc1", { g_dq, w_fc1_dq, "b_fc1" }, { "f1" }, { 0, 0, 0, 0 });
    std::string f1_dq = activation_qdq("f1", { 1, 1, 1, 24 });

    builder.AddNode("se_swish_sigmoid", "Sigmoid", { f1_dq }, { "s3" });
    std::string s3_dq = activation_qdq("s3", { 1, 1, 1, 24 });
    builder.AddNode("se_swish_mul", "Mul", { mul_feature("f1", { 1, 1, 1, 24 }), s3_dq }, { "a3" });
    std::string a3_dq = activation_qdq("a3", { 1, 1, 1, 24 });

    add_bias("b_fc2", 96);
    std::string w_fc2_dq = AddWeightDequantize(builder, "w_fc2", { 96, 24, 1, 1 }, { 96 });
    AddConvNode(builder, "se_fc2", { a3_dq, w_fc2_dq, "b_fc2" }, { "f2" }, { 0, 0, 0, 0 });
    std::string f2_dq = activation_qdq("f2", { 1, 1, 1, 96 });

    builder.AddNode("se_scale_sigmoid", "Sigmoid", { f2_dq }, { "s4" });
    std::string s4_dq = activation_qdq("s4", { 1, 1, 1, 96 });
    builder.AddNode("se_scale_mul", "Mul", { s4_dq, mul_feature("a2", { 1, 14, 14, 96 }) }, { "scaled" });
    std::string scaled_dq = activation_qdq("scaled", { 1, 14, 14, 96 });

    add_bias("b_project", 16);
    std::string w_project_dq = AddWeightDequantize(builder, "w_project", { 16, 96, 1, 1 }, { 16 });
    AddConvNode(builder, "conv_project", { scaled_dq, w_project_dq, "b_project" }, { "p" }, { 0, 0, 0, 0 });
    std::string p_dq = activation_qdq("p", { 1, 14, 14, 16 });

    builder.AddNode("add", "Add", { p_dq, x_dq }, { "a" });
    std::string out = activation_qdq("a", { 1, 14, 14, 16 });
    builder.MarkOutput(out);

    return builder.Build();
}

}  // namespace

std::unordered_map<std::string, std::vector<uint8_t>> BuildQdqModelInitializerData(
    const ::spacemit::framework::SpineGraph & graph) {
    enum class Role { kData, kActivationScale, kActivationZeroPoint, kWeightScale, kWeightZeroPoint };
    std::unordered_map<std::string, Role> roles;
    for (auto * node : graph.GetSpineNodes()) {
        if (node->OpType() == "QuantizeLinear") {
            roles[node->Input(1).Name()] = Role::kActivationScale;
            roles[node->Input(2).Name()] = Role::kActivationZeroPoint;
        } else if (node->OpType() == "DequantizeLinear") {
            const bool weight            = node->Input(0).IsConstant();
            roles[node->Input(1).Name()] = weight ? Role::kWeightScale : Role::kActivationScale;
            if (node->InputCount() == 3 && node->InputPtr(2) && !node->Input(2).Name().empty()) {
                roles[node->Input(2).Name()] = weight ? Role::kWeightZeroPoint : Role::kActivationZeroPoint;
            }
        }
    }
    std::unordered_map<std::string, std::vector<uint8_t>> data;
    for (const auto * tensor : graph.GetGraphInitializers()) {
        size_t count = 1;
        for (const auto dim : tensor->Dim()) {
            if (dim <= 0 || static_cast<uint64_t>(dim) > std::numeric_limits<size_t>::max() / count) {
                throw std::invalid_argument("QDQ fixture initializer must have a static, nonempty shape");
            }
            count *= static_cast<size_t>(dim);
        }
        const auto role_it = roles.find(tensor->Name());
        const auto role    = role_it == roles.end() ? Role::kData : role_it->second;
        if (tensor->Type() == ::spacemit::core::dtype::kFloat32) {
            if (count > std::numeric_limits<size_t>::max() / sizeof(float)) {
                throw std::invalid_argument("QDQ fixture initializer byte count overflows");
            }
            auto & bytes = data[tensor->Name()];
            bytes.resize(count * sizeof(float));
            for (size_t i = 0; i < count; ++i) {
                const float value = role == Role::kActivationScale ? 0.125f :
                                    role == Role::kWeightScale     ? 0.0625f * (1 + i % 4) :
                                                                     0.25f * (static_cast<int>(i % 5) - 2);
                std::memcpy(bytes.data() + i * sizeof(float), &value, sizeof(value));
            }
        } else if (tensor->Type() == ::spacemit::core::dtype::kInt8) {
            auto & bytes = data[tensor->Name()];
            bytes.resize(count);
            for (size_t i = 0; i < count; ++i) {
                const int8_t value = role == Role::kActivationZeroPoint ? 3 :
                                     role == Role::kWeightZeroPoint     ? 0 :
                                                                      static_cast<int8_t>(static_cast<int>(i % 13) - 6);
                std::memcpy(bytes.data() + i, &value, sizeof(value));
            }
        } else {
            if (tensor->Type() != ::spacemit::core::dtype::kInt32) {
                throw std::invalid_argument("QDQ fixture initializer must be i8/i32 or real-domain f32");
            }
            if (count > std::numeric_limits<size_t>::max() / sizeof(int32_t)) {
                throw std::invalid_argument("QDQ fixture initializer byte count overflows");
            }
            auto & bytes = data[tensor->Name()];
            bytes.resize(count * sizeof(int32_t));
            for (size_t i = 0; i < count; ++i) {
                const int32_t value = role == Role::kWeightZeroPoint ? 0 : static_cast<int32_t>(i % 13) - 6;
                std::memcpy(bytes.data() + i * sizeof(value), &value, sizeof(value));
            }
        }
    }
    return data;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildNativeDequantizeConcat(int64_t                      batch,
                                                                               int64_t                      channels,
                                                                               const std::vector<int64_t> & widths) {
    if (batch <= 0 || channels <= 0 || widths.size() != 3) {
        throw std::invalid_argument("Native DQ concat requires positive N/C and three widths");
    }
    int64_t total = 0;
    for (const auto width : widths) {
        if (width <= 0 || width > std::numeric_limits<int64_t>::max() - total) {
            throw std::invalid_argument("Native DQ concat widths must be positive without overflow");
        }
        total += width;
    }
    SpineGraphTestBuilder    builder("native_dequantize_concat");
    std::vector<std::string> inputs;
    for (size_t i = 0; i < widths.size(); ++i) {
        const auto suffix = std::to_string(i);
        const Dims shape{ batch, channels, widths[i] };
        builder.AddInput("x" + suffix, shape, ::spacemit::core::dtype::kInt8);
        builder.AddInitializer("scale" + suffix, { 1 }, ::spacemit::core::dtype::kFloat32);
        builder.AddInitializer("zp" + suffix, { 1 }, ::spacemit::core::dtype::kInt8);
        builder.AddTensor("dq" + suffix, shape, ::spacemit::core::dtype::kFloat32);
        builder.AddNode("dequantize" + suffix, "DequantizeLinear", { "x" + suffix, "scale" + suffix, "zp" + suffix },
                        { "dq" + suffix });
        inputs.push_back("dq" + suffix);
    }
    builder.AddOutput("out", { batch, channels, total }, ::spacemit::core::dtype::kFloat32);
    AddConcatNode(builder, "concat", inputs, { "out" }, 2);
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildNativeSingleAxisTranspose(const SpineDims &            shape,
                                                                                  const std::vector<int64_t> & perm) {
    if (shape.empty() || shape.size() != perm.size() ||
        std::any_of(shape.begin(), shape.end(), [](int64_t size) { return size <= 0; })) {
        throw std::invalid_argument("Native transpose requires positive dimensions and a matching permutation");
    }
    Dims              output_shape;
    std::vector<bool> used(shape.size(), false);
    for (const auto axis : perm) {
        if (axis < 0 || static_cast<size_t>(axis) >= shape.size() || used[axis]) {
            throw std::invalid_argument("Native transpose requires a permutation of all input axes");
        }
        used[axis] = true;
        output_shape.push_back(shape[axis]);
    }
    SpineGraphTestBuilder builder("native_single_axis_transpose");
    builder.AddInput("x", shape, ::spacemit::core::dtype::kInt8);
    builder.AddOutput("out", output_shape, ::spacemit::core::dtype::kInt8);
    AddTransposeNode(builder, "transpose", { "x" }, { "out" }, std::vector<int>(perm.begin(), perm.end()));
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildQuantizedSpatialPointwiseChain(const SpineDims & nhwc_shape,
                                                                                       int64_t output_channels) {
    if (nhwc_shape.size() != 4 || output_channels <= 0 ||
        std::any_of(nhwc_shape.begin(), nhwc_shape.end(), [](int64_t x) { return x <= 0; })) {
        throw std::invalid_argument("Quantized spatial/pointwise chain requires positive NHWC dimensions/channels");
    }
    const Dims downsampled{ nhwc_shape[0], (nhwc_shape[1] - 1) / 2 + 1, (nhwc_shape[2] - 1) / 2 + 1, output_channels };
    SpineGraphTestBuilder builder("quantized_spatial_pointwise_chain");
    builder.AddInput("x", nhwc_shape, ::spacemit::core::dtype::kInt8);
    builder.AddInitializer("x_scale", { 1 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("x_zp", { 1 }, ::spacemit::core::dtype::kInt8);
    builder.AddTensor("x_dq", nhwc_shape, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("dq_x", "DequantizeLinear", { "x", "x_scale", "x_zp" }, { "x_dq" });
    const auto swish = [&](const std::string & input, const std::string & name, const Dims & shape, bool last) {
        builder.AddTensor(name + "_sigmoid", shape, ::spacemit::core::dtype::kFloat32);
        builder.AddTensor(name, shape, ::spacemit::core::dtype::kFloat32);
        builder.AddNode(name + "_sigmoid", "Sigmoid", { input }, { name + "_sigmoid" });
        builder.AddNode(name + "_mul", "Mul", { input, name + "_sigmoid" }, { name });
        if (!last) {
            return AddActivationQdq(builder, name, shape);
        }
        builder.AddInitializer(name + "_scale", { 1 }, ::spacemit::core::dtype::kFloat32);
        builder.AddInitializer(name + "_zp", { 1 }, ::spacemit::core::dtype::kInt8);
        builder.AddOutput("out", shape, ::spacemit::core::dtype::kInt8);
        builder.AddNode("q_out", "QuantizeLinear", { name, name + "_scale", name + "_zp" }, { "out" });
        return std::string("out");
    };
    const auto a0 = swish("x_dq", "a0", nhwc_shape, false);
    const auto w0 = AddWeightDequantize(builder, "w0", { output_channels, nhwc_shape[3], 3, 3 }, { output_channels });
    builder.AddInitializer("b0", { output_channels }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("c0", downsampled, ::spacemit::core::dtype::kFloat32);
    AddConvNode(builder, "conv_spatial", { a0, w0, "b0" }, { "c0" }, { 1, 1, 1, 1 }, 1, { 2, 2 }, { 1, 1 }, true);
    const auto c0 = AddActivationQdq(builder, "c0", downsampled);
    const auto a1 = swish(c0, "a1", downsampled, false);
    const auto w1 = AddWeightDequantize(builder, "w1", { output_channels, output_channels, 1, 1 }, { output_channels });
    builder.AddInitializer("b1", { output_channels }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("c1", downsampled, ::spacemit::core::dtype::kFloat32);
    AddConvNode(builder, "conv_pointwise", { a1, w1, "b1" }, { "c1" }, { 0, 0, 0, 0 }, 1, { 1, 1 }, { 1, 1 }, true);
    const auto c1 = AddActivationQdq(builder, "c1", downsampled);
    swish(c1, "a2", downsampled, true);
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildQuantizedSpatialConvChain(const SpineDims & nhwc_shape,
                                                                                  bool export_intermediate) {
    if (nhwc_shape.size() != 4 || std::any_of(nhwc_shape.begin(), nhwc_shape.end(), [](int64_t x) { return x <= 0; })) {
        throw std::invalid_argument("Quantized spatial chain requires positive NHWC dimensions");
    }
    SpineGraphTestBuilder builder("quantized_spatial_conv_chain");
    builder.AddInput("x", nhwc_shape, ::spacemit::core::dtype::kInt8);
    builder.AddInitializer("x_scale", { 1 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("x_zp", { 1 }, ::spacemit::core::dtype::kInt8);
    builder.AddTensor("x_dq", nhwc_shape, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("dq_x", "DequantizeLinear", { "x", "x_scale", "x_zp" }, { "x_dq" });
    std::string input    = "x_dq";
    const auto  channels = nhwc_shape[3];
    for (int layer = 0; layer < 2; ++layer) {
        const std::string name = "c" + std::to_string(layer);
        const auto weight      = AddWeightDequantize(builder, name + "_w", { channels, channels, 3, 3 }, { channels });
        builder.AddInitializer(name + "_b", { channels }, ::spacemit::core::dtype::kFloat32);
        builder.AddTensor(name, nhwc_shape, ::spacemit::core::dtype::kFloat32);
        AddConvNode(builder, name, { input, weight, name + "_b" }, { name }, { 1, 1, 1, 1 }, 1, { 1, 1 }, { 1, 1 },
                    true);
        builder.AddInitializer(name + "_scale", { 1 }, ::spacemit::core::dtype::kFloat32);
        builder.AddInitializer(name + "_zp", { 1 }, ::spacemit::core::dtype::kInt8);
        builder.AddTensor(name + "_q", nhwc_shape, ::spacemit::core::dtype::kInt8);
        builder.AddNode(name + "_q", "QuantizeLinear", { name, name + "_scale", name + "_zp" }, { name + "_q" });
        if (layer == 1 || export_intermediate) {
            builder.MarkOutput(name + "_q");
        }
        if (layer == 0) {
            input = name + "_dq";
            builder.AddTensor(input, nhwc_shape, ::spacemit::core::dtype::kFloat32);
            builder.AddNode(input, "DequantizeLinear", { name + "_q", name + "_scale", name + "_zp" }, { input });
        }
    }
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildQdqBinaryBlock(const std::string & operation,
                                                                       bool                broadcast_last_axis,
                                                                       bool                scalar_left) {
    if (operation != "Add" && operation != "Mul" && operation != "Sub" && operation != "Div") {
        throw std::invalid_argument("QDQ binary fixture requires Add, Mul, Sub or Div");
    }
    SpineGraphTestBuilder builder("qdq_binary_" + operation);
    const Dims            shape{ 9, 13 };
    const Dims            scalar_shape{ 9, 1 };
    const auto            lhs_shape = broadcast_last_axis && scalar_left ? scalar_shape : shape;
    const auto            rhs_shape = broadcast_last_axis && !scalar_left ? scalar_shape : shape;
    builder.AddInput("lhs", lhs_shape, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("rhs", rhs_shape, ::spacemit::core::dtype::kFloat32);
    const auto lhs = AddActivationQdq(builder, "lhs", lhs_shape);
    const auto rhs = AddActivationQdq(builder, "rhs", rhs_shape);
    builder.AddTensor("result", shape, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("binary", operation, { lhs, rhs }, { "result" });
    builder.MarkOutput(AddActivationQdq(builder, "result", shape));
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildQdqResidualSections(int64_t rows,
                                                                            int64_t channels,
                                                                            bool    live_producer) {
    SpineGraphTestBuilder builder("qdq_residual_sections");
    const Dims            root{ 1, rows, 1, 2 * channels }, section{ 1, rows, 1, channels };
    builder.AddInput("x", root, ::spacemit::core::dtype::kInt8);
    builder.AddInput("rhs", section, ::spacemit::core::dtype::kInt8);
    builder.AddTensor("left", section, ::spacemit::core::dtype::kInt8);
    builder.AddTensor("right", section, ::spacemit::core::dtype::kInt8);
    auto & split = builder.AddNode("split", "Split", { "x" }, { "left", "right" });
    split.AddAttribute("axis", 3);
    split.AddAttribute("split", std::vector<int>{ static_cast<int>(channels), static_cast<int>(channels) });
    for (const std::string name : { "right", "rhs", "result", "joined" }) {
        builder.AddInitializer(name + "_scale", { 1 }, ::spacemit::core::dtype::kFloat32);
        builder.AddInitializer(name + "_zp", { 1 }, ::spacemit::core::dtype::kInt8);
    }
    for (const std::string name : { "right", "rhs" }) {
        builder.AddTensor(name + "_dq", section, ::spacemit::core::dtype::kFloat32);
        builder.AddNode(name + "_dq", "DequantizeLinear", { name, name + "_scale", name + "_zp" }, { name + "_dq" });
    }
    std::string lhs = "right_dq";
    if (live_producer) {
        builder.AddTensor("producer", section, ::spacemit::core::dtype::kFloat32);
        builder.AddNode("producer", "Add", { lhs, lhs }, { "producer" });
        builder.AddTensor("producer_q", section, ::spacemit::core::dtype::kInt8);
        builder.AddNode("producer_q", "QuantizeLinear", { "producer", "right_scale", "right_zp" }, { "producer_q" });
        builder.AddTensor("producer_dq", section, ::spacemit::core::dtype::kFloat32);
        builder.AddNode("producer_dq", "DequantizeLinear", { "producer_q", "right_scale", "right_zp" },
                        { "producer_dq" });
        lhs = "producer_dq";
    }
    builder.AddTensor("result", section, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("residual", "Add", { lhs, "rhs_dq" }, { "result" });
    builder.AddTensor("result_q", section, ::spacemit::core::dtype::kInt8);
    builder.AddNode("result_q", "QuantizeLinear", { "result", "result_scale", "result_zp" }, { "result_q" });
    const Dims joined{ 1, rows, 1, 3 * channels };
    builder.AddTensor("joined", joined, ::spacemit::core::dtype::kInt8);
    builder.AddNode("concat", "Concat", { "left", "right", "result_q" }, { "joined" }).AddAttribute("axis", 3);
    builder.AddOutput("output", joined, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("output", "DequantizeLinear", { "joined", "joined_scale", "joined_zp" }, { "output" });
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildExpandHead(int64_t                  kernel,
                                                                   int64_t                  channels,
                                                                   const std::vector<int> & pads) {
    SpineGraphTestBuilder builder("expand_head");
    const Dims            input_shape{ 1, channels, 16, 16 };
    const Dims            transposed_shape{ 1, 16, 16, channels };
    const int64_t         out_h = (16 + pads[0] + pads[2] - kernel) / 2 + 1;
    const int64_t         out_w = (16 + pads[1] + pads[3] - kernel) / 2 + 1;
    const Dims            output_shape{ 1, out_h, out_w, 8 };
    builder.AddInput("x", input_shape, ::spacemit::core::dtype::kFloat32);
    const auto feature = AddActivationQdq(builder, "x", input_shape);
    builder.AddTensor("transposed", transposed_shape, ::spacemit::core::dtype::kFloat32);
    AddTransposeNode(builder, "transpose", { feature }, { "transposed" }, { 0, 2, 3, 1 });
    const auto conv_input = AddActivationQdq(builder, "transposed", transposed_shape);
    const auto weight     = AddWeightDequantize(builder, "w", { 8, channels, kernel, kernel }, { 8 });
    builder.AddInitializer("bias", { 8 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("conv", output_shape, ::spacemit::core::dtype::kFloat32);
    AddConvNode(builder, "conv", { conv_input, weight, "bias" }, { "conv" }, pads, 1, { 2, 2 }, { 1, 1 }, true,
                { kernel, kernel });
    builder.MarkOutput(AddActivationQdq(builder, "conv", output_shape));
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildQdqInputTransposeHead(QdqInputTransposeCase variant) {
    SpineGraphTestBuilder builder("qdq_input_transpose_head");
    const int             kernel_width = variant == QdqInputTransposeCase::kImplicitNonSquareKernel ? 5 : 3;
    const Dims            input_shape{ 1, 3, 16, 16 }, transposed_shape{ 1, 16, 16, 3 };
    const Dims            output_shape{ 1, 8, (16 + 2 - kernel_width) / 2 + 1, 16 };
    builder.AddInput("x", input_shape, ::spacemit::core::dtype::kFloat32);
    const auto feature =
        variant == QdqInputTransposeCase::kFloatInput ? "x" : AddActivationQdq(builder, "x", input_shape);
    builder.AddTensor("transposed", transposed_shape, ::spacemit::core::dtype::kFloat32);
    AddTransposeNode(builder, "transpose", { feature }, { "transposed" }, { 0, 2, 3, 1 });
    const auto  conv_input = AddActivationQdq(builder, "transposed", transposed_shape);
    const auto  weight     = AddWeightDequantize(builder, "w", { 16, 3, 3, kernel_width }, { 16 });
    std::string bias       = "bias";
    if (variant == QdqInputTransposeCase::kQuantizedBias) {
        bias = AddWeightDequantize(builder, "bias", { 16 }, { 16 });
    } else if (variant == QdqInputTransposeCase::kImplicitBiasZeroPoint ||
               variant == QdqInputTransposeCase::kImplicitPerTensorBiasZeroPoint) {
        // ORT's weight/bias quantization produces an i32 bias DQ with no zp.
        const bool per_channel = variant == QdqInputTransposeCase::kImplicitBiasZeroPoint;
        builder.AddInitializer("bias_q", { 16 }, ::spacemit::core::dtype::kInt32);
        builder.AddInitializer("bias_scale", per_channel ? Dims{ 16 } : Dims{}, ::spacemit::core::dtype::kFloat32);
        builder.AddTensor(bias, { 16 }, ::spacemit::core::dtype::kFloat32);
        const std::vector<std::string> dq_inputs = per_channel ? std::vector<std::string>{ "bias_q", "bias_scale" } :
                                                                 std::vector<std::string>{ "bias_q", "bias_scale", "" };
        auto &                         dq        = builder.AddNode("bias_dq", "DequantizeLinear", dq_inputs, { bias });
        if (per_channel) {
            dq.AddAttribute("axis", 0);
        }
    } else if (variant == QdqInputTransposeCase::kRuntimeBias) {
        builder.AddInput(bias, { 16 }, ::spacemit::core::dtype::kFloat32);
    } else {
        builder.AddInitializer(bias, { 16 }, ::spacemit::core::dtype::kFloat32);
    }
    builder.AddTensor("conv", output_shape, ::spacemit::core::dtype::kFloat32);
    auto & conv = AddConvNode(builder, "conv", { conv_input, weight, bias }, { "conv" }, { 1, 1, 1, 1 }, 1, { 2, 2 },
                              { 1, 1 }, true, { 3, kernel_width });
    if (variant == QdqInputTransposeCase::kImplicitSquareKernel ||
        variant == QdqInputTransposeCase::kImplicitNonSquareKernel) {
        conv.Attributes().erase("kernel_shape");
    }
    if (variant == QdqInputTransposeCase::kActivationClip) {
        // The upper bound is inside the output encoding's representable range,
        // so output saturation cannot replace this real-domain activation.
        conv.AddAttribute("activation", "Clip");
        conv.AddAttribute("activation_params", std::vector<float>{ 0.f, 0.5f });
    } else if (variant == QdqInputTransposeCase::kActivationEmpty) {
        conv.AddAttribute("activation", "");
    } else if (variant == QdqInputTransposeCase::kActivationNone) {
        conv.AddAttribute("activation", "None");
    } else if (variant == QdqInputTransposeCase::kActivationMalformed) {
        conv.AddAttribute("activation", 1);
    } else if (variant == QdqInputTransposeCase::kPreMinmaxParams) {
        conv.AddAttribute("pre_minmax_params", std::vector<float>{ 0.f, 6.f });
    }
    builder.MarkOutput(AddActivationQdq(builder, "conv", output_shape));
    if (variant == QdqInputTransposeCase::kSideConsumer) {
        builder.AddOutput("side", transposed_shape, ::spacemit::core::dtype::kFloat32);
        builder.AddNode("side", "Add", { "transposed_dq", "transposed_dq" }, { "side" });
    } else if (variant == QdqInputTransposeCase::kIntermediateOutput) {
        builder.MarkOutput("transposed_q");
    }
    return builder.Build();
}

const PoolSpec & DescribePoolCase(PoolCase scenario) {
    // Batch two with a 35-wide tail row and a 65-channel tail exposes the batch
    // offset, the channel tail and a non-square plane at once.
    static const std::unordered_map<PoolCase, PoolSpec> kSpecs{
        { PoolCase::kMaxWindow,     { false, false, false, 3, 2, 1, { 2, 5, 7, 65 } }     },
        { PoolCase::kAvgExcludePad, { false, true, false, 3, 2, 1, { 2, 5, 7, 65 } }      },
        { PoolCase::kAvgIncludePad, { false, true, true, 3, 2, 1, { 2, 5, 7, 65 } }       },
        { PoolCase::kGlobalMax,     { true, false, false, 3, 2, 1, { 2, 5, 7, 65 } }      },
        { PoolCase::kDdrMax,        { false, false, false, 3, 2, 1, { 1, 112, 112, 64 } } },
        { PoolCase::kDdrAvg,        { false, true, false, 3, 2, 1, { 1, 112, 112, 64 } }  },
        // Stride one with symmetric padding: the window start is image padding
        // (not a ring-slot multiple) and the W extent exceeds the pool's mb
        // block, so the W blocks read columns rather than rows into the ring.
        { PoolCase::kDdrLineBuffer, { false, false, false, 3, 1, 1, { 1, 17, 20, 32 } }   },
    };
    return kSpecs.at(scenario);
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildPoolBlock(ModelPrecision precision, PoolCase scenario) {
    const auto & spec      = DescribePoolCase(scenario);
    const bool   quantized = precision == ModelPrecision::kQdqInt8;
    const auto   dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    const auto & input_shape = spec.input_shape;
    if (input_shape.size() != 4 ||
        std::any_of(input_shape.begin(), input_shape.end(), [](int64_t d) { return d <= 0; })) {
        throw std::invalid_argument("pool requires positive NHWC dimensions");
    }
    const auto half = [&](int64_t extent) {
        return (extent + 2 * spec.pad - spec.kernel) / spec.stride + 1;
    };
    const Dims            output_shape{ input_shape[0], spec.global ? 1 : half(input_shape[1]),
                             spec.global ? 1 : half(input_shape[2]), input_shape[3] };
    SpineGraphTestBuilder builder("pool_block");
    builder.AddInput("x", input_shape, dtype);
    builder.AddTensor("pool", output_shape, dtype);
    const auto input = quantized ? AddActivationQdq(builder, "x", input_shape) : "x";
    if (spec.global) {
        builder.AddNode("pool", spec.average ? "GlobalAveragePool" : "GlobalMaxPool", { input }, { "pool" })
            .AddAttribute("data_format", "NHWC");
    } else {
        AddPoolNode(builder, "pool", spec.average ? "AveragePool" : "MaxPool", { input }, { "pool" },
                    { spec.kernel, spec.kernel }, { spec.stride, spec.stride },
                    { spec.pad, spec.pad, spec.pad, spec.pad },
                    spec.average ? static_cast<int>(spec.count_include_pad) : -1, true);
    }
    if (quantized) {
        builder.AddInitializer("pool_scale", { 1 }, ::spacemit::core::dtype::kFloat32);
        builder.AddInitializer("pool_zp", { 1 }, ::spacemit::core::dtype::kInt8);
        builder.AddOutput("out", output_shape, ::spacemit::core::dtype::kInt8);
        builder.AddNode("q_pool", "QuantizeLinear", { "pool", "pool_scale", "pool_zp" }, { "out" });
    } else {
        builder.MarkOutput("pool");
    }
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildPoolChannelTail(ModelPrecision precision,
                                                                        bool           global,
                                                                        bool           average) {
    const bool       quantized = precision == ModelPrecision::kQdqInt8;
    const DLDataType dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder("pool_channel_tail");
    // At four workers, pool nb=32/64/128 and DW nb=32 all select a
    // canonical channel tile of 128. The final channel is a one-lane tail.
    constexpr int64_t     channels = 385;
    const Dims            input_shape{ 1, 3, 3, channels }, output_shape{ 1, 1, 1, channels };
    builder.AddInput("x", input_shape, dtype);
    builder.AddTensor("pool", output_shape, dtype);
    builder.AddTensor("out", output_shape, dtype);
    const std::string input = quantized ? AddActivationQdq(builder, "x", input_shape) : "x";
    if (global) {
        builder.AddNode("pool", average ? "GlobalAveragePool" : "GlobalMaxPool", { input }, { "pool" })
            .AddAttribute("data_format", "NHWC");
    } else {
        AddPoolNode(builder, "pool", average ? "AveragePool" : "MaxPool", { input }, { "pool" }, { 3, 3 }, { 1, 1 },
                    { 0, 0, 0, 0 }, average ? 0 : -1, true);
    }
    const std::string pooled = quantized ? AddActivationQdq(builder, "pool", output_shape) : "pool";
    builder.AddInitializer("b_dw", { channels }, ::spacemit::core::dtype::kFloat32);
    std::string weight = "w_dw";
    if (quantized) {
        weight = AddWeightDequantize(builder, weight, { channels, 1, 3, 3 }, { channels });
    } else {
        builder.AddInitializer(weight, { channels, 1, 3, 3 }, dtype);
    }
    // Reuse the registered k3s1p1 kernel: on a 1x1 spatial input only its
    // center tap contributes. Channel ownership remains identical to pool.
    AddConvNode(builder, "depthwise", { pooled, weight, "b_dw" }, { "out" }, { 1, 1, 1, 1 }, channels);
    const std::string output = quantized ? AddActivationQdq(builder, "out", output_shape) : "out";
    builder.MarkOutput(output);
    return builder.Build();
}

std::unordered_map<std::string, std::vector<uint8_t>> BuildPoolChannelTailInitializerData(
    const ::spacemit::framework::SpineGraph & graph) {
    std::unordered_map<std::string, std::vector<uint8_t>> data;
    for (const auto * tensor : graph.GetGraphInitializers()) {
        const auto & name  = tensor->Name();
        const size_t count = ::spacemit::core::ShapeSize(tensor->Dim());
        auto &       bytes = data[name];
        bytes.resize(count * ::spacemit::core::DTypeBytes(tensor->Type()), 0);
        // Identity DW makes every pool channel directly observable, including
        // the last lane. Bias and all zero points remain zero.
        for (size_t i = 0; i < count; ++i) {
            if (tensor->Type() == ::spacemit::core::dtype::kInt8) {
                if (name == "w_dw_q" && i % 9 == 4) {
                    bytes[i] = 16;
                }
            } else {
                const float value = name == "w_dw"       ? (i % 9 == 4 ? 1.0f : 0.0f) :
                                    name == "b_dw"       ? 0.0f :
                                    name == "w_dw_scale" ? 0.0625f :
                                                           0.03125f;
                if (tensor->Type() == ::spacemit::core::dtype::kFloat16) {
                    const auto half = Ort::Float16_t(value).val;
                    std::memcpy(bytes.data() + i * sizeof(half), &half, sizeof(half));
                } else if (tensor->Type() == ::spacemit::core::dtype::kFloat32) {
                    std::memcpy(bytes.data() + i * sizeof(value), &value, sizeof(value));
                } else {
                    throw std::invalid_argument("Unexpected pool-tail initializer dtype");
                }
            }
        }
    }
    return data;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetBlock(ModelPrecision precision) {
    switch (precision) {
        case ModelPrecision::kF32:
            return BuildResNetBlockBody(precision, "resnet_block_f32");
        case ModelPrecision::kF16:
            return BuildResNetBlockBody(precision, "resnet_block_f16");
        case ModelPrecision::kQdqInt8:
            return BuildResNetBlockBody(precision, "resnet_block_qdq_int8");
    }
    return nullptr;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildSymbolicConvHeight() {
    SpineGraphTestBuilder builder("symbolic_conv_height");
    builder.AddInput("x", { 1, ::spacemit::core::kSpineDynamicDim, 32, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("w", { 16, 3, 3, 3 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("out", { 1, ::spacemit::core::kSpineDynamicDim, 30, 16 }, ::spacemit::core::dtype::kFloat32);
    AddConvNode(builder, "conv", { "x", "w" }, { "out" }, { 0, 0, 0, 0 }, 1, { 1, 1 }, { 1, 1 }, false, { 3, 3 });
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildSymbolicBroadcastBatch() {
    SpineGraphTestBuilder builder("symbolic_broadcast_batch");
    builder.AddInput("x", { ::spacemit::core::kSpineDynamicDim, 4 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("y", { 4 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("out", { ::spacemit::core::kSpineDynamicDim, 4 }, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("add", "Add", { "x", "y" }, { "out" });
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildScalarEncodedDequantize(const Dims & shape,
                                                                                bool         constant_data) {
    SpineGraphTestBuilder builder("scalar_encoded_dequantize");
    if (constant_data) {
        builder.AddInput("model_input", { 1 }, ::spacemit::core::dtype::kFloat32);
        builder.AddInitializer("dq_data", shape, ::spacemit::core::dtype::kInt8);
    } else {
        builder.AddInput("dq_data", shape, ::spacemit::core::dtype::kInt8);
    }
    builder.AddInitializer("dq_scale", {}, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("dq_zp", {}, ::spacemit::core::dtype::kInt8);
    builder.AddOutput("out", shape, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("dequantize", "DequantizeLinear", { "dq_data", "dq_scale", "dq_zp" }, { "out" });
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildPreparedScalarClip() {
    SpineGraphTestBuilder builder("prepared_scalar_clip");
    builder.AddInput("feature", { 9, 13 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("dq_data", {}, ::spacemit::core::dtype::kInt8);
    builder.AddInitializer("dq_scale", {}, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("dq_zp", {}, ::spacemit::core::dtype::kInt8);
    builder.AddTensor("clip_min", {}, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("out", { 9, 13 }, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("prepare_min", "DequantizeLinear", { "dq_data", "dq_scale", "dq_zp" }, { "clip_min" });
    builder.AddNode("clip", "Clip", { "feature", "clip_min" }, { "out" });
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildDequantizedWeightConv(DLDataType storage,
                                                                              DLDataType real,
                                                                              bool       runtime_weight,
                                                                              bool       mismatched_zero_point) {
    SpineGraphTestBuilder builder("dequantized_weight_conv");
    builder.AddInput("x", { 1, 5, 5, 3 }, real);
    if (runtime_weight) {
        builder.AddInput("w_q", { 5, 3, 1, 1 }, storage);
    } else {
        builder.AddInitializer("w_q", { 5, 3, 1, 1 }, storage);
    }
    builder.AddInitializer("w_scale", { 5 }, ::spacemit::core::dtype::kFloat32);
    const auto zp_storage = mismatched_zero_point ?
                                (storage == ::spacemit::core::dtype::kInt8 ? ::spacemit::core::dtype::kInt32 :
                                                                             ::spacemit::core::dtype::kInt8) :
                                storage;
    builder.AddInitializer("w_zp", { 5 }, zp_storage);
    builder.AddInitializer("bias", { 5 }, real);
    builder.AddTensor("w", { 5, 3, 1, 1 }, real);
    builder.AddOutput("out", { 1, 5, 5, 5 }, real);
    const std::string dq_weight = real == ::spacemit::core::dtype::kFloat16 ? "w_f32" : "w";
    if (real == ::spacemit::core::dtype::kFloat16) {
        builder.AddTensor(dq_weight, { 5, 3, 1, 1 }, ::spacemit::core::dtype::kFloat32);
    }
    builder.AddNode("weight_dq", "DequantizeLinear", { "w_q", "w_scale", "w_zp" }, { dq_weight })
        .AddAttribute("axis", 0);
    if (real == ::spacemit::core::dtype::kFloat16) {
        builder.AddNode("weight_cast", "Cast", { dq_weight }, { "w" })
            .AddAttribute("to", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
    }
    AddConvNode(builder, "conv", { "x", "w", "bias" }, { "out" }, { 0, 0, 0, 0 });
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetHead(ModelPrecision precision) {
    switch (precision) {
        case ModelPrecision::kF32:
            return BuildResNetHeadPlain(::spacemit::core::dtype::kFloat32, "resnet_head_f32");
        case ModelPrecision::kF16:
            return BuildResNetHeadPlain(::spacemit::core::dtype::kFloat16, "resnet_head_f16");
        case ModelPrecision::kQdqInt8:
            return BuildResNetHeadQdq("resnet_head_qdq_int8");
    }
    return nullptr;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildConvPoolStem(ModelPrecision precision,
                                                                     const Dims &   nchw_shape,
                                                                     int64_t        output_channels) {
    if (nchw_shape.size() != 4 || output_channels <= 0 ||
        std::any_of(nchw_shape.begin(), nchw_shape.end(), [](int64_t dim) { return dim <= 0; })) {
        throw std::invalid_argument("ConvPoolStem requires positive NCHW dimensions and output channels");
    }
    const bool quantized = precision == ModelPrecision::kQdqInt8;
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder(quantized                         ? "conv_pool_stem_qdq_int8" :
                                  precision == ModelPrecision::kF16 ? "conv_pool_stem_f16" :
                                                                      "conv_pool_stem_f32");
    // Odd kernels with symmetric radius padding and stride two produce ceil(D/2).
    // Avoid D+1 so shape calculation itself does not overflow at large D.
    const auto            half = [](int64_t dim) {
        return dim / 2 + dim % 2;
    };
    const Dims transposed_shape{ nchw_shape[0], nchw_shape[2], nchw_shape[3], nchw_shape[1] };
    const Dims conv_shape{ nchw_shape[0], half(nchw_shape[2]), half(nchw_shape[3]), output_channels };
    const Dims pool_shape{ nchw_shape[0], half(conv_shape[1]), half(conv_shape[2]), output_channels };
    const Dims weight_shape{ output_channels, nchw_shape[1], 7, 7 };
    builder.AddInput("x", nchw_shape, ::spacemit::core::dtype::kFloat32);

    std::string input = "x";
    if (quantized) {
        input = AddActivationQdq(builder, "x", nchw_shape);
    } else if (precision == ModelPrecision::kF16) {
        builder.AddTensor("cast_input", nchw_shape, dtype);
        builder.AddNode("input_cast", "Cast", { input }, { "cast_input" })
            .AddAttribute("to", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
        input = "cast_input";
    }
    builder.AddTensor("transposed", transposed_shape, dtype);
    AddTransposeNode(builder, "transpose", { input }, { "transposed" }, { 0, 2, 3, 1 });
    const auto feature = quantized ? AddActivationQdq(builder, "transposed", transposed_shape) : "transposed";

    std::string weight = "w";
    if (quantized) {
        weight = AddWeightDequantize(builder, "w", weight_shape, { output_channels });
    } else {
        builder.AddInitializer(weight, weight_shape, dtype);
    }
    // Real-payload bindings supply the exact f32 fold of the original i32 bias DQ.
    builder.AddInitializer("bias", { output_channels }, dtype);
    builder.AddTensor("conv", conv_shape, dtype);
    AddConvNode(builder, "conv", { feature, weight, "bias" }, { "conv" }, { 3, 3, 3, 3 }, 1, { 2, 2 }, { 1, 1 }, true,
                { 7, 7 })
        .AddAttribute("group", 1);
    std::string pool_input;
    if (quantized) {
        pool_input = AddActivationQdq(builder, "conv", conv_shape);
    } else {
        builder.AddTensor("relu", conv_shape, dtype);
        builder.AddNode("relu", "Relu", { "conv" }, { "relu" });
        pool_input = "relu";
    }
    builder.AddTensor("pool", pool_shape, dtype);
    auto & pool = AddPoolNode(builder, "pool", "MaxPool", { pool_input }, { "pool" }, { 3, 3 }, { 2, 2 },
                              { 1, 1, 1, 1 }, -1, true);
    pool.AddAttribute("ceil_mode", 0);
    pool.AddAttribute("storage_order", 0);
    if (quantized) {
        builder.AddInitializer("pool_scale", { 1 }, ::spacemit::core::dtype::kFloat32);
        builder.AddInitializer("pool_zp", { 1 }, ::spacemit::core::dtype::kInt8);
        builder.AddTensor("pool_q", pool_shape, ::spacemit::core::dtype::kInt8);
        builder.AddNode("q_pool", "QuantizeLinear", { "pool", "pool_scale", "pool_zp" }, { "pool_q" });
        builder.MarkOutput("pool_q");
    } else {
        builder.MarkOutput("pool");
    }
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildClippedConv(ModelPrecision precision,
                                                                    const Dims &   input_shape,
                                                                    int64_t        output_channels,
                                                                    bool           depthwise) {
    if (input_shape.size() != 4 || output_channels <= 0 ||
        std::any_of(input_shape.begin(), input_shape.end(), [](int64_t d) { return d <= 0; }) ||
        (depthwise && output_channels != input_shape[3])) {
        throw std::invalid_argument("clipped convolution requires positive NHWC geometry");
    }
    const bool quantized = precision == ModelPrecision::kQdqInt8;
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    const int64_t         stride = depthwise ? 1 : 2;
    const Dims            output_shape{ input_shape[0], (input_shape[1] + stride - 1) / stride,
                             (input_shape[2] + stride - 1) / stride, output_channels };
    const Dims            weight_shape{ output_channels, depthwise ? 1 : input_shape[3], 3, 3 };
    SpineGraphTestBuilder builder("clipped_conv");
    builder.AddInput("x", input_shape, dtype);
    auto        x      = quantized ? AddActivationQdq(builder, "x", input_shape) : "x";
    std::string weight = "w";
    if (quantized) {
        weight = AddWeightDequantize(builder, "w", weight_shape, { output_channels });
    } else {
        builder.AddInitializer(weight, weight_shape, dtype);
    }
    builder.AddInitializer("bias", { output_channels }, dtype);
    builder.AddInitializer("clip_min", { 1 }, dtype);
    builder.AddInitializer("clip_max", { 1 }, dtype);
    builder.AddTensor("conv", output_shape, dtype);
    builder.AddTensor("clipped", output_shape, dtype);
    const std::vector<int> padding = depthwise ? std::vector<int>{ 1, 1, 1, 1 } : std::vector<int>{ 0, 0, 1, 1 };
    AddConvNode(builder, "conv", { x, weight, "bias" }, { "conv" }, padding,
                depthwise ? static_cast<int>(output_channels) : 1,
                { static_cast<int>(stride), static_cast<int>(stride) }, { 1, 1 }, true, { 3, 3 });
    builder.AddNode("clip", "Clip", { "conv", "clip_min", "clip_max" }, { "clipped" });
    if (quantized) {
        const auto out = AddActivationQdq(builder, "clipped", output_shape);
        builder.MarkOutput(out);
    } else {
        builder.MarkOutput("clipped");
    }
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetStem(ModelPrecision precision) {
    return BuildConvPoolStem(precision, { 1, 3, 224, 224 }, 64);
}

std::unordered_map<std::string, std::vector<uint8_t>> BuildConvPoolStemInitializerData(
    const ::spacemit::framework::SpineGraph & graph) {
    const auto * output = graph.GetSpineTensor("pool_q");
    if (!output || output->Type() != ::spacemit::core::dtype::kInt8) {
        throw std::invalid_argument("ConvPoolStem initializer provider requires a QDQ stem graph");
    }
    auto data = BuildQdqModelInitializerData(graph);
    // Explicit fixture roles, not a graph-name rule: keep the existing shared
    // mixed weights/biases, input scale .125/zp3 and matching Transpose clones.
    // Conv/Pool both use synthetic scale .125/zp-128 for nonnegative outputs.
    for (const auto * name : { "conv_zp", "pool_zp" }) {
        auto & bytes = data.at(name);
        if (bytes.size() != sizeof(int8_t)) {
            throw std::invalid_argument("ConvPoolStem output zero points must be scalar i8");
        }
        const int8_t zero_point = std::numeric_limits<int8_t>::min();
        std::memcpy(bytes.data(), &zero_point, sizeof(zero_point));
    }
    return data;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetMidS2(ModelPrecision precision) {
    switch (precision) {
        case ModelPrecision::kF32:
            return BuildResNetMidS2Plain(::spacemit::core::dtype::kFloat32, "resnet_mid_s2_f32");
        case ModelPrecision::kF16:
            return BuildResNetMidS2Plain(::spacemit::core::dtype::kFloat16, "resnet_mid_s2_f16");
        case ModelPrecision::kQdqInt8:
            return BuildResNetMidS2Qdq("resnet_mid_s2_qdq_int8");
    }
    return nullptr;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetLayer2Identity(ModelPrecision precision) {
    return BuildProductionResNetBottleneck(precision, kResNetLayer2IdentitySpec);
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildConvClassifier(ModelPrecision precision,
                                                                       int64_t        output_channels) {
    if (output_channels <= 0) {
        throw std::invalid_argument("Conv classifier output channels must be positive");
    }
    const bool quantized = precision == ModelPrecision::kQdqInt8;
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder("conv_classifier");
    // Preserve the wide classifier reduction: a small IC can keep the whole
    // weight and its bias prepared in TCM and conceal missing per-tile staging.
    constexpr int64_t     input_channels = 1024;
    const Dims            input_shape{ 1, 7, 7, input_channels }, pool_shape{ 1, 1, 1, input_channels };
    const Dims output_shape{ 1, 1, 1, output_channels }, weight_shape{ output_channels, input_channels, 1, 1 };
    builder.AddInput("x", input_shape, dtype);
    builder.AddTensor("pool", pool_shape, dtype);
    builder.AddTensor("conv", output_shape, dtype);
    const auto feature = quantized ? AddActivationQdq(builder, "x", input_shape) : "x";
    AddGlobalAveragePoolNode(builder, "global_average_pool", { feature }, { "pool" }, true);
    const auto  pooled = quantized ? AddActivationQdq(builder, "pool", pool_shape) : "pool";
    std::string weight = "w";
    if (quantized) {
        weight = AddWeightDequantize(builder, "w", weight_shape, { output_channels });
    } else {
        builder.AddInitializer(weight, weight_shape, dtype);
    }
    builder.AddInitializer("bias", { output_channels }, dtype);
    AddConvNode(builder, "classifier", { pooled, weight, "bias" }, { "conv" }, { 0, 0, 0, 0 }, 1, { 1, 1 }, { 1, 1 },
                true);
    builder.MarkOutput(quantized ? AddActivationQdq(builder, "conv", output_shape) : "conv");
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildPreparedOutputCase(PreparedOutputCase variant,
                                                                           DLDataType         output_type,
                                                                           const SpineDims &  shape) {
    SpineGraphTestBuilder builder("prepared_output");
    if (variant != PreparedOutputCase::kMixed) {
        // Real models have runtime inputs even when one selected CINN region
        // depends only on constants. Keep that enclosing-executor contract:
        // its empty input-shape key currently means "already compiled".
        // This input is deliberately not consumed by the constant-only region.
        builder.AddInput("model_input", { 1 }, ::spacemit::core::dtype::kFloat32);
    }
    const bool cast =
        variant != PreparedOutputCase::kDirectInitializer && output_type != ::spacemit::core::dtype::kInt8;
    const auto source_type =
        cast ? (output_type == ::spacemit::core::dtype::kFloat16 ? ::spacemit::core::dtype::kFloat32 :
                                                                   ::spacemit::core::dtype::kFloat16) :
               output_type;
    builder.AddInitializer("source", shape, source_type);
    std::string prepared = "source";
    if (cast) {
        prepared = "prepared";
        builder.AddTensor(prepared, shape, output_type);
        auto & node = builder.AddNode("prepare", "Cast", { "source" }, { prepared });
        node.AddAttribute("to", output_type == ::spacemit::core::dtype::kFloat16 ?
                                    ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 :
                                    ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    }
    if (variant == PreparedOutputCase::kDirectInitializer || variant == PreparedOutputCase::kDuplicateAlias) {
        const int outputs = variant == PreparedOutputCase::kDuplicateAlias ? 2 : 1;
        for (int i = 0; i < outputs; ++i) {
            const auto name = "out_" + std::to_string(i);
            builder.AddOutput(name, shape, output_type);
            auto & view = builder.AddNode("view_" + std::to_string(i), "Reshape", { prepared }, { name });
            view.AddAttribute("shape", shape);
        }
    } else {
        builder.MarkOutput(prepared);
    }
    if (variant == PreparedOutputCase::kMixed) {
        builder.AddInput("x", shape, output_type);
        builder.AddOutput("runtime", shape, output_type);
        builder.AddNode("runtime", "Add", { "x", prepared }, { "runtime" });
    }
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildPreparedDequantize(DLDataType real_type, int64_t axis) {
    SpineGraphTestBuilder builder("prepared_dequantize");
    const Dims            shape{ 2, 3, 5 };
    const int64_t         normalized_axis = axis < 0 ? axis + static_cast<int64_t>(shape.size()) : axis;
    if (normalized_axis < 0 || normalized_axis >= static_cast<int64_t>(shape.size())) {
        throw std::invalid_argument("Prepared dequantize axis is outside the tensor rank");
    }
    builder.AddInput("model_input", { 1 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("dq_data", shape, ::spacemit::core::dtype::kInt8);
    builder.AddInitializer("dq_scale", { shape[normalized_axis] }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("dq_zp", { shape[normalized_axis] }, ::spacemit::core::dtype::kInt8);
    builder.AddOutput("out", shape, real_type);
    const std::string dq_output = real_type == ::spacemit::core::dtype::kFloat16 ? "dequantized_f32" : "out";
    if (real_type == ::spacemit::core::dtype::kFloat16) {
        builder.AddTensor(dq_output, shape, ::spacemit::core::dtype::kFloat32);
    }
    builder.AddNode("dequantize", "DequantizeLinear", { "dq_data", "dq_scale", "dq_zp" }, { dq_output })
        .AddAttribute("axis", static_cast<int>(axis));
    if (real_type == ::spacemit::core::dtype::kFloat16) {
        builder.AddNode("cast", "Cast", { dq_output }, { "out" })
            .AddAttribute("to", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
    }
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildResidualExpandDepthwise(DLDataType   dtype,
                                                                                const Dims & input_shape,
                                                                                int          expanded_channels,
                                                                                int          kernel,
                                                                                int          stride) {
    if (input_shape.size() != 4 || kernel <= 0 || kernel % 2 == 0 || stride <= 0 || expanded_channels <= 0) {
        throw std::invalid_argument("Residual expansion requires NHWC shape, odd kernel, and positive geometry");
    }
    SpineGraphTestBuilder builder("residual_expand_depthwise");
    const int             padding = kernel / 2;
    const Dims            expanded{ input_shape[0], input_shape[1], input_shape[2], expanded_channels };
    const Dims output{ input_shape[0], (input_shape[1] + stride - 1) / stride, (input_shape[2] + stride - 1) / stride,
                       expanded_channels };
    builder.AddInput("x", input_shape, dtype);
    builder.AddInput("residual", input_shape, dtype);
    builder.AddInitializer("w_expand", { expanded_channels, input_shape[3], 1, 1 }, dtype);
    builder.AddInitializer("b_expand", { expanded_channels }, dtype);
    builder.AddInitializer("w_dw", { expanded_channels, 1, kernel, kernel }, dtype);
    builder.AddInitializer("b_dw", { expanded_channels }, dtype);
    builder.AddTensor("sum", input_shape, dtype);
    for (const auto * name : { "expanded", "expand_sigmoid", "expand_swish" }) {
        builder.AddTensor(name, expanded, dtype);
    }
    builder.AddTensor("depthwise", output, dtype);
    builder.AddTensor("dw_sigmoid", output, dtype);
    builder.AddOutput("out", output, dtype);
    builder.AddNode("residual_add", "Add", { "x", "residual" }, { "sum" });
    AddConvNode(builder, "expand", { "sum", "w_expand", "b_expand" }, { "expanded" }, { 0, 0, 0, 0 });
    builder.AddNode("expand_sigmoid", "Sigmoid", { "expanded" }, { "expand_sigmoid" });
    builder.AddNode("expand_swish", "Mul", { "expanded", "expand_sigmoid" }, { "expand_swish" });
    AddConvNode(builder, "depthwise", { "expand_swish", "w_dw", "b_dw" }, { "depthwise" },
                { padding, padding, padding, padding }, expanded_channels, { stride, stride });
    builder.AddNode("dw_sigmoid", "Sigmoid", { "depthwise" }, { "dw_sigmoid" });
    builder.AddNode("dw_swish", "Mul", { "depthwise", "dw_sigmoid" }, { "out" });
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildTrailingPaddedPointwiseConv(ModelPrecision precision,
                                                                                    bool           pad_bottom,
                                                                                    bool           pad_right) {
    if (precision != ModelPrecision::kF32 && precision != ModelPrecision::kF16) {
        throw std::invalid_argument("Trailing-padding pointwise fixture requires FP32 or FP16");
    }
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    const Dims            input_shape{ 2, 2, 3, 2 };
    const Dims            output_shape{ 2, 2 + int64_t(pad_bottom), 3 + int64_t(pad_right), 3 };
    SpineGraphTestBuilder builder("trailing_padded_pointwise");
    builder.AddInput("x", input_shape, dtype);
    builder.AddInitializer("weight", { 3, 2, 1, 1 }, dtype);
    builder.AddInitializer("bias", { 3 }, dtype);
    builder.AddOutput("out", output_shape, dtype);
    AddConvNode(builder, "pointwise", { "x", "weight", "bias" }, { "out" }, { 0, 0, int(pad_bottom), int(pad_right) },
                1, { 1, 1 }, { 1, 1 }, true, { 1, 1 });
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildGroupedConv(ModelPrecision          precision,
                                                                    const GroupedConvSpec & spec) {
    if (spec.groups < 1 || spec.group_input_channels < 1 || spec.group_output_channels < 1 || spec.kernel < 1 ||
        spec.stride < 1 || spec.pad < 0 || spec.height < 1 || spec.width < 1 || spec.batch < 1) {
        throw std::invalid_argument("Grouped conv fixture requires positive extents");
    }
    const bool quantized = precision == ModelPrecision::kQdqInt8;
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    const int64_t input_channels  = spec.group_input_channels * spec.groups;
    const int64_t output_channels = spec.group_output_channels * spec.groups;
    const int64_t output_h        = (spec.height + 2 * spec.pad - spec.kernel) / spec.stride + 1;
    const int64_t output_w        = (spec.width + 2 * spec.pad - spec.kernel) / spec.stride + 1;
    if (output_h < 1 || output_w < 1) {
        throw std::invalid_argument("Grouped conv fixture has an empty output");
    }
    SpineGraphTestBuilder builder("grouped_conv");
    const Dims            input_shape{ spec.batch, spec.height, spec.width, input_channels };
    const Dims            output_shape{ spec.batch, output_h, output_w, output_channels };
    // ONNX's grouped filter: [OC, IC/group, kh, kw] -- the per-group input
    // channel count is dim 1, the full output channel count dim 0.
    const Dims            weight_shape{ output_channels, spec.group_input_channels, spec.kernel, spec.kernel };
    builder.AddInput("x", input_shape, dtype);
    builder.AddTensor("conv", output_shape, dtype);
    const auto  feature = quantized ? AddActivationQdq(builder, "x", input_shape) : "x";
    std::string weight  = "w";
    if (quantized) {
        weight = AddWeightDequantize(builder, "w", weight_shape, { output_channels });
    } else {
        builder.AddInitializer(weight, weight_shape, dtype);
    }
    if (spec.runtime_bias) {
        builder.AddInput("bias", { output_channels }, dtype);
    } else {
        builder.AddInitializer("bias", { output_channels }, dtype);
    }
    AddConvNode(builder, "grouped", { feature, weight, "bias" }, { "conv" },
                { int(spec.pad), int(spec.pad), int(spec.pad), int(spec.pad) }, spec.groups,
                { int(spec.stride), int(spec.stride) }, { 1, 1 }, /*nhwc=*/true,
                { int(spec.kernel), int(spec.kernel) });
    builder.MarkOutput(quantized ? AddActivationQdq(builder, "conv", output_shape) : "conv");
    return builder.Build();
}

// Independent input/tap scatter oracle. It consumes the actual quantized input
// and weight bytes and rounds each full-IC tap dot once, before FP32 overlap
// accumulation. It does not share the lowering's output-window inverse map.
std::vector<float> ConvTransposeScatterReference(const ConvTransposeSpec &  spec,
                                                 const SpineDims &          shape,
                                                 ModelPrecision             precision,
                                                 const std::vector<float> & input,
                                                 const std::vector<float> & weight,
                                                 const std::vector<float> & bias) {
    const auto icg = spec.input_channels_per_group, ocg = spec.output_channels_per_group;
    const auto ic = spec.groups * icg, oc = spec.groups * ocg;
    const auto kh = spec.kernel[0], kw = spec.kernel[1];
    const auto oh = shape[1], ow = shape[2];
    auto       pads = spec.pads;
    for (int axis = 0; axis < 2; ++axis) {
        if (!spec.output_shape.empty() || spec.auto_pad == "SAME_UPPER" || spec.auto_pad == "SAME_LOWER") {
            const auto in      = axis ? spec.width : spec.height;
            const auto natural = (in - 1) * spec.strides[axis] + (spec.kernel[axis] - 1) * spec.dilations[axis] + 1 +
                                 spec.output_padding[axis];
            const auto total = std::max<int64_t>(0, natural - shape[axis + 1]);
            pads[axis]       = spec.auto_pad == "SAME_UPPER" ? total / 2 : total - total / 2;
        } else if (spec.auto_pad == "VALID") {
            pads[axis] = 0;
        }
    }
    const auto round = [precision](float x) {
        return precision == ModelPrecision::kF16 ? Ort::Float16_t(x).ToFloat() : x;
    };
    std::vector<float> output(static_cast<size_t>(spec.batch * oh * ow * oc), 0.f);
    for (int64_t n = 0; n < spec.batch; ++n) {
        for (int64_t g = 0; g < spec.groups; ++g) {
            for (int64_t h = 0; h < kh; ++h) {
                for (int64_t w = 0; w < kw; ++w) {
                    for (int64_t ih = 0; ih < spec.height; ++ih) {
                        const auto y = ih * spec.strides[0] - pads[0] + h * spec.dilations[0];
                        if (y < 0 || y >= oh) {
                            continue;
                        }
                        for (int64_t iw = 0; iw < spec.width; ++iw) {
                            const auto x = iw * spec.strides[1] - pads[1] + w * spec.dilations[1];
                            if (x < 0 || x >= ow) {
                                continue;
                            }
                            for (int64_t co = 0; co < ocg; ++co) {
                                float dot = 0.f;
                                for (int64_t ci = 0; ci < icg; ++ci) {
                                    const auto feature =
                                        input[((n * spec.height + ih) * spec.width + iw) * ic + g * icg + ci];
                                    const auto filter = weight[(((g * icg + ci) * ocg + co) * kh + h) * kw + w];
                                    dot               = std::fma(feature, filter, dot);
                                }
                                output[((n * oh + y) * ow + x) * oc + g * ocg + co] += round(dot);
                            }
                        }
                    }
                }
            }
        }
    }
    for (size_t i = 0; i < output.size(); ++i) {
        float value = output[i] + (bias.empty() ? 0.f : bias[i % oc]);
        if (spec.activation == "Relu") {
            value = std::max(value, 0.f);
        }
        if (spec.activation == "Clip") {
            value = std::min(std::max(value, spec.activation_params[0]), spec.activation_params[1]);
        }
        output[i] = round(value);
    }
    return output;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildConvTranspose(ModelPrecision            precision,
                                                                      const ConvTransposeSpec & spec) {
    const bool quantized = precision == ModelPrecision::kQdqInt8;
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    const auto ic = spec.groups * spec.input_channels_per_group;
    const auto oc = spec.groups * spec.output_channels_per_group;
    Dims       spatial{ spec.height, spec.width };
    for (size_t axis = 0; axis < 2; ++axis) {
        if (!spec.output_shape.empty()) {
            spatial[axis] = spec.output_shape.at(axis);
        } else if (spec.auto_pad == "SAME_UPPER" || spec.auto_pad == "SAME_LOWER") {
            spatial[axis] *= spec.strides.at(axis);
        } else {
            spatial[axis] = (spatial[axis] - 1) * spec.strides.at(axis) +
                            (spec.kernel.at(axis) - 1) * spec.dilations.at(axis) + 1 + spec.output_padding.at(axis) -
                            (spec.auto_pad == "VALID" ? 0 : spec.pads.at(axis) + spec.pads.at(axis + 2));
        }
    }
    SpineGraphTestBuilder builder("conv_transpose");
    const Dims            input_shape{ spec.batch, spec.height, spec.width, ic };
    builder.AddInput("x", input_shape, dtype);
    const auto        input = quantized ? AddActivationQdq(builder, "x", input_shape) : "x";
    const Dims        weight_shape{ ic, spec.output_channels_per_group, spec.kernel[0], spec.kernel[1] };
    const std::string weight = quantized ? "w_q" : "w";
    if (spec.runtime_weight) {
        builder.AddInput(weight, weight_shape, quantized ? ::spacemit::core::dtype::kInt8 : dtype);
    } else {
        builder.AddInitializer(weight, weight_shape, quantized ? ::spacemit::core::dtype::kInt8 : dtype);
    }
    if (quantized) {
        builder.AddInitializer("w_scale", { spec.output_channels_per_group }, ::spacemit::core::dtype::kFloat32);
        builder.AddInitializer("w_zp", { spec.output_channels_per_group }, ::spacemit::core::dtype::kInt8);
        builder.AddTensor("w_dq", weight_shape, ::spacemit::core::dtype::kFloat32);
        auto & dq = builder.AddNode("dq_w", "DequantizeLinear", { "w_q", "w_scale", "w_zp" }, { "w_dq" });
        // IOHW's output-channel-within-group axis is 1, unlike Conv's OIHW.
        dq.AddAttribute("axis", -3);
    }
    std::vector<std::string> inputs{ input, quantized ? "w_dq" : weight };
    if (spec.bias) {
        if (spec.runtime_bias) {
            builder.AddInput("bias", { oc }, dtype);
        } else {
            builder.AddInitializer("bias", { oc }, dtype);
        }
        inputs.push_back("bias");
    }
    const Dims output_shape{ spec.batch, spatial[0], spatial[1], oc };
    builder.AddTensor("out", output_shape, dtype);
    auto &     node  = builder.AddNode("transpose", "ConvTranspose", inputs, { "out" });
    const auto array = [&](const char * name, const std::vector<int64_t> & values) {
        auto & attr = node.Attributes()[name];
        attr.set_name(name);
        attr.set_type(ONNX_NAMESPACE::AttributeProto::INTS);
        for (auto value : values) {
            attr.add_ints(value);
        }
    };
    array("kernel_shape", spec.kernel);
    array("strides", spec.strides);
    array("dilations", spec.dilations);
    array("output_padding", spec.output_padding);
    if (spec.auto_pad == "NOTSET") {
        array("pads", spec.pads);
    }
    if (!spec.output_shape.empty()) {
        array("output_shape", spec.output_shape);
    }
    node.Attributes()["group"].set_name("group");
    node.Attributes()["group"].set_type(ONNX_NAMESPACE::AttributeProto::INT);
    node.Attributes()["group"].set_i(spec.groups);
    node.AddAttribute("data_format", std::string("NHWC"));
    node.AddAttribute("auto_pad", spec.auto_pad);
    if (!spec.activation.empty()) {
        node.AddAttribute("activation", spec.activation);
    }
    if (!spec.activation_params.empty()) {
        node.AddAttribute("activation_params", spec.activation_params);
    }
    builder.MarkOutput(quantized ? AddActivationQdq(builder, "out", output_shape) : "out");
    return builder.Build();
}

std::vector<float> GroupedConvOracle(const GroupedConvSpec &    spec,
                                     const std::vector<float> & input,
                                     const std::vector<float> & weights,
                                     const std::vector<float> & bias) {
    const int64_t      ic       = spec.group_input_channels * spec.groups;
    const int64_t      oc       = spec.group_output_channels * spec.groups;
    const int64_t      output_h = (spec.height + 2 * spec.pad - spec.kernel) / spec.stride + 1;
    const int64_t      output_w = (spec.width + 2 * spec.pad - spec.kernel) / spec.stride + 1;
    std::vector<float> out(static_cast<size_t>(spec.batch * output_h * output_w * oc), 0.0f);
    for (int64_t n = 0; n < spec.batch; ++n) {
        for (int64_t oh = 0; oh < output_h; ++oh) {
            for (int64_t ow = 0; ow < output_w; ++ow) {
                for (int64_t c = 0; c < oc; ++c) {
                    // The group is a problem partition: this output channel reads
                    // ONLY channels [g*icg, (g+1)*icg) of the feature, and only
                    // its own filter slice.
                    const int64_t g     = c / spec.group_output_channels;
                    const int64_t ci    = c % spec.group_output_channels;
                    float         value = bias[static_cast<size_t>(c)];
                    for (int64_t khi = 0; khi < spec.kernel; ++khi) {
                        const int64_t ih = oh * spec.stride + khi - spec.pad;
                        if (ih < 0 || ih >= spec.height) {
                            continue;
                        }
                        for (int64_t kwi = 0; kwi < spec.kernel; ++kwi) {
                            const int64_t iw = ow * spec.stride + kwi - spec.pad;
                            if (iw < 0 || iw >= spec.width) {
                                continue;
                            }
                            for (int64_t k = 0; k < spec.group_input_channels; ++k) {
                                const int64_t feature_c = g * spec.group_input_channels + k;
                                const auto    in_at =
                                    static_cast<size_t>(((n * spec.height + ih) * spec.width + iw) * ic + feature_c);
                                const auto w_at = static_cast<size_t>(
                                    ((c * spec.group_input_channels + k) * spec.kernel + khi) * spec.kernel + kwi);
                                value += input[in_at] * weights[w_at];
                            }
                        }
                    }
                    out[static_cast<size_t>(((n * output_h + oh) * output_w + ow) * oc + c)] = value;
                }
            }
        }
    }
    return out;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildDepthToSpace(DLDataType          dtype,
                                                                     int64_t             blocksize,
                                                                     const std::string & mode,
                                                                     bool                nhwc) {
    SpineGraphTestBuilder builder("depth_to_space");
    const int64_t         channels = 3 * blocksize * blocksize;
    const Dims            input    = nhwc ? Dims{ 2, 3, 5, channels } : Dims{ 2, channels, 3, 5 };
    const Dims output = nhwc ? Dims{ 2, 3 * blocksize, 5 * blocksize, 3 } : Dims{ 2, 3, 3 * blocksize, 5 * blocksize };
    builder.AddInput("x", input, dtype);
    builder.AddOutput("out", output, dtype);
    auto & node     = builder.AddNode("depth_to_space", "DepthToSpace", { "x" }, { "out" });
    node.OpDomain() = nhwc ? "com.ms.internal.nhwc" : "";
    auto & block    = node.Attributes()["blocksize"];
    block.set_name("blocksize");
    block.set_type(ONNX_NAMESPACE::AttributeProto::INT);
    block.set_i(blocksize);
    if (!mode.empty()) {
        auto & attr = node.Attributes()["mode"];
        attr.set_name("mode");
        attr.set_type(ONNX_NAMESPACE::AttributeProto::STRING);
        attr.set_s(mode);
    }
    return builder.Build();
}

const ResizeSpec & DescribeResizeCase(ResizeCase scenario) {
    // Batch 2 with a 35-wide tail row and a 2/3 non-uniform scale keeps the
    // spatial SPMD cut, the channel tail and the global output origin all
    // observable; the {1,7,5,1} shape forces a spatial-only cut.
    static const std::unordered_map<ResizeCase, ResizeSpec> kSpecs{
        { ResizeCase::kLinearHalfPixel,          { 2, 3, "linear", "half_pixel", "round_prefer_floor", { 2, 3, 5, 35 } } },
        { ResizeCase::kNearestAsymmetric,        { 2, 2, "nearest", "asymmetric", "floor", { 1, 7, 5, 1 } }              },
        { ResizeCase::kUnsupportedInterpolation, { 2, 2, "cubic", "half_pixel", "floor", { 2, 3, 5, 35 } }               },
        { ResizeCase::kUnsupportedCoordinate,    { 2, 2, "linear", "align_corners", "floor", { 2, 3, 5, 35 } }           },
        { ResizeCase::kUnsupportedNearest,       { 2, 2, "nearest", "half_pixel", "ceil", { 2, 3, 5, 35 } }              },
    };
    return kSpecs.at(scenario);
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildResizeLayoutAdapterBlock() {
    SpineGraphTestBuilder builder("resize_layout_adapter");
    builder.AddInput("x", { 2, 1, 3, 5 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("skip", { 2, 6, 10, 1 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("reshaped", { 2, 3, 5, 1 }, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("resized", { 2, 6, 10, 1 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("scales", { 4 }, ::spacemit::core::dtype::kFloat32);
    builder.AddOutput("out", { 2, 6, 10, 1 }, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("layout_view", "Reshape", { "x" }, { "reshaped" })
        .AddAttribute("shape", std::vector<int>{ 2, 3, 5, 1 });
    auto & resize     = builder.AddNode("resize", "Resize", { "reshaped", "", "scales" }, { "resized" });
    resize.OpDomain() = "com.ms.internal.nhwc";
    resize.AddAttribute("data_format", std::string("NHWC"));
    resize.AddAttribute("mode", std::string("nearest"));
    resize.AddAttribute("coordinate_transformation_mode", std::string("asymmetric"));
    resize.AddAttribute("nearest_mode", std::string("floor"));
    builder.AddNode("add", "Add", { "skip", "resized" }, { "out" });
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildResizeSingleOp(ModelPrecision precision, ResizeCase scenario) {
    // The fp32/fp16 fixture exports the Resize itself. The QDQ fixture exports
    // the same operator between explicit boundaries: the ONNX-level tensor
    // types stay f32, so SupportsResize (f32/f16 in, same dtype out) still
    // claims the node, and the integer payload exists only inside the imported
    // program. A natively i8 Resize is still never claimed.
    const bool   quantized = precision == ModelPrecision::kQdqInt8;
    const auto & spec      = DescribeResizeCase(scenario);
    const auto   dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    const auto & input_shape = spec.input_shape;
    if (input_shape.size() != 4 || spec.h_scale <= 0 || spec.w_scale <= 0 ||
        std::any_of(input_shape.begin(), input_shape.end(), [](int64_t d) { return d <= 0; })) {
        throw std::invalid_argument("Resize fixture requires positive NHWC geometry and scales");
    }
    SpineGraphTestBuilder builder(quantized ? "resize_single_qdq_int8" : "resize_single");
    const Dims            output_shape{ input_shape[0], input_shape[1] * spec.h_scale, input_shape[2] * spec.w_scale,
                             input_shape[3] };
    builder.AddInput("x", input_shape, dtype);
    builder.AddInitializer("scales", { 4 }, ::spacemit::core::dtype::kFloat32);
    // The test builder resolves node outputs by name, so the tensor has to
    // exist before the node that produces it.
    const std::string input = quantized ? AddActivationQdq(builder, "x", input_shape) : "x";
    builder.AddTensor("resized", output_shape, dtype);
    auto & node = builder.AddNode("resize", "Resize", { input, "", "scales" }, { "resized" });
    for (const auto & [key, value] : std::vector<std::pair<std::string, std::string>>{
             { "data_format",                    "NHWC"               },
             { "mode",                           spec.mode            },
             { "coordinate_transformation_mode", spec.coordinate_mode },
             { "nearest_mode",                   spec.nearest_mode    }
    }) {
        auto & attr = node.Attributes()[key];
        attr.set_name(key);
        attr.set_type(ONNX_NAMESPACE::AttributeProto::STRING);
        attr.set_s(value);
    }
    if (quantized) {
        // Boundaries on both sides of the sampling, exported as the native i8
        // image: a nearest Resize relocates the codes, so the matching output Q
        // is what an ordinary QDQ fusion absorbs. Same convention as the pool
        // fixture, whose quantized result is also an s8 graph output.
        builder.AddInitializer("resized_scale", { 1 }, ::spacemit::core::dtype::kFloat32);
        builder.AddInitializer("resized_zp", { 1 }, ::spacemit::core::dtype::kInt8);
        builder.AddOutput("out", output_shape, ::spacemit::core::dtype::kInt8);
        builder.AddNode("q_resized", "QuantizeLinear", { "resized", "resized_scale", "resized_zp" }, { "out" });
    } else {
        builder.MarkOutput("resized");
    }
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildResNetTail(ModelPrecision precision) {
    switch (precision) {
        case ModelPrecision::kF32:
            return BuildResNetTailPlain(::spacemit::core::dtype::kFloat32, "resnet_tail_f32");
        case ModelPrecision::kF16:
            return BuildResNetTailPlain(::spacemit::core::dtype::kFloat16, "resnet_tail_f16");
        case ModelPrecision::kQdqInt8:
            return BuildResNetTailQdq("resnet_tail_qdq_int8");
    }
    return nullptr;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildYoloV8Block(ModelPrecision precision) {
    const bool quantized = precision == ModelPrecision::kQdqInt8;
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder(quantized                         ? "yolov8_block_qdq_int8" :
                                  precision == ModelPrecision::kF16 ? "yolov8_block_f16" :
                                                                      "yolov8_block_f32");
    const Dims            nchw{ 1, 3, 640, 640 }, nhwc{ 1, 640, 640, 3 };
    builder.AddInput("x", nchw, ::spacemit::core::dtype::kFloat32);
    std::string input = "x";
    if (precision == ModelPrecision::kF16) {
        builder.AddTensor("x_half", nchw, dtype);
        builder.AddNode("cast", "Cast", { input }, { "x_half" })
            .AddAttribute("to", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
        input = "x_half";
    }
    builder.AddTensor("x_nhwc", nhwc, dtype);
    AddTransposeNode(builder, "transpose", { input }, { "x_nhwc" }, { 0, 2, 3, 1 });
    const auto activate = [&](const std::string & tensor, const Dims & shape) {
        return quantized ? AddActivationQdq(builder, tensor, shape) : tensor;
    };
    input = activate("x_nhwc", nhwc);

    // Export Swish as Sigmoid/Mul, as in the other ONNX fixtures. Its QDQ
    // boundaries surround the whole activation, so Default is an independent
    // numerical reference without a removed intermediate sigmoid QDQ.
    const auto conv_swish = [&](int index, const std::string & feature, const Dims & in_shape, int channels, int kernel,
                                int stride) {
        const auto  suffix = std::to_string(index);
        const auto  w = "w" + suffix, b = "b" + suffix, c = "c" + suffix;
        const auto  sigmoid = "sigmoid" + suffix, a = "a" + suffix;
        const Dims  weight_shape{ channels, in_shape[3], kernel, kernel };
        const Dims  shape{ 1, in_shape[1] / stride, in_shape[2] / stride, channels };
        std::string weight = w;
        if (quantized) {
            weight = AddWeightDequantize(builder, w, weight_shape, { channels });
        } else {
            builder.AddInitializer(w, weight_shape, dtype);
        }
        builder.AddInitializer(b, { channels }, dtype);
        builder.AddTensor(c, shape, dtype);
        const int pad = kernel / 2;
        AddConvNode(builder, "conv" + suffix, { feature, weight, b }, { c }, { pad, pad, pad, pad }, 1,
                    { stride, stride });
        const auto conv = activate(c, shape);
        builder.AddTensor(sigmoid, shape, dtype);
        builder.AddNode("swish_sigmoid" + suffix, "Sigmoid", { conv }, { sigmoid });
        builder.AddTensor(a, shape, dtype);
        builder.AddNode("swish_mul" + suffix, "Mul", { conv, sigmoid }, { a });
        return activate(a, shape);
    };
    const Dims stem1{ 1, 320, 320, 16 }, stem2{ 1, 160, 160, 32 };
    const Dims branch{ 1, 160, 160, 16 }, concat{ 1, 160, 160, 48 }, tail{ 1, 80, 80, 64 };
    const auto a0 = conv_swish(0, input, nhwc, 16, 3, 2);
    const auto a1 = conv_swish(1, a0, stem1, 32, 3, 2);
    const auto a2 = conv_swish(2, a1, stem2, 32, 1, 1);
    builder.AddTensor("split0", branch, dtype);
    builder.AddTensor("split1", branch, dtype);
    // Equal sections encode the supplied constant [16,16] without a runtime
    // shape buffer, consistent with the shared split/concat fixture.
    AddSplitNode(builder, "split", { a2 }, { "split0", "split1" }, 3);
    const auto left = activate("split0", branch), right = activate("split1", branch);
    const auto a3 = conv_swish(3, right, branch, 16, 3, 1);
    const auto a4 = conv_swish(4, a3, branch, 16, 3, 1);
    builder.AddTensor("residual", branch, dtype);
    builder.AddNode("add", "Add", { right, a4 }, { "residual" });
    const auto residual = activate("residual", branch);
    builder.AddTensor("concat", concat, dtype);
    AddConcatNode(builder, "concat", { left, right, residual }, { "concat" }, 3);
    const auto cat = activate("concat", concat);
    const auto a5  = conv_swish(5, cat, concat, 32, 1, 1);
    const auto a6  = conv_swish(6, a5, stem2, 64, 3, 2);
    const auto a7  = conv_swish(7, a6, tail, 64, 1, 1);
    builder.MarkOutput(a7);
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildSoftmaxSingleOp(ModelPrecision    precision,
                                                                        const SpineDims & shape,
                                                                        int               axis) {
    if (precision == ModelPrecision::kQdqInt8) {
        throw std::invalid_argument("Softmax fixture requires floating-point precision");
    }
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder("softmax");
    builder.AddInput("x", shape, dtype);
    builder.AddOutput("out", shape, dtype);
    builder.AddNode("softmax", "Softmax", { "x" }, { "out" }).AddAttribute("axis", axis);
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildConvSwishResidual(ModelPrecision precision,
                                                                          int            spatial,
                                                                          int            channels,
                                                                          bool           export_intermediate) {
    if (precision == ModelPrecision::kQdqInt8) {
        throw std::invalid_argument("BuildConvSwishResidual requires floating-point precision");
    }
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder("conv_swish_residual");
    const Dims            shape{ 1, spatial, spatial, channels };
    builder.AddInput("x", shape, dtype);
    std::string input = "x";
    for (int i = 0; i < 2; ++i) {
        const auto suffix = std::to_string(i);
        const auto w = "w" + suffix, b = "b" + suffix, c = "c" + suffix;
        const auto sig = "sig" + suffix, a = "a" + suffix;
        builder.AddInitializer(w, { channels, channels, 3, 3 }, dtype);
        builder.AddInitializer(b, { channels }, dtype);
        builder.AddTensor(c, shape, dtype);
        AddConvNode(builder, c, { input, w, b }, { c }, { 1, 1, 1, 1 });
        builder.AddTensor(sig, shape, dtype);
        builder.AddNode(sig, "Sigmoid", { c }, { sig });
        builder.AddTensor(a, shape, dtype);
        builder.AddNode(a, "Mul", { c, sig }, { a });
        if (i == 0 && export_intermediate) {
            builder.MarkOutput(a);
        }
        input = a;
    }
    builder.AddOutput("out", shape, dtype);
    builder.AddNode("residual", "Add", { "x", input }, { "out" });
    return builder.Build();
}

namespace {
/// The DFL decode body both decode fixtures share. `builder` must already hold
/// a channel-major [n, g*x+c, f] tensor named `raw`; every initializer the body
/// consumes is created here.
void AddYoloDecodeBody(SpineGraphTestBuilder & builder,
                       int64_t                 n,
                       int64_t                 g,
                       int64_t                 x,
                       int64_t                 c,
                       int64_t                 f,
                       DLDataType              dtype) {
    builder.AddInitializer("post_bias", { 1 }, dtype);
    builder.AddInitializer("sections", { 2 }, ::spacemit::core::dtype::kInt64);
    builder.AddInitializer("shape1", { 4 }, ::spacemit::core::dtype::kInt64);
    builder.AddInitializer("shape2", { 3 }, ::spacemit::core::dtype::kInt64);
    builder.AddInitializer("slice_axis", { 1 }, ::spacemit::core::dtype::kInt64);
    for (const auto * name : { "slice_start", "slice_middle", "slice_end" }) {
        builder.AddInitializer(name, { 1 }, ::spacemit::core::dtype::kInt64);
    }
    builder.AddInitializer("projection", { 1, x, 1, 1 }, dtype);
    builder.AddInitializer("left_offset", { 1, g / 2, f }, dtype);
    builder.AddInitializer("right_offset", { n, g / 2, 1 }, dtype);
    builder.AddInitializer("divisor", { 1 }, dtype);
    builder.AddInitializer("scale", { 1, f }, dtype);
    const auto add = [&](const char * name, SpineDims dims, const char * op,
                         std::vector<std::string> inputs) -> ::spacemit::framework::SpineNode & {
        builder.AddTensor(name, dims, dtype);
        return builder.AddNode(name, op, std::move(inputs), { name });
    };
    builder.AddTensor("bins", { n, g * x, f }, dtype);
    builder.AddTensor("classes", { n, c, f }, dtype);
    test_helpers::AddSplitNode(builder, "split", { "raw", "sections" }, { "bins", "classes" }, 1);
    add("scores", { n, c, f }, "Sigmoid", { "classes" });
    add("distribution", { n, g, x, f }, "Reshape", { "bins", "shape1" });
    add("probability", { n, g, x, f }, "Softmax", { "distribution" }).AddAttribute("axis", 2);
    add("transposed", { n, g, f, x }, "Transpose", { "probability" })
        .AddAttribute("perm", std::vector<int>{ 0, 1, 3, 2 });
    builder.AddTensor("projected", { n, g, f, 1 }, dtype);
    // SpineGraph is already in the EP's NHWC activation convention;
    // the importer and DefaultImpl therefore see the same convolution.
    test_helpers::AddConvNode(builder, "project", { "transposed", "projection" }, { "projected" }, { 0, 0, 0, 0 }, 1,
                              { 1, 1 }, { 1, 1 }, true);
    add("reordered", { n, 1, g, f }, "Transpose", { "projected" }).AddAttribute("perm", std::vector<int>{ 0, 3, 1, 2 });
    add("distance", { n, g, f }, "Reshape", { "reordered", "shape2" });
    add("first", { n, g / 2, f }, "Slice", { "distance", "slice_start", "slice_middle", "slice_axis" });
    add("second", { n, g / 2, f }, "Slice", { "distance", "slice_middle", "slice_end", "slice_axis" });
    add("left", { n, g / 2, f }, "Sub", { "left_offset", "first" });
    add("right", { n, g / 2, f }, "Add", { "right_offset", "second" });
    add("size", { n, g / 2, f }, "Sub", { "right", "left" });
    add("sum", { n, g / 2, f }, "Add", { "left", "right" });
    add("center", { n, g / 2, f }, "Div", { "sum", "divisor" });
    add("boxes", { n, g, f }, "Concat", { "center", "size" }).AddAttribute("axis", 1);
    add("scaled", { n, g, f }, "Mul", { "boxes", "scale" });
    add("decoded", { n, g + c, f }, "Concat", { "scaled", "scores" }).AddAttribute("axis", 1);
    builder.AddOutput("output", { n, g + c, f }, dtype);
    builder.AddNode("after_decode", "Add", { "decoded", "post_bias" }, { "output" });
}
}  // namespace

std::unordered_map<std::string, std::vector<uint8_t>> BuildYoloDecodeShapeData() {
    constexpr int64_t                                     n = 2, g = 4, x = 4, c = 3, f = 7;
    std::unordered_map<std::string, std::vector<uint8_t>> data;
    const auto                                            add = [&](const char * name, std::vector<int64_t> values) {
        auto & bytes = data[name];
        bytes.resize(values.size() * sizeof(int64_t));
        std::memcpy(bytes.data(), values.data(), bytes.size());
    };
    // The same values the e2e oracle pins: split sections, the two reshape
    // shapes and the slice bounds.
    add("sections", { g * x, c });
    add("shape1", { n, g, x, f });
    add("shape2", { n, g, f });
    add("slice_axis", { 1 });
    add("slice_start", { 0 });
    add("slice_middle", { g / 2 });
    add("slice_end", { g });
    return data;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildYoloDecodeBlock(ModelPrecision precision, bool concat_input) {
    if (precision == ModelPrecision::kQdqInt8) {
        throw std::invalid_argument("YoloDecode fixture supports only f16/f32");
    }
    constexpr int64_t n = 2, g = 4, x = 4, c = 3, f = 7;
    const auto        dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder("yolo_decode_whole_operator");
    if (concat_input) {
        builder.AddInput("input_left", { n, g * x + c, 3 }, dtype);
        builder.AddInput("input_right", { n, g * x + c, f - 3 }, dtype);
    } else {
        builder.AddInput("input", { n, g * x + c, f }, dtype);
    }
    builder.AddInitializer("pre_scale", { 1 }, dtype);
    const auto add = [&](const char * name, SpineDims dims, const char * op,
                         std::vector<std::string> inputs) -> ::spacemit::framework::SpineNode & {
        builder.AddTensor(name, dims, dtype);
        return builder.AddNode(name, op, std::move(inputs), { name });
    };
    if (concat_input) {
        add("raw_left", { n, g * x + c, 3 }, "Mul", { "input_left", "pre_scale" });
        add("raw_right", { n, g * x + c, f - 3 }, "Mul", { "input_right", "pre_scale" });
        add("raw", { n, g * x + c, f }, "Concat", { "raw_left", "raw_right" }).AddAttribute("axis", 2);
    } else {
        add("raw", { n, g * x + c, f }, "Mul", { "input", "pre_scale" });
    }
    AddYoloDecodeBody(builder, n, g, x, c, f, dtype);
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildYoloDecodeTransposeBlock(ModelPrecision precision,
                                                                                 int64_t        branches,
                                                                                 bool           per_axis_scale) {
    if (branches != 1 && branches != 3) {
        throw std::invalid_argument("the restored-transpose decode fixture covers one branch or three");
    }
    constexpr int64_t n = 2, g = 4, x = 4, c = 3, f = 7;
    const bool        quantized = precision == ModelPrecision::kQdqInt8;
    const auto        dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    const auto                 stored = quantized ? ::spacemit::core::dtype::kInt8 : dtype;
    SpineGraphTestBuilder      builder("yolo_decode_restored_transpose");
    // Unequal widths keep the joined position axis from being one uniform block,
    // the way three detector scales are not equal either.
    const std::vector<int64_t> widths = branches == 1 ? std::vector<int64_t>{ f } : std::vector<int64_t>{ 3, 2, 2 };
    std::vector<std::string>   branch_outputs;
    for (size_t i = 0; i < widths.size(); ++i) {
        const auto suffix   = std::to_string(i);
        const auto source   = "branch" + suffix;
        const auto restored = "restored" + suffix;
        // A rank-four NHWC tensor holding this branch's slice of the decoder's
        // raw, exactly as the EP's layout transform leaves it.
        const Dims transposed{ n, g * x + c, 1, widths[i] };
        const Dims reduced{ n, g * x + c, widths[i] };
        builder.AddInput(source, { n, 1, widths[i], g * x + c }, stored);
        builder.AddTensor(restored, transposed, stored);
        test_helpers::AddTransposeNode(builder, "restore" + suffix, { source }, { restored }, { 0, 3, 1, 2 });
        std::string flat_input = restored;
        if (quantized) {
            // The quantized model carries a per-tensor round trip on BOTH sides
            // of the flattening reshape, so the branch reads the transposed
            // rank-four tensor through one and the join through the other.
            const Dims parameter = per_axis_scale ? Dims{ g * x + c } : Dims{ 1 };
            builder.AddInitializer("scale" + suffix, parameter, ::spacemit::core::dtype::kFloat32);
            builder.AddInitializer("zp" + suffix, parameter, ::spacemit::core::dtype::kInt8);
            builder.AddTensor("requantized" + suffix, transposed, stored);
            auto & requantize =
                builder.AddNode("requantize" + suffix, "QuantizeLinear", { restored, "scale" + suffix, "zp" + suffix },
                                { "requantized" + suffix });
            builder.AddTensor("unpacked" + suffix, transposed, dtype);
            auto & unpack =
                builder.AddNode("unpack" + suffix, "DequantizeLinear",
                                { "requantized" + suffix, "scale" + suffix, "zp" + suffix }, { "unpacked" + suffix });
            if (per_axis_scale) {
                requantize.AddAttribute("axis", 1);
                unpack.AddAttribute("axis", 1);
            }
            flat_input = "unpacked" + suffix;
        }
        const auto flat = (branches == 1 && !quantized) ? std::string("raw") : "flat" + suffix;
        builder.AddTensor(flat, reduced, dtype);
        builder.AddNode("flatten" + suffix, "Reshape", { flat_input }, { flat })
            .AddAttribute("shape", std::vector<int>{ n, g * x + c, widths[i] });
        if (!quantized) {
            branch_outputs.push_back(flat);
            continue;
        }
        builder.AddTensor("packed" + suffix, reduced, stored);
        auto & pack = builder.AddNode("pack" + suffix, "QuantizeLinear", { flat, "scale" + suffix, "zp" + suffix },
                                      { "packed" + suffix });
        if (per_axis_scale) {
            // The channel axis of the flattened [N, C, F] branch. A per-axis
            // encoding's axis moves with the layout, so the rewrite must refuse
            // it rather than carry it across.
            pack.AddAttribute("axis", 1);
        }
        const auto dequantized = branches == 1 ? std::string("raw") : "dequantized" + suffix;
        builder.AddTensor(dequantized, reduced, dtype);
        auto & dequantize = builder.AddNode("dequantize" + suffix, "DequantizeLinear",
                                            { "packed" + suffix, "scale" + suffix, "zp" + suffix }, { dequantized });
        if (per_axis_scale) {
            dequantize.AddAttribute("axis", 1);
        }
        branch_outputs.push_back(dequantized);
    }
    if (branches > 1) {
        builder.AddTensor("raw", { n, g * x + c, f }, dtype);
        test_helpers::AddConcatNode(builder, "raw_positions", branch_outputs, { "raw" }, 2);
    }
    // No pre-scale here: the decoder's raw is the joined branches themselves,
    // the way the imported model hands a concat straight to the decoder.
    AddYoloDecodeBody(builder, n, g, x, c, f, dtype);
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildYoloV8Decode() {
    SpineGraphTestBuilder builder("yolov8_decode");
    const Dims            box_shape{ 1, 2, 8400 };
    builder.AddInput("lt", box_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddInput("rb", box_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddInput("scores", { 1, 80, 8400 }, ::spacemit::core::dtype::kFloat16);
    builder.AddInitializer("anchors", box_shape, ::spacemit::core::dtype::kFloat16);
    builder.AddInitializer("two", { 1 }, ::spacemit::core::dtype::kFloat16);
    builder.AddInitializer("strides", { 1, 8400 }, ::spacemit::core::dtype::kFloat16);
    for (const auto & name : { "low", "high", "wh", "sum", "center" }) {
        builder.AddTensor(name, box_shape, ::spacemit::core::dtype::kFloat16);
    }
    builder.AddNode("low", "Sub", { "anchors", "lt" }, { "low" });
    builder.AddNode("high", "Add", { "anchors", "rb" }, { "high" });
    builder.AddNode("wh", "Sub", { "high", "low" }, { "wh" });
    builder.AddNode("sum", "Add", { "low", "high" }, { "sum" });
    builder.AddNode("center", "Div", { "sum", "two" }, { "center" });
    builder.AddTensor("boxes", { 1, 4, 8400 }, ::spacemit::core::dtype::kFloat16);
    builder.AddTensor("scaled", { 1, 4, 8400 }, ::spacemit::core::dtype::kFloat16);
    AddConcatNode(builder, "boxes", { "center", "wh" }, { "boxes" }, 1);
    builder.AddNode("scaled", "Mul", { "boxes", "strides" }, { "scaled" });
    builder.AddOutput("out", { 1, 84, 8400 }, ::spacemit::core::dtype::kFloat16);
    AddConcatNode(builder, "out", { "scaled", "scores" }, { "out" }, 1);
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildYoloV8SppfPool(DLDataType dtype) {
    SpineGraphTestBuilder builder("yolov8_sppf_pool");
    builder.AddInput("x", { 1, 20, 20, 128 }, dtype);
    builder.AddOutput("out", { 1, 20, 20, 128 }, dtype);
    AddPoolNode(builder, "pool", "MaxPool", { "x" }, { "out" }, { 5, 5 }, { 1, 1 }, { 2, 2, 2, 2 }, -1, true);
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildYoloV8DetectionSplit(bool sections_operand) {
    SpineGraphTestBuilder builder("yolov8_detection_split");
    builder.AddInput("x", { 1, 144, 8400 }, ::spacemit::core::dtype::kFloat16);
    builder.AddTensor("boxes", { 1, 64, 8400 }, ::spacemit::core::dtype::kFloat16);
    builder.AddOutput("classes", { 1, 80, 8400 }, ::spacemit::core::dtype::kFloat16);
    std::vector<std::string> inputs{ "x" };
    if (sections_operand) {
        builder.AddInitializer("sections", { 2 }, ::spacemit::core::dtype::kInt64);
        inputs.push_back("sections");
    }
    auto & split = AddSplitNode(builder, "split", inputs, { "boxes", "classes" }, 1);
    if (!sections_operand) {
        split.AddAttribute("split", std::vector<int>{ 64, 80 });
    }
    builder.AddOutput("distribution", { 1, 4, 16, 8400 }, ::spacemit::core::dtype::kFloat16);
    builder.AddNode("reshape", "Reshape", { "boxes" }, { "distribution" })
        .AddAttribute("shape", std::vector<int>{ 1, 4, 16, 8400 });
    builder.AddTensor("projection_input", { 1, 4, 8400, 16 }, ::spacemit::core::dtype::kFloat16);
    builder.AddTensor("probabilities", { 1, 4, 16, 8400 }, ::spacemit::core::dtype::kFloat16);
    builder.AddNode("softmax", "Softmax", { "distribution" }, { "probabilities" }).AddAttribute("axis", 2);
    AddTransposeNode(builder, "transpose", { "probabilities" }, { "projection_input" }, { 0, 1, 3, 2 });
    builder.AddInitializer("weight", { 1, 16, 1, 1 }, ::spacemit::core::dtype::kFloat16);
    builder.AddOutput("projection", { 1, 4, 8400, 1 }, ::spacemit::core::dtype::kFloat16);
    AddConvNode(builder, "projection", { "projection_input", "weight" }, { "projection" }, { 0, 0, 0, 0 });
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildFireConcatConsumer(ModelPrecision precision,
                                                                           int64_t        spatial,
                                                                           int64_t        left_channels,
                                                                           int64_t        right_channels) {
    if (precision == ModelPrecision::kQdqInt8 || spatial <= 0 || left_channels <= 0 || right_channels <= 0) {
        throw std::invalid_argument("Fire concat requires floating point and positive dimensions");
    }
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder("fire_concat_consumer");
    builder.AddInput("x", { 1, spatial, spatial, 64 }, dtype);
    const auto conv_relu = [&](const std::string & name, const std::string & input, int64_t ic, int64_t oc, int kernel,
                               bool output) {
        builder.AddInitializer(name + "_w", { oc, ic, kernel, kernel }, dtype);
        builder.AddInitializer(name + "_b", { oc }, dtype);
        builder.AddTensor(name + "_conv", { 1, spatial, spatial, oc }, dtype);
        if (output) {
            builder.AddOutput(name, { 1, spatial, spatial, oc }, dtype);
        } else {
            builder.AddTensor(name, { 1, spatial, spatial, oc }, dtype);
        }
        const int pad = kernel / 2;
        AddConvNode(builder, name + "_conv", { input, name + "_w", name + "_b" }, { name + "_conv" },
                    { pad, pad, pad, pad });
        builder.AddNode(name + "_relu", "Relu", { name + "_conv" }, { name });
    };
    conv_relu("squeeze", "x", 64, 16, 1, false);
    conv_relu("left", "squeeze", 16, left_channels, 1, false);
    conv_relu("right", "squeeze", 16, right_channels, 3, false);
    builder.AddTensor("joined", { 1, spatial, spatial, left_channels + right_channels }, dtype);
    AddConcatNode(builder, "concat", { "left", "right" }, { "joined" }, -1);
    conv_relu("out", "joined", left_channels + right_channels, 16, 1, true);
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildConcatSplitBlock(ModelPrecision precision) {
    switch (precision) {
        case ModelPrecision::kF32:
            return BuildConcatSplitBlockPlain(::spacemit::core::dtype::kFloat32, "concat_split_block_f32");
        case ModelPrecision::kF16:
            return BuildConcatSplitBlockPlain(::spacemit::core::dtype::kFloat16, "concat_split_block_f16");
        case ModelPrecision::kQdqInt8:
            return BuildConcatSplitBlockQdq("concat_split_block_qdq_int8");
    }
    return nullptr;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildMobileNetBlock(ModelPrecision precision) {
    return BuildMobileNetBlockSized(precision, 14);
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildMobileNetBlockSized(ModelPrecision precision, int64_t spatial) {
    switch (precision) {
        case ModelPrecision::kF32:
            return BuildMobileNetBlockPlain(::spacemit::core::dtype::kFloat32, "mobilenet_block_f32", spatial);
        case ModelPrecision::kF16:
            return BuildMobileNetBlockPlain(::spacemit::core::dtype::kFloat16, "mobilenet_block_f16", spatial);
        case ModelPrecision::kQdqInt8:
            return BuildMobileNetBlockQdq("mobilenet_block_qdq_int8", spatial);
    }
    return nullptr;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildMobileNetV2DwConvSized(ModelPrecision precision,
                                                                               int64_t        spatial,
                                                                               int64_t        channels) {
    if (spatial <= 0 || channels <= 1) {
        throw std::invalid_argument("depthwise fixture requires positive spatial size and multiple channels");
    }
    return BuildMobileNetV2DwConv(precision, { "mobilenet_v2_dw_sized", spatial, channels, 1 });
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildEfficientNetBlockQdqVariant(EfficientNetBlockCase scenario) {
    switch (scenario) {
        case EfficientNetBlockCase::kIndependentQdqParameters:
            return BuildEfficientNetBlockQdq("efficientnet_block_independent_qdq_parameters", true, false);
        case EfficientNetBlockCase::kDuplicatedFeatureDq:
            return BuildEfficientNetBlockQdq("efficientnet_block_duplicated_qdq_inputs", true, true);
        case EfficientNetBlockCase::kRuntimeBias:
            return BuildEfficientNetBlockQdq("efficientnet_block_runtime_bias_qdq", true, true, true);
        case EfficientNetBlockCase::kBaseline:
            break;
    }
    throw std::invalid_argument("efficientnet QDQ variant requires a non-baseline case");
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildMeanBlock(ModelPrecision               precision,
                                                                  const SpineDims &            shape,
                                                                  const std::vector<int64_t> & axes) {
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    auto output_shape = shape;
    for (auto axis : axes) {
        output_shape.at(axis) = 1;
    }
    SpineGraphTestBuilder builder("retained_mean");
    builder.AddInput("x", shape, dtype);
    const auto input = precision == ModelPrecision::kQdqInt8 ? AddActivationQdq(builder, "x", shape) : "x";
    builder.AddTensor("mean", output_shape, dtype);
    auto & mean = builder.AddNode("mean", "ReduceMean", { input }, { "mean" });
    mean.AddAttribute("axes", axes);
    mean.AddAttribute("keepdims", 1);
    const auto output =
        precision == ModelPrecision::kQdqInt8 ? AddActivationQdq(builder, "mean", output_shape) : "mean";
    builder.MarkOutput(output);
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildSeActivationBlock(ModelPrecision      precision,
                                                                          const std::string & activation0,
                                                                          const std::string & activation1,
                                                                          bool                spatial_mean) {
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder("se_activations");
    builder.AddInput("x", { 2, 3, 4, 8 }, dtype);
    builder.AddTensor("pooled", { 2, 1, 1, 8 }, dtype);
    builder.AddOutput("out", { 2, 3, 4, 8 }, dtype);
    if (spatial_mean) {
        auto & mean = builder.AddNode("mean", "ReduceMean", { "x" }, { "pooled" });
        mean.AddAttribute("axes", std::vector<int64_t>{ 1, 2 });
        mean.AddAttribute("keepdims", 1);
    } else {
        AddGlobalAveragePoolNode(builder, "gap", { "x" }, { "pooled" });
    }
    for (int i = 0; i < 2; ++i) {
        const auto suffix   = std::to_string(i);
        const auto in       = i == 0 ? "pooled" : "a0";
        const auto channels = i == 0 ? 3 : 8;
        builder.AddInitializer("w" + suffix, { channels, i == 0 ? 8 : 3, 1, 1 }, dtype);
        builder.AddInitializer("b" + suffix, { channels }, dtype);
        builder.AddTensor("fc" + suffix, { 2, 1, 1, channels }, dtype);
        builder.AddTensor("a" + suffix, { 2, 1, 1, channels }, dtype);
        AddConvNode(builder, "fc" + suffix, { in, "w" + suffix, "b" + suffix }, { "fc" + suffix }, { 0, 0, 0, 0 });
        const auto & activation = i == 0 ? activation0 : activation1;
        if (activation == "swish") {
            builder.AddTensor("sig" + suffix, { 2, 1, 1, channels }, dtype);
            builder.AddNode("sig" + suffix, "Sigmoid", { "fc" + suffix }, { "sig" + suffix });
            builder.AddNode("act" + suffix, "Mul", { "fc" + suffix, "sig" + suffix }, { "a" + suffix });
        } else {
            builder.AddNode("act" + suffix, activation == "relu" ? "Relu" : "Sigmoid", { "fc" + suffix },
                            { "a" + suffix });
        }
    }
    builder.AddNode("gate", "Mul", { "x", "a1" }, { "out" });
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildEfficientNetBlock(ModelPrecision precision) {
    switch (precision) {
        case ModelPrecision::kF32:
            return BuildEfficientNetBlockPlain(::spacemit::core::dtype::kFloat32, "efficientnet_block_f32");
        case ModelPrecision::kF16:
            return BuildEfficientNetBlockPlain(::spacemit::core::dtype::kFloat16, "efficientnet_block_f16");
        case ModelPrecision::kQdqInt8:
            return BuildEfficientNetBlockQdq("efficientnet_block_qdq_int8");
    }
    return nullptr;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildSeDepthwiseTransition(ModelPrecision    precision,
                                                                              const SpineDims & input_shape,
                                                                              int               kernel,
                                                                              int               stride) {
    if ((precision != ModelPrecision::kF32 && precision != ModelPrecision::kF16 &&
         precision != ModelPrecision::kQdqInt8) ||
        input_shape.size() != 4 ||
        std::any_of(input_shape.begin(), input_shape.end(), [](int64_t dim) { return dim <= 0; }) || kernel <= 0 ||
        kernel % 2 == 0 || stride <= 0) {
        throw std::invalid_argument("SE depthwise transition requires FP32/FP16/QDQ, positive NHWC and odd kernel");
    }
    const bool quantized = precision == ModelPrecision::kQdqInt8;
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    const auto            channels = input_shape[3];
    const auto            hidden   = std::max<int64_t>(channels / 4, 1);
    const int             pad      = kernel / 2;
    const Dims            pooled{ input_shape[0], 1, 1, channels }, reduced{ input_shape[0], 1, 1, hidden };
    const Dims            output{ input_shape[0], (input_shape[1] + 2 * pad - kernel) / stride + 1,
                       (input_shape[2] + 2 * pad - kernel) / stride + 1, channels };
    SpineGraphTestBuilder builder("se_depthwise_transition");
    builder.AddInput("x", input_shape, dtype);
    const auto activation = [&](const std::string & name, const Dims & shape) {
        return quantized ? AddActivationQdq(builder, name, shape) : name;
    };
    const auto tensor = [&](const std::string & name, const Dims & shape) {
        builder.AddTensor(name, shape, dtype);
    };
    const auto conv = [&](const std::string & name, const std::string & input, const std::string & out,
                          const Dims & weights, int group, int step, int padding) {
        builder.AddInitializer("b_" + name, { weights[0] }, dtype);
        std::string weight = "w_" + name;
        if (quantized) {
            weight = AddWeightDequantize(builder, weight, weights, { weights[0] });
        } else {
            builder.AddInitializer(weight, weights, dtype);
        }
        AddConvNode(builder, name, { input, weight, "b_" + name }, { out }, { padding, padding, padding, padding },
                    group, { step, step });
    };
    const auto feature = activation("x", input_shape);
    tensor("pool", pooled);
    AddGlobalAveragePoolNode(builder, "se_pool", { feature }, { "pool" });
    const auto pool = activation("pool", pooled);
    tensor("fc1", reduced);
    conv("fc1", pool, "fc1", { hidden, channels, 1, 1 }, 1, 1, 0);
    const auto fc1 = activation("fc1", reduced);
    tensor("hidden_sigmoid", reduced);
    builder.AddNode("se_swish_sigmoid", "Sigmoid", { fc1 }, { "hidden_sigmoid" });
    const auto sigmoid = activation("hidden_sigmoid", reduced);
    tensor("hidden", reduced);
    builder.AddNode("se_swish_mul", "Mul", { fc1, sigmoid }, { "hidden" });
    const auto activated = activation("hidden", reduced);
    tensor("fc2", pooled);
    conv("fc2", activated, "fc2", { channels, hidden, 1, 1 }, 1, 1, 0);
    const auto fc2 = activation("fc2", pooled);
    tensor("gate", pooled);
    builder.AddNode("se_gate_sigmoid", "Sigmoid", { fc2 }, { "gate" });
    const auto gate = activation("gate", pooled);
    tensor("scaled", input_shape);
    builder.AddNode("se_gate_mul", "Mul", { gate, feature }, { "scaled" });
    const auto scaled = activation("scaled", input_shape);
    tensor("out", output);
    conv("dw", scaled, "out", { channels, 1, kernel, kernel }, static_cast<int>(channels), stride, pad);
    builder.MarkOutput(activation("out", output));
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildElementwiseBlock(ModelPrecision precision) {
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder("elementwise_block");
    builder.AddInput("x", { 64, 64 }, dtype);
    builder.AddInput("y", { 64, 64 }, dtype);
    builder.AddTensor("t0", { 64, 64 }, dtype);
    builder.AddTensor("t1", { 64, 64 }, dtype);
    builder.AddTensor("t2", { 64, 64 }, dtype);
    builder.AddTensor("t3", { 64, 64 }, dtype);
    builder.AddOutput("out", { 64, 64 }, dtype);
    builder.AddNode("add", "Add", { "x", "y" }, { "t0" });
    builder.AddNode("tanh", "Tanh", { "t0" }, { "t1" });
    builder.AddNode("mul", "Mul", { "t1", "x" }, { "t2" });
    builder.AddNode("sigmoid", "Sigmoid", { "t2" }, { "t3" });
    builder.AddNode("sub", "Sub", { "t3", "y" }, { "out" });
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildIndependentPreparedBiasOutputs(
    const std::vector<int64_t> & lengths) {
    if (lengths.empty() || std::any_of(lengths.begin(), lengths.end(), [](int64_t length) { return length <= 0; })) {
        throw std::invalid_argument("Independent Divide outputs require positive lengths");
    }
    SpineGraphTestBuilder builder("independent_prepared_bias_outputs");
    builder.AddInput("divisor", { 1 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("feature", { 1, 1, 1, 1 }, ::spacemit::core::dtype::kFloat32);
    std::vector<std::string> outputs;
    int64_t                  total_length = 0;
    for (size_t i = 0; i < lengths.size(); ++i) {
        const auto suffix = std::to_string(i);
        builder.AddInput("input_" + suffix, { lengths[i] }, ::spacemit::core::dtype::kFloat32);
        builder.AddTensor("bias_" + suffix, { lengths[i] }, ::spacemit::core::dtype::kFloat32);
        builder.AddInitializer("weight_" + suffix, { lengths[i], 1, 1, 1 }, ::spacemit::core::dtype::kFloat32);
        builder.AddOutput("output_" + suffix, { 1, 1, 1, lengths[i] }, ::spacemit::core::dtype::kFloat32);
        builder.AddNode("divide_" + suffix, "Div", { "input_" + suffix, "divisor" }, { "bias_" + suffix });
        AddConvNode(builder, "conv_" + suffix, { "feature", "weight_" + suffix, "bias_" + suffix },
                    { "output_" + suffix }, { 0, 0, 0, 0 });
        outputs.push_back("output_" + suffix);
        total_length += lengths[i];
    }
    builder.AddOutput("joined", { 1, 1, 1, total_length }, ::spacemit::core::dtype::kFloat32);
    AddConcatNode(builder, "join_outputs", outputs, { "joined" }, 3);
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildConnectedPreparedBiasOutputs(bool broadcast) {
    SpineGraphTestBuilder builder("connected_prepared_bias_outputs");
    builder.AddInput("input", { broadcast ? 1 : 96 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("divisor", { 96 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("scalar", { 1 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInput("feature", { 1, 1, 1, 1 }, ::spacemit::core::dtype::kFloat32);
    for (int i = 0; i < 2; ++i) {
        const auto    suffix = std::to_string(i);
        const int64_t length = i == 0 && broadcast ? 1 : 96;
        builder.AddTensor("bias_" + suffix, { length }, ::spacemit::core::dtype::kFloat32);
        builder.AddInitializer("weight_" + suffix, { length, 1, 1, 1 }, ::spacemit::core::dtype::kFloat32);
        builder.AddOutput("output_" + suffix, { 1, 1, 1, length }, ::spacemit::core::dtype::kFloat32);
        builder.AddNode("divide_" + suffix, "Div", { i == 0 ? "input" : "bias_0", i == 0 ? "scalar" : "divisor" },
                        { "bias_" + suffix });
    }
    for (int i = 0; i < 2; ++i) {
        const auto suffix = std::to_string(i);
        AddConvNode(builder, "conv_" + suffix, { "feature", "weight_" + suffix, "bias_" + suffix },
                    { "output_" + suffix }, { 0, 0, 0, 0 });
    }
    return builder.Build();
}

namespace {
struct SectionSlice {
    std::string name;
    std::string parent;
    int64_t     axis, begin, end;
};

struct SectionFixture {
    bool                      split;
    bool                      mixed;
    std::vector<SectionSlice> slices;
    std::vector<std::string>  selected;
};

SectionFixture DescribeSections(SectionViewCase scenario) {
    SectionFixture spec{
        scenario == SectionViewCase::kSplit || scenario == SectionViewCase::kMixed,
        scenario == SectionViewCase::kMixed,
        {},
        { "a", "b", "c" }
    };
    if (!spec.split) {
        spec.slices = {
            { "a", "root", 3, 0,  7  },
            { "b", "root", 3, 7,  18 },
            { "c", "root", 3, 18, 21 }
        };
    } else if (spec.mixed) {
        // Bounds are parent-relative, including the negative end of b.
        spec.slices = {
            { "b", "remainder", 3, 0,  -3 },
            { "c", "remainder", 3, -3, 14 }
        };
        spec.selected = { "a", "b0", "b1", "c" };
    }
    if (scenario == SectionViewCase::kRows) {
        for (auto & slice : spec.slices) {
            slice.axis = 1;
        }
    }
    if (scenario == SectionViewCase::kPartial) {
        spec.selected = { "b" };
    }
    if (scenario == SectionViewCase::kDuplicate || scenario == SectionViewCase::kSeparatedDuplicate) {
        spec.slices.push_back({ "another_a", "root", 3, 0, 7 });
        spec.selected.push_back("another_a");
    }
    if (scenario == SectionViewCase::kReordered) {
        spec.selected = { "b", "a", "c" };
    }
    if (scenario == SectionViewCase::kSideSlice) {
        spec.slices.push_back({ "side", "root", 3, 4, 10 });
    }
    if (scenario == SectionViewCase::kSpatialSide) {
        spec.slices.push_back({ "side", "root", 2, 1, 2 });
    }
    return spec;
}
}  // namespace

std::unique_ptr<::spacemit::framework::SpineGraph> BuildViewBlock(ModelPrecision precision, SectionViewCase scenario) {
    if (precision == ModelPrecision::kQdqInt8) {
        throw std::invalid_argument("section fixtures use floating data");
    }
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    const auto                            spec = DescribeSections(scenario);
    SpineGraphTestBuilder                 builder("section_views");
    std::unordered_map<std::string, Dims> shapes{
        { "root", scenario == SectionViewCase::kRows                   ? Dims{ 12, 21 } :
                  scenario == SectionViewCase::kSoftmaxSingletonReader ? Dims{ 2, 1, 1, 21 } :
                                                                         Dims{ 2, 2, 3, 21 } }
    };
    const auto tensor = [&](const std::string & name, int64_t channels) {
        auto shape   = shapes.at("root");
        shape.back() = channels;
        shapes[name] = shape;
        builder.AddTensor(name, shape, dtype);
    };
    builder.AddInput("x", shapes.at("root"), dtype);
    tensor("root", 21);
    if (scenario == SectionViewCase::kRows) {
        tensor("row_features", 21);
        builder.AddInitializer("identity_weight", { 21, 21 }, dtype);
        builder.AddInitializer("identity_bias", { 21 }, dtype);
        AddGemmNode(builder, "prepare_row_features", { "x", "identity_weight", "identity_bias" }, { "row_features" },
                    1);
        builder.AddNode("produce_root", "Add", { "row_features", "row_features" }, { "root" });
    } else {
        builder.AddNode("produce_root", "Add", { "x", "x" }, { "root" });
    }
    if (spec.split) {
        tensor("a", 7);
        if (spec.mixed) {
            tensor("remainder", 14);
            AddSplitNode(builder, "sections", { "root" }, { "a", "remainder" }, 3)
                .AddAttribute("split", std::vector<int>{ 7, 14 });
        } else {
            tensor("b", 11);
            tensor("c", 3);
            AddSplitNode(builder, "sections", { "root" }, { "a", "b", "c" }, 3)
                .AddAttribute("split", std::vector<int>{ 7, 11, 3 });
        }
    }
    for (const auto & slice : spec.slices) {
        auto       shape   = shapes.at(slice.parent);
        const auto extent  = shape[slice.axis];
        const auto begin   = slice.begin < 0 ? slice.begin + extent : slice.begin;
        const auto end     = slice.end < 0 ? slice.end + extent : slice.end;
        shape[slice.axis]  = end - begin;
        shapes[slice.name] = shape;
        builder.AddTensor(slice.name, shape, dtype);
        for (const auto * suffix : { "_starts", "_ends", "_axes" }) {
            builder.AddInitializer(slice.name + suffix, { 1 }, ::spacemit::core::dtype::kInt64);
        }
        builder.AddNode(slice.name + "_slice", "Slice",
                        { slice.parent, slice.name + "_starts", slice.name + "_ends", slice.name + "_axes" },
                        { slice.name });
    }
    if (spec.mixed) {
        tensor("b0", 5);
        tensor("b1", 6);
        AddSplitNode(builder, "split_sliced_section", { "b" }, { "b0", "b1" }, 3)
            .AddAttribute("split", std::vector<int>{ 5, 6 });
    }
    auto prefix_shape   = shapes.at("root");
    prefix_shape.back() = 5;
    builder.AddInput("prefix_input", prefix_shape, dtype);
    tensor("prefix", 5);
    builder.AddNode("produce_prefix", "Add", { "prefix_input", "prefix_input" }, { "prefix" });
    tensor("sibling", 11);
    builder.AddNode("read_section_write_sibling", "Add", { "b", "b" }, { "sibling" });
    std::vector<std::string> operands{ "prefix" };
    operands.insert(operands.end(), spec.selected.begin(), spec.selected.end());
    if (scenario == SectionViewCase::kSeparatedDuplicate) {
        operands.pop_back();
        operands.push_back("sibling");
        operands.push_back("another_a");
    } else {
        operands.push_back("sibling");
    }
    int64_t channels = 16;
    for (const auto & name : spec.selected) {
        channels += shapes.at(name).back();
    }
    tensor("joined", channels);
    AddConcatNode(builder, "section_concat", operands, { "joined" }, shapes.at("root").size() - 1);
    // Identity Conv establishes the semantic channel axis and observes the
    // relocated feature through the real direct-convolution operand contract.
    builder.AddOutput("out", shapes.at("joined"), dtype);
    if (scenario == SectionViewCase::kRows) {
        // The unaffected upstream Gemm establishes NC roles; only Add slots
        // participate in this boundary-storage rewrite.
        builder.AddNode("observe_channels", "Add", { "joined", "joined" }, { "out" });
    } else {
        builder.AddInitializer("identity_weight", { channels, channels, 1, 1 }, dtype);
        builder.AddInitializer("identity_bias", { channels }, dtype);
        AddConvNode(builder, "observe_channels", { "joined", "identity_weight", "identity_bias" }, { "out" },
                    { 0, 0, 0, 0 }, 1, { 1, 1 });
    }
    if (scenario == SectionViewCase::kCompeting) {
        tensor("other_joined", channels);
        auto other = spec.selected;
        other.push_back("prefix");
        other.push_back("sibling");
        AddConcatNode(builder, "competing_concat", other, { "other_joined" }, 3);
        builder.AddOutput("other_out", shapes.at("joined"), dtype);
        AddConvNode(builder, "observe_other", { "other_joined", "identity_weight", "identity_bias" }, { "other_out" },
                    { 0, 0, 0, 0 }, 1, { 1, 1 });
    }
    if (scenario == SectionViewCase::kExportedRoot) {
        builder.MarkOutput("root");
    }
    if (scenario == SectionViewCase::kReshapeSide) {
        const Dims flat{ 2, 6, 21 };
        builder.AddTensor("reshaped", flat, dtype);
        builder.AddNode("side_reshape", "Reshape", { "root" }, { "reshaped" })
            .AddAttribute("shape", std::vector<int>{ 2, 6, 21 });
        builder.AddOutput("reshape_out", flat, dtype);
        builder.AddNode("observe_reshape", "Add", { "reshaped", "reshaped" }, { "reshape_out" });
    }
    if (scenario == SectionViewCase::kSoftmaxReader || scenario == SectionViewCase::kSoftmaxInnerReader ||
        scenario == SectionViewCase::kSoftmaxSingletonReader) {
        builder.AddOutput("softmax_out", shapes.at("root"), dtype);
        builder.AddNode("softmax_reader", "Softmax", { "root" }, { "softmax_out" })
            .AddAttribute("axis", scenario == SectionViewCase::kSoftmaxReader          ? -1 :
                                  scenario == SectionViewCase::kSoftmaxSingletonReader ? 1 :
                                                                                         -2);
    }
    if (scenario == SectionViewCase::kSoftmaxPrefixReader) {
        builder.AddOutput("prefix_softmax_out", shapes.at("prefix"), dtype);
        builder.AddNode("prefix_softmax_reader", "Softmax", { "prefix" }, { "prefix_softmax_out" })
            .AddAttribute("axis", -2);
    }
    if (scenario == SectionViewCase::kTanhReader) {
        builder.AddOutput("tanh_out", shapes.at("root"), dtype);
        builder.AddNode("tanh_reader", "Tanh", { "root" }, { "tanh_out" });
    }
    if (shapes.count("side")) {
        builder.AddOutput("side_out", shapes.at("side"), dtype);
        builder.AddNode("observe_side", "Add", { "side", "side" }, { "side_out" });
    }
    return builder.Build();
}

std::unordered_map<std::string, std::vector<uint8_t>> BuildViewBlockInitializerData(ModelPrecision  precision,
                                                                                    SectionViewCase scenario) {
    std::unordered_map<std::string, std::vector<uint8_t>> data;
    const auto                                            spec = DescribeSections(scenario);
    for (const auto & slice : spec.slices) {
        for (const auto & entry : std::vector<std::pair<std::string, int64_t>>{
                 { "_starts", slice.begin },
                 { "_ends",   slice.end   },
                 { "_axes",   slice.axis  }
        }) {
            auto & bytes = data[slice.name + entry.first];
            bytes.resize(sizeof(int64_t));
            std::memcpy(bytes.data(), &entry.second, bytes.size());
        }
    }
    auto       graph    = BuildViewBlock(precision, scenario);
    const auto channels = graph->GetSpineTensor("identity_weight")->Dim().front();
    const auto bytes    = precision == ModelPrecision::kF16 ? sizeof(uint16_t) : sizeof(float);
    data["identity_weight"].resize(channels * channels * bytes, 0);
    data["identity_bias"].resize(channels * bytes, 0);
    for (int64_t c = 0; c < channels; ++c) {
        const float  one   = 1.f;
        const auto   half  = Ort::Float16_t(one).val;
        const void * value = precision == ModelPrecision::kF16 ? static_cast<const void *>(&half) : &one;
        std::memcpy(data["identity_weight"].data() + (c * channels + c) * bytes, value, bytes);
    }
    return data;
}

const ViewSpec & DescribeViewCase(ViewCase scenario) {
    // The static Slice keeps a rank-4 shape whose sliced axis is neither the
    // batch nor the channel, so alias offsets and the materialized pitch are
    // both observable.
    // Axis 1 keeps the source pitch, axis 2 does not: the frontend may alias the
    // first and must materialize the second (and any exported section).
    static const ViewSpec kSliceAlias{
        { 2, 5, 7, 8 },
        1, 1, 2
    };
    static const ViewSpec kSliceStrided{
        { 2, 5, 7, 8 },
        2, 1, 2
    };
    switch (scenario) {
        case ViewCase::kStaticSliceAlias:
        case ViewCase::kStaticSliceExported:
            return kSliceAlias;
        case ViewCase::kStaticSliceMaterialized:
            return kSliceStrided;
        default:
            throw std::invalid_argument("only the static-slice view cases carry geometry");
    }
}

std::unordered_map<std::string, std::vector<uint8_t>> BuildCopyCompositionInitializerData(
    int64_t             width,
    CopyCompositionCase scenario) {
    std::unordered_map<std::string, std::vector<uint8_t>> data;
    if (scenario != CopyCompositionCase::kStepped) {
        return data;
    }
    for (const auto & [name, value] : std::vector<std::pair<std::string, int64_t>>{
             { "even",  0     },
             { "odd",   1     },
             { "limit", width },
             { "axis",  2     },
             { "step",  2     }
    }) {
        auto & bytes = data[name];
        bytes.resize(sizeof(value));
        std::memcpy(bytes.data(), &value, sizeof(value));
    }
    return data;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildCopyCompositionBlock(int64_t             height,
                                                                             int64_t             width,
                                                                             CopyCompositionCase scenario) {
    SpineGraphTestBuilder b("copy_region_composition");
    const auto            dtype = ::spacemit::core::dtype::kFloat32;
    const Dims            shape{ 1, height, width, 4 };
    const auto            h = height / 2, w = width / 2;
    b.AddInput("x", shape, dtype);
    const bool external = scenario == CopyCompositionCase::kExternalSource;
    if (!external) {
        b.AddTensor("prepared", shape, dtype);
        b.AddNode("prepare", "Add", { "x", "x" }, { "prepared" });
    }
    b.AddTensor("top", { 1, h, width, 4 }, dtype);
    b.AddTensor("bottom", { 1, height - h, width, 4 }, dtype);
    b.AddTensor("rows", shape, dtype);
    b.AddTensor("left", { 1, height, scenario == CopyCompositionCase::kStepped ? width - w : w, 4 }, dtype);
    b.AddTensor("right", { 1, height, scenario == CopyCompositionCase::kStepped ? w : width - w, 4 }, dtype);
    b.AddOutput("out", shape, dtype);
    const bool tile_consumer = scenario != CopyCompositionCase::kMaterializedOutput;
    if (tile_consumer) {
        b.AddTensor("joined", shape, dtype);
    }
    AddSplitNode(b, "split_rows", { external ? "x" : "prepared" }, { "top", "bottom" }, 1)
        .AddAttribute("split", std::vector<int64_t>{ h, height - h });
    AddConcatNode(b, "join_rows", { "bottom", "top" }, { "rows" }, 1);
    if (scenario == CopyCompositionCase::kStepped) {
        for (const auto * name : { "even", "odd", "limit", "axis", "step" }) {
            b.AddInitializer(name, { 1 }, ::spacemit::core::dtype::kInt64);
        }
        b.AddNode("even_columns", "Slice", { "rows", "even", "limit", "axis", "step" }, { "left" });
        b.AddNode("odd_columns", "Slice", { "rows", "odd", "limit", "axis", "step" }, { "right" });
    } else {
        AddSplitNode(b, "split_columns", { "rows" }, { "left", "right" }, 2)
            .AddAttribute("split", std::vector<int64_t>{ w, width - w });
    }
    AddConcatNode(b, "join_columns", { "right", "left" }, { tile_consumer ? "joined" : "out" }, 2);
    if (tile_consumer) {
        b.AddNode("consume", "Add", { "joined", "joined" }, { "out" });
    }
    if (scenario == CopyCompositionCase::kComputeSide) {
        b.AddOutput("side", shape, dtype);
        b.AddNode("side_reader", "Add", { "rows", "rows" }, { "side" });
    } else if (scenario == CopyCompositionCase::kExportSide) {
        b.MarkOutput("rows");
    } else if (scenario == CopyCompositionCase::kCopyFanout) {
        // The same read is copied to a second caller output. This is a real
        // fanout, with no single-use assumption in the physical copy graph.
        b.AddOutput("other", shape, dtype);
        AddConcatNode(b, "join_again", { "right", "left" }, { "other" }, 2);
    }
    return b.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildMixedSplitPermuteBlock() {
    SpineGraphTestBuilder b("mixed_split_permute");
    const auto            dtype = ::spacemit::core::dtype::kFloat32;
    b.AddInput("x", { 1, 16, 4, 4 }, dtype);
    b.AddTensor("prep", { 1, 16, 4, 4 }, dtype);
    b.AddNode("prepare", "Add", { "x", "x" }, { "prep" });
    b.AddTensor("left", { 1, 8, 4, 4 }, dtype);
    b.AddTensor("right", { 1, 8, 4, 4 }, dtype);
    b.AddTensor("right_scaled", { 1, 8, 4, 4 }, dtype);
    b.AddTensor("joined", { 1, 16, 4, 4 }, dtype);
    b.AddTensor("split5d", { 1, 2, 8, 4, 4 }, dtype);
    b.AddTensor("shuffled", { 1, 8, 2, 4, 4 }, dtype);
    b.AddOutput("out", { 1, 16, 4, 4 }, dtype);
    AddSplitNode(b, "split_c", { "prep" }, { "left", "right" }, 1).AddAttribute("split", std::vector<int64_t>{ 8, 8 });
    b.AddNode("branch_add", "Add", { "right", "right" }, { "right_scaled" });
    AddConcatNode(b, "join_c", { "left", "right_scaled" }, { "joined" }, 1);
    b.AddNode("expand_c", "Reshape", { "joined" }, { "split5d" }).AddAttribute("shape", Dims{ 1, 2, 8, 4, 4 });
    b.AddNode("shuffle", "Transpose", { "split5d" }, { "shuffled" }).AddAttribute("perm", Dims{ 0, 2, 1, 3, 4 });
    b.AddNode("merge_c", "Reshape", { "shuffled" }, { "out" }).AddAttribute("shape", Dims{ 1, 16, 4, 4 });
    return b.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildWindowRollPermuteBlock() {
    SpineGraphTestBuilder b("window_roll_permute");
    const auto            dtype = ::spacemit::core::dtype::kFloat32;
    const Dims            shape{ 1, 14, 14, 8 };
    b.AddInput("x", shape, dtype);
    b.AddTensor("prep", shape, dtype);
    b.AddNode("prepare", "Add", { "x", "x" }, { "prep" });
    b.AddTensor("h_head", { 1, 3, 14, 8 }, dtype);
    b.AddTensor("h_tail", { 1, 11, 14, 8 }, dtype);
    b.AddTensor("h_rolled", shape, dtype);
    b.AddTensor("w_head", { 1, 14, 3, 8 }, dtype);
    b.AddTensor("w_tail", { 1, 14, 11, 8 }, dtype);
    b.AddTensor("w_rolled", shape, dtype);
    b.AddTensor("win6d", { 1, 2, 7, 2, 7, 8 }, dtype);
    b.AddTensor("win_perm", { 1, 2, 2, 7, 7, 8 }, dtype);
    b.AddOutput("out", { 1, 4, 7, 7, 8 }, dtype);
    AddSplitNode(b, "split_h", { "prep" }, { "h_head", "h_tail" }, 1)
        .AddAttribute("split", std::vector<int64_t>{ 3, 11 });
    AddConcatNode(b, "join_h", { "h_tail", "h_head" }, { "h_rolled" }, 1);
    AddSplitNode(b, "split_w", { "h_rolled" }, { "w_head", "w_tail" }, 2)
        .AddAttribute("split", std::vector<int64_t>{ 3, 11 });
    AddConcatNode(b, "join_w", { "w_tail", "w_head" }, { "w_rolled" }, 2);
    b.AddNode("to_windows", "Reshape", { "w_rolled" }, { "win6d" }).AddAttribute("shape", Dims{ 1, 2, 7, 2, 7, 8 });
    b.AddNode("perm_windows", "Transpose", { "win6d" }, { "win_perm" }).AddAttribute("perm", Dims{ 0, 1, 3, 2, 4, 5 });
    b.AddNode("flat_windows", "Reshape", { "win_perm" }, { "out" }).AddAttribute("shape", Dims{ 1, 4, 7, 7, 8 });
    return b.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildReverseWindowRollPermuteBlock() {
    SpineGraphTestBuilder b("reverse_window_roll_permute");
    const auto            dtype = ::spacemit::core::dtype::kFloat32;
    b.AddInput("x", { 1, 196, 8 }, dtype);
    b.AddInput("res", { 1, 196, 8 }, dtype);
    b.AddTensor("prep", { 1, 196, 8 }, dtype);
    b.AddNode("prepare", "Add", { "x", "x" }, { "prep" });
    b.AddTensor("win6d", { 1, 2, 2, 7, 7, 8 }, dtype);
    b.AddTensor("win_perm", { 1, 2, 7, 2, 7, 8 }, dtype);
    b.AddTensor("spatial", { 1, 14, 14, 8 }, dtype);
    b.AddTensor("h_tail", { 1, 3, 14, 8 }, dtype);
    b.AddTensor("h_head", { 1, 11, 14, 8 }, dtype);
    b.AddTensor("h_rolled", { 1, 14, 14, 8 }, dtype);
    b.AddTensor("w_tail", { 1, 14, 3, 8 }, dtype);
    b.AddTensor("w_head", { 1, 14, 11, 8 }, dtype);
    b.AddTensor("w_rolled", { 1, 14, 14, 8 }, dtype);
    b.AddTensor("flat", { 1, 196, 8 }, dtype);
    b.AddOutput("out", { 1, 196, 8 }, dtype);
    b.AddNode("unflat", "Reshape", { "prep" }, { "win6d" }).AddAttribute("shape", Dims{ 1, 2, 2, 7, 7, 8 });
    b.AddNode("unperm", "Transpose", { "win6d" }, { "win_perm" }).AddAttribute("perm", Dims{ 0, 1, 3, 2, 4, 5 });
    b.AddNode("to_4d", "Reshape", { "win_perm" }, { "spatial" }).AddAttribute("shape", Dims{ 1, 14, 14, 8 });
    AddSplitNode(b, "split_h", { "spatial" }, { "h_head", "h_tail" }, 1)
        .AddAttribute("split", std::vector<int64_t>{ 11, 3 });
    AddConcatNode(b, "join_h", { "h_tail", "h_head" }, { "h_rolled" }, 1);
    AddSplitNode(b, "split_w", { "h_rolled" }, { "w_head", "w_tail" }, 2)
        .AddAttribute("split", std::vector<int64_t>{ 11, 3 });
    AddConcatNode(b, "join_w", { "w_tail", "w_head" }, { "w_rolled" }, 2);
    b.AddNode("to_3d", "Reshape", { "w_rolled" }, { "flat" }).AddAttribute("shape", Dims{ 1, 196, 8 });
    b.AddNode("residual_add", "Add", { "flat", "res" }, { "out" });
    return b.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildViewBlock(ModelPrecision precision, ViewCase scenario) {
    if (precision == ModelPrecision::kQdqInt8) {
        throw std::invalid_argument("view blocks use float boundaries");
    }
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder("view_block");

    if (scenario == ViewCase::kBatchGap) {
        builder.AddInput("x", { 2, 6, 4, 12 }, dtype);
        builder.AddTensor("a", { 2, 2, 4, 12 }, dtype);
        builder.AddTensor("b", { 2, 4, 4, 12 }, dtype);
        builder.AddOutput("out", { 2, 2, 4, 12 }, dtype);
        AddSplitNode(builder, "input_split", { "x" }, { "a", "b" }, 1).AddAttribute("split", std::vector<int>{ 2, 4 });
        builder.AddNode("consume_batch_gap", "Add", { "a", "a" }, { "out" });
        return builder.Build();
    }

    if (scenario == ViewCase::kSliceConcat || scenario == ViewCase::kSliceConcatShared) {
        for (const auto * name : { "starts", "ends", "axes" }) {
            builder.AddInitializer(name, { 1 }, ::spacemit::core::dtype::kInt64);
        }
        builder.AddInput("x", { 2, 5, 7, 8 }, dtype);
        builder.AddInput("other", { 2, 5, 2, 8 }, dtype);
        builder.AddTensor("view", { 2, 5, 2, 8 }, dtype);
        builder.AddTensor("joined", { 2, 5, 4, 8 }, dtype);
        builder.AddNode("slice", "Slice", { "x", "starts", "ends", "axes" }, { "view" });
        builder.AddNode("join", "Concat", { "view", "other" }, { "joined" }).AddAttribute("axis", 2);
        builder.AddOutput("out", { 2, 5, 4, 8 }, dtype);
        builder.AddNode("consume", "Relu", { "joined" }, { "out" });
        if (scenario == ViewCase::kSliceConcatShared) {
            builder.AddOutput("side", { 2, 5, 2, 8 }, dtype);
            builder.AddNode("side_reader", "Relu", { "view" }, { "side" });
        }
        return builder.Build();
    }

    if (scenario == ViewCase::kStaticSliceAlias || scenario == ViewCase::kStaticSliceMaterialized ||
        scenario == ViewCase::kStaticSliceExported) {
        const auto & spec = DescribeViewCase(scenario);
        for (const auto * name : { "starts", "ends", "axes" }) {
            builder.AddInitializer(name, { 1 }, ::spacemit::core::dtype::kInt64);
        }
        auto view          = spec.shape;
        view.at(spec.axis) = spec.length;
        builder.AddInput("x", spec.shape, dtype);
        builder.AddTensor("view", view, dtype);
        builder.AddNode("slice", "Slice", { "x", "starts", "ends", "axes" }, { "view" });
        if (scenario == ViewCase::kStaticSliceExported) {
            builder.MarkOutput("view");
        }
        builder.AddOutput("out", view, dtype);
        builder.AddNode("double", "Add", { "view", "view" }, { "out" });
        return builder.Build();
    }

    if (scenario == ViewCase::kSplitReshape || scenario == ViewCase::kSplitConcat ||
        scenario == ViewCase::kOutputConcat || scenario == ViewCase::kMixedOutputConcat) {
        const Dims shape{ 2, 3, 4, 12 }, left{ 2, 3, 4, 4 }, right{ 2, 3, 4, 8 };
        builder.AddInput("x", shape, dtype);
        builder.AddTensor("a", left, dtype);
        builder.AddTensor("b", right, dtype);
        AddSplitNode(builder, "input_split", { "x" }, { "a", "b" }, 3).AddAttribute("split", std::vector<int>{ 4, 8 });
        if (scenario == ViewCase::kSplitReshape) {
            builder.AddOutput("out", { 2, 12, 4 }, dtype);
            builder.AddNode("reshape_section", "Reshape", { "a" }, { "out" })
                .AddAttribute("shape", std::vector<int>{ 2, 12, 4 });
            return builder.Build();
        }
        builder.AddOutput("out", shape, dtype);
        if (scenario == ViewCase::kSplitConcat) {
            AddConcatNode(builder, "output_concat", { "a", "b" }, { "out" }, 3);
            return builder.Build();
        }
        builder.AddTensor("pa", left, dtype);
        builder.AddTensor("pb", right, dtype);
        builder.AddNode("produce_left", "Add", { "a", "a" }, { "pa" });
        builder.AddNode("produce_right", "Add", { "b", "b" }, { "pb" });
        AddConcatNode(builder, "output_concat", { "pa", "pb" }, { "out" }, 3);
        if (scenario == ViewCase::kMixedOutputConcat) {
            builder.MarkOutput("pa");
        }
        return builder.Build();
    }

    if (scenario == ViewCase::kReshapeMetadata || scenario == ViewCase::kReshapeMetadataAttribute) {
        // [1,1,1,1001] -> [1,1001,1,1] -> [1,1001]: the permute moves the channel
        // across two size-one axes, so the byte stream is unchanged and the
        // Reshape carries only shape metadata. The Gemm keeps the view
        // intermediate, as it is in resnet50's GAP -> transpose -> flatten -> fc.
        constexpr int channels = 1001;
        builder.AddInput("x", { 1, 1, 1, channels }, dtype);
        builder.AddTensor("permuted", { 1, channels, 1, 1 }, dtype);
        builder.AddTensor("flat", { 1, channels }, dtype);
        builder.AddInitializer("target_shape", { 2 }, ::spacemit::core::dtype::kInt64);
        builder.AddInitializer("w", { 7, channels }, dtype);
        builder.AddInitializer("b", { 7 }, dtype);
        builder.AddOutput("out", { 1, 7 }, dtype);
        AddTransposeNode(builder, "view_permute", { "x" }, { "permuted" }, { 0, 3, 1, 2 });
        auto & reshape = builder.AddNode("view_reshape", "Reshape", { "permuted", "target_shape" }, { "flat" });
        if (scenario == ViewCase::kReshapeMetadataAttribute) {
            reshape.AddAttribute("shape", std::vector<int>{ 1, channels });
        }
        AddGemmNode(builder, "gemm", { "flat", "w", "b" }, { "out" }, 1);
        return builder.Build();
    }

    if (scenario == ViewCase::kCopyOnlyPermute) {
        // [1,1,1,2048] -> [1,2048,1,1] -> [1,2048]: the frontend must rewrite this
        // single-axis move to a zero-copy pd_op.reshape rather than materialize a
        // permute, because no byte changes position.
        builder.AddInput("x", { 1, 1, 1, 2048 }, dtype);
        builder.AddTensor("perm", { 1, 2048, 1, 1 }, dtype);
        builder.AddTensor("flat", { 1, 2048 }, dtype);
        builder.AddInitializer("w", { 10, 2048 }, dtype);
        builder.AddInitializer("b", { 10 }, dtype);
        builder.AddOutput("out", { 1, 10 }, dtype);
        AddTransposeNode(builder, "transpose", { "x" }, { "perm" }, { 0, 3, 1, 2 });
        AddFlattenNode(builder, "flatten", { "perm" }, { "flat" }, 1);
        AddGemmNode(builder, "gemm", { "flat", "w", "b" }, { "out" }, 1);
        return builder.Build();
    }

    if (scenario == ViewCase::kAdjacentAxisTranspose) {
        builder.AddInput("x", { 2, 3, 5, 7 }, dtype);
        builder.AddOutput("out", { 2, 3, 7, 5 }, dtype);
        AddTransposeNode(builder, "transpose", { "x" }, { "out" }, { 0, 1, 3, 2 });
        return builder.Build();
    }

    // kSingleAxisTranspose: perm [0,3,1,2] moves the channel (axis 3) inward, so
    // the specialization pass emits ONE pd_op.permute_single_axis{from=3,to=1}
    // that lowers to spe_permute (a true 2-D [56x56, 64] move).
    builder.AddInput("x", { 1, 56, 56, 64 }, dtype);
    builder.AddOutput("out", { 1, 64, 56, 56 }, dtype);
    AddTransposeNode(builder, "transpose", { "x" }, { "out" }, { 0, 3, 1, 2 });
    return builder.Build();
}

std::unordered_map<std::string, std::vector<uint8_t>> BuildViewBlockInitializerData(
    const ::spacemit::framework::SpineGraph & graph) {
    const auto encode = [](std::vector<int64_t> values) {
        std::vector<uint8_t> bytes(values.size() * sizeof(int64_t));
        std::memcpy(bytes.data(), values.data(), bytes.size());
        return bytes;
    };
    std::unordered_map<std::string, std::vector<uint8_t>> data;
    if (graph.GetSpineTensor("starts") != nullptr) {
        // Derive the axis from the graph (the single dimension the Slice
        // shortened) so the payload cannot drift away from the built geometry.
        const auto & input = graph.GetSpineTensor("x")->Dim();
        const auto & view  = graph.GetSpineTensor("view")->Dim();
        if (input.size() != view.size()) {
            throw std::invalid_argument("the slice fixture keeps the input rank");
        }
        int64_t axis = -1;
        for (size_t i = 0; i < input.size(); ++i) {
            if (input[i] != view[i]) {
                axis = static_cast<int64_t>(i);
            }
        }
        if (axis < 0) {
            throw std::invalid_argument("the slice fixture must shorten exactly one axis");
        }
        data["starts"] = encode({ 1 });
        data["ends"]   = encode({ 1 + view.at(axis) });
        data["axes"]   = encode({ axis });
    }
    if (const auto * flat = graph.GetSpineTensor("flat")) {
        if (graph.GetSpineTensor("target_shape") != nullptr) {
            data["target_shape"] = encode(flat->Dim());
        }
    }
    return data;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildExternalPortConcatBlock(ModelPrecision precision) {
    if (precision == ModelPrecision::kQdqInt8) {
        throw std::invalid_argument("ExternalPortConcatBlock uses float boundaries");
    }
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder("external_port_concat_block");
    builder.AddInput("x", { 2, 3, 4, 12 }, dtype);
    builder.AddInput("y", { 2, 3, 4, 6 }, dtype);
    builder.AddTensor("sum", { 2, 3, 4, 12 }, dtype);
    builder.AddTensor("s1", { 2, 3, 4, 6 }, dtype);
    builder.AddTensor("w", { 2, 3, 4, 6 }, dtype);
    builder.AddOutput("s0", { 2, 3, 4, 6 }, dtype);
    builder.AddOutput("joined", { 2, 3, 4, 12 }, dtype);
    // The split source is an INTERNAL value: only the exported section is a
    // caller port, so the split's other section stays an alias. Sections stay
    // equal because the DefaultImpl reference path derives an attributed
    // unequal split from the quotient instead of the ONNX split list.
    builder.AddNode("sum", "Add", { "x", "x" }, { "sum" });
    AddSplitNode(builder, "split", { "sum" }, { "s0", "s1" }, 3);
    builder.AddNode("w", "Add", { "s1", "s1" }, { "w" });
    AddConcatNode(builder, "join", { "y", "w" }, { "joined" }, 3);
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildAttentionValueWidthBlock(ModelPrecision precision,
                                                                                 int64_t        query_depth,
                                                                                 int64_t        value_depth,
                                                                                 bool           packed,
                                                                                 int64_t        spatial_rows,
                                                                                 int64_t        spatial_columns) {
    const bool quantized = precision == ModelPrecision::kQdqInt8;
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    constexpr int64_t     B = 2, H = 2;
    const int64_t         S     = spatial_rows * spatial_columns;
    const int64_t         width = 2 * query_depth + value_depth, channels = H * width;
    SpineGraphTestBuilder b("attention_value_width");
    if (quantized) {
        for (const std::string stage :
             { "source", "view", "q", "q_head", "k", "v", "v_pos", "v_merge", "pv", "pv_merge", "internal" }) {
            for (const std::string edge : { "q", "dq" }) {
                b.AddInitializer(stage + "_" + edge + "_scale", { 1 }, ::spacemit::core::dtype::kFloat32);
                b.AddInitializer(stage + "_" + edge + "_zp", { 1 }, ::spacemit::core::dtype::kInt8);
            }
        }
    }
    const auto quantize = [&](const std::string & input, const Dims & dims, const std::string & stage) {
        const auto output = input + "_encoded";
        b.AddTensor(output, dims, ::spacemit::core::dtype::kInt8);
        b.AddNode(output, "QuantizeLinear", { input, stage + "_q_scale", stage + "_q_zp" }, { output });
        return output;
    };
    const auto dequantize = [&](const std::string & input, const Dims & dims, const std::string & stage) {
        const auto output = input + "_" + stage + "_decoded";
        b.AddTensor(output, dims, dtype);
        b.AddNode(output, "DequantizeLinear", { input, stage + "_dq_scale", stage + "_dq_zp" }, { output });
        return output;
    };
    const auto qdq = [&](const std::string & input, const Dims & dims, const std::string & stage) {
        return quantized ? dequantize(quantize(input, dims, stage), dims, stage) : input;
    };
    b.AddInput("qkv", { B, spatial_rows, spatial_columns, channels }, dtype);
    b.AddInitializer("projection_weights", { channels, channels, 1, 1 }, dtype);
    b.AddTensor("projected", { B, spatial_rows, spatial_columns, channels }, dtype);
    AddConvNode(b, "projection", { "qkv", "projection_weights" }, { "projected" }, { 0, 0, 0, 0 }, 1, { 1, 1 },
                { 1, 1 }, true);
    std::string source       = "projected";
    const Dims  source_shape = packed ? Dims{ B, spatial_rows, spatial_columns, channels } :
                                        Dims{ B, channels, spatial_rows, spatial_columns };
    if (!packed) {
        b.AddTensor("nchw", source_shape, dtype);
        b.AddNode("nchw", "Transpose", { source }, { "nchw" }).AddAttribute("perm", Dims{ 0, 3, 1, 2 });
        source = "nchw";
    }
    source                 = qdq(source, source_shape, "source");
    const Dims split_shape = packed ? Dims{ B, S, H, width } : Dims{ B, H, width, S };
    b.AddTensor("split_input", split_shape, dtype);
    b.AddNode("split_input", "Reshape", { source }, { "split_input" }).AddAttribute("shape", split_shape);
    const auto split_input = qdq("split_input", split_shape, "view");
    for (const std::string name : { "q", "k", "v" }) {
        const int64_t depth = name == "v" ? value_depth : query_depth;
        b.AddTensor(name, packed ? Dims{ B, S, H, depth } : Dims{ B, H, depth, S }, dtype);
    }
    auto & split = b.AddNode("split", "Split", { split_input }, { "q", "k", "v" });
    split.AddAttribute("axis", packed ? 3 : 2);
    split.AddAttribute("split", Dims{ query_depth, query_depth, value_depth });
    const Dims value_shape   = packed ? Dims{ B, S, H, value_depth } : Dims{ B, H, value_depth, S };
    const auto value_integer = quantized ? quantize("v", value_shape, "v") : "v";
    const auto restore       = [&](const std::string & name, std::string input) {
        if (packed) {
            if (name == "pv") {
                b.AddTensor("merged", { B, S, H, value_depth }, dtype);
                b.AddNode("merged", "Transpose", { input }, { "merged" }).AddAttribute("perm", Dims{ 0, 3, 1, 2 });
                input = "merged";
            }
            b.AddTensor(name + "_out", { B, spatial_rows, spatial_columns, H * value_depth }, dtype);
            b.AddNode(name + "_out", "Reshape", { input }, { name + "_out" })
                .AddAttribute("shape", Dims{ B, spatial_rows, spatial_columns, H * value_depth });
        } else {
            const Dims shape{ B, H * value_depth, spatial_rows, spatial_columns };
            b.AddTensor(name + "_nchw", shape, dtype);
            b.AddNode(name + "_nchw", "Reshape", { input }, { name + "_nchw" }).AddAttribute("shape", shape);
            input = qdq(name + "_nchw", shape, name + "_merge");
            b.AddTensor(name + "_out", { B, spatial_rows, spatial_columns, H * value_depth }, dtype);
            b.AddNode(name + "_out", "Transpose", { input }, { name + "_out" })
                .AddAttribute("perm", Dims{ 0, 2, 3, 1 });
        }
    };
    // The integer V code fans out to independent decodings. Its positional
    // consumer deliberately precedes QK/PV to exercise replay dominance.
    restore("v", quantized ? dequantize(value_integer, value_shape, "v_pos") : "v");
    std::vector<std::string> inputs;
    for (const std::string name : { "q", "k", "v" }) {
        const int64_t depth = name == "v" ? value_depth : query_depth;
        const Dims    shape = packed ? Dims{ B, S, H, depth } : Dims{ B, H, depth, S };
        auto          input = name == "v" && quantized ? dequantize(value_integer, shape, "v") : qdq(name, shape, name);
        if (!packed && name != "q") {
            inputs.push_back(input);
            continue;
        }
        const Dims head_shape = name == "q" ? Dims{ B, H, S, depth } : Dims{ B, H, depth, S };
        b.AddTensor(name + "_head", head_shape, dtype);
        b.AddNode(name + "_head", "Transpose", { input }, { name + "_head" })
            .AddAttribute("perm", !packed     ? Dims{ 0, 1, 3, 2 } :
                                  name == "q" ? Dims{ 0, 2, 1, 3 } :
                                                Dims{ 0, 2, 3, 1 });
        inputs.push_back(name == "q" ? qdq(name + "_head", head_shape, "q_head") : name + "_head");
    }
    const Dims scores{ B, H, S, S };
    b.AddTensor("scores", scores, dtype);
    b.AddNode("qk", "MatMul", { inputs[0], inputs[1] }, { "scores" });
    const auto score = qdq("scores", scores, "internal");
    b.AddInitializer("factor", { 1 }, dtype);
    b.AddTensor("scaled_scores", scores, dtype);
    b.AddNode("score_scale", "Mul", { score, "factor" }, { "scaled_scores" });
    const auto scaled = qdq("scaled_scores", scores, "internal");
    b.AddTensor("probability", scores, dtype);
    b.AddNode("softmax", "Softmax", { scaled }, { "probability" }).AddAttribute("axis", -1);
    b.AddTensor("probability_t", scores, dtype);
    b.AddNode("probability_t", "Transpose", { "probability" }, { "probability_t" })
        .AddAttribute("perm", Dims{ 0, 1, 3, 2 });
    const auto probability = qdq("probability_t", scores, "internal");
    b.AddTensor("pv", { B, H, value_depth, S }, dtype);
    b.AddNode("pv", "MatMul", { inputs[2], probability }, { "pv" });
    restore("pv", qdq("pv", { B, H, value_depth, S }, "pv"));
    b.AddOutput("out", { B, spatial_rows, spatial_columns, H * value_depth }, dtype);
    b.AddNode("residual", "Add", { "pv_out", "v_out" }, { "out" });
    return b.Build();
}

std::unordered_map<std::string, std::vector<uint8_t>> BuildAttentionValueWidthInitializerData(ModelPrecision precision,
                                                                                              int64_t query_depth,
                                                                                              int64_t value_depth) {
    auto result = BuildTransposedAttentionInitializerData(precision);
    if (precision == ModelPrecision::kQdqInt8) {
        const auto put = [&](const std::string & name, auto value) {
            auto & bytes = result[name];
            bytes.resize(sizeof(value));
            std::memcpy(bytes.data(), &value, sizeof(value));
        };

        struct Encoding {
            const char * name;
            float        q_scale;
            int8_t       q_zp;
            float        dq_scale;
            int8_t       dq_zp;
        };

        for (const auto & e : std::vector<Encoding>{
                 { "source",   0.041f, -3, 0.039f, 2  },
                 { "view",     0.034f, -5, 0.034f, -5 },
                 { "q",        0.053f, 3,  0.047f, -2 },
                 { "q_head",   0.031f, -4, 0.029f, 6  },
                 { "k",        0.061f, -5, 0.057f, 4  },
                 { "v",        0.071f, 7,  0.067f, -3 },
                 { "v_pos",    0.073f, 5,  0.073f, 5  },
                 { "v_merge",  0.083f, 3,  0.079f, -4 },
                 { "pv",       0.043f, 7,  0.037f, 3  },
                 { "pv_merge", 0.047f, -6, 0.041f, 2  },
                 { "internal", 0.01f,  -1, 0.01f,  -1 }
        }) {
            put(std::string(e.name) + "_q_scale", e.q_scale);
            put(std::string(e.name) + "_q_zp", e.q_zp);
            put(std::string(e.name) + "_dq_scale", e.dq_scale);
            put(std::string(e.name) + "_dq_zp", e.dq_zp);
        }
        put("factor", 0.25f);
    }
    const int64_t channels = 2 * (2 * query_depth + value_depth);
    auto &        weights  = result["projection_weights"];
    const size_t  element  = precision == ModelPrecision::kF16 ? sizeof(uint16_t) : sizeof(float);
    weights.assign(channels * channels * element, 0);
    for (int64_t i = 0; i < channels; ++i) {
        const size_t offset = (i * channels + i) * element;
        if (precision == ModelPrecision::kF16) {
            const auto one = Ort::Float16_t(1.0f).val;
            std::memcpy(weights.data() + offset, &one, sizeof(one));
        } else {
            const float one = 1.0f;
            std::memcpy(weights.data() + offset, &one, sizeof(one));
        }
    }
    return result;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildTransposedAttentionBlock(ModelPrecision precision) {
    const bool quantized = precision == ModelPrecision::kQdqInt8;
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    const Dims            split{ 2, 7, 2, 3 }, heads{ 2, 2, 7, 3 }, transposed{ 2, 2, 3, 7 }, scores{ 2, 2, 7, 7 };
    SpineGraphTestBuilder b("transposed_attention");
    // The identity projection supplies the same channel-role anchor as the
    // real QKV convolution; graph-input default roles alone do not prove heads.
    b.AddInput("qkv", { 2, 1, 7, 18 }, dtype);
    b.AddInitializer("projection_weights", { 18, 18, 1, 1 }, dtype);
    b.AddTensor("projected", { 2, 1, 7, 18 }, dtype);
    AddConvNode(b, "projection", { "qkv", "projection_weights" }, { "projected" }, { 0, 0, 0, 0 }, 1, { 1, 1 },
                { 1, 1 }, true);
    b.AddTensor("split_input", { 2, 7, 2, 9 }, dtype);
    b.AddNode("split_input", "Reshape", { "projected" }, { "split_input" }).AddAttribute("shape", Dims{ 2, 7, 2, 9 });
    for (const std::string name : { "q", "k", "v" }) {
        b.AddTensor(name, split, dtype);
    }
    auto & split_node = b.AddNode("split", "Split", { "split_input" }, { "q", "k", "v" });
    split_node.AddAttribute("axis", 3);
    split_node.AddAttribute("split", Dims{ 3, 3, 3 });
    if (quantized) {
        b.AddInitializer("encoding_scale", { 1 }, ::spacemit::core::dtype::kFloat32);
        b.AddInitializer("encoding_zp", { 1 }, ::spacemit::core::dtype::kInt8);
        b.AddInitializer("factor_integer", { 1 }, ::spacemit::core::dtype::kInt8);
        b.AddInitializer("factor_scale", { 1 }, ::spacemit::core::dtype::kFloat32);
        b.AddInitializer("factor_zp", { 1 }, ::spacemit::core::dtype::kInt8);
        b.AddTensor("factor", { 1 }, dtype);
        b.AddNode("factor", "DequantizeLinear", { "factor_integer", "factor_scale", "factor_zp" }, { "factor" });
    } else {
        b.AddInitializer("factor", { 1 }, dtype);
    }
    const auto qdq = [&](const std::string & input, const Dims & dims) {
        if (!quantized) {
            return input;
        }
        b.AddTensor(input + "_q", dims, ::spacemit::core::dtype::kInt8);
        b.AddTensor(input + "_dq", dims, dtype);
        b.AddNode(input + "_q", "QuantizeLinear", { input, "encoding_scale", "encoding_zp" }, { input + "_q" });
        b.AddNode(input + "_dq", "DequantizeLinear", { input + "_q", "encoding_scale", "encoding_zp" },
                  { input + "_dq" });
        return input + "_dq";
    };
    std::vector<std::string> inputs;
    std::string              shared_v;
    for (const std::string name : { "q", "k", "v" }) {
        const auto source = qdq(name, split);
        if (name == "v") {
            shared_v = source;
        }
        const auto shape = name == "q" ? heads : transposed;
        b.AddTensor(name + "_head", shape, dtype);
        b.AddNode(name + "_head", "Transpose", { source }, { name + "_head" })
            .AddAttribute("perm", name == "q" ? Dims{ 0, 2, 1, 3 } : Dims{ 0, 2, 3, 1 });
        inputs.push_back(qdq(name + "_head", shape));
    }
    b.AddTensor("scores", scores, dtype);
    b.AddNode("qk", "MatMul", { inputs[0], inputs[1] }, { "scores" });
    const auto score = qdq("scores", scores);
    b.AddTensor("scaled_scores", scores, dtype);
    b.AddNode("score_scale", "Mul", { score, "factor" }, { "scaled_scores" });
    const auto scaled = qdq("scaled_scores", scores);
    b.AddTensor("probability", scores, dtype);
    b.AddNode("softmax", "Softmax", { scaled }, { "probability" }).AddAttribute("axis", -1);
    const auto probability = qdq("probability", scores);
    b.AddTensor("probability_t", scores, dtype);
    b.AddNode("probability_t", "Transpose", { probability }, { "probability_t" })
        .AddAttribute("perm", Dims{ 0, 1, 3, 2 });
    const auto pt = qdq("probability_t", scores);
    b.AddTensor("pv", transposed, dtype);
    b.AddNode("pv", "MatMul", { inputs[2], pt }, { "pv" });
    const auto pv = qdq("pv", transposed);
    b.AddTensor("merged", split, dtype);
    b.AddNode("merged", "Transpose", { pv }, { "merged" }).AddAttribute("perm", Dims{ 0, 3, 1, 2 });
    for (const auto & item : std::vector<std::pair<std::string, std::string>>{
             { "merged", "packed_y" },
             { shared_v, "packed_v" }
    }) {
        b.AddTensor(item.second, { 2, 7, 6 }, dtype);
        b.AddNode(item.second, "Reshape", { item.first }, { item.second }).AddAttribute("shape", Dims{ 2, 7, 6 });
    }
    b.AddOutput("out", { 2, 7, 6 }, dtype);
    b.AddNode("residual", "Add", { "packed_y", "packed_v" }, { "out" });
    return b.Build();
}

std::unordered_map<std::string, std::vector<uint8_t>> BuildTransposedAttentionInitializerData(
    ModelPrecision precision) {
    std::unordered_map<std::string, std::vector<uint8_t>> result;
    const auto                                            put = [&](const std::string & name, auto value) {
        auto & bytes = result[name];
        bytes.resize(sizeof(value));
        std::memcpy(bytes.data(), &value, sizeof(value));
    };
    if (precision == ModelPrecision::kQdqInt8) {
        put("encoding_scale", 0.0625f);
        put("encoding_zp", int8_t{ 2 });
        put("factor_integer", int8_t{ 8 });
        put("factor_scale", 0.03125f);
        put("factor_zp", int8_t{ 0 });
    } else if (precision == ModelPrecision::kF16) {
        put("factor", Ort::Float16_t(0.25f).val);
    } else {
        put("factor", 0.25f);
    }
    auto &       weights      = result["projection_weights"];
    const size_t element_size = precision == ModelPrecision::kF16 ? sizeof(uint16_t) : sizeof(float);
    weights.resize(18 * 18 * element_size, 0);
    for (int i = 0; i < 18; ++i) {
        const auto index = static_cast<size_t>(i * 18 + i) * element_size;
        if (precision == ModelPrecision::kF16) {
            const auto one = Ort::Float16_t(1.0f).val;
            std::memcpy(weights.data() + index, &one, sizeof(one));
        } else {
            const float one = 1.0f;
            std::memcpy(weights.data() + index, &one, sizeof(one));
        }
    }
    return result;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildAttentionBlock(ModelPrecision precision,
                                                                       int64_t        batch,
                                                                       bool           packed,
                                                                       bool           sequence_major,
                                                                       bool           four_scales,
                                                                       bool           exporter_views) {
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    constexpr int64_t S = 19, H = 3, D = 5;
    if (batch <= 0 || (sequence_major && (!packed || batch != 1)) ||
        (exporter_views && (!packed || sequence_major || !four_scales))) {
        throw std::invalid_argument("invalid attention fixture layout");
    }
    SpineGraphTestBuilder b("attention_head_layout");
    const Dims            input_external  = exporter_views ? Dims{ batch * S, H * D } :
                                            !packed        ? Dims{ batch, H, S, D } :
                                            sequence_major ? Dims{ S, batch, H * D } :
                                                             Dims{ batch, S, H * D };
    const Dims            output_external = sequence_major ? Dims{ S, H * D } : input_external;
    const Dims            heads           = sequence_major ? Dims{ H, S, D } : Dims{ batch, H, S, D };
    const Dims            kt              = sequence_major ? Dims{ H, D, S } : Dims{ batch, H, D, S };
    const Dims            scores          = sequence_major ? Dims{ H, S, S } : Dims{ batch, H, S, S };
    const auto            transpose       = [&](const std::string & in, const std::string & out, const Dims & perm) {
        b.AddNode(out, "Transpose", { in }, { out }).AddAttribute("perm", perm);
    };
    const auto reshape = [&](const std::string & in, const std::string & out, const Dims & shape) {
        b.AddNode(out, "Reshape", { in }, { out }).AddAttribute("shape", shape);
    };
    if (sequence_major) {
        b.AddInitializer("split_head_shape", { 3 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("merge_head_shape", { 2 }, ::spacemit::core::dtype::kInt64);
    }
    if (exporter_views) {
        b.AddInitializer("k_factor", {}, dtype);
    }
    for (const std::string name : { "q", "k", "v" }) {
        b.AddInput(name, input_external, dtype);
        if (packed) {
            const Dims split = sequence_major ? Dims{ S, H, D } : Dims{ batch, S, H, D };
            b.AddTensor(name + "_split", split, dtype);
            if (sequence_major) {
                b.AddNode(name + "_split", "Reshape", { name, "split_head_shape" }, { name + "_split" });
            } else {
                reshape(name, name + "_split", split);
            }
            b.AddTensor(name + "_head", name == "k" ? kt : heads, dtype);
            std::string head_input = name + "_split";
            if (exporter_views && name == "k") {
                b.AddTensor("scaled_k_split", split, dtype);
                b.AddNode("scale_k", "Mul", { head_input, "k_factor" }, { "scaled_k_split" });
                head_input = "scaled_k_split";
            }
            transpose(head_input, name + "_head",
                      name == "k" ? (sequence_major ? Dims{ 1, 2, 0 } : Dims{ 0, 2, 3, 1 }) :
                                    (sequence_major ? Dims{ 1, 0, 2 } : Dims{ 0, 2, 1, 3 }));
        }
    }
    if (four_scales) {
        for (const std::string name : { "k_factor", "v_factor", "qk_factor" }) {
            if (!exporter_views || name != "k_factor") {
                b.AddInitializer(name, {}, dtype);
            }
        }
        if (!exporter_views) {
            b.AddTensor("scaled_k", packed ? kt : heads, dtype);
            b.AddNode("scale_k", "Mul", { packed ? "k_head" : "k", "k_factor" }, { "scaled_k" });
        }
        b.AddTensor("scaled_v", heads, dtype);
        b.AddNode("scale_v", "Mul", { packed ? "v_head" : "v", "v_factor" }, { "scaled_v" });
    }
    if (!packed) {
        b.AddTensor("k_head", kt, dtype);
        transpose(four_scales ? "scaled_k" : "k", "k_head", { 0, 1, 3, 2 });
    }
    b.AddInitializer("divisor", exporter_views ? Dims{ 1, 1, 1, 1 } : Dims{}, dtype);
    std::string divisor = "divisor";
    if (exporter_views) {
        b.AddTensor("scalar_squeezed", { 1 }, dtype);
        b.AddTensor("scalar_expanded", { 1, 1 }, dtype);
        b.AddTensor("scalar_view", { 1 }, dtype);
        b.AddNode("scalar_squeeze", "Squeeze", { divisor }, { "scalar_squeezed" })
            .AddAttribute("axes", Dims{ 0, 1, 2 });
        b.AddNode("scalar_unsqueeze", "Unsqueeze", { "scalar_squeezed" }, { "scalar_expanded" })
            .AddAttribute("axes", Dims{ 0 });
        reshape("scalar_expanded", "scalar_view", { 1 });
        divisor = "scalar_view";
    }
    b.AddTensor("scaled_q", heads, dtype);
    b.AddNode("scale", "Div", { packed ? "q_head" : "q", divisor }, { "scaled_q" });
    b.AddTensor("scores", scores, dtype);
    b.AddTensor("prob", scores, dtype);
    b.AddTensor("head_out", heads, dtype);
    b.AddNode("qk", "MatMul", { "scaled_q", four_scales && packed && !exporter_views ? "scaled_k" : "k_head" },
              { "scores" });
    if (four_scales) {
        b.AddTensor("scaled_scores", scores, dtype);
        b.AddNode("scale_scores", "Mul", { "scores", "qk_factor" }, { "scaled_scores" });
    }
    b.AddNode("softmax", "Softmax", { four_scales ? "scaled_scores" : "scores" }, { "prob" }).AddAttribute("axis", -1);
    b.AddOutput("out", output_external, dtype);
    b.AddNode("pv", "MatMul", { "prob", four_scales ? "scaled_v" : (packed ? "v_head" : "v") },
              { packed ? "head_out" : "out" });
    if (packed) {
        const Dims merged = sequence_major ? Dims{ S, H, D } : Dims{ batch, S, H, D };
        b.AddTensor("merge", merged, dtype);
        transpose("head_out", "merge", sequence_major ? Dims{ 1, 0, 2 } : Dims{ 0, 2, 1, 3 });
        if (sequence_major) {
            b.AddNode("out", "Reshape", { "merge", "merge_head_shape" }, { "out" });
        } else {
            reshape("merge", "out", output_external);
        }
    }
    return b.Build();
}

std::unordered_map<std::string, std::vector<uint8_t>> BuildAttentionInitializerData(ModelPrecision precision) {
    std::vector<uint8_t> bytes(precision == ModelPrecision::kF16 ? 2 : 4);
    if (precision == ModelPrecision::kF16) {
        const uint16_t divisor = Ort::Float16_t(8.0f).val;
        std::memcpy(bytes.data(), &divisor, sizeof(divisor));
    } else {
        const float divisor = 8.0f;
        std::memcpy(bytes.data(), &divisor, sizeof(divisor));
    }
    std::unordered_map<std::string, std::vector<uint8_t>> payloads{
        { "divisor", bytes }
    };
    for (const auto & item : std::vector<std::pair<std::string, float>>{
             { "k_factor",  -0.75f },
             { "v_factor",  1.25f  },
             { "qk_factor", -0.5f  }
    }) {
        auto & data = payloads[item.first];
        data.resize(bytes.size());
        if (precision == ModelPrecision::kF16) {
            const uint16_t value = Ort::Float16_t(item.second).val;
            std::memcpy(data.data(), &value, sizeof(value));
        } else {
            std::memcpy(data.data(), &item.second, sizeof(item.second));
        }
    }
    const auto integers = [&](const std::string & name, const std::vector<int64_t> & values) {
        auto & data = payloads[name];
        data.resize(values.size() * sizeof(int64_t));
        std::memcpy(data.data(), values.data(), data.size());
    };
    integers("split_head_shape", { 19, 3, 5 });
    integers("merge_head_shape", { -1, 15 });
    return payloads;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildPackedQkvAttentionBlock(ModelPrecision precision,
                                                                                int64_t        batch) {
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    constexpr int64_t     S = 19, H = 3, D = 5, C = H * D;
    SpineGraphTestBuilder b("packed_qkv_attention");
    b.AddInput("x", { batch, S, C }, dtype);
    b.AddInitializer("qkv_w", { C, 3 * C }, dtype);
    b.AddInitializer("divisor", {}, dtype);
    b.AddTensor("qkv", { batch, S, 3 * C }, dtype);
    b.AddNode("qkv_proj", "MatMul", { "x", "qkv_w" }, { "qkv" });
    for (const std::string name : { "q", "k", "v" }) {
        b.AddTensor(name, { batch, S, C }, dtype);
    }
    auto & split = b.AddNode("qkv_split", "Split", { "qkv" }, { "q", "k", "v" });
    split.AddAttribute("axis", 2);
    split.AddAttribute("split", Dims{ C, C, C });
    for (const std::string name : { "q", "k", "v" }) {
        b.AddTensor(name + "_split", { batch, S, H, D }, dtype);
        b.AddNode(name + "_split", "Reshape", { name }, { name + "_split" })
            .AddAttribute("shape", Dims{ batch, S, H, D });
        b.AddTensor(name + "_head", name == "k" ? Dims{ batch, H, D, S } : Dims{ batch, H, S, D }, dtype);
        b.AddNode(name + "_head", "Transpose", { name + "_split" }, { name + "_head" })
            .AddAttribute("perm", name == "k" ? Dims{ 0, 2, 3, 1 } : Dims{ 0, 2, 1, 3 });
    }
    b.AddTensor("scaled_q", { batch, H, S, D }, dtype);
    b.AddNode("scale", "Div", { "q_head", "divisor" }, { "scaled_q" });
    b.AddTensor("scores", { batch, H, S, S }, dtype);
    b.AddNode("qk", "MatMul", { "scaled_q", "k_head" }, { "scores" });
    b.AddTensor("prob", { batch, H, S, S }, dtype);
    b.AddNode("softmax", "Softmax", { "scores" }, { "prob" }).AddAttribute("axis", -1);
    b.AddTensor("head_out", { batch, H, S, D }, dtype);
    b.AddNode("pv", "MatMul", { "prob", "v_head" }, { "head_out" });
    b.AddTensor("merge", { batch, S, H, D }, dtype);
    b.AddNode("merge", "Transpose", { "head_out" }, { "merge" }).AddAttribute("perm", Dims{ 0, 2, 1, 3 });
    b.AddOutput("out", { batch, S, C }, dtype);
    b.AddNode("out", "Reshape", { "merge" }, { "out" }).AddAttribute("shape", Dims{ batch, S, C });
    return b.Build();
}

std::unordered_map<std::string, std::vector<uint8_t>> BuildPackedQkvAttentionInitializerData(ModelPrecision precision) {
    constexpr int64_t                                     C = 15;
    std::unordered_map<std::string, std::vector<uint8_t>> payloads;
    auto &                                                w          = payloads["qkv_w"];
    const size_t                                          elem_bytes = precision == ModelPrecision::kF16 ? 2 : 4;
    w.resize(static_cast<size_t>(C * 3 * C) * elem_bytes);
    for (int64_t i = 0; i < C * 3 * C; ++i) {
        const float value = -0.35f + 0.01f * static_cast<float>((i * 13 + 7) % 71);
        if (precision == ModelPrecision::kF16) {
            const uint16_t h = Ort::Float16_t(value).val;
            std::memcpy(w.data() + static_cast<size_t>(i) * 2, &h, sizeof(h));
        } else {
            std::memcpy(w.data() + static_cast<size_t>(i) * 4, &value, sizeof(value));
        }
    }
    auto & divisor = payloads["divisor"];
    divisor.resize(elem_bytes);
    if (precision == ModelPrecision::kF16) {
        const uint16_t d = Ort::Float16_t(8.0f).val;
        std::memcpy(divisor.data(), &d, sizeof(d));
    } else {
        const float d = 8.0f;
        std::memcpy(divisor.data(), &d, sizeof(d));
    }
    return payloads;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildConstantMatmulRowViews(ModelPrecision precision) {
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder b("constant_matmul_row_views");
    b.AddInput("x", { 2, 38, 13 }, dtype);
    b.AddInput("rhs", { 2, 13, 35 }, dtype);
    b.AddInitializer("w", { 13, 35 }, dtype);
    b.AddTensor("left", { 2, 19, 13 }, dtype);
    b.AddTensor("right", { 2, 19, 13 }, dtype);
    b.AddTensor("runtime", { 2, 19, 35 }, dtype);
    b.AddOutput("matrix", { 2, 19, 35 }, dtype);
    b.AddOutput("out", { 2, 19, 35 }, dtype);
    AddSplitNode(b, "split", { "x" }, { "left", "right" }, 1);
    b.AddNode("constant", "MatMul", { "left", "w" }, { "matrix" });
    b.AddNode("runtime", "MatMul", { "left", "rhs" }, { "runtime" });
    b.AddNode("residual", "Add", { "matrix", "runtime" }, { "out" });
    return b.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildConstantMatmulRows(ModelPrecision    precision,
                                                                           const SpineDims & lhs_shape,
                                                                           int64_t           columns,
                                                                           bool              relu,
                                                                           bool              with_bias) {
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder("constant_matmul_rows");
    auto                  output_shape = lhs_shape;
    output_shape.back()                = columns;
    builder.AddInput("x", lhs_shape, dtype);
    builder.AddInitializer("w", { lhs_shape.back(), columns }, dtype);
    builder.AddOutput("out", output_shape, dtype);
    const std::string matrix = (relu || with_bias) ? "mm" : "out";
    if (matrix != "out") {
        builder.AddTensor(matrix, output_shape, dtype);
    }
    builder.AddNode("matmul", "MatMul", { "x", "w" }, { matrix });
    std::string linear = matrix;
    if (with_bias) {
        builder.AddInitializer("bias", { columns }, dtype);
        linear = relu ? "biased" : "out";
        if (relu) {
            builder.AddTensor(linear, output_shape, dtype);
        }
        builder.AddNode("bias_add", "Add", { matrix, "bias" }, { linear });
    }
    if (relu) {
        builder.AddNode("relu", "Relu", { linear }, { "out" });
    }
    return builder.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildNormalizedGeluProjection(ModelPrecision    precision,
                                                                                 const SpineDims & input_shape,
                                                                                 int64_t           output_channels) {
    if (precision == ModelPrecision::kQdqInt8 || input_shape.size() != 3 || output_channels <= 0 ||
        std::any_of(input_shape.begin(), input_shape.end(), [](int64_t size) { return size <= 0; })) {
        throw std::invalid_argument("normalized projection requires floating [B,S,K] input and positive N");
    }
    if (input_shape[0] > std::numeric_limits<int64_t>::max() / input_shape[1]) {
        throw std::invalid_argument("normalized projection row count overflows");
    }
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder("normalized_gelu_projection");
    auto                  output_shape = input_shape;
    output_shape.back()                = output_channels;
    builder.AddInput("x", input_shape, dtype);
    builder.AddInput("residual", output_shape, dtype);
    builder.AddInitializer("gamma", { input_shape.back() }, dtype);
    builder.AddInitializer("beta", { input_shape.back() }, dtype);
    builder.AddInitializer("w", { input_shape.back(), output_channels }, dtype);
    builder.AddInitializer("bias", { output_channels }, dtype);
    builder.AddTensor("normalized", input_shape, dtype);
    builder.AddTensor("activated", input_shape, dtype);
    const int64_t rows = input_shape[0] * input_shape[1];
    builder.AddTensor("matrix_input", { rows, input_shape.back() }, dtype);
    builder.AddTensor("matrix", { rows, output_channels }, dtype);
    builder.AddTensor("biased", output_shape, dtype);
    if (precision == ModelPrecision::kF16) {
        builder.AddTensor("sum", output_shape, dtype);
    }
    builder.AddOutput("out", output_shape, ::spacemit::core::dtype::kFloat32);
    auto & norm = builder.AddNode("normalize", "LayerNormalization", { "x", "gamma", "beta" }, { "normalized" });
    norm.AddAttribute("axis", -1);
    norm.AddAttribute("epsilon", 1e-5f);
    builder.AddNode("activate", "Gelu", { "normalized" }, { "activated" });
    // Standard exporter views keep ONNX Gemm rank-two. The frontend folds
    // both views, leaving the natural batched matrix with its bias epilogue.
    // A separate MatMul + Add would introduce another FP16 rounding boundary
    // and hide the matrix signature from the independent residual input.
    builder.AddNode("matrix_rows", "Reshape", { "activated" }, { "matrix_input" })
        .AddAttribute("shape", std::vector<int64_t>{ rows, input_shape.back() });
    AddGemmNode(builder, "project", { "matrix_input", "w", "bias" }, { "matrix" });
    builder.AddNode("matrix_restore", "Reshape", { "matrix" }, { "biased" }).AddAttribute("shape", output_shape);
    builder.AddNode("residual_add", "Add", { "biased", "residual" },
                    { precision == ModelPrecision::kF16 ? "sum" : "out" });
    if (precision == ModelPrecision::kF16) {
        builder.AddNode("output_cast", "Cast", { "sum" }, { "out" })
            .AddAttribute("to", static_cast<int>(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
    }
    return builder.Build();
}

std::unordered_map<std::string, std::vector<uint8_t>> BuildNormalizedGeluProjectionInitializerData(
    ModelPrecision precision,
    int64_t        input_channels,
    int64_t        output_channels) {
    if (precision == ModelPrecision::kQdqInt8 || input_channels <= 0 || output_channels <= 0 ||
        input_channels > std::numeric_limits<int64_t>::max() / output_channels) {
        throw std::invalid_argument("normalized projection parameters require positive floating channel extents");
    }
    const size_t width = precision == ModelPrecision::kF16 ? sizeof(uint16_t) : sizeof(float);
    std::unordered_map<std::string, std::vector<uint8_t>> data;
    for (const auto & item : std::vector<std::pair<std::string, int64_t>>{
             { "gamma", input_channels                   },
             { "beta",  input_channels                   },
             { "w",     input_channels * output_channels },
             { "bias",  output_channels                  }
    }) {
        if (static_cast<uint64_t>(item.second) > std::numeric_limits<size_t>::max() / width) {
            throw std::invalid_argument("normalized projection parameter byte count overflows");
        }
        auto & bytes = data[item.first];
        bytes.resize(static_cast<size_t>(item.second) * width);
        for (int64_t i = 0; i < item.second; ++i) {
            const float value = item.first == "gamma" ? .625f + static_cast<float>(i % 13) / 32.f :
                                item.first == "beta"  ? static_cast<float>(i % 11 - 5) / 32.f :
                                item.first == "bias"  ? static_cast<float>(i % 9 - 4) / 64.f :
                                                        static_cast<float>((i % 31) * 7 % 31 - 15) / 256.f;
            if (precision == ModelPrecision::kF16) {
                const uint16_t half = Ort::Float16_t(value).val;
                std::memcpy(bytes.data() + i * width, &half, width);
            } else {
                std::memcpy(bytes.data() + i * width, &value, width);
            }
        }
    }
    return data;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildFrontendCanonicalLinear(ModelPrecision precision,
                                                                                bool           split_views) {
    const auto dtype =
        precision == ModelPrecision::kF16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder b("frontend_canonical_linear");
    if (split_views) {
        b.AddInput("x", { 1, 15, 7 }, dtype);
    } else {
        b.AddInput("x", { 1, 3, 5, 7 }, dtype);
        b.AddTensor("nchw", { 1, 7, 3, 5 }, dtype);
        b.AddNode("to_nchw", "Transpose", { "x" }, { "nchw" }).AddAttribute("perm", std::vector<int64_t>{ 0, 3, 1, 2 });
        b.AddTensor("ncs", { 1, 7, 15 }, dtype);
        b.AddNode("flatten_spatial", "Reshape", { "nchw" }, { "ncs" })
            .AddAttribute("shape", std::vector<int64_t>{ 1, 7, 15 });
        b.AddTensor("nsc", { 1, 15, 7 }, dtype);
        b.AddNode("to_nsc", "Transpose", { "ncs" }, { "nsc" }).AddAttribute("perm", std::vector<int64_t>{ 0, 2, 1 });
    }
    const std::vector<int64_t> rows = split_views ? std::vector<int64_t>{ 15, 1, 7 } : std::vector<int64_t>{ 15, 7 };
    b.AddTensor("rows", rows, dtype);
    b.AddNode("rows", "Reshape", { split_views ? "x" : "nsc" }, { "rows" }).AddAttribute("shape", rows);
    b.AddInitializer("w", { 7, 9 }, dtype);
    auto matrix   = rows;
    matrix.back() = 9;
    b.AddTensor("matrix", matrix, dtype);
    b.AddNode("linear", "MatMul", { "rows", "w" }, { "matrix" });
    const std::vector<int64_t> middle =
        split_views ? std::vector<int64_t>{ 15, 1, 9 } : std::vector<int64_t>{ 1, 15, 9 };
    if (!split_views) {
        b.AddTensor("batched", middle, dtype);
        b.AddNode("restore", "Reshape", { "matrix" }, { "batched" }).AddAttribute("shape", middle);
    }
    for (int i = 0; i < 3; ++i) {
        auto part   = middle;
        part.back() = i + 2;
        b.AddTensor("part" + std::to_string(i), part, dtype);
        b.AddInitializer("bias" + std::to_string(i), { i + 2 }, dtype);
        if (split_views) {
            b.AddTensor("biased" + std::to_string(i), part, dtype);
        }
        b.AddOutput("out" + std::to_string(i), { 1, 15, i + 2 }, dtype);
    }
    auto & split = b.AddNode("split", "Split", { split_views ? "matrix" : "batched" }, { "part0", "part1", "part2" });
    split.AddAttribute("axis", -1);
    split.AddAttribute("split", std::vector<int64_t>{ 2, 3, 4 });
    // Deliberately different from split-result order; branch order is not a channel map.
    for (int i : { 2, 0, 1 }) {
        const auto biased = (split_views ? "biased" : "out") + std::to_string(i);
        b.AddNode("add" + std::to_string(i), "Add", { "bias" + std::to_string(i), "part" + std::to_string(i) },
                  { biased });
        if (split_views) {
            b.AddNode("view" + std::to_string(i), "Reshape", { biased }, { "out" + std::to_string(i) })
                .AddAttribute("shape", std::vector<int64_t>{ 1, 15, i + 2 });
        }
    }
    return b.Build();
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildDestinationConstraintBlock(DestinationConstraintCase scenario,
                                                                                   int                       height) {
    const auto            dtype    = ::spacemit::core::dtype::kFloat32;
    const bool            external = scenario == DestinationConstraintCase::kExternalSource;
    const bool            partial  = scenario == DestinationConstraintCase::kPartialSource;
    const bool            join     = scenario != DestinationConstraintCase::kExport;
    SpineGraphTestBuilder builder("destination_constraint");
    if (external) {
        builder.AddInput("root", { 2, height * 7, 3 }, dtype);
    } else {
        builder.AddInput("x", { 2, 3, height * 7 }, dtype);
        builder.AddTensor("root", { 2, height * 7, 3 }, dtype);
        builder.AddNode("writer", "Transpose", { "x" }, { "root" }).AddAttribute("perm", std::vector<int>{ 0, 2, 1 });
    }
    std::string source = "root";
    if (partial || scenario == DestinationConstraintCase::kSideSplit) {
        builder.AddTensor("left", { 2, height * 7, 1 }, dtype);
        builder.AddTensor("right", { 2, height * 7, 2 }, dtype);
        AddSplitNode(builder, "split", { "root" }, { "left", "right" }, 2)
            .AddAttribute("split", std::vector<int>{ 1, 2 });
        if (partial) {
            source = "left";
        }
    }
    if (scenario == DestinationConstraintCase::kSideSlice) {
        for (const auto * name : { "starts", "ends", "axes" }) {
            builder.AddInitializer(name, { 1 }, ::spacemit::core::dtype::kInt64);
        }
        builder.AddTensor("slice", { 2, height * 7, 2 }, dtype);
        builder.AddNode("slice_view", "Slice", { "root", "starts", "ends", "axes" }, { "slice" });
        builder.AddTensor("side", { 2, height * 7, 2 }, dtype);
        builder.AddNode("side_reader", "Add", { "slice", "slice" }, { "side" });
    }
    const int channels = partial ? 1 : 3;
    builder.AddInitializer("shape", { 4 }, ::spacemit::core::dtype::kInt64);
    builder.AddTensor("flat", { 2, height, 7, channels }, dtype);
    builder.AddNode("view", "Reshape", { source, "shape" }, { "flat" });
    if (scenario == DestinationConstraintCase::kIncompatiblePitch) {
        builder.AddInput("other", { 2, height, 10, channels }, dtype);
        builder.AddOutput("out", { 2, height, 17, channels }, dtype);
        builder.AddNode("join", "Concat", { "flat", "other" }, { "out" }).AddAttribute("axis", 2);
    } else if (join) {
        builder.AddInput("other", { 2, height, 7, 10 }, dtype);
        builder.AddOutput("out", { 2, height, 7, channels + 10 }, dtype);
        builder.AddNode("join", "Concat", { "flat", "other" }, { "out" }).AddAttribute("axis", 3);
    } else {
        builder.MarkOutput("flat");
    }
    if (scenario == DestinationConstraintCase::kSideSplit) {
        builder.AddOutput("side", { 2, height * 7, 1 }, dtype);
        builder.AddNode("side_reader", "Add", { "left", "left" }, { "side" });
    }
    if (scenario == DestinationConstraintCase::kSideSlice) {
        builder.MarkOutput("side");
    }
    if (scenario == DestinationConstraintCase::kAnchoredSource) {
        builder.MarkOutput("root");
    }
    return builder.Build();
}

std::unordered_map<std::string, std::vector<uint8_t>> BuildDestinationConstraintInitializerData(
    DestinationConstraintCase scenario,
    int                       height) {
    const std::vector<int64_t> shape{ 2, height, 7, scenario == DestinationConstraintCase::kPartialSource ? 1 : 3 };
    std::vector<uint8_t>       bytes(shape.size() * sizeof(int64_t));
    std::memcpy(bytes.data(), shape.data(), bytes.size());
    std::unordered_map<std::string, std::vector<uint8_t>> result{
        { "shape", std::move(bytes) }
    };
    if (scenario == DestinationConstraintCase::kSideSlice) {
        for (const auto & entry : { std::make_pair("starts", int64_t{ 1 }), std::make_pair("ends", int64_t{ 3 }),
                                    std::make_pair("axes", int64_t{ 2 }) }) {
            auto & value = result[entry.first];
            value.resize(sizeof(int64_t));
            std::memcpy(value.data(), &entry.second, value.size());
        }
    }
    return result;
}

std::unique_ptr<::spacemit::framework::SpineGraph> BuildPermuteMoveConcatBlock(DLDataType dtype) {
    SpineGraphTestBuilder builder("permute_move_concat");
    builder.AddInput("x", { 1, 640, 4 }, dtype);
    builder.AddTensor("transposed", { 1, 4, 640 }, dtype);
    builder.AddNode("writer", "Transpose", { "x" }, { "transposed" }).AddAttribute("perm", std::vector<int>{ 0, 2, 1 });
    builder.AddInput("other", { 1, 4, 16 }, dtype);
    builder.AddOutput("out", { 1, 4, 656 }, dtype);
    builder.AddNode("join", "Concat", { "transposed", "other" }, { "out" }).AddAttribute("axis", 2);
    return builder.Build();
}

}  // namespace spacemit
}  // namespace onnxruntime
