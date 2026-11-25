// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/yolo_decode_fusion_pass.h"
#include "paddle/pir/include/pass/pass_manager.h"
#include <sstream>

namespace spacemit::optimizer_test {
namespace {
struct DecodeGraph {
    std::unique_ptr<framework::SpineGraph>      graph;
    cinn::tile_compiler::SpineGraphImportResult imported;
    pir::Value                                  divisor;

    DecodeGraph(DLDataType dtype, SpineDims divisor_shape, bool constant_divisor, bool expose_probability = false) {
        SpineGraphTestBuilder builder("optimizer_yolo_decode");
        InitializerData       data;
        builder.AddInput("raw", { 1, 19, 7 }, dtype);
        builder.AddInput("left_offset", { 1, 2, 7 }, dtype);
        builder.AddInput("right_offset", { 1, 2, 7 }, dtype);
        builder.AddInput("scale", { 1, 7 }, dtype);
        if (constant_divisor) {
            builder.AddInitializer("divisor", divisor_shape, dtype);
            data["divisor"] = dtype == core::dtype::kFloat16 ? Bytes<_Float16>({ 2 }) : Bytes<float>({ 2 });
        } else {
            builder.AddInput("divisor", divisor_shape, dtype);
        }
        builder.AddInitializer("projection", { 1, 4, 1, 1 }, dtype);
        data["projection"] =
            dtype == core::dtype::kFloat16 ? Bytes<_Float16>({ 0, 1, 2, 3 }) : Bytes<float>({ 0, 1, 2, 3 });
        const auto control = [&](const std::string & name, const SpineDims & values) {
            builder.AddInitializer(name, { static_cast<int64_t>(values.size()) }, core::dtype::kInt64);
            data[name] = Bytes(values);
        };
        control("sections", { 16, 3 });
        control("shape1", { 1, 4, 4, 7 });
        control("shape2", { 1, 4, 7 });
        control("axis", { 1 });
        control("start", { 0 });
        control("middle", { 2 });
        control("end", { 4 });
        const auto add = [&](const std::string & name, const std::string & op, const SpineDims & shape,
                             std::vector<std::string> inputs) -> framework::SpineNode & {
            builder.AddTensor(name, shape, dtype);
            return builder.AddNode(name, op, std::move(inputs), { name });
        };
        builder.AddTensor("bins", { 1, 16, 7 }, dtype);
        builder.AddTensor("classes", { 1, 3, 7 }, dtype);
        builder.AddNode("split", "Split", { "raw", "sections" }, { "bins", "classes" }).AddAttribute("axis", 1);
        add("scores", "Sigmoid", { 1, 3, 7 }, { "classes" });
        add("distribution", "Reshape", { 1, 4, 4, 7 }, { "bins", "shape1" });
        add("probability", "Softmax", { 1, 4, 4, 7 }, { "distribution" }).AddAttribute("axis", 2);
        add("transposed", "Transpose", { 1, 4, 7, 4 }, { "probability" }).AddAttribute("perm", SpineDims{ 0, 1, 3, 2 });
        auto & conv     = add("projected", "Conv", { 1, 4, 7, 1 }, { "transposed", "projection" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", SpineDims{ 1, 1 });
        conv.AddAttribute("strides", SpineDims{ 1, 1 });
        conv.AddAttribute("pads", SpineDims{ 0, 0, 0, 0 });
        add("reordered", "Transpose", { 1, 1, 4, 7 }, { "projected" }).AddAttribute("perm", SpineDims{ 0, 3, 1, 2 });
        add("distance", "Reshape", { 1, 4, 7 }, { "reordered", "shape2" });
        add("first", "Slice", { 1, 2, 7 }, { "distance", "start", "middle", "axis" });
        add("second", "Slice", { 1, 2, 7 }, { "distance", "middle", "end", "axis" });
        add("left", "Sub", { 1, 2, 7 }, { "left_offset", "first" });
        add("right", "Add", { 1, 2, 7 }, { "right_offset", "second" });
        add("width", "Sub", { 1, 2, 7 }, { "right", "left" });
        add("sum", "Add", { 1, 2, 7 }, { "left", "right" });
        add("center", "Div", { 1, 2, 7 }, { "sum", "divisor" });
        add("boxes", "Concat", { 1, 4, 7 }, { "center", "width" }).AddAttribute("axis", 1);
        add("scaled", "Mul", { 1, 4, 7 }, { "boxes", "scale" });
        add("decoded", "Concat", { 1, 7, 7 }, { "scaled", "scores" }).AddAttribute("axis", 1);
        builder.MarkOutput("decoded");
        add("observed_divisor", "Neg", divisor_shape, { "divisor" });
        builder.MarkOutput("observed_divisor");
        if (expose_probability) {
            builder.MarkOutput("probability");
        }
        graph = builder.Build();
        cinn::tile_compiler::SpineGraphImportOptions options;
        options.activation_layout       = cinn::tile_compiler::ActivationLayout::kChannelsLast;
        options.preserve_logical_scalar = true;
        imported                        = cinn::tile_compiler::SpineGraphImporter::Import(*graph, data, options);
        const auto & names              = constant_divisor ? imported.initializer_names : imported.input_names;
        const auto & values             = constant_divisor ? imported.initializers : imported.inputs;
        divisor                         = values.at(std::find(names.begin(), names.end(), "divisor") - names.begin());
    }

    std::vector<pir::Operation *> Find(const std::string & name) const {
        std::vector<pir::Operation *> result;
        for (auto & op : *imported.program->block()) {
            if (op.name() == name) {
                result.push_back(&op);
            }
        }
        return result;
    }

    void Fuse() {
        pir::PassManager pm(imported.program->module_op().ir_context());
        auto             pass = pir::CreateYoloDecodeFusionPass();
        pass->SetNotOwned<pir::QuantizationContext>(pir::kQuantizationContextAttr, &imported.quantization_context);
        pass->SetNotOwned<std::vector<pir::Value>>(pir::kGraphOutputsAttr, &imported.outputs);
        pm.AddPass(std::move(pass));
        ASSERT_TRUE(pm.Run(imported.program.get()));
    }

    std::string Snapshot() const {
        std::ostringstream text;
        imported.program->Print(text);
        return text.str();
    }
};
}  // namespace

TEST(OptimizerYoloDecodeFusion, ScalarInitializerFusesThroughSharedPipelines) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const bool default_consumer : { false, true }) {
            DecodeGraph graph(dtype, {}, true);
            ASSERT_TRUE(pir::ValueDims(graph.divisor).empty());
            if (default_consumer) {
                cinn::tile_compiler::FrontendOptimizer::Optimize(graph.imported, DefaultTestTarget());
            } else {
                cinn::tile_compiler::RunPassesFrontendCommon(graph.imported);
                cinn::hlir::framework::RunPassesTargetSpecialization(graph.imported, DefaultTestTarget());
            }
            const auto fused = graph.Find("pd_op.yolo_decode");
            ASSERT_EQ(fused.size(), 1u);
            EXPECT_EQ(pir::ValueDims(fused.front()->operand_source(4)), SpineDims{ 1 });
            EXPECT_TRUE(graph.Find("pd_op.softmax").empty());
            EXPECT_TRUE(graph.Find("pd_op.conv2d").empty());
        }
    }
}

TEST(OptimizerYoloDecodeFusion, LiveDivisorViewPreservesOtherObservers) {
    for (const auto & shape : { SpineDims{}, SpineDims{ 1 } }) {
        DecodeGraph graph(core::dtype::kFloat32, shape, false);
        const auto  source_type = graph.divisor.type().cast<pir::DenseTensorType>();
        graph.Fuse();
        const auto fused = graph.Find("pd_op.yolo_decode");
        ASSERT_EQ(fused.size(), 1u);
        const auto operand = fused.front()->operand_source(4);
        EXPECT_EQ(pir::ValueDims(operand), SpineDims{ 1 });
        EXPECT_EQ(graph.divisor.type(), source_type);
        ASSERT_EQ(graph.Find("pd_op.neg").size(), 1u);
        EXPECT_EQ(graph.Find("pd_op.neg").front()->operand_source(0), graph.divisor);
        if (shape.empty()) {
            ASSERT_NE(operand.defining_op(), nullptr);
            EXPECT_EQ(operand.defining_op()->name(), "pd_op.reshape");
            EXPECT_EQ(operand.defining_op()->operand_source(0), graph.divisor);
            const auto view_type = operand.type().cast<pir::DenseTensorType>();
            EXPECT_EQ(view_type.dtype(), source_type.dtype());
            EXPECT_EQ(view_type.data_layout(), source_type.data_layout());
            EXPECT_EQ(view_type.lod(), source_type.lod());
            EXPECT_EQ(view_type.offset(), source_type.offset());
        } else {
            EXPECT_EQ(operand, graph.divisor);
            EXPECT_TRUE(graph.Find("pd_op.reshape").empty());
        }
        const auto snapshot = graph.Snapshot();
        graph.Fuse();
        EXPECT_EQ(graph.Snapshot(), snapshot);
        cinn::tile_compiler::FrontendOptimizer::Optimize(graph.imported, DefaultTestTarget());
        ASSERT_EQ(graph.Find("pd_op.yolo_decode").size(), 1u);
    }
}

TEST(OptimizerYoloDecodeFusion, IntegerWidthsPreserveTheAxisAndGeometryChecks) {
    for (const bool valid_axis : { true, false }) {
        DecodeGraph graph(core::dtype::kFloat32, { 1 }, false);
        auto *      softmax = graph.Find("pd_op.softmax").front();
        auto *      ctx     = softmax->ir_context();
        softmax->set_attribute("axis", valid_axis ? pir::Attribute(pir::Int64Attribute::get(ctx, -2)) :
                                                    pir::Attribute(pir::FloatAttribute::get(ctx, 2.f)));
        auto * conv = graph.Find("pd_op.conv2d").front();
        conv->set_attribute("groups", pir::Int32Attribute::get(ctx, 1));
        conv->set_attribute("strides", pir::ArrayAttribute::get(ctx, { pir::Int32Attribute::get(ctx, 1),
                                                                       pir::Int64Attribute::get(ctx, 1) }));
        const auto before = graph.Snapshot();
        graph.Fuse();
        EXPECT_EQ(graph.Find("pd_op.yolo_decode").size(), valid_axis ? 1u : 0u);
        if (!valid_axis) {
            EXPECT_EQ(graph.Snapshot(), before);
        }
    }
}

TEST(OptimizerYoloDecodeFusion, NonScalarBroadcastDivisorRemainsUnfused) {
    DecodeGraph graph(core::dtype::kFloat32, { 7 }, false);
    const auto  before = graph.Snapshot();
    graph.Fuse();
    EXPECT_TRUE(graph.Find("pd_op.yolo_decode").empty());
    EXPECT_EQ(graph.Snapshot(), before);
}

TEST(OptimizerYoloDecodeFusion, EscapingIntermediateRejectsWithoutInsertingScalarView) {
    DecodeGraph graph(core::dtype::kFloat32, {}, false, true);
    const auto  before = graph.Snapshot();
    graph.Fuse();
    EXPECT_TRUE(graph.Find("pd_op.yolo_decode").empty());
    EXPECT_EQ(graph.Snapshot(), before);
}
}  // namespace spacemit::optimizer_test
