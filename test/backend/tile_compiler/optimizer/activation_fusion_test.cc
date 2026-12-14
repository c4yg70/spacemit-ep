// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"
#include "paddle/common/pointwise_quantization.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include <cfenv>
#include <limits>

namespace spacemit::optimizer_test {
namespace {
std::unique_ptr<framework::SpineGraph> ConvRelu(bool expose_preactivation) {
    SpineGraphTestBuilder builder("optimizer_conv_relu");
    builder.AddInput("x", { 1, 3, 5, 4 }, core::dtype::kFloat32);
    builder.AddInitializer("w", { 6, 4, 1, 1 }, core::dtype::kFloat32);
    builder.AddTensor("conv", { 1, 3, 5, 6 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 1, 3, 5, 6 }, core::dtype::kFloat32);
    builder.AddNode("conv", "Conv", { "x", "w" }, { "conv" });
    builder.AddNode("relu", "Relu", { "conv" }, { "y" });
    if (expose_preactivation) {
        builder.MarkOutput("conv");
    }
    return builder.Build();
}
}  // namespace

TEST(OptimizerActivationFusion, TerminalReluBecomesConv2dEpilogue) {
    OptimizedGraph optimized(ConvRelu(false), {
                                                  { "w", Bytes(std::vector<float>(24, .25f)) }
    });
    const auto     convs = optimized.Forward("pd_op.conv2d_im2col_mmt4d");
    ASSERT_EQ(convs.size(), 1u);
    auto * conv = convs.front();
    EXPECT_TRUE(optimized.Forward("pd_op.relu").empty());
    EXPECT_NE(pir::IntAttr(conv, "epilogue") & paddle::dialect::SpineEpilogue::kRelu, 0);
    EXPECT_EQ(optimized.imported.outputs[0], conv->result(0));
    ASSERT_TRUE(OptimizedGraph::OwnedByInit(conv->operand_source(3)));
    const auto minimum = OptimizedGraph::PreparedSource(conv->operand_source(3));
    ASSERT_NE(minimum.defining_op(), nullptr);
    const auto fill = paddle::dialect::ReadAssignValueSplat(minimum);
    ASSERT_TRUE(fill);
    EXPECT_EQ(fill->to<double>(), 0.0);
    EXPECT_EQ(pir::ValueDims(conv->result(0)), (SpineDims{ 1, 3, 5, 6 }));
}

TEST(OptimizerActivationFusion, ExportedPreactivationPreventsEpilogueMutation) {
    OptimizedGraph optimized(ConvRelu(true), {
                                                 { "w", Bytes(std::vector<float>(24, .25f)) }
    });
    const auto     convs = optimized.Forward("pd_op.conv2d_im2col_mmt4d");
    const auto     relus = optimized.Forward("pd_op.relu");
    ASSERT_EQ(convs.size(), 1u);
    ASSERT_EQ(relus.size(), 1u);
    auto * conv = convs.front();
    // The shared dense mask always provides clip capability; absent bounds
    // represent an unactivated result even when that capability bit is set.
    EXPECT_FALSE(conv->operand_source(3));
    EXPECT_FALSE(conv->operand_source(4));
    EXPECT_EQ(relus.front()->operand_source(0), conv->result(0));
    ASSERT_EQ(optimized.imported.outputs.size(), 2u);
    EXPECT_EQ(optimized.imported.outputs[0], relus.front()->result(0));
    EXPECT_EQ(optimized.imported.outputs[1], conv->result(0));
    EXPECT_NE(optimized.imported.outputs[0], optimized.imported.outputs[1]);
}

TEST(OptimizerActivationFusion, ConstantMatmulReluRetainsTransposedLhsAndClipStaysExplicit) {
    using namespace core::dtype;
    for (const bool relu : { false, true }) {
        SpineGraphTestBuilder builder("transposed_gemm_activation");
        builder.AddInput("x", { 3, 2 }, kFloat32);
        builder.AddInitializer("w", { 3, 4 }, kFloat32);
        builder.AddTensor("dot", { 2, 4 }, kFloat32);
        builder.AddOutput("y", { 2, 4 }, kFloat32);
        builder.AddNode("dot", "Gemm", { "x", "w" }, { "dot" }).AddAttribute("transA", 1);
        auto & activation = builder.AddNode("activate", relu ? "Relu" : "Clip", { "dot" }, { "y" });
        if (!relu) {
            activation.AddAttribute("min", -1.f);
            activation.AddAttribute("max", 2.f);
        }
        const InitializerData data{
            { "w", Bytes(std::vector<float>(12, .25f)) }
        };
        auto graph = builder.Build();
        for (const bool allow_transpose : { false, true }) {
            SCOPED_TRACE(::testing::Message() << relu << ":" << allow_transpose);
            auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
            cinn::hlir::framework::TargetSpecializationOptions options;
            options.algorithms.matmul.prepacked_transpose_a = allow_transpose;
            cinn::hlir::framework::RunPassesTargetSpecialization(imported, DefaultTestTarget(), options);
            auto * output = imported.outputs.front().defining_op();
            ASSERT_NE(output, nullptr);
            const bool fused = allow_transpose && relu;
            if (!fused) {
                ASSERT_EQ(output->name(), relu ? "pd_op.relu" : "pd_op.clip");
            }
            auto * dot = fused ? output : output->operand_source(0).defining_op();
            ASSERT_NE(dot, nullptr);
            ASSERT_EQ(dot->name(), allow_transpose ? "pd_op.matmul_mmt4d_constant" : "pd_op.matmul");
            ASSERT_TRUE(dot->HasAttribute("transA"));
            EXPECT_TRUE(dot->attribute<pir::BoolAttribute>("transA").data());
            EXPECT_EQ(pir::ValueDims(dot->result(0)), (SpineDims{ 2, 4 }));
            EXPECT_TRUE(HasValidSsaOrder(*imported.program->block()));
            if (!allow_transpose) {
                continue;
            }
            EXPECT_FALSE(dot->operand_source(4));
            EXPECT_EQ(bool(dot->operand_source(3)), relu);
            if (relu) {
                EXPECT_NE(pir::IntAttr(dot, "epilogue") & paddle::dialect::SpineEpilogue::kRelu, 0);
                const auto minimum = OptimizedGraph::PreparedSource(dot->operand_source(3));
                const auto fill    = paddle::dialect::ReadAssignValueSplat(minimum);
                ASSERT_TRUE(fill);
                EXPECT_EQ(fill->to<double>(), 0.);
            }
        }
    }
}

TEST(OptimizerActivationFusion, FloatingRuntimeBoundsRequirePrivateUnclampedConv) {
    using namespace core::dtype;
    enum class Input { Private, Shared, Clamped };
    for (const auto input : { Input::Private, Input::Shared, Input::Clamped }) {
        SCOPED_TRACE(static_cast<int>(input));
        SpineGraphTestBuilder builder("runtime_clip_domain");
        const SpineDims       shape{ 1, 3, 5, 6 };
        builder.AddInput("x", { 1, 3, 5, 4 }, kFloat32);
        builder.AddInput("lo", { 1 }, kFloat32);
        builder.AddInput("hi", { 1 }, kFloat32);
        builder.AddInitializer("w", { 6, 4, 1, 1 }, kFloat32);
        builder.AddTensor("conv", shape, kFloat32);
        builder.AddOutput("y", shape, kFloat32);
        builder.AddNode("conv", "Conv", { "x", "w" }, { "conv" });
        if (input == Input::Shared) {
            builder.AddOutput("observer", shape, kFloat16);
            builder.AddNode("cast", "Cast", { "conv" }, { "observer" }).AddAttribute("to", 10);
        } else if (input == Input::Clamped) {
            builder.AddTensor("activated", shape, kFloat32);
            builder.AddNode("relu", "Relu", { "conv" }, { "activated" });
        }
        builder.AddNode("clip", "Clip", { input == Input::Clamped ? "activated" : "conv", "lo", "hi" }, { "y" });
        OptimizedGraph optimized(builder.Build(), {
                                                      { "w", Bytes(std::vector<float>(24, .25f)) }
        });
        const auto     convs = optimized.Forward("pd_op.conv2d_im2col_mmt4d");
        ASSERT_EQ(convs.size(), 1u);
        auto *     conv  = convs.front();
        const auto clips = optimized.Forward("pd_op.clip");
        ASSERT_EQ(clips.size(), input == Input::Private ? 0u : 1u);
        EXPECT_TRUE(optimized.Forward("pd_op.relu").empty());
        EXPECT_TRUE(HasValidSsaOrder(*optimized.imported.program->block()));
        if (input == Input::Private) {
            EXPECT_EQ(optimized.imported.outputs[0], conv->result(0));
            EXPECT_EQ(conv->operand_source(3), optimized.imported.inputs[1]);
            EXPECT_EQ(conv->operand_source(4), optimized.imported.inputs[2]);
        } else {
            EXPECT_EQ(optimized.imported.outputs[0], clips.front()->result(0));
            EXPECT_EQ(clips.front()->operand_source(0), conv->result(0));
            EXPECT_EQ(bool(conv->operand_source(3)), input == Input::Clamped);
            EXPECT_FALSE(conv->operand_source(4));
            if (input == Input::Shared) {
                EXPECT_EQ(optimized.imported.outputs[1].defining_op()->operand_source(0), conv->result(0));
            }
        }
    }
}

TEST(OptimizerActivationFusion, ReluAfterNegativeClipProducesZeroAtBothBounds) {
    SpineGraphTestBuilder builder("ordered_real_clamps");
    const SpineDims       shape{ 1, 3, 5, 6 };
    builder.AddInput("x", { 1, 3, 5, 4 }, core::dtype::kFloat32);
    builder.AddInitializer("w", { 6, 4, 1, 1 }, core::dtype::kFloat32);
    builder.AddTensor("conv", shape, core::dtype::kFloat32);
    builder.AddTensor("clipped", shape, core::dtype::kFloat32);
    builder.AddOutput("y", shape, core::dtype::kFloat32);
    builder.AddNode("conv", "Conv", { "x", "w" }, { "conv" });
    auto & clip = builder.AddNode("clip", "Clip", { "conv" }, { "clipped" });
    clip.AddAttribute("min", -4.f);
    clip.AddAttribute("max", -2.f);
    builder.AddNode("relu", "Relu", { "clipped" }, { "y" });
    OptimizedGraph optimized(builder.Build(), {
                                                  { "w", Bytes(std::vector<float>(24, .25f)) }
    });
    EXPECT_TRUE(optimized.Forward("pd_op.clip").empty());
    EXPECT_TRUE(optimized.Forward("pd_op.relu").empty());
    const auto * conv = optimized.imported.outputs[0].defining_op();
    ASSERT_NE(conv, nullptr);
    ASSERT_EQ(conv->name(), "pd_op.conv2d_im2col_mmt4d");
    for (const auto slot : { 3u, 4u }) {
        const auto bound = OptimizedGraph::PreparedSource(conv->operand_source(slot));
        const auto fill  = paddle::dialect::ReadAssignValueSplat(bound);
        ASSERT_TRUE(fill);
        EXPECT_EQ(fill->to<double>(), 0.);
    }
}

TEST(OptimizerActivationFusion, QuantizedClipCompositionKeepsExecutionOrderAcrossConvRanks) {
    // The compiler host's rounding mode must neither affect encoded bounds
    // nor be changed by constant evaluation. Volatile inputs prevent folding
    // this witness before the test selects each hardware rounding mode.
    const int      original_rounding = std::fegetround();
    volatile float bound = 1.5f, scale = 3.f;
    for (int rounding : { FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO }) {
        EXPECT_EQ(std::fesetround(rounding), 0);
        EXPECT_EQ(::common::pointwise_quantization::QuantizeClipBound(bound, scale, 3), 3.f);
        EXPECT_EQ(std::fegetround(), rounding);
    }
    EXPECT_EQ(std::fesetround(original_rounding), 0);
    for (int rank : { 1, 2, 3 }) {
        for (int mode : { 0, 1, 2 }) {
            const bool reverse = mode == 1;
            SCOPED_TRACE(::testing::Message() << "rank=" << rank << " mode=" << mode);
            SpineGraphTestBuilder builder("optimizer_conv_quantized_clip_sequence");
            InitializerData       data;
            SpineDims             shape{ 1 }, weight{ 4, 4 };
            shape.insert(shape.end(), rank, 2);
            shape.push_back(4);
            weight.insert(weight.end(), rank, 1);
            builder.AddInput("x", shape, core::dtype::kInt8);
            builder.AddInitializer("w", weight, core::dtype::kInt8);
            data["w"] = Bytes(std::vector<int8_t>(16, 1));
            for (const auto * name : { "xs", "ws", "ys" }) {
                builder.AddInitializer(name, { 1 }, core::dtype::kFloat32);
                data[name] = Bytes<float>({ .5f });
            }
            for (const auto * name : { "xz", "wz", "yz" }) {
                builder.AddInitializer(name, { 1 }, core::dtype::kInt8);
                data[name] = Bytes<int8_t>({ std::string(name) == "yz" ? int8_t{ 3 } : int8_t{ 0 } });
            }
            builder.AddTensor("x_real", shape, core::dtype::kFloat32);
            builder.AddTensor("w_real", weight, core::dtype::kFloat32);
            builder.AddTensor("conv_real", shape, core::dtype::kFloat32);
            builder.AddTensor("conv_codes", shape, core::dtype::kInt8);
            builder.AddNode("dx", "DequantizeLinear", { "x", "xs", "xz" }, { "x_real" });
            builder.AddNode("dw", "DequantizeLinear", { "w", "ws", "wz" }, { "w_real" });
            builder.AddNode("conv", "Conv", { "x_real", "w_real" }, { "conv_real" });
            builder.AddNode("cq", "QuantizeLinear", { "conv_real", "ys", "yz" }, { "conv_codes" });
            std::string previous = "conv_codes";
            for (int i = 0; i < 2; ++i) {
                const auto  suffix = std::to_string(i);
                const float lo     = mode == 2 ? -.25f : (i == int(reverse)) ? 0.0f : 4.0f;
                builder.AddInitializer("lo" + suffix, {}, core::dtype::kFloat32);
                builder.AddInitializer("hi" + suffix, {}, core::dtype::kFloat32);
                data["lo" + suffix] = Bytes<float>({ lo });
                data["hi" + suffix] = Bytes<float>({ mode == 2 ? .75f : lo + 2 });
                builder.AddTensor("dq" + suffix, shape, core::dtype::kFloat32);
                builder.AddTensor("clip" + suffix, shape, core::dtype::kFloat32);
                builder.AddTensor("codes" + suffix, shape, core::dtype::kInt8);
                builder.AddNode("dq" + suffix, "DequantizeLinear", { previous, "ys", "yz" }, { "dq" + suffix });
                builder.AddNode("clip" + suffix, "Clip", { "dq" + suffix, "lo" + suffix, "hi" + suffix },
                                { "clip" + suffix });
                builder.AddNode("q" + suffix, "QuantizeLinear", { "clip" + suffix, "ys", "yz" }, { "codes" + suffix });
                previous = "codes" + suffix;
            }
            builder.MarkOutput(previous);
            OptimizedGraph optimized(builder.Build(), data);
            const auto     convs = optimized.Forward("pd_op.conv" + std::to_string(rank) + "d_im2col_mmt4d");
            ASSERT_EQ(convs.size(), 1u);
            EXPECT_TRUE(optimized.Forward("pd_op.clip").empty());
            EXPECT_TRUE(optimized.Forward("pd_op.quantize_linear").empty());
            EXPECT_TRUE(optimized.Forward("pd_op.dequantize_linear").empty());
            EXPECT_EQ(optimized.imported.outputs[0], convs.front()->result(0));
            // Disjoint intervals preserve execution order. Fractional bounds
            // exercise compile-time RNE before odd output zero-point addition.
            for (size_t slot : { 3u, 4u }) {
                const auto bound = OptimizedGraph::PreparedSource(convs.front()->operand_source(slot));
                ASSERT_TRUE(bound);
                const auto fill = paddle::dialect::ReadAssignValueSplat(bound);
                ASSERT_TRUE(fill);
                const double expected = mode == 2 ? (slot == 3 ? 3.0 : 5.0) : reverse ? 7.0 : 11.0;
                EXPECT_EQ(fill->to<double>(), expected);
            }
        }
    }
}

TEST(OptimizerActivationFusion, QuantizedClipKeepsObservedOrChangedEncodingBoundary) {
    for (int mode : { 0, 1, 2, 3, 4, 5 }) {
        SCOPED_TRACE(mode);
        SpineGraphTestBuilder builder("optimizer_conv_clip_boundary");
        InitializerData       data;
        const SpineDims       shape{ 1, 2, 2, 4 }, weights{ 4, 4, 1, 1 };
        builder.AddInput("x", shape, core::dtype::kInt8);
        builder.AddInitializer("w", weights, core::dtype::kInt8);
        data["w"] = Bytes(std::vector<int8_t>(16, 1));
        for (const auto * name : { "xs", "ws", "cs", "ys" }) {
            builder.AddInitializer(name, { 1 }, core::dtype::kFloat32);
            data[name] = Bytes<float>({ mode >= 3 ? 1.f : mode == 0 && std::string(name) == "ys" ? .25f : .5f });
        }
        for (const auto * name : { "xz", "wz", "cz", "yz" }) {
            builder.AddInitializer(name, { 1 }, core::dtype::kInt8);
            data[name] = Bytes<int8_t>({ std::string(name) == "cz" || std::string(name) == "yz" ?
                                             (mode == 1 && std::string(name) == "yz" ? int8_t{ 7 } : int8_t{ 3 }) :
                                             int8_t{ 0 } });
        }
        builder.AddTensor("dx", shape, core::dtype::kFloat32);
        builder.AddTensor("dw", weights, core::dtype::kFloat32);
        builder.AddTensor("conv", shape, core::dtype::kFloat32);
        builder.AddTensor("codes", shape, core::dtype::kInt8);
        builder.AddTensor("decoded", shape, core::dtype::kFloat32);
        builder.AddTensor("clipped", shape, core::dtype::kFloat32);
        builder.AddOutput("y", shape, core::dtype::kInt8);
        builder.AddNode("dx", "DequantizeLinear", { "x", "xs", "xz" }, { "dx" });
        builder.AddNode("dw", "DequantizeLinear", { "w", "ws", "wz" }, { "dw" });
        builder.AddNode("conv", "Conv", { "dx", "dw" }, { "conv" });
        builder.AddNode("cq", "QuantizeLinear", { "conv", "cs", "cz" }, { "codes" });
        builder.AddNode("decode", "DequantizeLinear", { "codes", "cs", "cz" }, { "decoded" });
        if (mode == 5) {
            builder.AddInput("runtime_min", { 1 }, core::dtype::kFloat32);
            builder.AddNode("clip", "Clip", { "decoded", "runtime_min" }, { "clipped" });
        } else {
            auto & clip_node = builder.AddNode("clip", "Clip", { "decoded" }, { "clipped" });
            clip_node.AddAttribute("min", -.5f);
            // With unit scale, half(1.4999)=1.5 rounds to code 2, whereas
            // FP32 clip-bound conversion rounds to code 1.
            clip_node.AddAttribute("max", mode >= 3 ? 1.4999f : 1.5f);
        }
        auto & q = builder.AddNode("encode", "QuantizeLinear", { "clipped", "ys", "yz" }, { "y" });
        if (mode == 3 || mode == 4) {
            q.SetSinceVersion(23);
            q.AddAttribute("precision", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16));
        }
        if (mode == 2) {
            builder.MarkOutput("codes");
        }
        OptimizedGraph optimized(builder.Build(), data, mode == 4);
        const auto     convs = optimized.Forward("pd_op.conv2d_im2col_mmt4d");
        const auto     clips = optimized.Forward("pd_op.clip");
        ASSERT_EQ(convs.size(), 1u);
        ASSERT_EQ(clips.size(), 1u);
        if (mode == 5) {
            EXPECT_EQ(optimized.Forward("pd_op.dequantize_linear").size(), 1u);
            EXPECT_EQ(clips.front()->operand_source(1), optimized.imported.inputs[1]);
            EXPECT_EQ(optimized.imported.outputs[0].defining_op()->name(), "pd_op.quantize_linear");
            EXPECT_FALSE(convs.front()->operand_source(3));
            EXPECT_FALSE(convs.front()->operand_source(4));
            continue;
        }
        if (mode == 3) {
            // Shared specialization retains the explicit Q; Default's scoped
            // binder below may instead encode Clip, but never fold it into Conv.
            const auto quantizes = optimized.Forward("pd_op.quantize_linear");
            ASSERT_EQ(quantizes.size(), 1u);
            EXPECT_EQ(quantizes.front()->attribute<pir::StrAttribute>("quantize_dtype").AsString(), "float16");
            EXPECT_EQ(optimized.imported.outputs[0], quantizes.front()->result(0));
            EXPECT_FALSE(convs.front()->operand_source(3));
            EXPECT_FALSE(convs.front()->operand_source(4));
            continue;
        }
        if (mode == 4) {
            EXPECT_EQ(clips.front()->attribute<pir::StrAttribute>("quantize_dtype").AsString(), "float16");
        }
        ASSERT_EQ(clips.front()->num_operands(), 5u);
        EXPECT_EQ(clips.front()->operand_source(0), convs.front()->result(0));
        EXPECT_FALSE(convs.front()->operand_source(3));
        EXPECT_FALSE(convs.front()->operand_source(4));
        EXPECT_EQ(optimized.imported.outputs[0], clips.front()->result(0));
        if (mode == 2) {
            EXPECT_EQ(optimized.imported.outputs[1], convs.front()->result(0));
        }
        EXPECT_TRUE(optimized.Forward("pd_op.quantize_linear").empty());
        EXPECT_TRUE(optimized.Forward("pd_op.dequantize_linear").empty());
    }
}

TEST(OptimizerActivationFusion, CseRetainsCurrentOutputAfterClipRebuild) {
    for (bool protected_first : { false, true }) {
        SCOPED_TRACE(protected_first);
        SpineGraphTestBuilder builder("stage2_clip_output_cse");
        const SpineDims       shape{ 1, 3, 5, 6 };
        builder.AddInput("x", { 1, 3, 5, 4 }, core::dtype::kFloat32);
        builder.AddInitializer("w", { 6, 4, 1, 1 }, core::dtype::kFloat32);
        builder.AddInitializer("lo", { 1 }, core::dtype::kFloat32);
        builder.AddInitializer("hi", { 1 }, core::dtype::kFloat32);
        builder.AddTensor("first_conv", shape, core::dtype::kFloat32);
        builder.AddTensor("first_clip", shape, core::dtype::kFloat32);
        builder.AddTensor("second_conv", shape, core::dtype::kFloat32);
        builder.AddOutput("second_clip", shape, core::dtype::kFloat32);
        builder.AddOutput("first_cast", shape, core::dtype::kFloat16);
        builder.AddNode("first_conv", "Conv", { "x", "w" }, { "first_conv" });
        builder.AddNode("first_clip", "Clip", { "first_conv", "lo", "hi" }, { "first_clip" });
        builder.AddNode("first_cast", "Cast", { "first_clip" }, { "first_cast" }).AddAttribute("to", 10);
        builder.AddNode("second_conv", "Conv", { "x", "w" }, { "second_conv" });
        builder.AddNode("second_clip", "Clip", { "second_conv", "lo", "hi" }, { "second_clip" });
        auto            graph = builder.Build();
        InitializerData data{
            { "w", Bytes(std::vector<float>(24, .25f)) },
            { "lo", Bytes<float>({ 0.f }) },
            { "hi", Bytes<float>({ 1.f }) }
        };
        auto   imported    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        // Pin each legal schedule explicitly: a protected canonical result can
        // absorb a later duplicate; a later protected result must stay live.
        auto * first_clip  = imported.outputs.at(1).defining_op()->operand_source(0).defining_op();
        auto * second_clip = imported.outputs.at(0).defining_op();
        auto * first_conv  = first_clip->operand_source(0).defining_op();
        auto * second_conv = second_clip->operand_source(0).defining_op();
        ASSERT_EQ(first_clip->name(), "pd_op.clip");
        ASSERT_EQ(second_clip->name(), "pd_op.clip");
        auto * earlier_conv = protected_first ? second_conv : first_conv;
        auto * earlier_clip = protected_first ? second_clip : first_clip;
        auto * later_conv   = protected_first ? first_conv : second_conv;
        earlier_conv->MoveTo(imported.program->block(), *later_conv);
        earlier_clip->MoveTo(imported.program->block(), *later_conv);
        auto * cast = imported.outputs.at(1).defining_op();
        cast->MoveTo(imported.program->block(), imported.program->block()->end());
        ASSERT_TRUE(HasValidSsaOrder(*imported.program->block()));
        // Exercise Stage2 itself: frontend CSE must not erase the duplicate before
        // specialization/Clip replace the graph output's defining operation.
        cinn::hlir::framework::RunPassesTargetSpecialization(imported, DefaultTestTarget());
        std::vector<pir::Value>       live_results;
        std::vector<pir::Operation *> convs;
        for (auto & op : *imported.program->block()) {
            EXPECT_NE(op.name(), "pd_op.clip");
            if (op.name() == "pd_op.conv2d_im2col_mmt4d") {
                convs.push_back(&op);
            }
            for (uint32_t i = 0; i < op.num_results(); ++i) {
                live_results.push_back(op.result(i));
            }
        }
        ASSERT_EQ(imported.outputs.size(), 2u);
        // Compare handles before dereferencing: stale-output CSE can leave a freed
        // producer behind. Both exported handles must still belong to live IR.
        for (const auto output : imported.outputs) {
            ASSERT_NE(std::find(live_results.begin(), live_results.end(), output), live_results.end());
        }
        ASSERT_EQ(convs.size(), protected_first ? 1u : 2u);
        cast = imported.outputs[1].defining_op();
        ASSERT_EQ(cast->name(), "pd_op.cast");
        EXPECT_EQ(cast->operand_source(0) == imported.outputs[0], protected_first);
    }
}

TEST(OptimizerActivationFusion, FloatingClipDoesNotTreatInvalidConstantsAsRuntimeBounds) {
    for (int mode : { 0, 1, 2, 3 }) {
        SCOPED_TRACE(mode);
        SpineGraphTestBuilder builder("stage2_float_clip_bound_validity");
        builder.AddInput("x", { 1, 3, 5, 4 }, core::dtype::kFloat32);
        builder.AddInitializer("w", { 6, 4, 1, 1 }, core::dtype::kFloat32);
        if (mode >= 2) {
            builder.AddInput("minimum", { 1 }, core::dtype::kFloat32);
        } else {
            builder.AddInitializer("minimum", { 1 }, mode == 0 ? core::dtype::kFloat32 : core::dtype::kInt32);
        }
        builder.AddTensor("conv", { 1, 3, 5, 6 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 1, 3, 5, 6 }, core::dtype::kFloat32);
        builder.AddNode("conv", "Conv", { "x", "w" }, { "conv" });
        auto & clip_node = builder.AddNode("clip", "Clip", { "conv", "minimum" }, { "y" });
        // Forwarding only runtime operands must not drop an attribute bound.
        if (mode == 3) {
            clip_node.AddAttribute("max", 1.f);
        }
        auto            graph = builder.Build();
        InitializerData data{
            { "w", Bytes(std::vector<float>(24, .25f)) }
        };
        if (mode == 0) {
            data["minimum"] = Bytes<float>({ std::numeric_limits<float>::quiet_NaN() });
        }
        if (mode == 1) {
            data["minimum"] = Bytes<int32_t>({ 0 });
        }
        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        cinn::hlir::framework::RunPassesTargetSpecialization(imported, DefaultTestTarget());
        size_t           clips = 0;
        pir::Operation * conv  = nullptr;
        for (auto & op : *imported.program->block()) {
            if (op.name() == "pd_op.clip") {
                ++clips;
            }
            if (op.name() == "pd_op.conv2d_im2col_mmt4d") {
                conv = &op;
            }
        }
        ASSERT_NE(conv, nullptr);
        EXPECT_EQ(clips, mode == 2 ? 0u : 1u);
        if (mode == 2) {
            EXPECT_EQ(conv->operand_source(3), imported.inputs[1]);
        } else {
            EXPECT_FALSE(conv->operand_source(3));
        }
    }
}

}  // namespace spacemit::optimizer_test
