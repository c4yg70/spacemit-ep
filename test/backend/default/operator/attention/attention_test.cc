// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/native_kernel.h"
#include "operator_test_utils.h"
#include "pir_item_fixture.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
struct AttentionCase {
    Precision precision;
    bool      packed, mask, scales;
};

float RoundAttention(float value, DType dtype) {
    return dtype == core::dtype::kFloat16 ? static_cast<float>(static_cast<_Float16>(value)) : value;
}

std::vector<double> AttentionReference(const std::vector<double> &  q,
                                       const std::vector<double> &  k,
                                       const std::vector<double> &  v,
                                       const std::vector<double> &  mask,
                                       DType                        dtype,
                                       bool                         packed,
                                       int64_t                      batch,
                                       int64_t                      heads,
                                       int64_t                      sequence,
                                       int64_t                      depth,
                                       int64_t                      value_depth,
                                       const std::array<float, 4> & scales) {
    const auto offset = [&](int64_t b, int64_t h, int64_t s, int64_t d, int64_t width) {
        return packed ? ((b * sequence + s) * heads + h) * width + d : ((b * heads + h) * sequence + s) * width + d;
    };
    const auto rounded = [dtype](float value) {
        return RoundAttention(value, dtype);
    };
    std::vector<double> output(v.size());
    std::vector<float>  scores(sequence), probabilities(sequence);
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t h = 0; h < heads; ++h) {
            for (int64_t row = 0; row < sequence; ++row) {
                float maximum = -std::numeric_limits<float>::infinity();
                for (int64_t col = 0; col < sequence; ++col) {
                    float dot = 0;
                    for (int64_t d = 0; d < depth; ++d) {
                        const float a = rounded(rounded(q[offset(b, h, row, d, depth)]) * scales[0]);
                        const float c = rounded(rounded(k[offset(b, h, col, d, depth)]) * scales[1]);
                        dot += a * c;
                    }
                    scores[col] = rounded(rounded(dot) * scales[3]);
                    if (!mask.empty()) {
                        scores[col] = rounded(scores[col] + mask[col]);
                    }
                    maximum = std::max(maximum, scores[col]);
                }
                float sum = 0;
                for (int64_t col = 0; col < sequence; ++col) {
                    probabilities[col] = std::exp(scores[col] - maximum);
                    sum += probabilities[col];
                }
                for (auto & value : probabilities) {
                    value = rounded(value / sum);
                }
                for (int64_t d = 0; d < value_depth; ++d) {
                    float dot = 0;
                    for (int64_t col = 0; col < sequence; ++col) {
                        dot += probabilities[col] * rounded(rounded(v[offset(b, h, col, d, value_depth)]) * scales[2]);
                    }
                    output[offset(b, h, row, d, value_depth)] = rounded(dot);
                }
            }
        }
    }
    return output;
}

class OperatorAttention : public ::testing::TestWithParam<AttentionCase> {};

TEST_P(OperatorAttention, FusedPrimitivesRespectLayoutScalesMaskAndLiveBindings) {
    const auto                 test      = GetParam();
    const bool                 quantized = test.precision == Precision::StaticInt8;
    const DType                dtype     = StorageType(test.precision);
    const DType                real      = quantized ? core::dtype::kFloat32 : dtype;
    const DType                compute   = quantized ? core::dtype::kFloat16 : dtype;
    constexpr int64_t          B = 2, H = 3, S = 19, D = 5;
    const int64_t              V      = test.packed ? D : 11;
    const Dims                 qshape = test.packed ? Dims{ B, S, H * D } : Dims{ B, H, S, D };
    const Dims                 vshape = test.packed ? Dims{ B, S, H * V } : Dims{ B, H, S, V };
    const Dims                 heads{ B, H, S, D }, values{ B, H, S, V }, kt{ B, H, D, S }, score{ B, H, S, S };
    const std::array<float, 4> scales =
        test.scales ? std::array<float, 4>{ .125f, -.75f, 1.25f, -.5f } : std::array<float, 4>{ 1, 1, 1, 1 };
    GraphBuilder builder("operator_attention");
    TensorMap    initializers;
    builder.AddOutput("y", vshape, dtype);
    if (quantized) {
        AddInitializer(builder, initializers, "xs", core::dtype::kFloat32, {}, { .0625 });
        AddInitializer(builder, initializers, "xz", core::dtype::kInt8, {}, { -3 });
        AddInitializer(builder, initializers, "ys", core::dtype::kFloat32, {}, { .03125 });
        AddInitializer(builder, initializers, "yz", core::dtype::kInt8, {}, { 7 });
    }
    std::array<std::string, 3> names;
    size_t                     index = 0;
    for (const std::string name : { "q", "k", "v" }) {
        const auto & shape = name == "v" ? vshape : qshape;
        builder.AddInput(name, shape, dtype);
        std::string input = name;
        if (quantized) {
            input = name + "_dq";
            builder.AddTensor(input, shape, real);
            builder.AddNode(input, "DequantizeLinear", { name, "xs", "xz" }, { input });
        }
        if (test.packed) {
            const auto split = name + "_split";
            const auto head  = name + "_head";
            builder.AddTensor(split, { B, S, H, D }, real);
            builder.AddNode(split, "Reshape", { input }, { split }).AddAttribute("shape", Dims{ B, S, H, D });
            builder.AddTensor(head, name == "k" ? kt : heads, real);
            builder.AddNode(head, "Transpose", { split }, { head })
                .AddAttribute("perm", name == "k" ? Dims{ 0, 2, 3, 1 } : Dims{ 0, 2, 1, 3 });
            input = head;
        }
        if (test.scales) {
            const auto factor = name + "_factor";
            AddInitializer(builder, initializers, factor, real, {}, { name == "q" ? 8. : scales[index] });
            const auto scaled = name + "_scaled";
            builder.AddTensor(scaled, test.packed && name == "k" ? kt : name == "v" ? values : heads, real);
            builder.AddNode(scaled, name == "q" ? "Div" : "Mul", { input, factor }, { scaled });
            input = scaled;
        }
        if (name == "k" && !test.packed) {
            builder.AddTensor("k_transposed", kt, real);
            builder.AddNode("k_transposed", "Transpose", { input }, { "k_transposed" })
                .AddAttribute("perm", Dims{ 0, 1, 3, 2 });
            input = "k_transposed";
        }
        names[index++] = input;
    }
    builder.AddTensor("scores", score, real);
    builder.AddNode("qk", "MatMul", { names[0], names[1] }, { "scores" });
    std::string logits = "scores";
    if (test.scales) {
        AddInitializer(builder, initializers, "qk_factor", real, {}, { scales[3] });
        builder.AddTensor("scaled_scores", score, real);
        builder.AddNode("scale_scores", "Mul", { logits, "qk_factor" }, { "scaled_scores" });
        logits = "scaled_scores";
    }
    if (test.mask) {
        builder.AddInput("mask", { 1, 1, 1, S }, real);
        builder.AddTensor("masked", score, real);
        builder.AddNode("add_mask", "Add", { logits, "mask" }, { "masked" });
        logits = "masked";
    }
    builder.AddTensor("prob", score, real);
    builder.AddNode("softmax", "Softmax", { logits }, { "prob" }).AddAttribute("axis", -1);
    const std::string out = test.packed ? "head_out" : quantized ? "real_y" : "y";
    if (out != "y") {
        builder.AddTensor(out, values, real);
    }
    builder.AddNode("pv", "MatMul", { "prob", names[2] }, { out });
    if (test.packed) {
        builder.AddTensor("merged", { B, S, H, D }, real);
        builder.AddNode("merged", "Transpose", { out }, { "merged" }).AddAttribute("perm", Dims{ 0, 2, 1, 3 });
        builder.AddNode("merge", "Reshape", { "merged" }, { "y" }).AddAttribute("shape", vshape);
    }
    if (quantized) {
        builder.AddNode("y_q", "QuantizeLinear", { out, "ys", "yz" }, { "y" });
    }
    std::vector<TensorMap>           frames;
    std::vector<std::vector<double>> references;
    for (int frame = 0; frame < 2; ++frame) {
        TensorMap                          inputs;
        std::array<std::vector<double>, 3> decoded;
        index = 0;
        for (const std::string name : { "q", "k", "v" }) {
            const auto &        shape = name == "v" ? vshape : qshape;
            std::vector<double> data(core::ShapeSize(shape));
            for (size_t i = 0; i < data.size(); ++i) {
                data[i] =
                    (static_cast<int>((i * 7 + i / 11 + frame * 13 + index * 3) % 31) - 15) * (quantized ? 1 : .0625) +
                    (quantized ? -3 : 0);
            }
            inputs.emplace(name, MakeTensor(dtype, shape, data));
            decoded[index] = Values(inputs.at(name));
            if (quantized) {
                for (auto & value : decoded[index]) {
                    value = (value + 3) * .0625;
                }
            }
            ++index;
        }
        std::vector<double> mask;
        if (test.mask) {
            mask.resize(S);
            for (int64_t s = 0; s < S; ++s) {
                mask[s] = (s % 5 - 2) * .25;
            }
            inputs.emplace("mask", MakeTensor(real, { 1, 1, 1, S }, mask));
        }
        auto expected =
            AttentionReference(decoded[0], decoded[1], decoded[2], mask, compute, test.packed, B, H, S, D, V, scales);
        if (quantized) {
            for (auto & value : expected) {
                value = std::clamp(std::nearbyint(value * 32) + 7, -128., 127.);
            }
        }
        references.push_back(std::move(expected));
        frames.push_back(std::move(inputs));
    }
    auto       graph = builder.Build();
    const auto actual =
        RunGraphSequence(std::make_unique<framework::SpineGraph>(*graph), frames, initializers, 3, "attention",
                         /*dense_accuracy_level=*/0);
    // Match the existing contrib Attention absolute gate: the public RVV
    // Softmax uses an exp approximation, including near signed-V cancellation.
    for (size_t frame = 0; frame < actual.size(); ++frame) {
        ExpectTensorNear(actual[frame].at("y"), dtype, vshape, references[frame],
                         quantized                        ? 1 :
                         compute == core::dtype::kFloat16 ? .002 :
                                                            2e-4);
    }
    if (test.precision == Precision::F32) {
        const auto default_actual = RunGraphSequence(std::move(graph), frames, initializers, 3, "attention");
        for (size_t frame = 0; frame < default_actual.size(); ++frame) {
            ExpectTensorNear(default_actual[frame].at("y"), dtype, vshape, references[frame], .002);
        }
    }
}

TEST(OperatorAttentionFusion, SoftmaxOverQueriesPreservesTheSourceReduction) {
    GraphBuilder builder("attention_over_queries");
    const auto   dtype = core::dtype::kFloat16;
    const Dims   heads{ 1, 1, 2, 1 }, scores{ 1, 1, 2, 2 };
    for (const auto * name : { "q", "k", "v" }) {
        builder.AddInput(name, heads, dtype);
    }
    builder.AddTensor("kt", { 1, 1, 1, 2 }, dtype);
    builder.AddTensor("scores", scores, dtype);
    builder.AddTensor("prob", scores, dtype);
    builder.AddOutput("y", heads, dtype);
    builder.AddNode("transpose", "Transpose", { "k" }, { "kt" }).AddAttribute("perm", Dims{ 0, 1, 3, 2 });
    builder.AddNode("qk", "MatMul", { "q", "kt" }, { "scores" });
    auto & softmax = builder.AddNode("softmax", "Softmax", { "scores" }, { "prob" });
    softmax.SetSinceVersion(13);
    softmax.AddAttribute("axis", 2);
    builder.AddNode("pv", "MatMul", { "prob", "v" }, { "y" });

    const auto   input  = MakeTensor(dtype, heads, { 0, 1 });
    const auto   result = RunGraph(builder.Build(),
                                   {
                                     { "q", input },
                                     { "k", input },
                                     { "v", input }
    },
                                   {});
    // The first query receives 1/(1+e) of the second value. Fusing a
    // last-axis Softmax here would normalize the first row to [0.5, 0.5].
    const double first  = 1.0 / (1.0 + std::exp(1.0));
    ExpectTensorNear(result.at("y"), dtype, heads, { first, 1.0 - first }, .001);
}

TEST(OperatorAttentionSchedule, CooperatesOnlyWhenShardedKvFitsPerWorker) {
    constexpr int64_t  S = 145, D = 11, V = 19;
    constexpr uint32_t workers    = 3;
    const auto         dtype      = core::dtype::kFloat32;
    const auto         make_input = [=](int64_t width, int64_t seed) {
        std::vector<double> data(S * width);
        for (int64_t i = 0; i < S * width; ++i) {
            data[i] = ((i * 13 + i / 7 + seed) % 31 - 15) * .0625;
        }
        return MakeTensor(dtype, { 1, 1, S, width }, data);
    };
    auto q = make_input(D, 0), k = make_input(D, 5), v = make_input(V, 9), y = v;
    std::fill(y.bytes.begin(), y.bytes.end(), 0xff);
    const auto view = [](Tensor & t) {
        return core::MakeTensor(t.bytes.data(), t.dtype, t.shape.size(), t.shape.data());
    };
    auto mask                     = make_input(1, 4);
    mask.shape                    = { S };
    auto                       qv = view(q), kv = view(k), vv = view(v), yv = view(y), mv = view(mask);
    const std::array<float, 4> scales{ .5f, -.75f, 1.25f, .25f };
    const auto                 expected =
        AttentionReference(Values(q), Values(k), Values(v), Values(mask), dtype, false, 1, 1, S, D, V, scales);
    PirItems          ops;
    pir::AttributeMap attrs{
        { "q_num_heads", ops.builder.int64_attr(1) }
    };
    size_t i = 0;
    for (const char * key : { "q_scale", "k_scale", "v_scale", "qk_scale" }) {
        attrs[key] = ops.builder.float_attr(scales[i++]);
    }
    auto item = ops.Wire("pd_op.attention", { &qv, &kv, &vv, &mv }, { &yv }, {}, attrs);

    // The last query group has one row. All three workers must still synchronize.
    operator_impl::NativeKernelOptions options{ 0, 128, workers, 20 * 1024 };
    item->KernelDispatch(options);
    EXPECT_EQ(item->DispatchName(), "attention_cooperative");
    std::unique_ptr<void, decltype(&spert::Free)> scratch(spert::Alloc(item->WorkspaceBytes()), &spert::Free);
    ASSERT_NE(scratch, nullptr);
    spert::Stream stream(spert::default_backend(), workers);
    auto          future = stream.launch(spert::Grid(workers), [&](spert::Context * context) {
        item->Predict(context->program_id(0), workers, context, scratch.get());
        context->sync();
    });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
    ExpectTensorNear(y, dtype, v.shape, expected, 2e-4);

    // Rebinding must drop the cooperative plan when full K/V fits or even a shard cannot fit.
    for (size_t budget : { 128 * 1024, 1024 }) {
        options.shared_mem_bytes = budget;
        item->KernelReDispatch(options);
        EXPECT_EQ(item->DispatchName(), "attention");
    }
}

TEST(OperatorAttentionSchedule, CooperativeTilesCanShareOnePhysicalWorker) {
    // Each shard fits alone. A tile holding TCM while waiting at the grid
    // barrier would prevent the second tile from ever reaching that barrier.
    constexpr int64_t  sequence = 1024, depth = 64;
    int64_t            shape[]{ 1, 1, sequence, depth };
    std::vector<float> q(sequence * depth), k(q), v(q.size(), 1.f), y(q);
    const auto         view = [&](auto & data) {
        return core::MakeTensor(data.data(), core::dtype::kFloat32, 4, shape);
    };
    auto                    qv = view(q), kv = view(k), vv = view(v), yv = view(y);
    PirItems                ops;
    const pir::AttributeMap attrs{
        { "q_num_heads", ops.builder.int64_attr(1) }
    };
    auto item = ops.Wire("pd_op.attention", { &qv, &kv, &vv }, { &yv }, {}, attrs);
    item->KernelDispatch({ 0, 128, 2, 384 * 1024 });
    ASSERT_EQ(item->DispatchName(), "attention_cooperative");
    std::unique_ptr<void, decltype(&spert::Free)> scratch(spert::Alloc(item->WorkspaceBytes()), &spert::Free);
    ASSERT_NE(scratch, nullptr);
    spert::Stream stream(spert::default_backend(), 1);
    auto          future = stream.launch(spert::Grid(2), [&](spert::Context * context) {
        item->Predict(context->program_id(), 2, context, scratch.get());
    });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
    EXPECT_TRUE(std::all_of(y.begin(), y.end(), [](float v) { return std::abs(v - 1.f) < 1e-5f; }));
}

TEST(OperatorAttentionDynamic, ResolvedGeometryUpdatesTheExistingDispatch) {
    // This graph carries the already normalized shared Attention schema. The
    // separate primitive cases above prove static frontend fusion itself.
    GraphBuilder builder("operator_attention_dynamic");
    for (const std::string name : { "q", "k", "v" }) {
        builder.AddInput(name, { -1, 3, -1, -1 }, core::dtype::kFloat32);
    }
    builder.AddOutput("y", { -1, 3, -1, -1 }, core::dtype::kFloat32);
    auto & attention = builder.AddNode("attention", "Attention", { "q", "k", "v" }, { "y" });
    attention.AddAttribute("q_num_heads", 3);
    attention.AddAttribute("kv_num_heads", 3);
    const std::array<float, 4> scales{ .5f, -.75f, 1.25f, .125f };
    size_t                     i = 0;
    for (const char * key : { "q_scale", "k_scale", "v_scale", "qk_scale" }) {
        attention.AddAttribute(key, scales[i++]);
    }
    std::vector<TensorMap> frames;
    std::vector<Tensor>    references;
    for (int frame = 0; frame < 2; ++frame) {
        const int64_t                      B = frame + 1, S = frame ? 11 : 7, D = frame ? 9 : 5, V = frame ? 6 : 3;
        TensorMap                          inputs;
        std::array<std::vector<double>, 3> decoded;
        i = 0;
        for (const std::string name : { "q", "k", "v" }) {
            const Dims          shape{ B, 3, S, name == "v" ? V : D };
            std::vector<double> data(core::ShapeSize(shape));
            for (size_t j = 0; j < data.size(); ++j) {
                data[j] = (static_cast<int>((j * 13 + j / 7 + frame * 3 + i * 5) % 23) - 11) * .0625;
            }
            inputs.emplace(name, MakeTensor(core::dtype::kFloat32, shape, data));
            decoded[i++] = Values(inputs.at(name));
        }
        references.push_back(MakeTensor(core::dtype::kFloat32, { B, 3, S, V },
                                        AttentionReference(decoded[0], decoded[1], decoded[2], {},
                                                           core::dtype::kFloat32, false, B, 3, S, D, V, scales)));
        frames.push_back(std::move(inputs));
    }
    auto       graph  = builder.Build();
    const auto actual = RunGraphSequence(std::make_unique<framework::SpineGraph>(*graph), frames, {}, 3, "attention",
                                         /*dense_accuracy_level=*/0);
    ASSERT_EQ(actual.size(), references.size());
    for (size_t frame = 0; frame < actual.size(); ++frame) {
        ExpectTensorNear(actual[frame].at("y"), core::dtype::kFloat32, references[frame].shape,
                         Values(references[frame]), 2e-4);
    }
    const auto default_actual = RunGraphSequence(std::move(graph), frames, {}, 3, "attention");
    ASSERT_EQ(default_actual.size(), references.size());
    for (size_t frame = 0; frame < default_actual.size(); ++frame) {
        ExpectTensorNear(default_actual[frame].at("y"), core::dtype::kFloat32, references[frame].shape,
                         Values(references[frame]), .002);
    }
}

INSTANTIATE_TEST_SUITE_P(FusedGraphs,
                         OperatorAttention,
                         ::testing::Values(AttentionCase{ Precision::F32, false, false, false },
                                           AttentionCase{ Precision::F16, false, false, false },
                                           AttentionCase{ Precision::F32, true, false, true },
                                           AttentionCase{ Precision::F16, true, false, true },
                                           AttentionCase{ Precision::F32, false, true, false },
                                           AttentionCase{ Precision::F16, false, true, false },
                                           AttentionCase{ Precision::StaticInt8, false, false, false }));
}  // namespace
}  // namespace spacemit::test
