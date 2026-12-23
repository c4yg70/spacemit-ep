// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/native_kernel.h"
#include "backend/default/spine_default_capability.h"
#include "common/se_module_test_graph.h"
#include "operator_test_utils.h"
#include "pir_item_fixture.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {

// =============================================================================
// Attention (Fused QKV / Softmax / Cooperative Schedule / Dynamic)
// =============================================================================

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

INSTANTIATE_TEST_SUITE_P(Fast,
                         OperatorAttention,
                         ::testing::Values(AttentionCase{ Precision::F32, false, false, false },
                                           AttentionCase{ Precision::F16, false, false, false },
                                           AttentionCase{ Precision::F32, true, false, true },
                                           AttentionCase{ Precision::F16, true, false, true },
                                           AttentionCase{ Precision::F32, false, true, false },
                                           AttentionCase{ Precision::F16, false, true, false },
                                           AttentionCase{ Precision::StaticInt8, false, false, false }));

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

TEST(OperatorAttentionSchedule, CooperativeTilesCanShareOnePhysicalWorker_Full) {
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

// =============================================================================
// RotaryEmbedding
// =============================================================================

class OperatorRotary : public ::testing::TestWithParam<std::tuple<DType, bool, bool>> {};

TEST_P(OperatorRotary, RotatesEveryBatchCacheAndPreservesUnrotatedSuffix) {
    const auto [dtype, interleaved, rank_four] = GetParam();
    const Dims   shape                         = rank_four ? Dims{ 2, 2, 3, 6 } : Dims{ 2, 3, 12 };
    GraphBuilder builder("rotary_embedding");
    builder.AddInput("x", shape, dtype);
    builder.AddInput("cos", { 2, 3, 2 }, dtype);
    builder.AddInput("sin", { 2, 3, 2 }, dtype);
    builder.AddOutput("y", shape, dtype);
    auto & node = builder.AddNode("rotary", "RotaryEmbedding", { "x", "cos", "sin" }, { "y" });
    node.SetSinceVersion(23);
    node.AddAttribute("num_heads", 2);
    node.AddAttribute("rotary_embedding_dim", 4);
    node.AddAttribute("interleaved", int(interleaved));
    std::vector<TensorMap>           frames;
    std::vector<std::vector<double>> references;
    const auto                       round = [&](double value) {
        return Values(MakeTensor(dtype, {}, { value })).front();
    };
    for (int frame = 0; frame < 2; ++frame) {
        std::vector<double> input(72), cosine(12), sine(12);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = round((int(i % 17) - 8 + frame) * 0.173 + (i % 3) * 0.007);
        }
        for (size_t i = 0; i < cosine.size(); ++i) {
            cosine[i] = round(0.3125 + (i % 5) * 0.119);
            sine[i]   = round((int(i % 7) - 3 + frame) * 0.137 + 0.021);
        }
        auto expected                = input;
        bool staged_rounding_matters = false;
        for (int b = 0; b < 2; ++b) {
            for (int h = 0; h < 2; ++h) {
                for (int s = 0; s < 3; ++s) {
                    const int base = rank_four ? ((b * 2 + h) * 3 + s) * 6 : ((b * 3 + s) * 2 + h) * 6;
                    for (int r = 0; r < 2; ++r) {
                        const int first  = base + (interleaved ? r * 2 : r);
                        const int second = first + (interleaved ? 1 : 2);
                        const int cache  = (b * 3 + s) * 2 + r;
                        // Existing project Rotary rounds each product to the
                        // tensor dtype before its final add/subtract.
                        expected[first] =
                            round(round(input[first] * cosine[cache]) - round(input[second] * sine[cache]));
                        expected[second] =
                            round(round(input[first] * sine[cache]) + round(input[second] * cosine[cache]));
                        staged_rounding_matters |=
                            expected[first] != round(input[first] * cosine[cache] - input[second] * sine[cache]);
                    }
                }
            }
        }
        if (dtype == core::dtype::kFloat16) {
            EXPECT_TRUE(staged_rounding_matters);
        }
        frames.push_back({
            { "x",   MakeTensor(dtype, shape,       input)  },
            { "cos", MakeTensor(dtype, { 2, 3, 2 }, cosine) },
            { "sin", MakeTensor(dtype, { 2, 3, 2 }, sine)   }
        });
        references.push_back(expected);
    }
    const auto actual = RunGraphSequence(builder.Build(), frames, {}, 3);
    for (size_t frame = 0; frame < actual.size(); ++frame) {
        ExpectTensorNear(actual[frame].at("y"), dtype, shape, references[frame], 0);
    }
}

INSTANTIATE_TEST_SUITE_P(Fast,
                         OperatorRotary,
                         ::testing::Combine(::testing::Values(core::dtype::kFloat32, core::dtype::kFloat16),
                                            ::testing::Bool(),
                                            ::testing::Bool()));

// =============================================================================
// Squeeze-and-Excitation (SEModule)
// =============================================================================

struct SECase {
    DType       dtype;
    int64_t     batch, channels, hidden;
    std::string activation0, activation1;
    bool        rebind_batch{ false };
};

class OperatorSEModule : public ::testing::TestWithParam<SECase> {};

TEST_P(OperatorSEModule, FusedAttentionMatchesSourceGraphArithmetic) {
    const auto    test    = GetParam();
    const int64_t spatial = 7 * 13;
    const Dims    shape{ test.batch, 7, 13, test.channels };
    GraphBuilder  builder("se_module");
    TensorMap     initializers;
    const int64_t batch = test.rebind_batch ? -1 : test.batch;
    builder.AddInput("x", { batch, 7, 13, test.channels }, test.dtype);
    builder.AddOutput("y", { batch, 7, 13, test.channels }, test.dtype);
    const auto pattern = [](int64_t count, int seed, double scale) {
        std::vector<double> values(count);
        for (int64_t i = 0; i < count; ++i) {
            values[i] = (static_cast<int>((i * seed + 3) % 23) - 11) * scale;
        }
        return values;
    };
    const auto x = MakeTensor(test.dtype, shape, pattern(core::ShapeSize(shape), 7, .125));
    AddInitializer(builder, initializers, "w0", test.dtype, { test.hidden, test.channels, 1, 1 },
                   pattern(test.hidden * test.channels, 5, .03125));
    AddInitializer(builder, initializers, "w1", test.dtype, { test.channels, test.hidden, 1, 1 },
                   pattern(test.channels * test.hidden, 11, .0625));
    AddInitializer(builder, initializers, "b0", test.dtype, { test.hidden }, pattern(test.hidden, 13, .0625));
    AddInitializer(builder, initializers, "b1", test.dtype, { test.channels }, pattern(test.channels, 17, .03125));
    builder.AddTensor("pooled", { batch, 1, 1, test.channels }, test.dtype);
    builder.AddNode("gap", "GlobalAveragePool", { "x" }, { "pooled" }).OpDomain() = framework::kMSInternalNHWCDomain;
    const auto fc = [&](const std::string & in, const std::string & out, int stage, int64_t channels) {
        builder.AddTensor(out, { batch, 1, 1, channels }, test.dtype);
        auto & conv =
            builder.AddNode(out, "Conv", { in, "w" + std::to_string(stage), "b" + std::to_string(stage) }, { out });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", std::vector<int>{ 1, 1 });
        conv.AddAttribute("strides", std::vector<int>{ 1, 1 });
        conv.AddAttribute("pads", std::vector<int>{ 0, 0, 0, 0 });
        conv.AddAttribute("dilations", std::vector<int>{ 1, 1 });
        conv.AddAttribute("group", 1);
    };
    const auto activation = [&](const std::string & in, const std::string & out, const std::string & kind,
                                int64_t channels) {
        const Dims dims{ batch, 1, 1, channels };
        builder.AddTensor(out, dims, test.dtype);
        if (kind == "swish") {
            builder.AddTensor(out + "_sigmoid", dims, test.dtype);
            builder.AddNode(out + "_sigmoid", "Sigmoid", { in }, { out + "_sigmoid" });
            builder.AddNode(out, "Mul", { in, out + "_sigmoid" }, { out });
        } else {
            builder.AddNode(out, kind == "relu" ? "Relu" : "Sigmoid", { in }, { out });
        }
    };
    fc("pooled", "fc0", 0, test.hidden);
    activation("fc0", "hidden", test.activation0, test.hidden);
    fc("hidden", "fc1", 1, test.channels);
    activation("fc1", "gate", test.activation1, test.channels);
    builder.AddNode("scale_feature", "Mul", { "x", "gate" }, { "y" });

    const auto values = Values(x), w0 = Values(initializers.at("w0")), w1 = Values(initializers.at("w1"));
    const auto b0 = Values(initializers.at("b0")), b1 = Values(initializers.at("b1"));
    const auto round = [&](double value) {
        return Values(MakeTensor(test.dtype, {}, { value }))[0];
    };
    const auto activate = [&](double value, const std::string & kind) {
        return round(kind == "relu"    ? std::max(0., value) :
                     kind == "sigmoid" ? 1 / (1 + std::exp(-value)) :
                                         value / (1 + std::exp(-value)));
    };
    std::vector<double> expected(values.size());
    for (int64_t b = 0; b < test.batch; ++b) {
        std::vector<double> pooled(test.channels), hidden(test.hidden), gate(test.channels);
        for (int64_t c = 0; c < test.channels; ++c) {
            double sum = 0;
            for (int64_t s = 0; s < spatial; ++s) {
                sum += values[(b * spatial + s) * test.channels + c];
            }
            pooled[c] = round(sum / spatial);
        }
        for (int64_t h = 0; h < test.hidden; ++h) {
            double value = b0[h];
            for (int64_t c = 0; c < test.channels; ++c) {
                value += pooled[c] * w0[h * test.channels + c];
            }
            hidden[h] = activate(round(value), test.activation0);
        }
        for (int64_t c = 0; c < test.channels; ++c) {
            double value = b1[c];
            for (int64_t h = 0; h < test.hidden; ++h) {
                value += hidden[h] * w1[c * test.hidden + h];
            }
            gate[c] = activate(round(value), test.activation1);
        }
        for (int64_t s = 0; s < spatial; ++s) {
            for (int64_t c = 0; c < test.channels; ++c) {
                const auto i = (b * spatial + s) * test.channels + c;
                expected[i]  = round(values[i] * gate[c]);
            }
        }
    }
    if (test.rebind_batch) {
        // Reuse all operations and prepared weights across 1 -> 2 -> 1. The
        // previous concrete result must not constrain the next symbolic batch.
        auto doubled = x;
        doubled.shape[0] *= 2;
        doubled.bytes.insert(doubled.bytes.end(), x.bytes.begin(), x.bytes.end());
        auto reference = expected;
        reference.insert(reference.end(), expected.begin(), expected.end());
        auto frames = RunGraphSequence(builder.Build(), { { { "x", x } }, { { "x", doubled } }, { { "x", x } } },
                                       initializers, 3, "se_module");
        ASSERT_EQ(frames.size(), 3u);
        ExpectTensorNear(frames[0].at("y"), test.dtype, shape, expected, 3e-6, 2e-5);
        ExpectTensorNear(frames[1].at("y"), test.dtype, doubled.shape, reference, 3e-6, 2e-5);
        ExpectTensorNear(frames[2].at("y"), test.dtype, shape, expected, 3e-6, 2e-5);
        return;
    }
    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "x", x }
    },
                                 initializers, 3, "se_module");
    ExpectTensorNear(actual.at("y"), test.dtype, shape, expected, test.dtype == core::dtype::kFloat16 ? 2e-3 : 3e-6,
                     test.dtype == core::dtype::kFloat16 ? 3e-3 : 2e-5);
}

std::vector<SECase> SEFastCases() {
    std::vector<SECase> cases;
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const auto & activation : { "swish", "relu", "sigmoid" }) {
            cases.push_back({ dtype, 1, 35, 9, activation, "sigmoid" });
        }
    }
    cases.push_back({ core::dtype::kFloat32, 1, 35, 9, "relu", "sigmoid", true });
    return cases;
}

std::vector<SECase> SEFullCases() {
    std::vector<SECase> cases;
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const auto & activation : { "swish", "relu", "sigmoid" }) {
            cases.push_back({ dtype, 4, 64, 16, "swish", activation });
        }
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(Fast, OperatorSEModule, ::testing::ValuesIn(SEFastCases()));
INSTANTIATE_TEST_SUITE_P(Full, OperatorSEModule, ::testing::ValuesIn(SEFullCases()));

TEST(OperatorSEModuleInt8, HalfInteriorUsesRealWeightsAndPreservesBoundaryEncodings) {
    using Q = QuantizedSEGraph;
    for (const int activation : { 0, 1, 2 }) {
        const bool swish = activation == 1;
        Q          source(true, swish, false, true, activation == 2);
        TensorMap  initializers;
        for (auto * value : source.graph->GetGraphInitializers()) {
            initializers.emplace(value->Name(), Tensor{ value->Type(), value->Dim(), source.data.at(value->Name()) });
        }
        const Dims          shape{ Q::batch, 3, 5, Q::channels };
        std::vector<double> x(core::ShapeSize(shape)), expected(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = (i * 13 + 5) % 151 - 72.;
        }
        const auto half = [](double value) {
            return Values(MakeTensor(core::dtype::kFloat16, {}, { value }))[0];
        };
        const auto quantize = [](double value, float scale, int8_t zero) {
            return std::clamp(double(std::nearbyint(float(value) / scale)) + zero, -128., 127.);
        };
        for (int64_t batch = 0; batch < Q::batch; ++batch) {
            std::vector<double> pooled(Q::channels), hidden(Q::hidden), gate(Q::channels);
            for (int64_t c = 0; c < Q::channels; ++c) {
                double sum = 0;
                for (int64_t s = 0; s < Q::spatial; ++s) {
                    sum += x[(batch * Q::spatial + s) * Q::channels + c] - Q::input_zero;
                }
                pooled[c] = half(sum * Q::input_scale / Q::spatial);
            }
            for (int64_t h = 0; h < Q::hidden; ++h) {
                double value = half(source.b0[h] * source.bs0[h]);
                for (int64_t c = 0; c < Q::channels; ++c) {
                    value += pooled[c] * half((source.w0[h * Q::channels + c] - source.w0_zero) * source.ws0[h]);
                }
                value     = half(value);
                hidden[h] = half(swish ? value / (1 + std::exp(-value)) : std::max(0., value));
            }
            for (int64_t c = 0; c < Q::channels; ++c) {
                double value = half(source.b1[c] * source.bs1[c]);
                for (int64_t h = 0; h < Q::hidden; ++h) {
                    value += hidden[h] * half(source.w1[c * Q::hidden + h] * source.ws1[c]);
                }
                gate[c] = quantize(half(1 / (1 + std::exp(-half(value)))), Q::gate_scale, Q::gate_zero);
            }
            for (int64_t s = 0; s < Q::spatial; ++s) {
                for (int64_t c = 0; c < Q::channels; ++c) {
                    const auto i = (batch * Q::spatial + s) * Q::channels + c;
                    expected[i] =
                        quantize((x[i] - Q::input_zero) * Q::input_scale * (gate[c] - Q::gate_zero) * Q::gate_scale,
                                 Q::output_scale, Q::output_zero);
                }
            }
        }
        const auto actual = RunGraph(std::move(source.graph),
                                     {
                                         { "x", MakeTensor(core::dtype::kInt8, shape, x) }
        },
                                     initializers, 3, "se_module");
        // Half activation implementations may choose adjacent gate bins.
        ExpectTensorNear(actual.at("y"), core::dtype::kInt8, shape, expected, 1);
    }
}

// =============================================================================
// YoloDecode
// =============================================================================

struct DecodeCase {
    DType dtype;
    bool  large;
};

float RoundDecode(double value, DType dtype) {
    return dtype == core::dtype::kFloat16 ? float(_Float16(value)) : float(value);
}

class OperatorYoloDecode : public ::testing::TestWithParam<DecodeCase> {};

TEST(OperatorYoloDecodeImport, UsesFunctionProjectionOffsetsAndCenterDivisor) {
    using namespace core::dtype;
    GraphBuilder builder("custom_yolo_decode");
    TensorMap    initializers;
    builder.AddInput("raw", { 1, 9, 2 }, kFloat16);
    AddInitializer(builder, initializers, "projection", kFloat32, { 2 }, { 1, 3 });
    builder.AddInput("left", { 1, 2, 2 }, kFloat32);
    builder.AddInput("right", { 1, 2, 2 }, kFloat32);
    builder.AddInput("scale", { 1, 2 }, kFloat32);
    builder.AddOutput("y", { -1, -1, -1 }, kFloat16);
    auto & node = builder.AddNode("decode", "YoloDecode", { "raw", "projection", "left", "right", "scale" }, { "y" });
    node.OpDomain() = "spacemit_functions";
    node.SetSinceVersion(1);
    node.AddAttribute("num_class", 1);
    node.AddAttribute("reg_max", 2);

    // Equal bin logits project to (1 + 3) / 2 on all four sides.
    std::vector<double> raw(18, 0.);
    raw.back() = std::log(3.);
    TensorMap inputs{
        { "raw",   MakeTensor(kFloat16, { 1, 9, 2 }, raw)              },
        { "left",  MakeTensor(kFloat32, { 1, 2, 2 }, { 2, 4, 7, 9 })   },
        { "right", MakeTensor(kFloat32, { 1, 2, 2 }, { 5, 9, 11, 15 }) },
        { "scale", MakeTensor(kFloat32, { 1, 2 },    { .5, 2 })        },
    };
    auto graph = builder.Build();
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
    const auto outputs = RunGraph(std::move(graph), inputs, initializers, 2, "yolo_decode");
    ExpectTensorNear(outputs.at("y"), kFloat16, { 1, 5, 2 }, { 1.75, 13, 4.5, 24, 3.5, 18, 4, 20, .5, .75 }, .001);
}

TEST_P(OperatorYoloDecode, FusedDflMatchesReferenceWithLiveBroadcastOperands) {
    const auto    test = GetParam();
    const int64_t n = test.large ? 2 : 1, g = test.large ? 6 : 4, x = test.large ? 7 : 4;
    const int64_t c = test.large ? 5 : 3, f = test.large ? 67 : 7, channels = g * x + c;
    const auto    dtype = test.dtype;
    const Dims    raw_shape{ n, channels, f }, left_shape{ test.large ? n : 1, g / 2, test.large ? 1 : f };
    const Dims    right_shape{ test.large ? 1 : n, g / 2, test.large ? f : 1 }, scale_shape{ 1, test.large ? 1 : f };
    const Dims    output_shape{ n, g + c, f }, divisor_shape = test.large ? Dims{ 1 } : Dims{};
    GraphBuilder  builder("default_yolo_decode");
    TensorMap     initializers;
    builder.AddInput("x", raw_shape, dtype);
    builder.AddInput("left_offset", left_shape, dtype);
    builder.AddInput("right_offset", right_shape, dtype);
    builder.AddInput("divisor", divisor_shape, dtype);
    builder.AddInput("scale", scale_shape, dtype);
    AddInitializer(builder, initializers, "pre_scale", dtype, { 1 }, { .5 });
    AddInitializer(builder, initializers, "post_bias", dtype, { 1 }, { .125 });
    std::vector<double> weight(x);
    for (int64_t i = 0; i < x; ++i) {
        weight[i] = double((i * 3) % 11 - 2) / 8;
    }
    AddInitializer(builder, initializers, "projection", dtype, { 1, x, 1, 1 }, weight);
    AddInitializer(builder, initializers, "sections", core::dtype::kInt64, { 2 }, { double(g * x), double(c) });
    AddInitializer(builder, initializers, "shape1", core::dtype::kInt64, { 4 },
                   { double(n), double(g), double(x), double(f) });
    AddInitializer(builder, initializers, "shape2", core::dtype::kInt64, { 3 }, { double(n), double(g), double(f) });
    AddInitializer(builder, initializers, "axis", core::dtype::kInt64, { 1 }, { 1 });
    AddInitializer(builder, initializers, "start", core::dtype::kInt64, { 1 }, { 0 });
    AddInitializer(builder, initializers, "middle", core::dtype::kInt64, { 1 }, { double(g / 2) });
    AddInitializer(builder, initializers, "end", core::dtype::kInt64, { 1 }, { double(g) });
    const auto add = [&](const std::string & name, const std::string & op, const Dims & shape,
                         std::vector<std::string> inputs) -> framework::SpineNode & {
        builder.AddTensor(name, shape, dtype);
        return builder.AddNode(name, op, std::move(inputs), { name });
    };
    add("raw", "Mul", raw_shape, { "x", "pre_scale" });
    builder.AddTensor("bins", { n, g * x, f }, dtype);
    builder.AddTensor("classes", { n, c, f }, dtype);
    builder.AddNode("split", "Split", { "raw", "sections" }, { "bins", "classes" }).AddAttribute("axis", 1);
    add("scores", "Sigmoid", { n, c, f }, { "classes" });
    add("distribution", "Reshape", { n, g, x, f }, { "bins", "shape1" });
    add("probability", "Softmax", { n, g, x, f }, { "distribution" }).AddAttribute("axis", 2);
    add("transposed", "Transpose", { n, g, f, x }, { "probability" }).AddAttribute("perm", Dims{ 0, 1, 3, 2 });
    auto & conv     = add("projected", "Conv", { n, g, f, 1 }, { "transposed", "projection" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("kernel_shape", Dims{ 1, 1 });
    conv.AddAttribute("strides", Dims{ 1, 1 });
    conv.AddAttribute("pads", Dims{ 0, 0, 0, 0 });
    add("reordered", "Transpose", { n, 1, g, f }, { "projected" }).AddAttribute("perm", Dims{ 0, 3, 1, 2 });
    add("distance", "Reshape", { n, g, f }, { "reordered", "shape2" });
    add("first", "Slice", { n, g / 2, f }, { "distance", "start", "middle", "axis" });
    add("second", "Slice", { n, g / 2, f }, { "distance", "middle", "end", "axis" });
    add("left", "Sub", { n, g / 2, f }, { "left_offset", "first" });
    add("right", "Add", { n, g / 2, f }, { "right_offset", "second" });
    add("width", "Sub", { n, g / 2, f }, { "right", "left" });
    add("sum", "Add", { n, g / 2, f }, { "left", "right" });
    add("center", "Div", { n, g / 2, f }, { "sum", "divisor" });
    add("boxes", "Concat", { n, g, f }, { "center", "width" }).AddAttribute("axis", 1);
    add("scaled", "Mul", { n, g, f }, { "boxes", "scale" });
    add("decoded", "Concat", output_shape, { "scaled", "scores" }).AddAttribute("axis", 1);
    builder.AddOutput("y", output_shape, dtype);
    builder.AddNode("post", "Add", { "decoded", "post_bias" }, { "y" });

    const auto count = [](const Dims & shape) {
        return std::accumulate(shape.begin(), shape.end(), int64_t(1), std::multiplies<int64_t>());
    };
    std::vector<TensorMap>           frames;
    std::vector<std::vector<double>> expected;
    for (int frame = 0; frame < 2; ++frame) {
        TensorMap tensors;
        for (const auto & entry : std::vector<std::pair<std::string, Dims>>{
                 { "x",            raw_shape   },
                 { "left_offset",  left_shape  },
                 { "right_offset", right_shape },
                 { "scale",        scale_shape }
        }) {
            std::vector<double> values(count(entry.second));
            for (size_t i = 0; i < values.size(); ++i) {
                if (entry.first == "x") {
                    values[i] = (int64_t((i * 17 + frame * 13) % 79) - 39) / 16.;
                } else if (entry.first == "scale") {
                    values[i] = .5 + ((i + frame) % 5) / 8.;
                } else {
                    values[i] = (entry.first == "left_offset" ? .75 : 1.25) + ((i + frame * 3) % 7) / 16.;
                }
            }
            tensors.emplace(entry.first, MakeTensor(dtype, entry.second, values));
        }
        tensors.emplace("divisor", MakeTensor(dtype, divisor_shape, { frame ? 3. : 2. }));
        auto raw = Values(tensors.at("x"));
        for (auto & value : raw) {
            value = RoundDecode(value * .5, dtype);
        }
        const auto projection = Values(initializers.at("projection")), left = Values(tensors.at("left_offset"));
        const auto right = Values(tensors.at("right_offset")), scales = Values(tensors.at("scale"));
        const auto divisor = Values(tensors.at("divisor"))[0];
        std::vector<double> output(count(output_shape));
        const auto          round = [dtype](double value) {
            return RoundDecode(value, dtype);
        };
        const auto offset = [](int64_t b, int64_t side, int64_t point, const Dims & shape) {
            return ((shape[0] == 1 ? 0 : b) * shape[1] + side) * shape[2] + (shape[2] == 1 ? 0 : point);
        };
        for (int64_t b = 0; b < n; ++b) {
            for (int64_t point = 0; point < f; ++point) {
                std::vector<double> distance(g);
                for (int64_t side = 0; side < g; ++side) {
                    double maximum = -std::numeric_limits<double>::infinity(), sum = 0, dot = 0;
                    for (int64_t bin = 0; bin < x; ++bin) {
                        maximum = std::max(maximum, raw[(b * channels + side * x + bin) * f + point]);
                    }
                    for (int64_t bin = 0; bin < x; ++bin) {
                        sum += std::exp(raw[(b * channels + side * x + bin) * f + point] - maximum);
                    }
                    for (int64_t bin = 0; bin < x; ++bin) {
                        dot += round(std::exp(raw[(b * channels + side * x + bin) * f + point] - maximum) / sum) *
                               projection[bin];
                    }
                    distance[side] = round(dot);
                }
                const double scale = scales[scale_shape[1] == 1 ? 0 : point];
                for (int64_t side = 0; side < g / 2; ++side) {
                    const auto a = round(left[offset(b, side, point, left_shape)] - distance[side]);
                    const auto z = round(right[offset(b, side, point, right_shape)] + distance[g / 2 + side]);
                    output[(b * (g + c) + side) * f + point] =
                        round(round(round(round(a + z) / divisor) * scale) + .125);
                    output[(b * (g + c) + g / 2 + side) * f + point] = round(round(round(z - a) * scale) + .125);
                }
                for (int64_t cls = 0; cls < c; ++cls) {
                    const double value                          = raw[(b * channels + g * x + cls) * f + point];
                    output[(b * (g + c) + g + cls) * f + point] = round(round(1 / (1 + std::exp(-value))) + .125);
                }
            }
        }
        frames.push_back(std::move(tensors));
        expected.push_back(std::move(output));
    }
    const auto results = RunGraphSequence(builder.Build(), frames, initializers, test.large ? 3 : 1, "yolo_decode");
    ASSERT_EQ(results.size(), expected.size());
    for (size_t frame = 0; frame < results.size(); ++frame) {
        ExpectTensorNear(results[frame].at("y"), dtype, output_shape, expected[frame],
                         dtype == core::dtype::kFloat16 ? .01 : 1e-4, dtype == core::dtype::kFloat16 ? .005 : 1e-4);
    }
}

INSTANTIATE_TEST_SUITE_P(Fast,
                         OperatorYoloDecode,
                         ::testing::Values(DecodeCase{ core::dtype::kFloat32, false },
                                           DecodeCase{ core::dtype::kFloat16, false },
                                           DecodeCase{ core::dtype::kFloat32, true },
                                           DecodeCase{ core::dtype::kFloat16, true }),
                         [](const auto & info) {
                             return std::string(info.param.dtype == core::dtype::kFloat32 ? "F32" : "F16") +
                                    (info.param.large ? "_BatchPositionTail" : "_Small");
                         });
}  // namespace
}  // namespace spacemit::test
