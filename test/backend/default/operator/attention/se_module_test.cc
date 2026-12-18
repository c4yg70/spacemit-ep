// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "common/se_module_test_graph.h"
#include "operator_test_utils.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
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
    for (int64_t batch = 0; batch < test.batch; ++batch) {
        std::vector<double> pooled(test.channels), hidden(test.hidden), gate(test.channels);
        for (int64_t c = 0; c < test.channels; ++c) {
            double sum = 0;
            for (int64_t s = 0; s < spatial; ++s) {
                sum += values[(batch * spatial + s) * test.channels + c];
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
                const auto i = (batch * spatial + s) * test.channels + c;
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

std::vector<SECase> SECases() {
    std::vector<SECase> cases;
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const auto & activation : { "swish", "relu", "sigmoid" }) {
            cases.push_back({ dtype, 1, 35, 9, activation, "sigmoid" });
            cases.push_back({ dtype, 4, 64, 16, "swish", activation });
        }
    }
    cases.push_back({ core::dtype::kFloat32, 1, 35, 9, "relu", "sigmoid", true });
    return cases;
}

INSTANTIATE_TEST_SUITE_P(SourceGraphs, OperatorSEModule, ::testing::ValuesIn(SECases()));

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
}  // namespace
}  // namespace spacemit::test
