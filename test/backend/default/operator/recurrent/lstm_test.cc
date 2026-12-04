// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/pir/include/core/program.h"

#include <array>
#include <cmath>

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {

constexpr auto kF32 = core::dtype::kFloat32;
constexpr auto kF16 = core::dtype::kFloat16;

double Sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

TEST(DefaultLstm, RecurrenceTakesNoAttributesAndPropagatesIoDtype) {
    namespace pd = paddle::dialect;
    auto * ctx   = pir::IrContext::Instance();
    pd::RegisterOperatorDialect();
    pir::Program program(ctx);
    pir::Builder builder(ctx, program.block());
    const auto   f32 = pir::Float32Type::get(ctx);
    const auto   f16 = pir::Float16Type::get(ctx);
    const auto   i8  = pir::Int8Type::get(ctx);
    for (const auto io : { pir::Type(f32), pir::Type(f16) }) {
        const auto xw = program.block()->AddArg(pir::DenseTensorType::get(ctx, io, common::make_ddim({ 2, 1, 4 })));
        for (const auto r_type : { pir::Type(f32), pir::Type(f16) }) {
            const auto r = program.block()->AddArg(pir::DenseTensorType::get(ctx, r_type, common::make_ddim({ 4, 1 })));
            const auto op = builder.Build<pd::LstmRecurrenceOp>(xw, r);
            EXPECT_TRUE(op.operation()->attributes().empty());
            EXPECT_EQ(op.result(0).type(), pir::DenseTensorType::get(ctx, io, common::make_ddim({ 2, 1, 1, 1 })));
            EXPECT_EQ(op.result(1).type(), pir::DenseTensorType::get(ctx, io, common::make_ddim({ 1, 1, 1 })));
            EXPECT_EQ(op.result(2).type(), pir::DenseTensorType::get(ctx, io, common::make_ddim({ 1, 1, 1 })));
        }
    }
    EXPECT_TRUE(pd::GetPdAttributeSpecs("pd_op.lstm_recurrence").empty());
    const auto xw    = program.block()->AddArg(pir::DenseTensorType::get(ctx, f32, common::make_ddim({ 2, 1, 4 })));
    const auto bad_r = program.block()->AddArg(pir::DenseTensorType::get(ctx, i8, common::make_ddim({ 4, 1 })));
    EXPECT_THROW(builder.Build<pd::LstmRecurrenceOp>(xw, bad_r), std::exception);
}

TEST(DefaultLstm, HalfPrecisionInitialStatesAndOmittedMiddleOutput) {
    GraphBuilder builder("lstm_half");
    TensorMap    initializers;
    builder.AddInput("X", { 2, 1, 2 }, kF16);
    builder.AddInput("B", { 1, 8 }, kF16);
    builder.AddInput("H", { 1, 1, 1 }, kF16);
    builder.AddInput("C", { 1, 1, 1 }, kF16);
    AddInitializer(builder, initializers, "W", kF16, { 1, 4, 2 }, { 0.5, -0.5, 0.25, 0.5, 0.5, 0.5, 1, -1 });
    AddInitializer(builder, initializers, "R", kF16, { 1, 4, 1 }, { -0.5, 0.75, -0.25, 0.5 });
    builder.AddOutput("Y", { 2, 1, 1, 1 }, kF16);
    builder.AddOutput("Yc", { 1, 1, 1 }, kF16);
    auto & node = builder.AddNode("lstm", "LSTM", { "X", "W", "R", "B", "", "H", "C" }, { "Y", "", "Yc" });
    node.AddAttribute("hidden_size", 1);
    node.SetSinceVersion(14);

    const std::vector<double> x{ 0.125, -0.5, 0.75, 0.25 };
    const std::vector<double> b{ 0.125, 0.5, -0.5, 0.25, 0.25, -0.25, 0.125, -0.375 };
    const TensorMap           inputs{
                  { "X", MakeTensor(kF16, { 2, 1, 2 }, x)        },
                  { "B", MakeTensor(kF16, { 1, 8 },    b)        },
                  { "H", MakeTensor(kF16, { 1, 1, 1 }, { 0.25 }) },
                  { "C", MakeTensor(kF16, { 1, 1, 1 }, { -0.5 }) },
    };
    const auto outputs = RunGraph(builder.Build(), inputs, initializers, 3, "lstm_recurrence");

    // Distinct gate weights and both bias halves make IOFC swaps observable.
    double              h = 0.25;
    double              c = -0.5;
    std::vector<double> y;
    for (size_t step = 0; step < 2; ++step) {
        const double x0 = x[2 * step], x1 = x[2 * step + 1];
        const double i = Sigmoid(0.5 * x0 - 0.5 * x1 - 0.5 * h + 0.375);
        const double o = Sigmoid(0.25 * x0 + 0.5 * x1 + 0.75 * h + 0.25);
        const double f = Sigmoid(0.5 * x0 + 0.5 * x1 - 0.25 * h - 0.375);
        const double g = std::tanh(x0 - x1 + 0.5 * h - 0.125);
        c              = f * c + i * g;
        h              = o * std::tanh(c);
        y.push_back(h);
    }
    ExpectTensorNear(outputs.at("Y"), kF16, { 2, 1, 1, 1 }, y, 1e-3, 0);
    ExpectTensorNear(outputs.at("Yc"), kF16, { 1, 1, 1 }, { c }, 1e-3, 0);
}

class DefaultDynamicQuantizeLstm : public ::testing::TestWithParam<bool> {};

TEST_P(DefaultDynamicQuantizeLstm, QuantizesBothProjectionsWithOnnxGateEncodings) {
    const bool   unsigned_weights = GetParam();
    const auto   storage          = unsigned_weights ? core::dtype::kUInt8 : core::dtype::kInt8;
    const double offset           = unsigned_weights ? 128 : 0;
    auto         encode           = [&](std::vector<double> values) {
        for (auto & value : values) {
            value += offset;
        }
        return values;
    };
    GraphBuilder builder("dynamic_quantize_lstm");
    TensorMap    initializers;
    builder.AddInput("X", { 2, 2, 2 }, kF32);
    AddInitializer(builder, initializers, "W", storage, { 1, 2, 4 }, encode({ 2, -5, 9, 4, 3, 5, -1, -3 }));
    AddInitializer(builder, initializers, "R", storage, { 1, 1, 4 }, encode({ 9, -4, -6, 5 }));
    AddInitializer(builder, initializers, "Ws", kF32, { 1, 4 }, { 0.18, 0.11, 0.08, 0.15 });
    AddInitializer(builder, initializers, "Wz", storage, { 1, 4 }, encode({ 0, 0, 0, 0 }));
    AddInitializer(builder, initializers, "Rs", kF32, { 1 }, { 0.17 });
    AddInitializer(builder, initializers, "Rz", storage, { 1 }, encode({ -4 }));
    AddInitializer(builder, initializers, "B", kF32, { 1, 8 }, { 0.02, 0.03, -0.05, 0.3, -0.2, 0.04, 0.1, 0.12 });
    AddInitializer(builder, initializers, "H", kF32, { 1, 2, 1 }, { 0.4, -0.21 });
    if (!unsigned_weights) {
        builder.AddOutput("Y", { 2, 1, 2, 1 }, kF32);
    }
    builder.AddOutput("Yh", { 1, 2, 1 }, kF32);
    builder.AddOutput("Yc", { 1, 2, 1 }, kF32);
    auto & node     = builder.AddNode("dq_lstm", "DynamicQuantizeLSTM",
                                      { "X", "W", "R", "B", "", "H", "", "", "Ws", "Wz", "Rs", "Rz" },
                                      { unsigned_weights ? "" : "Y", "Yh", "Yc" });
    node.OpDomain() = framework::kMSDomain;
    node.SetSinceVersion(1);
    node.AddAttribute("hidden_size", 1);
    const TensorMap inputs{
        { "X", MakeTensor(kF32, { 2, 2, 2 }, { 0.32, -0.82, 1.14, 0.08, 0.53, 0.75, -0.22, -0.13 }) }
    };
    // INT8 weights must reach the projection as an integer matmul: the weight
    // dequantization is fused into it instead of being materialized as FP32.
    // UINT8 weights have no integer path and keep the FP32 projection.
    const auto outputs = RunGraph(builder.Build(), inputs, initializers, 4,
                                  unsigned_weights ? "matmul_mmt4d_constant" : "matmul_mmt4d_constant_int8");

    // Expected values come from ORT CPU. ORT also quantizes the hidden state to
    // UINT8 at every step, while the Default recurrence keeps it in FP32; that
    // drifts these outputs by up to 2.7e-4. The bound sits between that drift
    // and the 1.4e-3 error left if the X projection skipped UINT8 rounding.
    const double tolerance = 5e-4;
    if (!unsigned_weights) {
        ExpectTensorNear(outputs.at("Y"), kF32, { 2, 1, 2, 1 }, { 0.18082587, 0.10415465, 0.33919847, 0.18037397 },
                         tolerance, 0);
    }
    ExpectTensorNear(outputs.at("Yh"), kF32, { 1, 2, 1 }, { 0.33919847, 0.18037397 }, tolerance, 0);
    ExpectTensorNear(outputs.at("Yc"), kF32, { 1, 2, 1 }, { 0.72334081, 0.35435796 }, tolerance, 0);
}

INSTANTIATE_TEST_SUITE_P(WeightEncoding, DefaultDynamicQuantizeLstm, ::testing::Bool());

// A recurrent scale whose decoded 8-bit values exceed finite FP16 must fall back
// to FP32 R instead of overflowing to Inf/NaN.
TEST(DefaultLstm, DynamicQuantizeFallsBackToFp32RWhenScaleExceedsFp16Range) {
    GraphBuilder builder("dq_lstm_large_r_scale");
    TensorMap    initializers;
    builder.AddInput("X", { 2, 1, 1 }, kF32);
    AddInitializer(builder, initializers, "W", core::dtype::kInt8, { 1, 1, 4 }, { 1, 1, 1, 1 });
    AddInitializer(builder, initializers, "R", core::dtype::kInt8, { 1, 1, 4 }, { 127, 127, 127, 127 });
    AddInitializer(builder, initializers, "Ws", kF32, { 1 }, { 0.25 });
    AddInitializer(builder, initializers, "Wz", core::dtype::kInt8, { 1 }, { 0 });
    AddInitializer(builder, initializers, "Rs", kF32, { 1 }, { 600.0 });
    AddInitializer(builder, initializers, "Rz", core::dtype::kInt8, { 1 }, { 0 });
    builder.AddOutput("Yh", { 1, 1, 1 }, kF32);
    auto & node     = builder.AddNode("dq_lstm", "DynamicQuantizeLSTM",
                                      { "X", "W", "R", "", "", "", "", "", "Ws", "Wz", "Rs", "Rz" }, { "", "Yh" });
    node.OpDomain() = framework::kMSDomain;
    node.SetSinceVersion(1);
    node.AddAttribute("hidden_size", 1);
    const TensorMap inputs{
        { "X", MakeTensor(kF32, { 2, 1, 1 }, { 0.5, 0.25 }) }
    };
    // Step 0 starts from h=0 (0 * Inf would be NaN if R overflowed FP16).
    const auto   outputs = RunGraph(builder.Build(), inputs, initializers, 2, "lstm_recurrence");
    const double g0      = 0.5 * 0.25;
    const double c1      = Sigmoid(g0) * std::tanh(g0);
    const double h1      = Sigmoid(g0) * std::tanh(c1);
    const double g1      = 0.25 * 0.25 + 127.0 * 600.0 * h1;
    const double c2      = Sigmoid(g1) * c1 + Sigmoid(g1) * std::tanh(g1);
    const double h2      = Sigmoid(g1) * std::tanh(c2);
    ExpectTensorNear(outputs.at("Yh"), kF32, { 1, 1, 1 }, { h2 }, 5e-4, 0);
}

// An 8-bit R whose decoded values all fit in normal FP16 is decoded to FP16, so
// the recurrence rounds h and R*h to FP16 at every step. The expected value is
// computed in FP32 with R kept at full precision; the tolerance covers that
// rounding and nothing larger.
TEST(DefaultLstm, DynamicQuantizeDecodesRecurrentWeightAsFp16WhenItFits) {
    GraphBuilder builder("dq_lstm_fp16_r");
    TensorMap    initializers;
    builder.AddInput("X", { 3, 1, 1 }, kF32);
    AddInitializer(builder, initializers, "W", core::dtype::kInt8, { 1, 1, 4 }, { 4, -3, 2, 5 });
    AddInitializer(builder, initializers, "R", core::dtype::kInt8, { 1, 1, 4 }, { 9, -7, 3, -11 });
    AddInitializer(builder, initializers, "Ws", kF32, { 1 }, { 0.05 });
    AddInitializer(builder, initializers, "Wz", core::dtype::kInt8, { 1 }, { 0 });
    AddInitializer(builder, initializers, "Rs", kF32, { 1 }, { 0.02 });
    AddInitializer(builder, initializers, "Rz", core::dtype::kInt8, { 1 }, { 0 });
    builder.AddOutput("Yh", { 1, 1, 1 }, kF32);
    auto & node     = builder.AddNode("dq_lstm", "DynamicQuantizeLSTM",
                                      { "X", "W", "R", "", "", "", "", "", "Ws", "Wz", "Rs", "Rz" }, { "", "Yh" });
    node.OpDomain() = framework::kMSDomain;
    node.SetSinceVersion(1);
    node.AddAttribute("hidden_size", 1);
    const TensorMap inputs{
        { "X", MakeTensor(kF32, { 3, 1, 1 }, { 0.4, -0.3, 0.6 }) }
    };
    const auto outputs = RunGraph(builder.Build(), inputs, initializers, 1, "lstm_recurrence");

    // Reference keeps R at full precision and only rounds the hidden state to
    // FP16 between steps, matching the recurrence's FP16 R path.
    double h = 0.0, c = 0.0;
    for (double value : { 0.4, -0.3, 0.6 }) {
        const double i = Sigmoid(value * 0.2 + h * 0.18);
        const double o = Sigmoid(value * -0.15 + h * -0.14);
        const double f = Sigmoid(value * 0.1 + h * 0.06);
        const double g = std::tanh(value * 0.25 + h * -0.22);
        c              = f * c + i * g;
        h              = static_cast<double>(static_cast<_Float16>(o * std::tanh(c)));
    }
    ExpectTensorNear(outputs.at("Yh"), kF32, { 1, 1, 1 }, { h }, 5e-5, 0);
}

// H > 1 forces the gate-column split, which copies a subset of R rows per worker.
// FP16 R changes that copy from elements to bytes, so the split must still match
// the single-worker result exactly.
TEST(DefaultLstm, Fp16RecurrentWeightMatchesAcrossGateSplit) {
    constexpr int64_t kSteps = 4, kInput = 2, kHidden = 3;
    const auto        pattern = [](size_t count, size_t salt) {
        std::vector<double> values(count);
        for (size_t i = 0; i < count; ++i) {
            values[i] = (static_cast<double>((i * 7919 + salt * 104729) % 101) - 50.0) * 0.01;
        }
        return values;
    };
    const auto run = [&](int64_t workers) {
        GraphBuilder builder("lstm_fp16_r_gate_split");
        TensorMap    initializers;
        builder.AddInput("X", { kSteps, 1, kInput }, kF16);
        builder.AddOutput("Yh", { 1, 1, kHidden }, kF16);
        builder.AddOutput("Yc", { 1, 1, kHidden }, kF16);
        AddInitializer(builder, initializers, "W", kF16, { 1, 4 * kHidden, kInput }, pattern(4 * kHidden * kInput, 1));
        AddInitializer(builder, initializers, "R", kF16, { 1, 4 * kHidden, kHidden },
                       pattern(4 * kHidden * kHidden, 2));
        AddInitializer(builder, initializers, "B", kF16, { 1, 8 * kHidden }, pattern(8 * kHidden, 3));
        auto & node = builder.AddNode("lstm", "LSTM", { "X", "W", "R", "B" }, { "", "Yh", "Yc" });
        node.AddAttribute("hidden_size", static_cast<int>(kHidden));
        node.SetSinceVersion(14);
        std::vector<double> x(kSteps * kInput);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = 0.05 * static_cast<double>(i) - 0.1;
        }
        return RunGraph(builder.Build(),
                        {
                            { "X", MakeTensor(kF16, { kSteps, 1, kInput }, x) }
        },
                        initializers, workers, "lstm_recurrence");
    };
    const auto single = run(1);
    const auto split  = run(4);
    for (const auto * name : { "Yh", "Yc" }) {
        EXPECT_EQ(single.at(name).bytes, split.at(name).bytes) << name;
    }
}

TEST(DefaultLstm, UpdatesSequenceAndBatchGeometryOnRebind) {
    GraphBuilder builder("lstm_rebind");
    TensorMap    initializers;
    builder.AddInput("X", { -1, -1, 1 }, kF32);
    AddInitializer(builder, initializers, "W", kF32, { 1, 4, 1 }, { 0, 0, 0, 1 });
    AddInitializer(builder, initializers, "R", kF32, { 1, 4, 1 }, { 0, 0, 0, 0.5 });
    builder.AddOutput("Y", { -1, 1, -1, 1 }, kF32);
    auto & node = builder.AddNode("lstm", "LSTM", { "X", "W", "R" }, { "Y" });
    node.AddAttribute("hidden_size", 1);
    node.SetSinceVersion(14);

    const std::array<int64_t, 4>     lengths{ 2, 2, 3, 2 }, batches{ 2, 2, 1, 2 };
    std::vector<TensorMap>           input_batches;
    std::vector<std::vector<double>> expected;
    for (size_t frame = 0; frame < lengths.size(); ++frame) {
        const auto          length = lengths[frame], batch = batches[frame];
        std::vector<double> h(batch), c(batch), x(length * batch), y(length * batch);
        for (int64_t i = 0; i < length * batch; ++i) {
            x[i]         = 0.125 * (1 + i + frame);
            const auto b = i % batch;
            c[b]         = 0.5 * (c[b] + std::tanh(x[i] + 0.5 * h[b]));
            h[b]         = 0.5 * std::tanh(c[b]);
            y[i]         = h[b];
        }
        input_batches.push_back({
            { "X", MakeTensor(kF32, { length, batch, 1 }, x) }
        });
        expected.push_back(y);
    }
    const auto outputs = RunGraphSequence(builder.Build(), input_batches, initializers, 3, "lstm_recurrence");
    ASSERT_EQ(outputs.size(), lengths.size());
    for (size_t frame = 0; frame < lengths.size(); ++frame) {
        ExpectTensorNear(outputs[frame].at("Y"), kF32, { lengths[frame], 1, batches[frame], 1 }, expected[frame], 3e-5,
                         0);
    }
}

// The recurrence splits work over batch rows when there are enough of them and
// over hidden columns otherwise. Both splits, with even and uneven partitions,
// must reproduce the single-worker result exactly: the per-element arithmetic is
// independent of who computes it.
struct WorkerSplitCase {
    bool    dynamic;
    int64_t batch;
    int64_t workers;
};

class DefaultLstmWorkerSplit : public ::testing::TestWithParam<WorkerSplitCase> {};

TEST_P(DefaultLstmWorkerSplit, MatchesSingleWorkerForEveryPartition) {
    const auto [dynamic, batch, workers] = GetParam();
    constexpr int64_t kSteps = 5, kInput = 3, kHidden = 10;
    const auto        pattern = [](size_t count, size_t salt, double scale) {
        std::vector<double> values(count);
        for (size_t i = 0; i < count; ++i) {
            values[i] = (static_cast<double>((i * 7919 + salt * 104729) % 101) - 50.0) * scale;
        }
        return values;
    };
    const auto run = [&](int64_t worker_count) {
        GraphBuilder builder("lstm_worker_split");
        TensorMap    initializers;
        builder.AddInput("X", { kSteps, batch, kInput }, kF32);
        builder.AddOutput("Y", { kSteps, 1, batch, kHidden }, kF32);
        builder.AddOutput("Yh", { 1, batch, kHidden }, kF32);
        builder.AddOutput("Yc", { 1, batch, kHidden }, kF32);
        AddInitializer(builder, initializers, "B", kF32, { 1, 8 * kHidden }, pattern(8 * kHidden, 3, 0.004));
        if (dynamic) {
            const auto int8 = core::dtype::kInt8;
            AddInitializer(builder, initializers, "W", int8, { 1, kInput, 4 * kHidden },
                           pattern(kInput * 4 * kHidden, 1, 0.5));
            AddInitializer(builder, initializers, "R", int8, { 1, kHidden, 4 * kHidden },
                           pattern(kHidden * 4 * kHidden, 2, 0.5));
            AddInitializer(builder, initializers, "Ws", kF32, { 1, 4 * kHidden },
                           std::vector<double>(4 * kHidden, 0.01));
            AddInitializer(builder, initializers, "Wz", int8, { 1, 4 * kHidden }, std::vector<double>(4 * kHidden, 0));
            AddInitializer(builder, initializers, "Rs", kF32, { 1 }, { 0.01 });
            AddInitializer(builder, initializers, "Rz", int8, { 1 }, { 0 });
            auto & node =
                builder.AddNode("lstm", "DynamicQuantizeLSTM",
                                { "X", "W", "R", "B", "", "", "", "", "Ws", "Wz", "Rs", "Rz" }, { "Y", "Yh", "Yc" });
            node.OpDomain() = framework::kMSDomain;
            node.SetSinceVersion(1);
            node.AddAttribute("hidden_size", static_cast<int>(kHidden));
        } else {
            AddInitializer(builder, initializers, "W", kF32, { 1, 4 * kHidden, kInput },
                           pattern(4 * kHidden * kInput, 1, 0.01));
            AddInitializer(builder, initializers, "R", kF32, { 1, 4 * kHidden, kHidden },
                           pattern(4 * kHidden * kHidden, 2, 0.01));
            auto & node = builder.AddNode("lstm", "LSTM", { "X", "W", "R", "B" }, { "Y", "Yh", "Yc" });
            node.SetSinceVersion(14);
            node.AddAttribute("hidden_size", static_cast<int>(kHidden));
        }
        const TensorMap inputs{
            { "X", MakeTensor(kF32, { kSteps, batch, kInput }, pattern(kSteps * batch * kInput, 4, 0.02)) }
        };
        return RunGraph(builder.Build(), inputs, initializers, worker_count, "lstm_recurrence");
    };
    const auto single = run(1);
    const auto split  = run(workers);
    for (const auto * name : { "Y", "Yh", "Yc" }) {
        EXPECT_EQ(single.at(name).bytes, split.at(name).bytes) << name;
    }
}

INSTANTIATE_TEST_SUITE_P(Partitions,
                         DefaultLstmWorkerSplit,
                         ::testing::Values(WorkerSplitCase{ false, 1, 4 },
                                           WorkerSplitCase{ false, 3, 5 },
                                           WorkerSplitCase{ false, 6, 4 },
                                           WorkerSplitCase{ true, 1, 4 },
                                           WorkerSplitCase{ true, 3, 5 },
                                           WorkerSplitCase{ true, 6, 4 }));

}  // namespace
}  // namespace spacemit::test
