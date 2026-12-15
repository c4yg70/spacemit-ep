// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "backend/tile_compiler/spine_tile_compiler_capability.h"
#include "operator_test_utils.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
class OperatorDynamicQuantize : public ::testing::TestWithParam<std::pair<DType, DType>> {};

TEST_P(OperatorDynamicQuantize, PublishesAllThreeResultsAndRefreshesEncodingEveryFrame) {
    const auto [input_dtype, dtype] = GetParam();
    GraphBuilder builder("dynamic_quantize");
    builder.AddInput("x", { 3 }, input_dtype);
    builder.AddOutput("y", { 3 }, dtype);
    builder.AddOutput("scale", {}, core::dtype::kFloat32);
    builder.AddOutput("zp", {}, dtype);
    auto & node = builder.AddNode("dynamic_q", "DynamicQuantizeLinear", { "x" }, { "y", "scale", "zp" });
    if (dtype == core::dtype::kInt8) {
        node.AddAttribute("dtype", int(ONNX_NAMESPACE::TensorProto_DataType_INT8));
    }
    const std::vector<std::vector<double>> values{
        { -3,   0,   5   },
        { 1,    3,   5   },
        { -5,   -3,  -1  },
        { 0,    0,   0   },
        { 0,    0.5, 255 },
        { -128, 1.5, 127 }
    };
    std::vector<TensorMap> frames;
    for (const auto & v : values) {
        frames.push_back({
            { "x", MakeTensor(input_dtype, { 3 }, v) }
        });
    }
    // More workers than elements exercises empty worker participation in the
    // global encoding phases without adding synchronization assertions here.
    const auto actual = RunGraphSequence(builder.Build(), frames, {}, 4);
    const int  qmin = dtype == core::dtype::kInt8 ? -128 : 0, qmax = qmin + 255;
    for (size_t i = 0; i < values.size(); ++i) {
        const float         low   = std::min(0.0, *std::min_element(values[i].begin(), values[i].end()));
        const float         high  = std::max(0.0, *std::max_element(values[i].begin(), values[i].end()));
        const float         scale = high == low ? 1 : (high - low) / 255;
        const auto          zp    = std::nearbyint(std::clamp(float(qmin) - low / scale, float(qmin), float(qmax)));
        std::vector<double> expected;
        for (double v : values[i]) {
            expected.push_back(std::clamp(std::nearbyint(float(v) / scale) + zp, float(qmin), float(qmax)));
        }
        ExpectTensorNear(actual[i].at("y"), dtype, { 3 }, expected, 0);
        ExpectTensorNear(actual[i].at("scale"), core::dtype::kFloat32, {}, { scale }, 1e-8);
        ExpectTensorNear(actual[i].at("zp"), dtype, {}, { zp }, 0);
    }
}

INSTANTIATE_TEST_SUITE_P(SourceGraphs,
                         OperatorDynamicQuantize,
                         ::testing::Values(std::make_pair(core::dtype::kFloat32, core::dtype::kUInt8),
                                           std::make_pair(core::dtype::kFloat32, core::dtype::kInt8),
                                           std::make_pair(core::dtype::kFloat16, core::dtype::kUInt8),
                                           std::make_pair(core::dtype::kFloat16, core::dtype::kInt8)));

TEST_P(OperatorDynamicQuantize, FeedsDequantizeLinearAndRefreshesEncodingEveryFrame) {
    const auto [float_dtype, quant_dtype] = GetParam();
    GraphBuilder builder("dynamic_quantize_to_dequantize");
    builder.AddInput("x", { 2, 4 }, float_dtype);
    builder.AddTensor("q", { 2, 4 }, quant_dtype);
    builder.AddTensor("scale", {}, core::dtype::kFloat32);
    builder.AddTensor("zp", {}, quant_dtype);
    builder.AddOutput("y", { 2, 4 }, float_dtype);
    auto & dql = builder.AddNode("dql", "DynamicQuantizeLinear", { "x" }, { "q", "scale", "zp" });
    if (quant_dtype == core::dtype::kInt8) {
        dql.AddAttribute("dtype", int(ONNX_NAMESPACE::TensorProto_DataType_INT8));
    }
    auto & dq = builder.AddNode("dq", "DequantizeLinear", { "q", "scale", "zp" }, { "y" });
    dq.SetSinceVersion(23);
    dq.AddAttribute("output_dtype", float_dtype == core::dtype::kFloat16 ?
                                        int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) :
                                        int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));

    auto graph = builder.Build();
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
    // TileCompiler does not support dynamic scale/zero-point DQ.
    EXPECT_FALSE(backend::SpineTileCompilerCapability::Support(*graph->GetSpineNode(1), graph.get()));

    const std::vector<std::vector<double>> values{
        { -3.0,  -1.5, 0.0,  0.5,  1.0,  2.0, 4.0, 5.0 },
        { 0.0,   0.0,  0.0,  0.0,  0.0,  0.0, 0.0, 0.0 },
        { -10.0, -4.0, -2.0, -1.0, -0.5, 0.0, 0.0, 0.0 },
    };
    std::vector<TensorMap> frames;
    for (const auto & v : values) {
        frames.push_back({
            { "x", MakeTensor(float_dtype, { 2, 4 }, v) }
        });
    }
    const auto actual = RunGraphSequence(std::move(graph), frames, {}, 2);
    const int  qmin = quant_dtype == core::dtype::kInt8 ? -128 : 0, qmax = qmin + 255;
    for (size_t i = 0; i < values.size(); ++i) {
        const auto          input_vals = Values(frames[i].at("x"));
        const float         low        = std::min(0.0, *std::min_element(input_vals.begin(), input_vals.end()));
        const float         high       = std::max(0.0, *std::max_element(input_vals.begin(), input_vals.end()));
        const float         scale      = high == low ? 1.0f : (high - low) / 255.0f;
        const float         zp = std::nearbyint(std::clamp(float(qmin) - low / scale, float(qmin), float(qmax)));
        std::vector<double> expected;
        for (double v : input_vals) {
            const float q = std::clamp(std::nearbyint(float(v) / scale) + zp, float(qmin), float(qmax));
            expected.push_back(double((q - zp) * scale));
        }
        expected = Values(MakeTensor(float_dtype, { 2, 4 }, expected));
        ExpectTensorNear(actual[i].at("y"), float_dtype, { 2, 4 }, expected,
                         float_dtype == core::dtype::kFloat16 ? 1e-2 : 1e-5);
    }
}

TEST(OperatorDynamicQuantize, RuntimeScalarDequantizeAdmissionBoundary) {
    // Default accepts runtime scalar ({} and {1}) scale/zero-point DQ in FP32 and FP16,
    // while still rejecting runtime per-channel DQ and runtime QuantizeLinear.
    for (const Dims scale_shape : { Dims{}, Dims{ 1 } }) {
        for (const DType scale_dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
            SCOPED_TRACE(scale_shape.size());
            GraphBuilder builder("runtime_scalar_dq");
            builder.AddInput("q", { 2, 3 }, core::dtype::kUInt8);
            builder.AddInput("scale", scale_shape, scale_dtype);
            builder.AddInput("zp", scale_shape, core::dtype::kUInt8);
            builder.AddOutput("y", { 2, 3 }, scale_dtype);
            auto & dq = builder.AddNode("dq", "DequantizeLinear", { "q", "scale", "zp" }, { "y" });
            dq.SetSinceVersion(19);
            auto graph = builder.Build();
            EXPECT_TRUE(operator_impl::IsDefaultNodeSupported(dq, *graph));
            EXPECT_FALSE(backend::SpineTileCompilerCapability::Support(dq, graph.get()));

            const auto outputs =
                RunGraph(std::move(graph),
                         {
                             { "q",     MakeTensor(core::dtype::kUInt8, { 2, 3 },    { 126, 128, 130, 132, 136, 140 }) },
                             { "scale", MakeTensor(scale_dtype,         scale_shape, { 0.25 })                         },
                             { "zp",    MakeTensor(core::dtype::kUInt8, scale_shape, { 128 })                          },
            },
                         {}, 2);
            ExpectTensorNear(outputs.at("y"), scale_dtype, { 2, 3 }, { -0.5, 0.0, 0.5, 1.0, 2.0, 3.0 }, 0);
        }
    }

    // Runtime per-channel DQ must remain rejected.
    {
        GraphBuilder builder("runtime_per_channel_dq");
        builder.AddInput("q", { 2, 4 }, core::dtype::kInt8);
        builder.AddInput("scale", { 4 }, core::dtype::kFloat32);
        builder.AddInput("zp", { 4 }, core::dtype::kInt8);
        builder.AddOutput("y", { 2, 4 }, core::dtype::kFloat32);
        auto & dq = builder.AddNode("dq", "DequantizeLinear", { "q", "scale", "zp" }, { "y" });
        dq.AddAttribute("axis", 1);
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(dq, *graph));
    }

    // Runtime QuantizeLinear must remain rejected.
    {
        GraphBuilder builder("runtime_q");
        builder.AddInput("x", { 2, 4 }, core::dtype::kFloat32);
        builder.AddInput("scale", {}, core::dtype::kFloat32);
        builder.AddInput("zp", {}, core::dtype::kInt8);
        builder.AddOutput("q", { 2, 4 }, core::dtype::kInt8);
        auto & q     = builder.AddNode("q", "QuantizeLinear", { "x", "scale", "zp" }, { "q" });
        auto   graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(q, *graph));
    }
}

TEST(OperatorDynamicQuantize, ResidualBranchWithLargeKMatMulIntegerMatchesReference) {
    // Mirrors residual activation quantization: a single UINT8 DynamicQuantizeLinear
    // feeds both DequantizeLinear -> Sub (residual) and a large-K MatMulInteger -> Cast -> Mul chain.
    constexpr int64_t M = 2, K = 768, N = 4;
    GraphBuilder      builder("laya_residual_dynq_dq_mmi");
    TensorMap         initializers;
    builder.AddInput("x", { M, K }, core::dtype::kFloat32);
    builder.AddTensor("q", { M, K }, core::dtype::kUInt8);
    builder.AddTensor("a_scale", {}, core::dtype::kFloat32);
    builder.AddTensor("a_zp", {}, core::dtype::kUInt8);
    builder.AddTensor("dq", { M, K }, core::dtype::kFloat32);
    builder.AddOutput("residual", { M, K }, core::dtype::kFloat32);

    std::vector<double> x_vals(M * K);
    for (int64_t i = 0; i < M * K; ++i) {
        x_vals[i] = double(((i * 17) % 41) - 20) * 0.125;
    }
    std::vector<double> w_vals(K * N);
    for (int64_t i = 0; i < K * N; ++i) {
        w_vals[i] = double(((i * 13) % 11) - 5);
    }
    const std::vector<double> w_scales{ 0.0625, 0.125, 0.25, 0.5 };
    AddInitializer(builder, initializers, "w_i8", core::dtype::kInt8, { K, N }, w_vals);
    AddInitializer(builder, initializers, "w_scale", core::dtype::kFloat32, { N }, w_scales);
    builder.AddTensor("mm_i32", { M, N }, core::dtype::kInt32);
    builder.AddTensor("mm_f32", { M, N }, core::dtype::kFloat32);
    builder.AddTensor("comb_scale", { N }, core::dtype::kFloat32);
    builder.AddOutput("proj", { M, N }, core::dtype::kFloat32);

    builder.AddNode("dql", "DynamicQuantizeLinear", { "x" }, { "q", "a_scale", "a_zp" }).SetSinceVersion(11);
    builder.AddNode("dq_node", "DequantizeLinear", { "q", "a_scale", "a_zp" }, { "dq" }).SetSinceVersion(13);
    builder.AddNode("sub_res", "Sub", { "x", "dq" }, { "residual" }).SetSinceVersion(13);
    builder.AddNode("mmi", "MatMulInteger", { "q", "w_i8", "a_zp" }, { "mm_i32" }).SetSinceVersion(10);
    auto & cast = builder.AddNode("cast_mm", "Cast", { "mm_i32" }, { "mm_f32" });
    cast.SetSinceVersion(13);
    cast.AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
    builder.AddNode("mul_s", "Mul", { "a_scale", "w_scale" }, { "comb_scale" }).SetSinceVersion(13);
    builder.AddNode("mul_out", "Mul", { "mm_f32", "comb_scale" }, { "proj" }).SetSinceVersion(13);

    auto graph = builder.Build();
    for (const auto & [name, tensor] : initializers) {
        auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        data->set_name(name);
        data->set_data_type(tensor.dtype == core::dtype::kInt8 ? ONNX_NAMESPACE::TensorProto_DataType_INT8 :
                                                                 ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
        for (auto dim : tensor.shape) {
            data->add_dims(dim);
        }
        data->set_raw_data(tensor.bytes.data(), tensor.bytes.size());
        graph->AddInitializerData(std::move(data), true);
    }
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

    const auto outputs = RunGraph(std::move(graph),
                                  {
                                      { "x", MakeTensor(core::dtype::kFloat32, { M, K }, x_vals) }
    },
                                  {}, 2);

    // Compute exact reference from UINT8 DynamicQuantizeLinear formula.
    const float         low   = std::min(0.0, *std::min_element(x_vals.begin(), x_vals.end()));
    const float         high  = std::max(0.0, *std::max_element(x_vals.begin(), x_vals.end()));
    const float         scale = high == low ? 1.0f : (high - low) / 255.0f;
    const int           zp    = static_cast<int>(std::nearbyint(std::clamp(-low / scale, 0.0f, 255.0f)));
    std::vector<int>    q_vals(M * K);
    std::vector<double> expected_res(M * K);
    for (int64_t i = 0; i < M * K; ++i) {
        q_vals[i]       = static_cast<int>(std::clamp(std::nearbyint(float(x_vals[i]) / scale) + zp, 0.0f, 255.0f));
        expected_res[i] = double(float(x_vals[i]) - float(q_vals[i] - zp) * scale);
    }
    std::vector<double> expected_proj(M * N, 0.0);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            int32_t acc = 0;
            for (int64_t k = 0; k < K; ++k) {
                acc += (q_vals[m * K + k] - zp) * static_cast<int32_t>(w_vals[k * N + n]);
            }
            expected_proj[m * N + n] = double(float(acc) * (scale * float(w_scales[n])));
        }
    }
    ExpectTensorNear(outputs.at("residual"), core::dtype::kFloat32, { M, K }, expected_res, 1e-5);
    ExpectTensorNear(outputs.at("proj"), core::dtype::kFloat32, { M, N }, expected_proj, 1e-4, 1e-5);
}

TEST(OperatorDynamicQuantize, DynamicUInt8DequantizeBeforeSignedInt8QuantizeDoesNotCrashQdqFusion) {
    GraphBuilder builder("dynq_u8_dq_relu_q_i8");
    TensorMap    initializers;
    builder.AddInput("x", { 2, 4 }, core::dtype::kFloat32);
    builder.AddTensor("q_u8", { 2, 4 }, core::dtype::kUInt8);
    builder.AddTensor("a_scale", {}, core::dtype::kFloat32);
    builder.AddTensor("a_zp", {}, core::dtype::kUInt8);
    builder.AddTensor("dq", { 2, 4 }, core::dtype::kFloat32);
    builder.AddTensor("relu_y", { 2, 4 }, core::dtype::kFloat32);
    AddInitializer(builder, initializers, "out_scale", core::dtype::kFloat32, {}, { 0.125 });
    AddInitializer(builder, initializers, "out_zp", core::dtype::kInt8, {}, { 0 });
    builder.AddOutput("y_i8", { 2, 4 }, core::dtype::kInt8);

    builder.AddNode("dql", "DynamicQuantizeLinear", { "x" }, { "q_u8", "a_scale", "a_zp" }).SetSinceVersion(11);
    builder.AddNode("dq", "DequantizeLinear", { "q_u8", "a_scale", "a_zp" }, { "dq" }).SetSinceVersion(13);
    builder.AddNode("relu", "Relu", { "dq" }, { "relu_y" }).SetSinceVersion(13);
    builder.AddNode("q_out", "QuantizeLinear", { "relu_y", "out_scale", "out_zp" }, { "y_i8" }).SetSinceVersion(13);

    const std::vector<double> x_vals{ -4.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0 };
    const auto                outputs = RunGraph(builder.Build(),
                                                 {
                                      { "x", MakeTensor(core::dtype::kFloat32, { 2, 4 }, x_vals) }
    },
                                                 initializers, 2);

    const float         scale = (4.0f - (-4.0f)) / 255.0f;
    const float         zp    = std::nearbyint(std::clamp(4.0f / scale, 0.0f, 255.0f));
    std::vector<double> expected;
    for (double v : x_vals) {
        const float q    = std::clamp(std::nearbyint(float(v) / scale) + zp, 0.0f, 255.0f);
        const float dq_v = std::max(0.0f, (q - zp) * scale);
        expected.push_back(std::clamp(std::nearbyint(dq_v / 0.125f), -128.0f, 127.0f));
    }
    ExpectTensorNear(outputs.at("y_i8"), core::dtype::kInt8, { 2, 4 }, expected, 0);
}
}  // namespace
}  // namespace spacemit::test
