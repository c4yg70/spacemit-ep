// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License

#include "../bench_util.h"
#include "unit_test/test_ops.h"
static const std::vector<std::string> UNARY_arg_names = { "N", "Threads" };

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType> class SpineUnaryOpBench : public SpineOptester {
  public:
    SpineUnaryOpBench(const std::string & op_type,
                      const SpineDims &   shape,
                      bool                is_quantize = false,
                      int64_t             threads     = 1) :
        SpineOptester(threads) {
        op_type_ = op_type;
        if (op_type_ == "Relu") {
        } else if (op_type_ == "LeakyRelu") {
            // https://onnx.ai/onnx/operators/onnx__LeakyRelu.html#attributes
            alpha_ = 0.01f;
        } else if (op_type_ == "Tanh") {
        } else if (op_type_ == "Sigmoid") {
        } else if (op_type_ == "Clip") {
            // https://onnx.ai/onnx/operators/onnx__Clip.html#attributes
            if constexpr (std::is_same_v<ActType, float>) {
                max_ = INFINITY;
                min_ = -INFINITY;
            } else {
                max_ = std::numeric_limits<ActType>::max();
                min_ = std::numeric_limits<ActType>::min();
            }
        } else if (op_type_ == "HardSigmoid") {
            // https://onnx.ai/onnx/operators/onnx__HardSigmoid.html#attributes
            alpha_ = 0.2f;
            beta_  = 0.5f;
        } else if (op_type_ == "HardSwish") {
            // https://onnx.ai/onnx/operators/onnx__HardSwish.html#attributes
            alpha_ = 1.0f / 6.0f;
            beta_  = 0.5f;
        } else if (op_type_ == "Swish") {
            alpha_ = 1.0f;
        } else if (op_type_ == "Elu") {
            alpha_ = 1.0f;
        } else if (op_type_ == "GeluTanh") {
            // https://onnx.ai/onnx/operators/onnx__Gelu.html#attributes
            approximate_ = "tanh";
            op_type_     = "Gelu";
        } else if (op_type_ == "GeluErf") {
            // https://onnx.ai/onnx/operators/onnx__Gelu.html#attributes
            approximate_ = "none";
            op_type_     = "Gelu";
        } else {
            throw std::invalid_argument("Unsupported op type " + op_type_);
        }
        is_quantized_ = is_quantize;
        if constexpr (std::is_same_v<ActType, float>) {
            GenerateRandomInputF(shape, -256.0f, 256.0f);
        } else {
            GenerateRandomInput(shape, 0.2873435914516449, 90);
        }
    }

    void SetOutputScaleAndZeroPoint(float output_scale, ActType output_zero_point) {
        output_scale_      = output_scale;
        output_zero_point_ = output_zero_point;
    }

    void SetAlpha(float alpha) { alpha_ = alpha; }

    void SetBeta(float beta) { beta_ = beta; }

    void SetMax(ActType max) { max_ = static_cast<ActType>(max); }

    void SetMin(ActType min) { min_ = static_cast<ActType>(min); }

    void SetApproximate(std::string approximate) { approximate_ = approximate; }

    void GenerateRandomInputF(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        GenerateRandom(X_F_, shape, range_min, range_max);
    }

    void GenerateRandomInput(const SpineDims & shape, float scale, ActType zero_point) {
        GenerateRandom(X_, shape, 1, scale, zero_point, std::numeric_limits<ActType>::min(),
                       std::numeric_limits<ActType>::max());
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * q_in_tensor = MakeTensor("q_in", true, false);
            input_tensors.push_back(q_in_tensor);

            std::vector<::spacemit::framework::SpineTensor *> unary_input_tensors;

            if (is_quantized_) {
                auto * q_in_scale_tensor = MakeTensor("q_in_scale", true, false);
                AddlInitializers(q_in_scale_tensor);
                auto * q_in_zp_tensor = MakeTensor("q_in_zp", true, false);
                AddlInitializers(q_in_zp_tensor);
                auto * q_in_node =
                    MakeNode("DequantizeLinear", "q_in_node", { q_in_tensor, q_in_scale_tensor, q_in_zp_tensor }, 1);
                auto & dq_in_tensor = q_in_node->Output(0);

                input_tensors.push_back(q_in_scale_tensor);
                input_tensors.push_back(q_in_zp_tensor);
                unary_input_tensors.push_back(&dq_in_tensor);
            } else {
                unary_input_tensors.push_back(q_in_tensor);
            }

            if (op_type_ == "Clip") {
                auto * clip_min_tensor = MakeTensor("clip_min", true, false);
                AddlInitializers(clip_min_tensor);
                auto * clip_max_tensor = MakeTensor("clip_max", true, false);
                AddlInitializers(clip_max_tensor);

                unary_input_tensors.push_back(clip_min_tensor);
                unary_input_tensors.push_back(clip_max_tensor);

                input_tensors.push_back(clip_min_tensor);
                input_tensors.push_back(clip_max_tensor);
            }

            auto * unary_node = MakeNode(op_type_, "unary_node", unary_input_tensors, 1);

            if (op_type_ == "Gelu") {
                unary_node->AddAttribute("approximate", approximate_);
            }

            if (op_type_ == "LeakyRelu" || op_type_ == "HardSigmoid" ||  //
                op_type_ == "HardSwish" || op_type_ == "Elu" ||          //
                op_type_ == "Swish"                                      //
            ) {
                unary_node->AddAttribute("alpha", alpha_);
            }

            if (op_type_ == "HardSigmoid" || op_type_ == "HardSwish") {
                unary_node->AddAttribute("beta", beta_);
            }

            auto & dq_out_tensor = unary_node->Output(0);

            if (is_quantized_) {
                auto * q_out_scale_tensor = MakeTensor("q_out_scale", true, false);
                AddlInitializers(q_out_scale_tensor);
                auto * q_out_zp_tensor = MakeTensor("q_out_zp", true, false);
                AddlInitializers(q_out_zp_tensor);
                input_tensors.push_back(q_out_scale_tensor);
                input_tensors.push_back(q_out_zp_tensor);
                auto * q_out_node   = MakeNode("QuantizeLinear", "q_out_node",
                                               { &dq_out_tensor, q_out_scale_tensor, q_out_zp_tensor }, 1);
                auto & q_out_tensor = q_out_node->Output(0);
                output_tensors.push_back(&q_out_tensor);
                AddOutputs(&q_out_tensor);
            } else {
                output_tensors.push_back(&dq_out_tensor);
                AddOutputs(&dq_out_tensor);
            }

            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        size_t input_data_idx = 0;
        if constexpr (std::is_same_v<ActType, float>) {
            input_data.emplace(
                input_tensors[input_data_idx]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, X_F_.shape_),
                    X_F_.data_.get()));
        } else if constexpr (std::is_same_v<ActType, int8_t>) {
            input_data.emplace(
                input_tensors[input_data_idx]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, X_.shape_), X_.data_.get()));
        } else if constexpr (std::is_same_v<ActType, uint8_t>) {
            input_data.emplace(
                input_tensors[input_data_idx]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kUInt8, X_.shape_), X_.data_.get()));
        } else {
            throw std::invalid_argument("Unsupported data type");
        }
        input_data_idx += 1;

        if (is_quantized_) {
            if constexpr (std::is_same_v<ActType, int8_t>) {
                input_data.emplace(input_tensors[input_data_idx]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }),
                                       X_.scale_.get()));
                input_data.emplace(input_tensors[input_data_idx + 1]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, { 1 }),
                                       X_.zero_point_.get()));
            } else if constexpr (std::is_same_v<ActType, uint8_t>) {
                input_data.emplace(input_tensors[input_data_idx]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }),
                                       X_.scale_.get()));
                input_data.emplace(input_tensors[input_data_idx + 1]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kUInt8, { 1 }),
                                       X_.zero_point_.get()));
            } else {
                throw std::invalid_argument("Unsupported data type");
            }
            input_data_idx += 2;
        }

        if (op_type_ == "Clip") {
            if constexpr (std::is_same_v<ActType, float>) {
                input_data.emplace(
                    input_tensors[input_data_idx]->Name(),
                    ::spacemit::framework::OnnxTensorData(
                        ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }), &min_));
                input_data.emplace(
                    input_tensors[input_data_idx + 1]->Name(),
                    ::spacemit::framework::OnnxTensorData(
                        ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }), &max_));
            } else if constexpr (std::is_same_v<ActType, int8_t>) {
                input_data.emplace(
                    input_tensors[input_data_idx]->Name(),
                    ::spacemit::framework::OnnxTensorData(
                        ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, { 1 }), &min_));
                input_data.emplace(
                    input_tensors[input_data_idx + 1]->Name(),
                    ::spacemit::framework::OnnxTensorData(
                        ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, { 1 }), &max_));
            } else if constexpr (std::is_same_v<ActType, uint8_t>) {
                input_data.emplace(
                    input_tensors[input_data_idx]->Name(),
                    ::spacemit::framework::OnnxTensorData(
                        ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kUInt8, { 1 }), &min_));
                input_data.emplace(
                    input_tensors[input_data_idx + 1]->Name(),
                    ::spacemit::framework::OnnxTensorData(
                        ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kUInt8, { 1 }), &max_));
            } else {
                throw std::invalid_argument("Unsupported data type");
            }
            input_data_idx += 2;
        }

        if (is_quantized_) {
            if constexpr (std::is_same_v<ActType, int8_t>) {
                input_data.emplace(input_tensors[input_data_idx]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }),
                                       &output_scale_));
                input_data.emplace(input_tensors[input_data_idx + 1]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, { 1 }),
                                       &output_zero_point_));
            } else if constexpr (std::is_same_v<ActType, uint8_t>) {
                input_data.emplace(input_tensors[input_data_idx]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }),
                                       &output_scale_));
                input_data.emplace(input_tensors[input_data_idx + 1]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kUInt8, { 1 }),
                                       &output_zero_point_));
            } else {
                throw std::invalid_argument("Unsupported data type");
            }
            input_data_idx += 2;
        }

        Execute(input_data, output_data);
    }

  private:
    std::string op_type_;
    bool        is_quantized_{ false };

    QuantizedTensor<ActType> X_;
    FloatTensor<ActType>     X_F_;

    std::vector<::spacemit::framework::SpineTensor *> input_tensors;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors;

    float   output_scale_{ 1.0f };
    ActType output_zero_point_{ 0 };

    ActType     min_;
    ActType     max_;
    float       alpha_;
    float       beta_;
    std::string approximate_{ "none" };
};

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime

#define TEST_UNARY(op_type)                                                                                           \
    op_type(Relu) op_type(LeakyRelu) op_type(Tanh) op_type(Sigmoid) op_type(Clip) op_type(HardSigmoid) op_type(Swish) \
        op_type(HardSwish) op_type(Elu) op_type(GeluTanh) op_type(GeluErf)

#define BENCH_QLINEAR_UNARY_F32(op_type)                                                                      \
    void bench_unary_##op_type##_F32(benchmark::State & state) {                                              \
        const int64_t                                         N       = static_cast<int64_t>(state.range(0)); \
        const int                                             threads = static_cast<int>(state.range(1));     \
        onnxruntime::spacemit::test::SpineUnaryOpBench<float> op_bench(#op_type, { N }, false, threads);      \
        op_bench.Run();                                                                                       \
        for (auto _ : state) {                                                                                \
            op_bench.Run();                                                                                   \
        }                                                                                                     \
    }
TEST_UNARY(BENCH_QLINEAR_UNARY_F32)

#define BENCH_QLINEAR_UNARY_S8(op_type)                                                                        \
    void bench_unary_##op_type##_S8(benchmark::State & state) {                                                \
        const int64_t                                          N       = static_cast<int64_t>(state.range(0)); \
        const int                                              threads = static_cast<int>(state.range(1));     \
        onnxruntime::spacemit::test::SpineUnaryOpBench<int8_t> op_bench(#op_type, { N }, true, threads);       \
        op_bench.Run();                                                                                        \
        for (auto _ : state) {                                                                                 \
            op_bench.Run();                                                                                    \
        }                                                                                                      \
    }
TEST_UNARY(BENCH_QLINEAR_UNARY_S8)

#define BENCH_QLINEAR_UNARY_U8(op_type)                                                                         \
    void bench_unary_##op_type##_U8(benchmark::State & state) {                                                 \
        const int64_t                                           N       = static_cast<int64_t>(state.range(0)); \
        const int                                               threads = static_cast<int>(state.range(1));     \
        onnxruntime::spacemit::test::SpineUnaryOpBench<uint8_t> op_bench(#op_type, { N }, true, threads);       \
        op_bench.Run();                                                                                         \
        for (auto _ : state) {                                                                                  \
            op_bench.Run();                                                                                     \
        }                                                                                                       \
    }
TEST_UNARY(BENCH_QLINEAR_UNARY_U8)

static void QUnarySize(benchmark::internal::Benchmark * b) {
    b->ArgNames(UNARY_arg_names);
    // Args for  "N", "Threads"

    b->Args({ 128, 1 });
    b->Args({ 128, 2 });
    b->Args({ 128, 4 });

    b->Args({ 256, 1 });
    b->Args({ 256, 2 });
    b->Args({ 256, 4 });

    b->Args({ 512, 1 });
    b->Args({ 512, 2 });
    b->Args({ 512, 4 });

    b->Args({ 1024, 1 });
    b->Args({ 1024, 2 });
    b->Args({ 1024, 4 });

    b->Args({ 2048, 1 });
    b->Args({ 2048, 2 });
    b->Args({ 2048, 4 });
}

#define BENCH_TEST_QLINEAR_UNARY_F32(op_type) BENCHMARK(bench_unary_##op_type##_F32)->Apply(QUnarySize)->UseRealTime();
#define BENCH_TEST_QLINEAR_UNARY_S8(op_type)  BENCHMARK(bench_unary_##op_type##_S8)->Apply(QUnarySize)->UseRealTime();
#define BENCH_TEST_QLINEAR_UNARY_U8(op_type)  BENCHMARK(bench_unary_##op_type##_U8)->Apply(QUnarySize)->UseRealTime();

TEST_UNARY(BENCH_TEST_QLINEAR_UNARY_F32)
TEST_UNARY(BENCH_TEST_QLINEAR_UNARY_S8)
TEST_UNARY(BENCH_TEST_QLINEAR_UNARY_U8)
