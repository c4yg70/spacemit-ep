// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License

#include "../bench_util.h"
#include "unit_test/test_ops.h"

static const std::vector<std::string> qconv2d_arg_names = { "M",   "N",     "K",     "Kernel_w", "Stride",
                                                            "Pad", "Batch", "Group", "Threads" };

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

namespace test {

template <typename ActType, typename FilterType> class SpineDynamicQLinearConvOpBench : public SpineOptester {
  public:
    SpineDynamicQLinearConvOpBench(int threads = 1) : SpineOptester(threads) {}

    void SetKernelShape(const std::vector<int> & kernel_shape) { kernel_shape_ = kernel_shape; }

    void SetPads(const std::vector<int> & pads) { pads_ = pads; }

    void SetStrides(const std::vector<int> & strides) { strides_ = strides; }

    void SetDilations(const std::vector<int> & dilations) { dilations_ = dilations; }

    void SetGroups(int groups) { groups_ = groups; }

    void GenerateRandomWeights(const SpineDims & shape, float scale, FilterType zero_point, bool per_channel) {
        if (std::is_signed<FilterType>::value) {
            GenerateRandom(W_, shape, per_channel ? shape[0] : 1, scale, zero_point, -63, 63);
        } else {
            GenerateRandom(W_, shape, per_channel ? shape[0] : 1, scale, zero_point, 0, 255);
        }
    }

    void GenerateRandomBias(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        GenerateRandom(B_, shape, range_min, range_max);
    }

    void GenerateRandomInput(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        GenerateRandom(X_, shape, range_min, range_max);
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * f_in_tensor = MakeTensor("f_in", true, false);

            auto * dynq_in_node = MakeNode("DynamicQuantizeLinear", "dynq_in_node",  //
                                           { f_in_tensor }, 3);
            dynq_in_node->AddAttribute("dtype", ONNX_NAMESPACE::TensorProto_DataType_INT8);
            auto & dynq_out_tensor   = dynq_in_node->Output(0);
            auto & dynq_scale_tensor = dynq_in_node->Output(1);
            auto & dynq_zp_tensor    = dynq_in_node->Output(2);

            auto * dq_in_node    = MakeNode("DequantizeLinear", "dq_in_node",  //
                                            { &dynq_out_tensor, &dynq_scale_tensor, &dynq_zp_tensor }, 1);
            auto & dq_out_tensor = dq_in_node->Output(0);

            input_tensors.push_back(f_in_tensor);

            auto * q_w_tensor = MakeTensor("q_w", true, false);
            AddlInitializers(q_w_tensor);
            auto * q_w_scale_tensor = MakeTensor("q_w_scale", true, false);
            AddlInitializers(q_w_scale_tensor);
            auto * q_w_zp_tensor = MakeTensor("q_w_zp", true, false);
            AddlInitializers(q_w_zp_tensor);
            auto * q_w_node =
                MakeNode("DequantizeLinear", "q_w_node", { q_w_tensor, q_w_scale_tensor, q_w_zp_tensor }, 1);
            auto & dq_w_tensor = q_w_node->Output(0);

            input_tensors.push_back(q_w_tensor);
            input_tensors.push_back(q_w_scale_tensor);
            input_tensors.push_back(q_w_zp_tensor);

            std::vector<::spacemit::framework::SpineTensor *> conv_input = { &dq_out_tensor, &dq_w_tensor };
            if (B_.data_) {
                auto * f_b_tensor = MakeTensor("f_b", true, false);
                AddlInitializers(f_b_tensor);
                conv_input.push_back(f_b_tensor);
                bias_tensors.push_back(f_b_tensor);
            }

            auto * conv_node    = MakeNode("Conv", "conv_node", conv_input, 1);
            auto & f_out_tensor = conv_node->Output(0);

            if (pads_.size() > 0) {
                conv_node->AddAttribute("pads", pads_);
            }
            if (dilations_.size() > 0) {
                conv_node->AddAttribute("dilations", dilations_);
            }
            if (groups_ > 1) {
                conv_node->AddAttribute("group", groups_);
            }
            if (kernel_shape_.size() > 0) {
                conv_node->AddAttribute("kernel_shape", kernel_shape_);
            }
            if (strides_.size() > 0) {
                conv_node->AddAttribute("strides", strides_);
            }

            output_tensors.push_back(&f_out_tensor);
            AddOutputs(&f_out_tensor);

            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;
        input_data.reserve(input_tensors.size() + bias_tensors.size());

        // input
        input_data.emplace(input_tensors[0]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(SpineDType::kFloat32, X_.shape_), X_.data_.get()));

        // weight
        if constexpr (std::is_same_v<FilterType, int8_t>) {
            input_data.emplace(
                input_tensors[1]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(SpineDType::kInt8, W_.shape_), W_.data_.get()));
            input_data.emplace(input_tensors[3]->Name(), ::spacemit::framework::OnnxTensorData(
                                                             ::spacemit::framework::OnnxTensorInfo(
                                                                 SpineDType::kInt8, W_.quantize_parameter_shape_),
                                                             W_.zero_point_.get()));
        } else if constexpr (std::is_same_v<FilterType, uint8_t>) {
            input_data.emplace(
                input_tensors[1]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(SpineDType::kUInt8, W_.shape_), W_.data_.get()));
            input_data.emplace(input_tensors[3]->Name(), ::spacemit::framework::OnnxTensorData(
                                                             ::spacemit::framework::OnnxTensorInfo(
                                                                 SpineDType::kUInt8, W_.quantize_parameter_shape_),
                                                             W_.zero_point_.get()));
        }
        input_data.emplace(input_tensors[2]->Name(), ::spacemit::framework::OnnxTensorData(
                                                         ::spacemit::framework::OnnxTensorInfo(
                                                             SpineDType::kFloat32, W_.quantize_parameter_shape_),
                                                         W_.scale_.get()));

        if (bias_tensors.size() > 0) {
            // bias
            input_data.emplace(
                bias_tensors[0]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(SpineDType::kFloat32, B_.shape_), B_.data_.get()));
        }

        Execute(input_data, output_data);
    }

  private:
    FloatTensor<ActType>            X_;
    QuantizedTensor<FilterType>     W_;
    FloatTensor<ActType>            B_;
    IAllocatorUniquePtr<ActType>    Y_Ref_;
    size_t                          Y_Ref_size_{ 0 };
    IAllocatorUniquePtr<FilterType> X_quant_;
    size_t                          X_quant_size_{ 0 };
    std::vector<int>                pads_;
    std::vector<int>                strides_;
    std::vector<int>                dilations_;
    std::vector<int>                kernel_shape_;
    int                             groups_{ 0 };

    std::vector<::spacemit::framework::SpineTensor *> input_tensors;
    std::vector<::spacemit::framework::SpineTensor *> bias_tensors;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors;
};

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime

void DYNAMIC_QCONV2D(benchmark::State & state, bool per_channel) {
    const int64_t M = static_cast<int64_t>(state.range(0));
    const int64_t N = static_cast<int64_t>(state.range(1));
    const int64_t K = static_cast<int64_t>(state.range(2));

    const int kernel  = static_cast<int>(state.range(3));
    const int stride  = static_cast<int>(state.range(4));
    const int pad     = static_cast<int>(state.range(5));
    const int batch   = static_cast<int>(state.range(6));
    const int group   = static_cast<int>(state.range(7));
    const int threads = static_cast<int>(state.range(8));

    onnxruntime::spacemit::test::SpineDynamicQLinearConvOpBench<float, int8_t> op_bench(threads);
    op_bench.SetKernelShape({ kernel });
    op_bench.SetStrides({ stride });
    op_bench.SetPads({ pad, pad });
    op_bench.GenerateRandomWeights({ N, K, kernel }, 0.0625f, 0, true);
    op_bench.GenerateRandomBias({ N });
    op_bench.GenerateRandomInput({ 1, M, K }, -2.0, 3.0);
    op_bench.Run();

    for (auto _ : state) {
        op_bench.Run();
    }

    double ops = 2 * (M + 2 * pad - kernel + 1) * N * K * kernel * batch / (stride * stride * group);

    state.counters["GOPS"] = benchmark::Counter(uint64_t(state.iterations()) * ops / 1e09, benchmark::Counter::kIsRate);
}

static void DynamicQConv2DSLIDEWINDOWSize(benchmark::internal::Benchmark * b) {
    b->ArgNames(qconv2d_arg_names);
    // Args for  "M", "N", "K", "Kernel_w", "Stride", "Pad", "Batch", "Group", "Threads"
    b->Args({ 32, 256, 128, 11, 1, 0, 1, 1, 1 });
    b->Args({ 840, 256, 128, 11, 1, 0, 1, 1, 1 });
    b->Args({ 840, 256, 128, 11, 1, 0, 1, 1, 2 });
    b->Args({ 840, 256, 128, 11, 1, 0, 1, 1, 2 });
    b->Args({ 840, 256, 128, 11, 1, 0, 1, 1, 4 });
    b->Args({ 840, 256, 128, 11, 1, 0, 1, 1, 4 });
}

BENCHMARK_CAPTURE(DYNAMIC_QCONV2D, QC_SLIDEWINDOW_GEMM, true)->Apply(DynamicQConv2DSLIDEWINDOWSize)->UseRealTime();
