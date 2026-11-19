// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License

#include "../bench_util.h"
#include "unit_test/test_ops.h"

static const std::vector<std::string> qconv2d_arg_names = { "M",   "N",     "K",     "Kernel", "Stride",
                                                            "Pad", "Batch", "Group", "Threads" };

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType, typename FilterType> class SpineQLinearConvOpBench : public SpineOptester {
  public:
    SpineQLinearConvOpBench(const SpineDims &        input_shape,      //
                            const std::vector<int> & kernel_shape,     //
                            const std::vector<int> & pads,             //
                            const std::vector<int> & strides,          //
                            const std::vector<int> & dilations,        //
                            int64_t                  groups,           //
                            int64_t                  batch_size,       //
                            int64_t                  output_channels,  //
                            int64_t                  input_channels,   //
                            bool                     per_channel,      //
                            int                      num_threads) :
        SpineOptester(num_threads) {
        kernel_shape_ = kernel_shape;
        pads_         = pads;
        strides_      = strides;
        dilations_    = dilations;
        groups_       = groups;
        per_channel_  = per_channel;

        if (input_shape.size() == 2) {
            GenerateRandom(X_, { batch_size, input_shape[0], input_shape[1], input_channels }, 1, 0.125f, (ActType) 10,
                           std::numeric_limits<ActType>::min(), std::numeric_limits<ActType>::max());

            SpineDims weight_shape = { output_channels, input_channels / groups_, kernel_shape[0], kernel_shape[1] };
            if (std::is_signed<FilterType>::value) {
                GenerateRandom(W_, weight_shape, per_channel_ ? weight_shape[0] : 1, 0.125f, (FilterType) 0, -63, 63);
            } else {
                GenerateRandom(W_, weight_shape, per_channel_ ? weight_shape[0] : 1, 0.125f, (FilterType) 0, 0, 255);
            }
            GenerateRandom(B_, { output_channels }, per_channel ? output_channels : 1, 0.03125f, 0, -1024, 1024);
        } else {
            throw std::invalid_argument("input shape size must be 2");
        }
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * q_in_tensor       = MakeTensor("q_in", true, false);
            auto * q_in_scale_tensor = MakeTensor("q_in_scale", true, false);
            AddlInitializers(q_in_scale_tensor);
            auto * q_in_zp_tensor = MakeTensor("q_in_zp", true, false);
            AddlInitializers(q_in_zp_tensor);
            auto * q_in_node =
                MakeNode("DequantizeLinear", "q_in_node", { q_in_tensor, q_in_scale_tensor, q_in_zp_tensor }, 1);
            auto & dq_in_tensor = q_in_node->Output(0);

            input_tensors.push_back(q_in_tensor);
            input_tensors.push_back(q_in_scale_tensor);
            input_tensors.push_back(q_in_zp_tensor);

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

            std::vector<::spacemit::framework::SpineTensor *> conv_input = { &dq_in_tensor, &dq_w_tensor };

            if (B_.data_) {
                auto * q_b_tensor = MakeTensor("q_b", true, false);
                AddlInitializers(q_b_tensor);
                auto * q_b_scale_tensor = MakeTensor("q_b_scale", true, false);
                AddlInitializers(q_b_scale_tensor);
                auto * q_b_zp_tensor = MakeTensor("q_b_zp", true, false);
                AddlInitializers(q_b_zp_tensor);
                auto * q_b_node =
                    MakeNode("DequantizeLinear", "q_b_node", { q_b_tensor, q_b_scale_tensor, q_b_zp_tensor }, 1);
                auto & dq_b_tensor = q_b_node->Output(0);
                conv_input.push_back(&dq_b_tensor);

                bias_tensors.push_back(q_b_tensor);
                bias_tensors.push_back(q_b_scale_tensor);
                bias_tensors.push_back(q_b_zp_tensor);
            }
            auto * conv_node     = MakeNode("Conv", "conv_node", conv_input, 1);
            auto & dq_out_tensor = conv_node->Output(0);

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

            auto * q_out_scale_tensor = MakeTensor("q_out_scale", true, false);
            AddlInitializers(q_out_scale_tensor);
            auto * q_out_zp_tensor = MakeTensor("q_out_zp", true, false);
            AddlInitializers(q_out_zp_tensor);
            input_tensors.push_back(q_out_scale_tensor);
            input_tensors.push_back(q_out_zp_tensor);
            auto * q_out_node =
                MakeNode("QuantizeLinear", "q_out_node", { &dq_out_tensor, q_out_scale_tensor, q_out_zp_tensor }, 1);
            auto & q_out_tensor = q_out_node->Output(0);

            output_tensors.push_back(&q_out_tensor);
            AddOutputs(&q_out_tensor);

            CreateExecutor();

            input_data.reserve(input_tensors.size() + bias_tensors.size());

            // input
            if constexpr (std::is_same_v<ActType, int8_t>) {
                input_data.emplace(input_tensors[0]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, X_.shape_),
                                       X_.data_.get()));
                input_data.emplace(input_tensors[2]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8,
                                                                             X_.quantize_parameter_shape_),
                                       X_.zero_point_.get()));
            } else if constexpr (std::is_same_v<ActType, uint8_t>) {
                input_data.emplace(input_tensors[0]->Name(), ::spacemit::framework::OnnxTensorData(
                                                                 ::spacemit::framework::OnnxTensorInfo(
                                                                     ::spacemit::core::dtype::kUInt8, X_.shape_),
                                                                 X_.data_.get()));
                input_data.emplace(input_tensors[2]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kUInt8,
                                                                             X_.quantize_parameter_shape_),
                                       X_.zero_point_.get()));
            }
            input_data.emplace(input_tensors[1]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                         X_.quantize_parameter_shape_),
                                   X_.scale_.get()));

            // weight
            if constexpr (std::is_same_v<FilterType, int8_t>) {
                input_data.emplace(input_tensors[3]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, W_.shape_),
                                       W_.data_.get()));
                input_data.emplace(input_tensors[5]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8,
                                                                             W_.quantize_parameter_shape_),
                                       W_.zero_point_.get()));
            } else if constexpr (std::is_same_v<FilterType, uint8_t>) {
                input_data.emplace(input_tensors[3]->Name(), ::spacemit::framework::OnnxTensorData(
                                                                 ::spacemit::framework::OnnxTensorInfo(
                                                                     ::spacemit::core::dtype::kUInt8, W_.shape_),
                                                                 W_.data_.get()));
                input_data.emplace(input_tensors[5]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kUInt8,
                                                                             W_.quantize_parameter_shape_),
                                       W_.zero_point_.get()));
            }
            input_data.emplace(input_tensors[4]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                         W_.quantize_parameter_shape_),
                                   W_.scale_.get()));

            if (bias_tensors.size() > 2) {
                // bias
                input_data.emplace(bias_tensors[0]->Name(), ::spacemit::framework::OnnxTensorData(
                                                                ::spacemit::framework::OnnxTensorInfo(
                                                                    ::spacemit::core::dtype::kInt32, B_.shape_),
                                                                B_.data_.get()));
                input_data.emplace(bias_tensors[1]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                             B_.quantize_parameter_shape_),
                                       B_.scale_.get()));
                input_data.emplace(bias_tensors[2]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt32,
                                                                             B_.quantize_parameter_shape_),
                                       B_.zero_point_.get()));
            }

            // output
            input_data.emplace(
                input_tensors[6]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }), &output_scale_));
            if constexpr (std::is_same_v<ActType, int8_t>) {
                input_data.emplace(input_tensors[7]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, { 1 }),
                                       &output_zero_point_));
            } else if constexpr (std::is_same_v<ActType, uint8_t>) {
                input_data.emplace(input_tensors[7]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kUInt8, { 1 }),
                                       &output_zero_point_));
            }
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;
        Execute(input_data, output_data);
    }

  private:
    QuantizedTensor<ActType>    X_;
    QuantizedTensor<FilterType> W_;
    QuantizedTensor<int32_t>    B_;

    std::vector<::spacemit::framework::SpineTensor *>                                     input_tensors;
    std::vector<::spacemit::framework::SpineTensor *>                                     bias_tensors;
    std::vector<::spacemit::framework::SpineTensor *>                                     output_tensors;
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;

    bool             per_channel_{ false };
    int              groups_{ 1 };
    std::vector<int> pads_;
    std::vector<int> strides_;
    std::vector<int> dilations_;
    std::vector<int> kernel_shape_;

    float   output_scale_{ 1.0f };
    ActType output_zero_point_{ 0 };
};

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime

void QCONV2D(benchmark::State & state, bool per_channel) {
    if (state.range(0) <= 0) {
        throw std::invalid_argument("M must greater than 0!");
    }
    if (state.range(1) <= 0) {
        throw std::invalid_argument("N must greater than 0!");
    }
    if (state.range(2) <= 0) {
        throw std::invalid_argument("K must greater than 0!");
    }
    if (state.range(3) <= 0) {
        throw std::invalid_argument("Kernel must greater than 0!");
    }
    if (state.range(4) <= 0) {
        throw std::invalid_argument("Stride must greater than 0!");
    }
    if (state.range(5) < 0) {
        throw std::invalid_argument("Pad must greater than 0!");
    }
    if (state.range(6) <= 0) {
        throw std::invalid_argument("Batch must greater than 0!");
    }
    if (state.range(7) <= 0) {
        throw std::invalid_argument("Group must greater than 0!");
    }
    if (state.range(8) <= 0) {
        throw std::invalid_argument("Threads must greater than 0!");
    }

    const int64_t M = static_cast<int64_t>(state.range(0));
    const int64_t N = static_cast<int64_t>(state.range(1));
    const int64_t K = static_cast<int64_t>(state.range(2));

    const int kernel  = static_cast<int>(state.range(3));
    const int stride  = static_cast<int>(state.range(4));
    const int pad     = static_cast<int>(state.range(5));
    const int batch   = static_cast<int>(state.range(6));
    const int group   = static_cast<int>(state.range(7));
    const int threads = static_cast<int>(state.range(8));

    onnxruntime::spacemit::test::SpineQLinearConvOpBench<int8_t, int8_t> op_bench(  //
        { M, M },                                                                   //
        { kernel, kernel },                                                         //
        { pad, pad, pad, pad },                                                     //
        { stride, stride },                                                         //
        { 1, 1 },                                                                   //
        group, batch, N, K, per_channel, threads);

    op_bench.EnableProfiling(
        "qconv2d_" + std::to_string(M) + "_" + std::to_string(N) + "_" + std::to_string(K)         //
        + "_" + std::to_string(kernel) + "_" + std::to_string(stride) + "_" + std::to_string(pad)  //
        + "_" + std::to_string(batch) + "_" + std::to_string(group) + "_" + std::to_string(threads) + "_");
    op_bench.Run();

    for (auto _ : state) {
        op_bench.Run();
    }

    double ops = 2 * (M + 2 * pad) * (M + 2 * pad) * K * N * kernel * kernel * batch / (stride * stride * group);

    state.counters["GOPS"] = benchmark::Counter(uint64_t(state.iterations()) * ops / 1e09, benchmark::Counter::kIsRate);
}

static void QConv2DIM2COLSize(benchmark::internal::Benchmark * b) {
    b->ArgNames(qconv2d_arg_names);
    // Args for  "M", "N", "K", "Kernel", "Stride", "Pad", "Batch", "Group", "Threads"
    b->Args({ 56, 512, 256, 1, 2, 0, 1, 1, 1 });
    b->Args({ 56, 512, 256, 1, 2, 0, 1, 1, 2 });
    b->Args({ 56, 512, 256, 1, 2, 0, 1, 1, 4 });

    b->Args({ 7, 2048, 512, 1, 1, 0, 1, 1, 1 });
    b->Args({ 7, 2048, 512, 1, 1, 0, 1, 1, 2 });
    b->Args({ 7, 2048, 512, 1, 1, 0, 1, 1, 4 });

    b->Args({ 14, 512, 1024, 1, 1, 0, 1, 1, 1 });
    b->Args({ 14, 512, 1024, 1, 1, 0, 1, 1, 2 });
    b->Args({ 14, 512, 1024, 1, 1, 0, 1, 1, 4 });

    b->Args({ 7, 128, 1024, 1, 1, 0, 1, 1, 1 });
    b->Args({ 7, 128, 1024, 1, 1, 0, 1, 1, 2 });
    b->Args({ 7, 128, 1024, 1, 1, 0, 1, 1, 4 });

    // b=2
    b->Args({ 56, 512, 256, 1, 2, 0, 2, 1, 1 });
    b->Args({ 56, 512, 256, 1, 2, 0, 2, 1, 2 });
    b->Args({ 56, 512, 256, 1, 2, 0, 2, 1, 4 });

    b->Args({ 7, 2048, 512, 1, 1, 0, 2, 1, 1 });
    b->Args({ 7, 2048, 512, 1, 1, 0, 2, 1, 2 });
    b->Args({ 7, 2048, 512, 1, 1, 0, 2, 1, 4 });

    b->Args({ 14, 512, 1024, 1, 1, 0, 2, 1, 1 });
    b->Args({ 14, 512, 1024, 1, 1, 0, 2, 1, 2 });
    b->Args({ 14, 512, 1024, 1, 1, 0, 2, 1, 4 });

    b->Args({ 7, 128, 1024, 1, 1, 0, 2, 1, 1 });
    b->Args({ 7, 128, 1024, 1, 1, 0, 2, 1, 2 });
    b->Args({ 7, 128, 1024, 1, 1, 0, 2, 1, 4 });

    // b=4
    b->Args({ 56, 512, 256, 1, 2, 0, 4, 1, 1 });
    b->Args({ 56, 512, 256, 1, 2, 0, 4, 1, 2 });
    b->Args({ 56, 512, 256, 1, 2, 0, 4, 1, 4 });

    b->Args({ 7, 2048, 512, 1, 1, 0, 4, 1, 1 });
    b->Args({ 7, 2048, 512, 1, 1, 0, 4, 1, 2 });
    b->Args({ 7, 2048, 512, 1, 1, 0, 4, 1, 4 });

    b->Args({ 14, 512, 1024, 1, 1, 0, 4, 1, 1 });
    b->Args({ 14, 512, 1024, 1, 1, 0, 4, 1, 2 });
    b->Args({ 14, 512, 1024, 1, 1, 0, 4, 1, 4 });

    b->Args({ 7, 128, 1024, 1, 1, 0, 4, 1, 1 });
    b->Args({ 7, 128, 1024, 1, 1, 0, 4, 1, 2 });
    b->Args({ 7, 128, 1024, 1, 1, 0, 4, 1, 4 });

    // b=8
    b->Args({ 56, 512, 256, 1, 2, 0, 8, 1, 1 });
    b->Args({ 56, 512, 256, 1, 2, 0, 8, 1, 2 });
    b->Args({ 56, 512, 256, 1, 2, 0, 8, 1, 4 });

    b->Args({ 7, 2048, 512, 1, 1, 0, 8, 1, 1 });
    b->Args({ 7, 2048, 512, 1, 1, 0, 8, 1, 2 });
    b->Args({ 7, 2048, 512, 1, 1, 0, 8, 1, 4 });

    b->Args({ 14, 512, 1024, 1, 1, 0, 8, 1, 1 });
    b->Args({ 14, 512, 1024, 1, 1, 0, 8, 1, 2 });
    b->Args({ 14, 512, 1024, 1, 1, 0, 8, 1, 4 });

    b->Args({ 7, 128, 1024, 1, 1, 0, 8, 1, 1 });
    b->Args({ 7, 128, 1024, 1, 1, 0, 8, 1, 2 });
    b->Args({ 7, 128, 1024, 1, 1, 0, 8, 1, 4 });
}

static void QConv2DSLIDEWINDOWSize(benchmark::internal::Benchmark * b) {
    b->ArgNames(qconv2d_arg_names);
    // Args for  "M", "N", "K", "Kernel", "Stride", "Pad", "Batch", "Group", "Threads"
    b->Args({ 28, 256, 256, 3, 2, 1, 1, 1, 1 });
    b->Args({ 28, 256, 256, 3, 2, 1, 1, 1, 2 });
    b->Args({ 28, 256, 256, 3, 2, 1, 1, 1, 4 });

    b->Args({ 28, 128, 128, 3, 1, 1, 1, 1, 1 });
    b->Args({ 28, 128, 128, 3, 1, 1, 1, 1, 2 });
    b->Args({ 28, 128, 128, 3, 1, 1, 1, 1, 4 });

    b->Args({ 14, 256, 256, 3, 1, 1, 1, 1, 1 });
    b->Args({ 14, 256, 256, 3, 1, 1, 1, 1, 2 });
    b->Args({ 14, 256, 256, 3, 1, 1, 1, 1, 4 });

    b->Args({ 7, 512, 512, 3, 1, 1, 1, 1, 1 });
    b->Args({ 7, 512, 512, 3, 1, 1, 1, 1, 2 });
    b->Args({ 7, 512, 512, 3, 1, 1, 1, 1, 4 });
}

BENCHMARK_CAPTURE(QCONV2D, QC_IM2COL_GEMM, true)->Apply(QConv2DIM2COLSize)->UseRealTime();

BENCHMARK_CAPTURE(QCONV2D, QC_SLIDEWINDOW_GEMM, true)->Apply(QConv2DSLIDEWINDOWSize)->UseRealTime();
