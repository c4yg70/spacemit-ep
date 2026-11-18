// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "../bench_util.h"
#include "unit_test/dense_op_test.h"
#include "unit_test/test_ops.h"

static const std::vector<std::string> conv2d_arg_names = { "Batch",  "H",        "W",   "IC",    "OC",     "Kernel",
                                                           "Stride", "Dilation", "Pad", "Group", "Threads" };

struct Conv2DBenchConfig {
    SpineDims        input_shape;
    std::vector<int> kernel_shape;
    std::vector<int> pads;
    std::vector<int> strides;
    std::vector<int> dilations;
    int64_t          output_channels;
    int64_t          groups;
    bool             has_bias;
    int              num_threads;
};

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

namespace test {

template <typename ActType, typename FilterType, typename BiasType, typename OutputType>
class SpineConvOpBench : public SpineOptester {
  public:
    SpineConvOpBench(const Conv2DBenchConfig & config) :

        SpineOptester(config.num_threads) {
        int64_t Batch = config.input_shape[0];
        int64_t H     = config.input_shape[1];
        int64_t W     = config.input_shape[2];
        int64_t IC    = config.input_shape[3];

        int64_t OC = config.output_channels;
        int64_t KH = config.kernel_shape[0];
        int64_t KW = config.kernel_shape[1];

        GenerateRandomInputF(config.input_shape);
        GenerateRandomWeightsF({ OC, IC / config.groups, KH, KW });
        if (config.has_bias) {
            GenerateRandomBiasF({ OC });
        }

        int64_t stride_h = config.strides[0];
        int64_t stride_w = config.strides[1];

        int64_t pt = config.pads[0];
        int64_t pd = config.pads[1];
        int64_t pl = config.pads[2];
        int64_t pr = config.pads[3];

        int64_t OH = (H + pt + pd - KH) / stride_h + 1;
        int64_t OW = (W + pl + pr - KW) / stride_w + 1;
        (void) OH;
        (void) OW;

        kernel_shape_    = config.kernel_shape;
        pads_            = config.pads;
        strides_         = config.strides;
        dilations_       = config.dilations;
        groups_          = config.groups;
        output_channels_ = config.output_channels;
    }

    void GenerateRandomInputF(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        GenerateRandom(XF_, shape, (ActType) range_min, (ActType) range_max);
    }

    void GenerateRandomWeightsF(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        GenerateRandom(WF_, shape, (ActType) range_min, (ActType) range_max);
    }

    void GenerateRandomBiasF(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        GenerateRandom(BF_, shape, (ActType) range_min, (ActType) range_max);
    }

    void Run() {
        if (!IsExecutorCreated()) {
            std::vector<::spacemit::framework::SpineTensor *> dense_input = {};
            auto *                                            q_in_tensor = MakeTensor("q_in", true, false);
            input_tensors.push_back(q_in_tensor);
            dense_input.push_back(q_in_tensor);

            auto * q_w_tensor = MakeTensor("q_w", true, false);
            if (weight_is_const_) {
                AddlInitializers(q_w_tensor);
            }

            input_tensors.push_back(q_w_tensor);
            dense_input.push_back(q_w_tensor);

            if (BF_.data_) {
                auto * b_tensor = MakeTensor("b", true, false);
                AddlInitializers(b_tensor);
                dense_input.push_back(b_tensor);
                bias_tensors.push_back(b_tensor);
            }

            auto * dense_node    = MakeNode(op_type_, "dense_node", dense_input, 1);
            auto & dq_out_tensor = dense_node->Output(0);

            SetNodeAttributes(dense_node);

            output_tensors.push_back(&dq_out_tensor);
            AddOutputs(&dq_out_tensor);

            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;
        input_data.reserve(input_tensors.size() + bias_tensors.size());

        // input
        size_t input_index = 0;
        auto   data_type   = SpineDType::kFloat16;
        input_data.emplace(input_tensors[input_index]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(data_type, XF_.shape_), XF_.data_.get()));
        input_index += 1;

        // weight
        input_data.emplace(input_tensors[input_index]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(data_type, WF_.shape_), WF_.data_.get()));
        input_index += 1;

        // bias
        if (bias_tensors.size()) {
            input_data.emplace(bias_tensors[0]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(data_type, BF_.shape_), BF_.data_.get()));
        }

        assert(input_index == (1 + 1));

        Execute(input_data, output_data);
    }

  private:
    virtual void SetNodeAttributes(::spacemit::framework::SpineNode * node) {
        if (pads_.size() > 0) {
            node->AddAttribute("pads", pads_);
        }
        if (dilations_.size() > 0) {
            node->AddAttribute("dilations", dilations_);
        }
        if (groups_ > 1) {
            node->AddAttribute("group", groups_);
        }
        if (kernel_shape_.size() > 0) {
            node->AddAttribute("kernel_shape", kernel_shape_);
        }
        if (strides_.size() > 0) {
            node->AddAttribute("strides", strides_);
        }
        if (transA_) {
            node->AddAttribute("transA", transA_);
        }
        if (transB_) {
            node->AddAttribute("transB", transB_);
        }
        if (alpha_ != 1.0) {
            node->AddAttribute("alpha", alpha_);
        }
        if (beta_ != 1.0) {
            node->AddAttribute("beta", beta_);
        }
    }

    QuantizedTensor<ActType>        X_;
    QuantizedTensor<FilterType>     W_;
    QuantizedTensor<float>          B_;
    FloatTensor<ActType>            XF_;
    FloatTensor<ActType>            WF_;
    FloatTensor<ActType>            BF_;
    IAllocatorUniquePtr<OutputType> Y_Ref_;
    size_t                          Y_Ref_size_{ 0 };

    std::vector<::spacemit::framework::SpineTensor *> input_tensors;
    std::vector<::spacemit::framework::SpineTensor *> bias_tensors;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors;

    float   output_scale_{ 1.0f };
    ActType output_zero_point_{ 0 };

    std::string      op_type_{ "Conv" };
    std::vector<int> pads_;
    std::vector<int> strides_;
    std::vector<int> dilations_;
    std::vector<int> kernel_shape_;
    int              groups_{ 0 };
    int64_t          output_channels_{ 0 };
    bool             transA_{ false };
    bool             transB_{ false };
    float            alpha_ = 1.0;
    float            beta_  = 1.0;

    bool weight_is_const_{ true };
};

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime

static Conv2DBenchConfig MakeConv2DBenchConfig(const benchmark::State & state, bool has_bias) {
    const int64_t Batch    = static_cast<int64_t>(state.range(0));
    const int64_t H        = static_cast<int64_t>(state.range(1));
    const int64_t W        = static_cast<int64_t>(state.range(2));
    const int64_t IC       = static_cast<int64_t>(state.range(3));
    const int64_t OC       = static_cast<int64_t>(state.range(4));
    const int64_t Kernel   = static_cast<int64_t>(state.range(5));
    const int64_t Stride   = static_cast<int64_t>(state.range(6));
    const int64_t Dilation = static_cast<int64_t>(state.range(7));
    const int64_t Pad      = static_cast<int64_t>(state.range(8));
    const int64_t Group    = static_cast<int64_t>(state.range(9));
    const int64_t Threads  = static_cast<int64_t>(state.range(10));

    return {
        { Batch, H, W, IC },
        { static_cast<int>(Kernel), static_cast<int>(Kernel) },
        { static_cast<int>(Pad), static_cast<int>(Pad), static_cast<int>(Pad), static_cast<int>(Pad) },
        { static_cast<int>(Stride), static_cast<int>(Stride) },
        { static_cast<int>(Dilation), static_cast<int>(Dilation) },
        OC,
        Group,
        has_bias,
        static_cast<int>(Threads)
    };
}

void CONV2D_FP16(benchmark::State & state, bool HasBias) {
    const auto config = MakeConv2DBenchConfig(state, HasBias);

    const int64_t Batch    = config.input_shape[0];
    const int64_t H        = config.input_shape[1];
    const int64_t W        = config.input_shape[2];
    const int64_t IC       = config.input_shape[3];
    const int64_t OC       = config.output_channels;
    const int64_t Kernel   = config.kernel_shape[0];
    const int64_t Stride   = config.strides[0];
    const int64_t Dilation = config.dilations[0];
    const int64_t Pad      = config.pads[0];
    const int64_t Group    = config.groups;
    const int64_t Threads  = config.num_threads;

    onnxruntime::spacemit::test::SpineConvOpBench<_spe_fp16_, _spe_fp16_, _spe_fp16_, _spe_fp16_> op_bench(config);

    op_bench.EnableProfiling("conv2d_" + std::to_string(Batch) + "x" + std::to_string(H) + "x" + std::to_string(W) +
                             "x" + std::to_string(IC)                               //
                             + "_" + std::to_string(OC) + "x" + std::to_string(IC / Group) + "x" +
                             std::to_string(Kernel) + "+" + std::to_string(Kernel)  //
                             + "_G" + std::to_string(Group) + "_S" + std::to_string(Stride) + "P" +
                             std::to_string(Pad) + "D" + std::to_string(Dilation)   //
                             + "_" + std::to_string(Threads));

    op_bench.Run();

    for (auto _ : state) {
        op_bench.Run();
    }

    double ops = 2 * Batch * ((H + 2 * Pad - Kernel) / Stride + 1) * ((W + 2 * Pad - Kernel) / Stride + 1) * OC *
                 (Kernel * Kernel * (IC / Group));

    double volume_in_byte =
        Batch * H * W * IC * sizeof(_spe_fp16_) + OC * (IC / Group) * Kernel * Kernel * sizeof(_spe_fp16_) +
        Batch * ((H + 2 * Pad - Kernel) / Stride + 1) * ((W + 2 * Pad - Kernel) / Stride + 1) * OC * sizeof(_spe_fp16_);

    //state.counters["GOPS"] = benchmark::Counter(uint64_t(state.iterations()) * ops / 1e09, benchmark::Counter::kIsRate);
    state.counters["GBPS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume_in_byte / 1e09, benchmark::Counter::kIsRate);
}

static void DWConv2DK3S1D1P1Size(benchmark::internal::Benchmark * b) {
    b->ArgNames(conv2d_arg_names);
    // Args for  "Batch", "H", "W", "IC", "OC", "Kernel", "Stride", "Dilation", "Pad", "Group", "Threads"
    b->Args({ 1, 128, 128, 192, 192, 3, 1, 1, 1, 192, 1 });
    b->Args({ 1, 256, 256, 192, 192, 3, 1, 1, 1, 192, 1 });
    b->Args({ 1, 128, 128, 384, 384, 3, 1, 1, 1, 384, 1 });
    b->Args({ 1, 256, 256, 384, 384, 3, 1, 1, 1, 384, 1 });
    // b->Args({ 1, 56, 56, 16, 16, 5, 1, 1, 1, 16, 1 });
    // b->Args({ 1, 56, 56, 16, 16, 5, 1, 1, 1, 16, 1 });
    // b->Args({ 1, 28, 28, 16, 16, 5, 1, 1, 1, 16, 1 });
    // b->Args({ 1, 14, 14, 16, 16, 5, 1, 1, 1, 16, 1 });
    // b->Args({ 1, 7, 7, 16, 16, 5, 1, 1, 1, 16, 1 });
    b->Args({ 1, 128, 128, 192, 192, 5, 1, 1, 1, 192, 1 });
    b->Args({ 1, 256, 256, 192, 192, 5, 1, 1, 1, 192, 1 });
    b->Args({ 1, 128, 128, 384, 384, 5, 1, 1, 1, 384, 1 });
    b->Args({ 1, 256, 256, 384, 384, 5, 1, 1, 1, 384, 1 });

    // b->Args({ 1, 56, 56, 16, 16, 7, 1, 1, 1, 16, 1 });
    // b->Args({ 1, 56, 56, 16, 16, 7, 1, 1, 1, 16, 1 });
    // b->Args({ 1, 28, 28, 16, 16, 7, 1, 1, 1, 16, 1 });
    // b->Args({ 1, 14, 14, 16, 16, 7, 1, 1, 1, 16, 1 });
    // b->Args({ 1, 7, 7, 16, 16, 7, 1, 1, 1, 16, 1 });
    b->Args({ 1, 128, 128, 192, 192, 7, 1, 1, 1, 192, 1 });
    b->Args({ 1, 256, 256, 192, 192, 7, 1, 1, 1, 192, 1 });
    b->Args({ 1, 128, 128, 384, 384, 7, 1, 1, 1, 384, 1 });
    b->Args({ 1, 256, 256, 384, 384, 7, 1, 1, 1, 384, 1 });

    // b->Args({ 1, 56, 56, 64, 64, 3, 1, 1, 1, 64, 1 });
    // b->Args({ 1, 28, 28, 64, 64, 3, 1, 1, 1, 64, 1 });
    // b->Args({ 1, 14, 14, 64, 64, 3, 1, 1, 1, 64, 1 });
    // b->Args({ 1, 7, 7, 64, 64, 3, 1, 1, 1, 64, 1 });

    // b->Args({ 1, 128, 128, 64, 64, 3, 1, 1, 1, 64, 1 });
    // b->Args({ 1, 256, 256, 64, 64, 3, 1, 1, 1, 64, 1 });
    // b->Args({ 1, 256, 256, 96, 96, 3, 1, 1, 1, 96, 1 });
    // b->Args({ 1, 128, 128, 192, 192, 3, 1, 1, 1, 192, 1 });
    // b->Args({ 1, 128, 128, 384, 384, 3, 1, 1, 1, 384, 1 });

    b->Args({ 1, 112, 122, 32, 32, 3, 1, 1, 1, 32, 1 });
    b->Args({ 1, 56, 56, 96, 96, 3, 2, 1, 1, 96, 1 });
    b->Args({ 1, 56, 56, 144, 144, 3, 1, 1, 1, 144, 1 });
    b->Args({ 1, 56, 56, 144, 144, 5, 2, 1, 2, 144, 1 });
    b->Args({ 1, 28, 28, 144, 144, 5, 2, 1, 2, 144, 1 });
    b->Args({ 1, 28, 28, 240, 240, 5, 1, 1, 2, 240, 1 });
    b->Args({ 1, 14, 14, 480, 480, 5, 1, 1, 2, 480, 1 });
    b->Args({ 1, 14, 14, 672, 672, 5, 1, 1, 2, 672, 1 });
    b->Args({ 1, 7, 7, 1152, 1152, 5, 1, 1, 2, 1152, 1 });
    b->Args({ 1, 7, 7, 1152, 1152, 3, 1, 1, 1, 1152, 1 });
}

static void Conv2DK3S1D1P1Size(benchmark::internal::Benchmark * b) {
    b->ArgNames(conv2d_arg_names);
    b->Args({ 1, 11, 11, 11, 11, 3, 1, 1, 1, 1, 1 });
    b->Args({ 1, 32, 32, 31, 31, 3, 1, 1, 1, 1, 1 });
    b->Args({ 1, 32, 64, 31, 31, 3, 1, 1, 1, 1, 1 });
    b->Args({ 2, 32, 32, 31, 31, 3, 1, 1, 1, 1, 1 });
    b->Args({ 1, 32, 32, 31, 31, 3, 1, 1, 1, 1, 4 });
    b->Args({ 1, 32, 32, 31, 63, 3, 1, 1, 1, 1, 1 });
    b->Args({ 1, 63, 63, 11, 63, 3, 1, 1, 0, 1, 1 });
    b->Args({ 1, 32, 32, 31, 32, 3, 1, 1, 1, 4, 1 });
}

static void Conv2DK1S1D1P0Size(benchmark::internal::Benchmark * b) {
    b->ArgNames(conv2d_arg_names);
    b->Args({ 1, 11, 11, 11, 11, 1, 1, 1, 0, 1, 1 });
    b->Args({ 1, 32, 64, 31, 31, 1, 1, 1, 0, 1, 1 });
    b->Args({ 2, 32, 32, 31, 31, 1, 1, 1, 0, 1, 1 });
    b->Args({ 1, 32, 32, 31, 63, 1, 1, 1, 0, 1, 4 });
    b->Args({ 1, 32, 32, 32, 32, 1, 1, 1, 0, 32, 1 });
    b->Args({ 1, 32, 32, 32, 32, 1, 1, 1, 0, 4, 1 });
}

BENCHMARK_CAPTURE(CONV2D_FP16, DW_K3S1D1P1, false)->Apply(DWConv2DK3S1D1P1Size)->UseRealTime();
BENCHMARK_CAPTURE(CONV2D_FP16, Conv_K3S1D1P1, false)->Apply(Conv2DK3S1D1P1Size)->UseRealTime();
BENCHMARK_CAPTURE(CONV2D_FP16, Conv_K1S1D1P0, false)->Apply(Conv2DK1S1D1P0Size)->UseRealTime();
