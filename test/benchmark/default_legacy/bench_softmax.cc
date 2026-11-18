// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "../bench_util.h"
#include "unit_test/test_ops.h"

static const std::vector<std::string> softmax_bench_arg_names = { "Case", "Axis", "Threads", "Rank", "Numel" };

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

namespace test {

struct SoftmaxBenchCase {
    std::string name;
    int64_t     axis;
    int64_t     threads;
    SpineDims   shape;
};

static std::vector<SoftmaxBenchCase> GenerateSoftmaxBenchCases() {
    std::vector<SoftmaxBenchCase> cases;

    auto add = [&](std::string name, SpineDims shape, int64_t axis, int64_t threads) {
        cases.push_back(SoftmaxBenchCase{ std::move(name), axis, threads, std::move(shape) });
    };

    // Real Softmax workloads in the model:
    //   1) 18x attention softmax : [2, 4, 512, 512], axis=-1
    //   2) 1x log_assignment     : [1, 512, 512], axis=2
    //   3) 1x log_assignment     : [1, 512, 512], axis=1
    for (const int64_t threads : { 1, 4, 8 }) {
        add("LIGHTGLUE_ATTENTION_B2_H4_S512_AXIS_LAST_T" + std::to_string(threads), { 2, 4, 512, 512 }, -1, threads);
        add("LIGHTGLUE_LOG_ASSIGN_B1_S512_AXIS2_T" + std::to_string(threads), { 1, 512, 512 }, 2, threads);
        add("LIGHTGLUE_LOG_ASSIGN_B1_S512_AXIS1_T" + std::to_string(threads), { 1, 512, 512 }, 1, threads);
    }

    // Attention-like fp16/f32 NC sweeps for row-tile/thread scaling analysis: [2, 4, n, c], axis=-1.
    for (const int64_t threads : { 4, 8 }) {
        for (const int64_t c : { 1024, 512, 256, 128, 64 }) {
            add("ATTENTION_B2_H4_N128_C" + std::to_string(c) + "_AXIS_LAST_T" + std::to_string(threads),
                { 2, 4, 128, c }, -1, threads);
        }
        for (const int64_t c : { 512, 256, 128, 64 }) {
            add("ATTENTION_B2_H4_N512_C" + std::to_string(c) + "_AXIS_LAST_T" + std::to_string(threads),
                { 2, 4, 512, c }, -1, threads);
        }
    }

    return cases;
}

template <typename ActType> class SpineSoftmaxOpBench : public SpineOptester {
  public:
    explicit SpineSoftmaxOpBench(const SoftmaxBenchCase & bench_case) :
        SpineOptester(bench_case.threads),
        axis_(bench_case.axis) {
        GenerateRandom(X_, bench_case.shape, static_cast<ActType>(-5.0f), static_cast<ActType>(5.0f));
    }

    void PrepareForPredictOnly() {
        if (!IsExecutorCreated()) {
            auto * x_tensor = MakeTensor("X", true, false);
            input_tensors_.push_back(x_tensor);

            auto * softmax_node = MakeNode("Softmax", "softmax_node", { x_tensor }, 1);
            softmax_node->AddAttribute("axis", static_cast<int>(axis_));
            auto & y_tensor = softmax_node->Output(0);
            AddOutputs(&y_tensor);

            CreateExecutor();
        }

        input_data_.clear();
        input_data_.emplace(input_tensors_[0]->Name(),
                            ::spacemit::framework::OnnxTensorData(
                                ::spacemit::framework::OnnxTensorInfo(GetDataType(), X_.shape_), X_.data_.get()));

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;
        PrepareForPredict(input_data_, output_data);
    }

    void RunPredictOnly() { SpineOptester::RunPredictOnly(input_data_); }

  private:
    static constexpr SpineDType GetDataType() {
        if constexpr (std::is_same_v<ActType, float>) {
            return SpineDType::kFloat32;
        } else if constexpr (std::is_same_v<ActType, _spe_fp16_>) {
            return SpineDType::kFloat16;
        } else {
            static_assert(sizeof(ActType) == 0, "Unsupported ActType for GetDataType()");
        }
    }

    int64_t axis_{ -1 };

    FloatTensor<ActType> X_;

    std::vector<::spacemit::framework::SpineTensor *>                                     input_tensors_;
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data_;
};

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime

template <typename ActType> static void SoftmaxBench(benchmark::State & state) {
    const auto   cases      = onnxruntime::spacemit::test::GenerateSoftmaxBenchCases();
    const auto   case_index = static_cast<size_t>(state.range(0));
    const auto & c          = cases.at(case_index);

    onnxruntime::spacemit::test::SpineSoftmaxOpBench<ActType> test(c);
    test.PrepareForPredictOnly();
    test.RunPredictOnly();

    state.SetLabel(c.name);

    for (auto _ : state) {
        test.RunPredictOnly();
    }

    state.SetItemsProcessed(state.iterations() * onnxruntime::spacemit::test::SpineOptester::ShapeSize(c.shape));
}

static void SoftmaxBenchSize(benchmark::internal::Benchmark * b) {
    b->ArgNames(softmax_bench_arg_names);

    const auto cases = onnxruntime::spacemit::test::GenerateSoftmaxBenchCases();
    for (int64_t i = 0; i < static_cast<int64_t>(cases.size()); ++i) {
        const auto & c = cases[i];
        b->Args({ i, c.axis, c.threads, static_cast<int64_t>(c.shape.size()),
                  onnxruntime::spacemit::test::SpineOptester::ShapeSize(c.shape) });
    }
}

void SoftmaxBench_F32(benchmark::State & state) {
    SoftmaxBench<float>(state);
}

void SoftmaxBench_F16(benchmark::State & state) {
    SoftmaxBench<_spe_fp16_>(state);
}

BENCHMARK(SoftmaxBench_F32)->Apply(SoftmaxBenchSize)->UseRealTime();
BENCHMARK(SoftmaxBench_F16)->Apply(SoftmaxBenchSize)->UseRealTime();
