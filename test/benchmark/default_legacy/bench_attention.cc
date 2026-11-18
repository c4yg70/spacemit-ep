// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "../bench_util.h"
#include "unit_test/test_ops.h"

#include <string>
#include <vector>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

namespace test {

namespace {

class SpineAttentionPacked3DBench : public SpineOptester {
  public:
    SpineAttentionPacked3DBench(int64_t batch, int64_t heads, int64_t sequence, int threads) :
        SpineOptester(threads),
        batch_(batch),
        heads_(heads),
        sequence_(sequence),
        hidden_size_(heads * kHeadSize),
        shape_{ batch, sequence, hidden_size_ } {
        GenerateRandom(q_, shape_, -0.5f, 0.5f);
        GenerateRandom(k_, shape_, -0.5f, 0.5f);
        GenerateRandom(v_, shape_, -0.5f, 0.5f);
    }

    void PrepareForPredictOnly() {
        if (!IsExecutorCreated()) {
            auto * q_tensor = MakeTensor("Q", true, false);
            auto * k_tensor = MakeTensor("K", true, false);
            auto * v_tensor = MakeTensor("V", true, false);
            input_tensors_  = { q_tensor, k_tensor, v_tensor };

            auto * attention = MakeNode("Attention", "attention", input_tensors_, 1);
            attention->AddAttribute("is_causal", 0);
            attention->AddAttribute("kv_num_heads", static_cast<int>(heads_));
            attention->AddAttribute("q_num_heads", static_cast<int>(heads_));
            attention->AddAttribute("qk_matmul_output_mode", 0);
            attention->AddAttribute("scale", kScale);
            attention->AddAttribute("softcap", 0.0f);
            AddOutputs(&attention->Output(0));
            CreateExecutor();
        }

        input_data_.clear();
        output_data_.clear();
        input_data_.emplace(input_tensors_[0]->Name(),
                            ::spacemit::framework::OnnxTensorData(
                                ::spacemit::framework::OnnxTensorInfo(SpineDType::kFloat16, shape_), q_.data_.get()));
        input_data_.emplace(input_tensors_[1]->Name(),
                            ::spacemit::framework::OnnxTensorData(
                                ::spacemit::framework::OnnxTensorInfo(SpineDType::kFloat16, shape_), k_.data_.get()));
        input_data_.emplace(input_tensors_[2]->Name(),
                            ::spacemit::framework::OnnxTensorData(
                                ::spacemit::framework::OnnxTensorInfo(SpineDType::kFloat16, shape_), v_.data_.get()));
        PrepareForPredict(input_data_, output_data_);
    }

    void RunPredictOnly() { SpineOptester::RunPredictOnly(input_data_); }

    int64_t Elements() const { return batch_ * sequence_ * hidden_size_; }

    double Operations() const {
        return 4.0 * static_cast<double>(batch_) * static_cast<double>(heads_) * static_cast<double>(sequence_) *
               static_cast<double>(sequence_) * static_cast<double>(kHeadSize);
    }

  private:
    static constexpr int64_t kHeadSize = 64;
    static constexpr float   kScale    = 0.125f;

    int64_t   batch_{ 0 };
    int64_t   heads_{ 0 };
    int64_t   sequence_{ 0 };
    int64_t   hidden_size_{ 0 };
    SpineDims shape_;

    FloatTensor<_spe_fp16_> q_;
    FloatTensor<_spe_fp16_> k_;
    FloatTensor<_spe_fp16_> v_;

    std::vector<::spacemit::framework::SpineTensor *>                                     input_tensors_;
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data_;
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data_;
};

}  // namespace

void RunAttentionHeadParallelBench(benchmark::State & state) {
    const int64_t batch    = state.range(0);
    const int64_t heads    = state.range(1);
    const int64_t sequence = state.range(2);
    const int64_t threads  = state.range(3);

    SpineAttentionPacked3DBench op_bench(batch, heads, sequence, static_cast<int>(threads));
    op_bench.PrepareForPredictOnly();
    op_bench.RunPredictOnly();

    state.SetLabel("automatic");
    for (auto _ : state) {
        op_bench.RunPredictOnly();
    }

    state.SetItemsProcessed(state.iterations() * op_bench.Elements());
    state.counters["GOPS"] =
        benchmark::Counter(state.iterations() * op_bench.Operations() / 1e9, benchmark::Counter::kIsRate);
}

void ApplyAttentionRowSplitCases(benchmark::internal::Benchmark * benchmark) {
    benchmark->ArgNames({ "Batch", "Heads", "Sequence", "Threads" });
    for (const int64_t sequence : { 64, 128, 256, 512 }) {
        benchmark->Args({ 1, 4, sequence, 8 });
    }
    for (const int64_t sequence : { 128, 256, 512 }) {
        benchmark->Args({ 1, 2, sequence, 8 });
    }
    for (const int64_t heads : { 9, 10, 12, 15 }) {
        for (const int64_t sequence : { 128, 256, 512 }) {
            benchmark->Args({ 1, heads, sequence, 8 });
        }
    }
    benchmark->Args({ 1, 1, 512, 8 });
    benchmark->Args({ 2, 4, 128, 8 });
    benchmark->Args({ 2, 4, 256, 8 });
    benchmark->Args({ 2, 4, 512, 8 });
    benchmark->Args({ 1, 16, 512, 8 });
}

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime

static void AttentionHeadParallelAutomatic(benchmark::State & state) {
    onnxruntime::spacemit::test::RunAttentionHeadParallelBench(state);
}

BENCHMARK(AttentionHeadParallelAutomatic)
    ->Apply(onnxruntime::spacemit::test::ApplyAttentionRowSplitCases)
    ->UseRealTime();
