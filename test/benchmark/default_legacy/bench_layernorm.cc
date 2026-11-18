// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "../bench_util.h"
#include "unit_test/test_ops.h"

static const std::vector<std::string> layernorm_bench_arg_names = { "Batch", "Seq", "Hidden", "Axis", "Threads" };

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

namespace test {

template <typename ActType> class SpineLayerNormBench : public SpineOptester {
  public:
    SpineLayerNormBench(const SpineDims & shape, int64_t axis, int64_t num_threads) :
        SpineOptester(num_threads),
        axis_(axis) {
        if (shape.size() < 2) {
            throw std::invalid_argument("LayerNorm benchmark expects at least 2D input shape");
        }

        // Build normalized_shape for Scale/Bias: dimensions from axis to end
        int64_t   rank      = static_cast<int64_t>(shape.size());
        int64_t   real_axis = (axis < 0) ? rank + axis : axis;
        SpineDims norm_shape;
        for (int64_t i = real_axis; i < rank; ++i) {
            norm_shape.push_back(shape[i]);
        }

        GenerateRandom(A_, shape, static_cast<ActType>(-5.0f), static_cast<ActType>(5.0f));
        GenerateRandom(Scale_, norm_shape, static_cast<ActType>(0.5f), static_cast<ActType>(1.5f));
        GenerateRandom(Bias_, norm_shape, static_cast<ActType>(-0.5f), static_cast<ActType>(0.5f));
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * a_tensor     = MakeTensor("A", true, false);
            auto * scale_tensor = MakeTensor("Scale", true, false);
            auto * bias_tensor  = MakeTensor("Bias", true, false);
            AddlInitializers(scale_tensor);
            AddlInitializers(bias_tensor);

            input_tensors_.push_back(a_tensor);
            input_tensors_.push_back(scale_tensor);
            input_tensors_.push_back(bias_tensor);

            auto * ln_node =
                MakeNode("LayerNormalization", "layernorm_node", { a_tensor, scale_tensor, bias_tensor }, 1);
            ln_node->AddAttribute("axis", static_cast<int>(axis_));
            ln_node->AddAttribute("epsilon", 1e-5f);
            auto & ln_out = ln_node->Output(0);

            AddOutputs(&ln_out);

            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        auto data_type = GetDataType();

        input_data.emplace(input_tensors_[0]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(data_type, A_.shape_), A_.data_.get()));
        input_data.emplace(input_tensors_[1]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(data_type, Scale_.shape_), Scale_.data_.get()));
        input_data.emplace(input_tensors_[2]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(data_type, Bias_.shape_), Bias_.data_.get()));

        Execute(input_data, output_data);
    }

    void PrepareForPredictOnly() {
        if (!IsExecutorCreated()) {
            const bool enable_profiling = ExchangeProfilingEnabledForWarmup(false);
            Run();
            ExchangeProfilingEnabledForWarmup(enable_profiling);
        }

        // A_/Scale_/Bias_ are generated once in the benchmark constructor and
        // are not regenerated after warmup. Refresh OnnxTensorData after Run()
        // so predict-only runs cache pointers to the current stable buffers.

        prepared_input_data_.clear();
        prepared_output_data_.clear();

        auto data_type = GetDataType();
        prepared_input_data_.emplace(input_tensors_[0]->Name(),
                                     ::spacemit::framework::OnnxTensorData(
                                         ::spacemit::framework::OnnxTensorInfo(data_type, A_.shape_), A_.data_.get()));
        prepared_input_data_.emplace(
            input_tensors_[1]->Name(),
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(data_type, Scale_.shape_),
                                                  Scale_.data_.get()));
        prepared_input_data_.emplace(
            input_tensors_[2]->Name(),
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(data_type, Bias_.shape_),
                                                  Bias_.data_.get()));

        SpineOptester::PrepareForPredict(prepared_input_data_, prepared_output_data_);
    }

    void RunPredictOnly() { SpineOptester::RunPredictOnly(prepared_input_data_); }

  private:
    SpineDType GetDataType() const {
        if constexpr (std::is_same_v<ActType, float>) {
            return SpineDType::kFloat32;
        } else if constexpr (std::is_same_v<ActType, _spe_fp16_>) {
            return SpineDType::kFloat16;
        }
        throw std::invalid_argument("Unsupported data type");
    }

    int64_t axis_{ -1 };

    FloatTensor<ActType> A_;
    FloatTensor<ActType> Scale_;
    FloatTensor<ActType> Bias_;

    std::vector<::spacemit::framework::SpineTensor *>                                     input_tensors_;
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> prepared_input_data_;
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> prepared_output_data_;
};

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime

// ── Helper: parse benchmark args ────────────────────────────────────────────

static void ExtractArgs(const benchmark::State & state,
                        int64_t &                batch,
                        int64_t &                seq,
                        int64_t &                hidden,
                        int64_t &                axis,
                        int &                    threads) {
    batch   = static_cast<int64_t>(state.range(0));
    seq     = static_cast<int64_t>(state.range(1));
    hidden  = static_cast<int64_t>(state.range(2));
    axis    = static_cast<int64_t>(state.range(3));
    threads = static_cast<int>(state.range(4));
}

// ── F32 benchmark ───────────────────────────────────────────────────────────

void LayerNormBench_F32(benchmark::State & state) {
    int64_t batch, seq, hidden, axis;
    int     threads;
    ExtractArgs(state, batch, seq, hidden, axis, threads);

    SpineDims shape = (hidden > 0) ? std::vector<int64_t>{ batch, seq, hidden } : std::vector<int64_t>{ batch, seq };
    onnxruntime::spacemit::test::SpineLayerNormBench<float> test(shape, axis, threads);
    test.PrepareForPredictOnly();
    test.RunPredictOnly();

    for (auto _ : state) {
        test.RunPredictOnly();
    }
}

// ── FP16 benchmark ──────────────────────────────────────────────────────────

void LayerNormBench_F16(benchmark::State & state) {
    int64_t batch, seq, hidden, axis;
    int     threads;
    ExtractArgs(state, batch, seq, hidden, axis, threads);

    SpineDims shape = (hidden > 0) ? std::vector<int64_t>{ batch, seq, hidden } : std::vector<int64_t>{ batch, seq };
    onnxruntime::spacemit::test::SpineLayerNormBench<_spe_fp16_> test(shape, axis, threads);
    test.PrepareForPredictOnly();
    test.RunPredictOnly();

    for (auto _ : state) {
        test.RunPredictOnly();
    }
}

// ── Size configurations ─────────────────────────────────────────────────────

static void LayerNormBenchSize(benchmark::internal::Benchmark * b) {
    b->ArgNames(layernorm_bench_arg_names);

    // ── Target: 3D input, axis=-1 (normalize last dim) ──
    b->Args({ 2, 512, 512, -1, 1 });
    b->Args({ 2, 512, 512, -1, 2 });
    b->Args({ 2, 512, 512, -1, 4 });
    b->Args({ 2, 512, 512, -1, 8 });
    b->Args({ 2, 512, 1024, -1, 1 });
    b->Args({ 2, 512, 1024, -1, 2 });
    b->Args({ 2, 512, 1024, -1, 4 });
    b->Args({ 2, 512, 1024, -1, 8 });

    // ── Extra: larger hidden sizes ──
    b->Args({ 2, 256, 2048, -1, 1 });
    b->Args({ 2, 256, 4096, -1, 1 });

    // ── Extra: varying batch/seq ──
    b->Args({ 1, 128, 512, -1, 1 });
    b->Args({ 4, 512, 512, -1, 1 });
    b->Args({ 8, 256, 512, -1, 1 });

    // ── Extra: axis=1 for 3D (normalize over seq+hidden) ──
    b->Args({ 2, 512, 512, 1, 1 });
    b->Args({ 2, 512, 1024, 1, 1 });

    // ── Extra: 2D input ──
    b->Args({ 16, 256, 0, -1, 1 });
    b->Args({ 32, 512, 0, -1, 1 });
    b->Args({ 64, 1024, 0, -1, 1 });
}

BENCHMARK(LayerNormBench_F32)->Apply(LayerNormBenchSize)->UseRealTime();
BENCHMARK(LayerNormBench_F16)->Apply(LayerNormBenchSize)->UseRealTime();
