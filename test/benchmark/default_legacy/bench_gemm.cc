// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "../bench_util.h"
#include "unit_test/dense_op_test.h"
#include "unit_test/test_ops.h"

static const std::vector<std::string> gemm_bench_arg_names = { "M", "N", "K", "Threads" };

namespace onnxruntime {
namespace spacemit {
namespace test {

template <typename ActType, typename OutputType>
class SpineGemmOpBench : public SpineDenseOpTester<ActType, ActType, OutputType, QTypeEnum::FLOAT_ENUM> {
  public:
    explicit SpineGemmOpBench(int threads = 1) :
        SpineDenseOpTester<ActType, ActType, OutputType, QTypeEnum::FLOAT_ENUM>(threads) {
        this->SetOpType("Gemm");
    }

    void SetAlpha(float alpha) { this->alpha_ = alpha; }

    void SetBeta(float beta) { this->beta_ = beta; }

    void SetTransA(bool transA) { this->transA_ = transA; }

    void SetTransB(bool transB) { this->transB_ = transB; }
};

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime

static void GemmBench_F16_LightGlue(benchmark::State & state) {
    const int64_t M       = static_cast<int64_t>(state.range(0));
    const int64_t N       = static_cast<int64_t>(state.range(1));
    const int64_t K       = static_cast<int64_t>(state.range(2));
    const int64_t Threads = static_cast<int64_t>(state.range(3));

    onnxruntime::spacemit::test::SpineGemmOpBench<_spe_fp16_, _spe_fp16_> op_bench(Threads);
    op_bench.SetAlpha(1.0f);
    op_bench.SetBeta(1.0f);
    op_bench.SetTransA(false);
    op_bench.SetTransB(false);
    op_bench.GenerateRandomInputF({ M, K });
    op_bench.GenerateRandomWeightsF({ K, N });
    op_bench.GenerateRandomBiasF({ N });
    op_bench.EnableProfiling("gemm_lightglue_f16_" + std::to_string(M) + "x" + std::to_string(K) + "_" +
                             std::to_string(K) + "x" + std::to_string(N) + "_" + std::to_string(Threads));

    op_bench.Run();
    for (auto _ : state) {
        op_bench.Run();
    }

    const double ops       = 2.0 * M * N * K;
    state.counters["GOPS"] = benchmark::Counter(state.iterations() * ops / 1e9, benchmark::Counter::kIsRate);
}

static void GemmPredictOnlyBench_F16_LightGlue(benchmark::State & state) {
    const int64_t M       = static_cast<int64_t>(state.range(0));
    const int64_t N       = static_cast<int64_t>(state.range(1));
    const int64_t K       = static_cast<int64_t>(state.range(2));
    const int64_t Threads = static_cast<int64_t>(state.range(3));

    onnxruntime::spacemit::test::SpineGemmOpBench<_spe_fp16_, _spe_fp16_> op_bench(Threads);
    op_bench.SetAlpha(1.0f);
    op_bench.SetBeta(1.0f);
    op_bench.SetTransA(false);
    op_bench.SetTransB(false);
    op_bench.GenerateRandomInputF({ M, K });
    op_bench.GenerateRandomWeightsF({ K, N });
    op_bench.GenerateRandomBiasF({ N });
    op_bench.EnableProfiling("gemm_predict_only_lightglue_f16_" + std::to_string(M) + "x" + std::to_string(K) + "_" +
                             std::to_string(K) + "x" + std::to_string(N) + "_" + std::to_string(Threads));

    op_bench.PrepareForPredictOnly();
    op_bench.RunPredictOnly();
    for (auto _ : state) {
        op_bench.RunPredictOnly();
    }

    const double ops       = 2.0 * M * N * K;
    state.counters["GOPS"] = benchmark::Counter(state.iterations() * ops / 1e9, benchmark::Counter::kIsRate);
}

static void LightGlueGemmSize(benchmark::internal::Benchmark * b) {
    b->ArgNames(gemm_bench_arg_names);
    b->Args({ 1024, 256, 256, 4 });
    b->Args({ 1024, 256, 512, 4 });
    b->Args({ 1024, 512, 512, 4 });
    b->Args({ 1024, 1, 256, 4 });
}

BENCHMARK(GemmBench_F16_LightGlue)->Apply(LightGlueGemmSize)->UseRealTime();
BENCHMARK(GemmPredictOnlyBench_F16_LightGlue)->Apply(LightGlueGemmSize)->UseRealTime();
