// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "../bench_util.h"
#include "unit_test/dense_op_test.h"
#include "unit_test/test_ops.h"

static const std::vector<std::string> multi_head_matmul_bench_arg_names = { "M", "N", "K", "Case", "Threads" };

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType, typename OutputType>
class SpineMultiHeadMatMulOpBench : public SpineDenseOpTester<ActType, ActType, OutputType, QTypeEnum::FLOAT_ENUM> {
  public:
    explicit SpineMultiHeadMatMulOpBench(int threads = 1) :
        SpineDenseOpTester<ActType, ActType, OutputType, QTypeEnum::FLOAT_ENUM>(threads) {
        this->SetOpType("MultiHeadMatMul");
        this->weight_is_const_ = false;
    }

    void SetTransposeA(const SpineDims & transpose_a) { transpose_a_ = transpose_a; }

    void SetTransposeB(const SpineDims & transpose_b) { transpose_b_ = transpose_b; }

    void SetTransposeC(const SpineDims & transpose_c) { transpose_c_ = transpose_c; }

    void SetNodeAttributes(::spacemit::framework::SpineNode * node) final {
        if (!transpose_a_.empty()) {
            node->AddAttribute("transA", transpose_a_);
        }
        if (!transpose_b_.empty()) {
            node->AddAttribute("transB", transpose_b_);
        }
        if (!transpose_c_.empty()) {
            node->AddAttribute("transC", transpose_c_);
        }
    }

  private:
    SpineDims transpose_a_;
    SpineDims transpose_b_;
    SpineDims transpose_c_;
};

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime

static SpineDims GetPhysicalShapeForTranspose(const SpineDims & logical_shape, const SpineDims & transpose) {
    if (transpose.empty()) {
        return logical_shape;
    }

    SpineDims physical_shape(logical_shape.size(), 1);
    for (size_t i = 0; i < transpose.size(); ++i) {
        physical_shape[transpose[i]] = logical_shape[i];
    }

    return physical_shape;
}

static void MultiHeadMatMulPredictOnlyBench_F16_LightGlue(benchmark::State & state) {
    const int64_t M       = static_cast<int64_t>(state.range(0));
    const int64_t N       = static_cast<int64_t>(state.range(1));
    const int64_t K       = static_cast<int64_t>(state.range(2));
    const int64_t Case    = static_cast<int64_t>(state.range(3));
    const int64_t Threads = static_cast<int64_t>(state.range(4));

    constexpr int64_t B = 2;
    constexpr int64_t H = 4;

    SpineDims   transpose_a;
    SpineDims   transpose_b;
    SpineDims   transpose_c;
    std::string case_name;

    if (Case == 0) {
        transpose_a = { 0, 2, 1, 3 };
        transpose_b = { 0, 2, 3, 1 };
        case_name   = "score";
    } else {
        transpose_b = { 0, 2, 1, 3 };
        transpose_c = { 0, 2, 1, 3 };
        case_name   = "value";
    }

    SpineDims input_shape  = GetPhysicalShapeForTranspose({ B, H, M, K }, transpose_a);
    SpineDims weight_shape = GetPhysicalShapeForTranspose({ B, H, K, N }, transpose_b);

    onnxruntime::spacemit::test::SpineMultiHeadMatMulOpBench<_spe_fp16_, _spe_fp16_> op_bench(Threads);
    op_bench.SetTransposeA(transpose_a);
    op_bench.SetTransposeB(transpose_b);
    op_bench.SetTransposeC(transpose_c);
    op_bench.GenerateRandomInputF(input_shape);
    op_bench.GenerateRandomWeightsF(weight_shape);
    op_bench.EnableProfiling("multi_head_matmul_predict_only_lightglue_f16_" + case_name + "_" + std::to_string(B) +
                             "x" + std::to_string(H) + "_" + std::to_string(M) + "x" + std::to_string(N) + "x" +
                             std::to_string(K) + "_" + std::to_string(Threads));

    op_bench.PrepareForPredictOnly();
    op_bench.RunPredictOnly();
    for (auto _ : state) {
        op_bench.RunPredictOnly();
    }

    const double ops       = 2.0 * B * H * M * N * K;
    state.counters["GOPS"] = benchmark::Counter(state.iterations() * ops / 1e9, benchmark::Counter::kIsRate);
}

static void LightGlueMultiHeadMatMulSize(benchmark::internal::Benchmark * b) {
    b->ArgNames(multi_head_matmul_bench_arg_names);
    b->Args({ 512, 512, 64, 0, 4 });
    b->Args({ 512, 64, 512, 1, 4 });
}

BENCHMARK(MultiHeadMatMulPredictOnlyBench_F16_LightGlue)->Apply(LightGlueMultiHeadMatMulSize)->UseRealTime();
