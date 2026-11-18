// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "../bench_util.h"
#include "unit_test/dense_op_test.h"
#include "unit_test/test_ops.h"

namespace onnxruntime {
namespace spacemit {
namespace test {

static const std::vector<std::string> conv_transpose_arg_names = { "M",   "N",     "K",     "Kernel", "Stride",
                                                                   "Pad", "Batch", "Group", "Threads" };

template <typename ActType, typename FilterType, typename OutputType, QTypeEnum QType>
class SpineConvTransposeOpTester : public SpineDenseOpTesterBase {
  public:
    SpineConvTransposeOpTester(int threads = 1) : SpineDenseOpTesterBase(threads) {}

    void SetOutputPads(const std::vector<int> & pads) { output_pads_ = pads; }

    void SetNodeAttributes(::spacemit::framework::SpineNode * node) { SpineDenseOpTesterBase::SetNodeAttributes(node); }

  private:
    std::vector<int> output_pads_;
};

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime

template <typename ActType, typename FilterType, typename OutputType>
void ConvTransposeBench(benchmark::State & state, int64_t RANK, onnxruntime::spacemit::test::QTypeEnum QType) {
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

    std::vector<int64_t> weight_shape(RANK + 2);
    std::vector<int64_t> bias_shape(1);
    std::vector<int64_t> input_shape(RANK + 2);
    int64_t              input_image_size  = 1;
    int64_t              kernel_image_size = 1;
    weight_shape[0]                        = K;
    weight_shape[1]                        = N / group;
    for (int i = 0; i < RANK; i++) {
        weight_shape[i + 2] = kernel;
        kernel_image_size *= kernel;
    }

    input_shape[0] = batch;
    for (int i = 0; i < RANK; i++) {
        input_shape[i + 1] = M;
        input_image_size *= M;
    }
    input_shape[RANK + 1] = K;

    bias_shape[0] = N;
    if (QType == onnxruntime::spacemit::test::QTypeEnum::FLOAT_ENUM) {
        onnxruntime::spacemit::test::SpineConvTransposeOpTester<ActType, FilterType, OutputType,
                                                                onnxruntime::spacemit::test::QTypeEnum::FLOAT_ENUM>
            test(threads);
        test.SetOpType("ConvTranspose");
        test.SetKernelShape(std::vector<int>(RANK, kernel));
        test.SetStrides(std::vector<int>(RANK, stride));
        test.SetPads(std::vector<int>(RANK * 2, pad));
        test.SetGroups(group);

        test.GenerateRandomWeightsF(weight_shape);
        test.GenerateRandomBiasF(bias_shape);
        test.GenerateRandomInputF(input_shape);

        test.Run();

        for (auto _ : state) {
            test.Run();
        }

    } else if (QType == onnxruntime::spacemit::test::QTypeEnum::QLINEAR_ENUM) {
        onnxruntime::spacemit::test::SpineConvTransposeOpTester<ActType, FilterType, OutputType,
                                                                onnxruntime::spacemit::test::QTypeEnum::QLINEAR_ENUM>
            test(threads);
        test.SetOpType("ConvTranspose");
        test.SetKernelShape(std::vector<int>(RANK, kernel));
        test.SetStrides(std::vector<int>(RANK, stride));
        test.SetPads(std::vector<int>(RANK * 2, pad));
        test.SetGroups(group);

        test.GenerateRandomWeights(weight_shape);
        test.GenerateRandomBias(bias_shape);
        test.GenerateRandomInput(input_shape);

        if constexpr (std::is_integral<FilterType>::value) {
            test.SetInputScaleAndZeroPoint(0.125f, 12);
            test.SetWeightScaleAndZeroPoint(0.0625f, 0, N);
            test.SetOutputScaleAndZeroPoint(0.1625f, 54);
        }

        test.Run();

        for (auto _ : state) {
            test.Run();
        }
    } else if (QType == onnxruntime::spacemit::test::QTypeEnum::DYNAMIC_QLINEAR_ENUM) {
        onnxruntime::spacemit::test::SpineConvTransposeOpTester<ActType, FilterType, OutputType,
                                                                onnxruntime::spacemit::test::QTypeEnum::QLINEAR_ENUM>
            test(threads);
        test.SetOpType("ConvTranspose");
        test.SetKernelShape(std::vector<int>(RANK, kernel));
        test.SetStrides(std::vector<int>(RANK, stride));
        test.SetPads(std::vector<int>(RANK * 2, pad));
        test.SetGroups(group);

        test.GenerateRandomWeights(weight_shape);
        test.GenerateRandomBias(bias_shape);
        test.GenerateRandomInput(input_shape);

        if constexpr (std::is_integral<FilterType>::value) {
            test.SetInputScaleAndZeroPoint(0.125f, 12);
            test.SetWeightScaleAndZeroPoint(0.0625f, 0, N);
        }

        test.Run();

        for (auto _ : state) {
            test.Run();
        }
    }

    double ops = 2 * input_image_size * K * N * kernel_image_size * batch / (group);

    state.counters["GOPS"] = benchmark::Counter(uint64_t(state.iterations()) * ops / 1e09, benchmark::Counter::kIsRate);
}

static void conv_transpose_1d_arg_size(benchmark::internal::Benchmark * b) {
    b->ArgNames(onnxruntime::spacemit::test::conv_transpose_arg_names);
    // Args for  "M", "N", "K", "Kernel", "Stride", "Pad", "Batch", "Group", "Threads"
    b->Args({ 1024, 128, 256, 16, 8, 4, 1, 1, 1 });
    b->Args({ 1024, 128, 256, 16, 8, 4, 1, 1, 4 });

    b->Args({ 1024, 128, 256, 8, 2, 3, 1, 1, 1 });
    b->Args({ 1024, 128, 256, 8, 2, 3, 1, 1, 4 });
}

#define ConvTransposeBenchF32   ConvTransposeBench<float, float, float>
#define ConvTransposeBenchF16   ConvTransposeBench<_spe_fp16_, _spe_fp16_, _spe_fp16_>
#define ConvTransposeBenchS8S8  ConvTransposeBench<int8_t, int8_t, int8_t>
#define ConvTransposeBenchS8F32 ConvTransposeBench<int8_t, int8_t, float>

BENCHMARK_CAPTURE(ConvTransposeBenchF32, 1DF32, 1, onnxruntime::spacemit::test::QTypeEnum::FLOAT_ENUM)
    ->Apply(conv_transpose_1d_arg_size)
    ->UseRealTime();

BENCHMARK_CAPTURE(ConvTransposeBenchF16, 1DF16, 1, onnxruntime::spacemit::test::QTypeEnum::FLOAT_ENUM)
    ->Apply(conv_transpose_1d_arg_size)
    ->UseRealTime();

BENCHMARK_CAPTURE(ConvTransposeBenchS8S8, 1DS8S8, 1, onnxruntime::spacemit::test::QTypeEnum::QLINEAR_ENUM)
    ->Apply(conv_transpose_1d_arg_size)
    ->UseRealTime();

BENCHMARK_CAPTURE(ConvTransposeBenchS8F32, 1DS8F32, 1, onnxruntime::spacemit::test::QTypeEnum::DYNAMIC_QLINEAR_ENUM)
    ->Apply(conv_transpose_1d_arg_size)
    ->UseRealTime();
