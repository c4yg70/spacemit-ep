// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "dense_op_test.h"
#include "test_ops.h"

namespace onnxruntime {
namespace spacemit {
namespace test {

template <typename ActType, typename FilterType, typename OutputType, QTypeEnum QType>
class SpineMatMulOpTester : public SpineDenseOpTesterBase {
  public:
    SpineMatMulOpTester(int threads = 1) : SpineDenseOpTesterBase(threads) {}

    void SetNodeAttributes(::spacemit::framework::SpineNode * node) final {}

    void SetWeightNotConstant() { SpineDenseOpTesterBase::weight_is_const_ = false; }

    void ComputeExpectedOutput(std::vector<int64_t> & Y_shape) final {
        auto & a_shape =
            QType == QTypeEnum::FLOAT_ENUM ? SpineDenseOpTesterBase::XF_.shape_ : SpineDenseOpTesterBase::X_.shape_;
        auto & b_shape =
            QType == QTypeEnum::FLOAT_ENUM ? SpineDenseOpTesterBase::WF_.shape_ : SpineDenseOpTesterBase::W_.shape_;

        const int64_t K = a_shape[a_shape.size() - 1];
        const int64_t M = a_shape.size() > 1 ? a_shape[a_shape.size() - 2] : 1;
        const int64_t N = b_shape[b_shape.size() - 1];

        int64_t a_batch_size = SpineOptester::ShapeSize(a_shape) / (M * K);
        int64_t b_batch_size = SpineOptester::ShapeSize(b_shape) / (N * K);

        // Compute the expected shape of the output.
        Y_shape.reserve(std::max(a_shape.size(), b_shape.size()));
        for (int64_t i = 0; i < a_shape.size() - 2; i++) {
            Y_shape.push_back(a_shape[i]);
        }
        Y_shape.push_back(M);
        Y_shape.push_back(N);

        const int64_t output_shape_numel = SpineOptester::ShapeSize(Y_shape);
        if (SpineDenseOpTesterBase::Y_Ref_size_ < output_shape_numel) {
            SpineDenseOpTesterBase::Y_Ref_ =
                TestAllocator::MakeUniquePtr<OutputType>(SpineDenseOpTesterBase::allocator_, output_shape_numel);
            SpineDenseOpTesterBase::Y_Ref_size_ = output_shape_numel;
        }

        const ActType *    Xdata = QType == QTypeEnum::FLOAT_ENUM ? SpineDenseOpTesterBase::XF_.data_.get() :
                                                                    SpineDenseOpTesterBase::X_.data_.get();
        OutputType *       Ydata = SpineDenseOpTesterBase::Y_Ref_.get();
        const FilterType * Wdata = QType == QTypeEnum::FLOAT_ENUM ? SpineDenseOpTesterBase::WF_.data_.get() :
                                                                    SpineDenseOpTesterBase::W_.data_.get();
        const void * Bdata = QType == QTypeEnum::FLOAT_ENUM ? (const void *) (SpineDenseOpTesterBase::BF_.data_.get()) :
                                                              (const void *) (SpineDenseOpTesterBase::B_.data_.get());

        double x_scale      = QType == QTypeEnum::FLOAT_ENUM ? 1.0f : (SpineDenseOpTesterBase::X_.scale_.get())[0];
        double x_zp         = QType == QTypeEnum::FLOAT_ENUM ? 0 : (SpineDenseOpTesterBase::X_.zero_point_.get())[0];
        double y_scale      = QType == QTypeEnum::FLOAT_ENUM ? 1.0f : SpineDenseOpTesterBase::output_scale_;
        auto * w_scale_data = SpineDenseOpTesterBase::W_.scale_.get();
        auto * w_zp_data    = SpineDenseOpTesterBase::W_.zero_point_.get();
        auto   w_scale_size =
            QType == QTypeEnum::FLOAT_ENUM ? 0 : SpineDenseOpTesterBase::W_.quantize_parameter_shape_[0];

        SpineOptester::RequantizeValues<ActType> requantize_values(SpineDenseOpTesterBase::output_zero_point_);
        for (int64_t bi = 0; bi < std::max(a_batch_size, b_batch_size); bi++) {
            const ActType *    Xdata_batch = Xdata + (bi % a_batch_size) * K * M;
            const FilterType * Wdata_batch = Wdata + (bi % b_batch_size) * K * N;
            OutputType *       Ydata_batch = Ydata + bi * M * N;
            for (int64_t mi = 0; mi < M; mi++) {
                for (int64_t ni = 0; ni < N; ni++) {
                    double requant_bias = 0.0f;
                    if constexpr (QType == QTypeEnum::FLOAT_ENUM) {
                        requant_bias = Bdata != nullptr ? ((const ActType *) Bdata)[ni] : 0.0f;
                    } else {
                        requant_bias = Bdata != nullptr ? ((const float *) Bdata)[ni] : 0.0f;
                        requant_bias = requant_bias / y_scale;
                    }

                    double weight_scale =
                        QType == QTypeEnum::FLOAT_ENUM ? 1.0f : w_scale_data[(w_scale_size == 1) ? 0 : ni];
                    double weight_zp = QType == QTypeEnum::FLOAT_ENUM ? 0 : w_zp_data[(w_scale_size == 1) ? 0 : ni];
                    double requantize_scale = (x_scale * weight_scale) / y_scale;

                    double acc = 0;
                    for (int64_t ki = 0; ki < K; ki++) {
                        double x_val = Xdata_batch[mi * K + ki];
                        double w_val = Wdata_batch[ki * N + ni];
                        acc += (x_val - x_zp) * (w_val - weight_zp);
                    }

                    if constexpr (QType == QTypeEnum::DYNAMIC_QLINEAR_ENUM || QType == QTypeEnum::FLOAT_ENUM) {
                        Ydata_batch[mi * N + ni] = OutputType{ acc * requantize_scale + requant_bias };
                    } else {
                        auto output_ref_data = SpineOptester::RequantizeOutput<ActType>(
                            acc, requant_bias, requantize_scale, requantize_values);
                        Ydata_batch[mi * N + ni] = output_ref_data;
                    }
                }
            }
        }
    }

  private:
};

template <typename in_type,
          typename out_type,
          QTypeEnum qtype,
          bool      no_constant_b,
          bool      with_bias,
          bool      batched_const_b = false>
class MatMulTestSuite : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t B, M, N, K, T;
        std::tie(B, M, N, K, T) = GetParam();

        SpineMatMulOpTester<in_type, in_type, out_type, qtype> test(T);
        test.SetOpType("MatMul");
        if constexpr (qtype == QTypeEnum::DYNAMIC_QLINEAR_ENUM && std::is_same_v<out_type, _spe_fp16_>) {
            test.SetUseDynamicQuantizeInput();
        }

        if constexpr (with_bias && no_constant_b) {
            // skip the case where B is not 1 and no constant B
            GTEST_SKIP();
        }

        if constexpr (qtype == QTypeEnum::FLOAT_ENUM) {
            if constexpr (with_bias) {
                test.GenerateRandomBiasF({ N });
            }
            if constexpr (no_constant_b) {
                test.SetWeightNotConstant();
                for (int i = 0; i < 5; i++) {
                    test.GenerateRandomWeightsF({ B, K, N });
                    test.GenerateRandomInputF({ B, M, K });
                    test.Run();
                }
            } else if constexpr (batched_const_b) {
                // Constant B with a batch dim: the compile-time pack must cover every
                // [K, N] slice, not only the first. RF-DETR decoder attn@V hits this.
                test.GenerateRandomWeightsF({ B, K, N });
                for (int i = 0; i < 5; i++) {
                    test.GenerateRandomInputF({ B, M, K });
                    test.Run();
                }
            } else {
                test.GenerateRandomWeightsF({ K, N });
                for (int i = 0; i < 5; i++) {
                    test.GenerateRandomInputF({ B, M, K });
                    test.Run();
                }
            }
        } else if constexpr (qtype == QTypeEnum::QLINEAR_ENUM) {
            if constexpr (with_bias) {
                test.GenerateRandomBias({ N });
            }
            float input_scale  = 0.02306;
            float weight_scale = 0.0625f;
            float output_scale = 0.0319;

            input_scale  = input_scale + 0.01 * input_scale * (M * K % 10 - 5);
            weight_scale = weight_scale + 0.01 * weight_scale * (N * K % 10 - 5);
            output_scale = output_scale + 0.01 * output_scale * (M * N % 10 - 5);

            test.SetInputScaleAndZeroPoint(input_scale, 12);
            test.SetWeightScaleAndZeroPoint(weight_scale, 0, N);
            test.SetOutputScaleAndZeroPoint(output_scale, 54);

            if constexpr (no_constant_b) {
                test.SetWeightNotConstant();
                for (int i = 0; i < 5; i++) {
                    test.GenerateRandomWeights({ B, K, N });
                    test.GenerateRandomInput({ B, M, K });
                    test.Run();
                }
            } else {
                test.GenerateRandomWeights({ K, N });
                for (int i = 0; i < 5; i++) {
                    test.GenerateRandomInput({ B, M, K });
                    test.Run();
                }
            }
        } else if constexpr (qtype == QTypeEnum::DYNAMIC_QLINEAR_ENUM) {
            if constexpr (with_bias) {
                test.GenerateRandomBias({ N });
            }
            float input_scale  = 0.125f;
            float weight_scale = 0.0625f;
            float output_scale = 0.125f;

            input_scale  = input_scale + 0.01 * input_scale * (M * K % 10 - 5);
            weight_scale = weight_scale + 0.01 * weight_scale * (N * K % 10 - 5);
            output_scale = output_scale + 0.01 * output_scale * (M * N % 10 - 5);

            if constexpr (no_constant_b) {
                test.SetWeightNotConstant();

                for (int i = 0; i < 5; i++) {
                    test.GenerateRandomWeights({ B, K, N });
                    test.SetWeightScaleAndZeroPoint(weight_scale + 0.0025f * (i % 2), -20 + 2 * (i % 2), 1);

                    test.SetInputScaleAndZeroPoint(input_scale + 0.0025f * (i % 2), 12 + 3 * (i % 2));
                    test.GenerateRandomInput({ B, M, K });

                    test.Run();
                }
            } else {
                test.GenerateRandomWeights({ K, N });
                test.SetWeightScaleAndZeroPoint(weight_scale, 0, N);

                for (int i = 0; i < 5; i++) {
                    test.SetInputScaleAndZeroPoint(input_scale + 0.0025f * (i % 2), 12 + 3 * (i % 2));
                    test.GenerateRandomInput({ B, M, K });

                    test.Run();
                }
            }
        } else {
            GTEST_SKIP();
        }
    }
};

std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>> GenerateMatMulTestCases() {
    std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>> test_cases;

    // Each tuple: (B, M, N, K, Threads)
    // Small odd dimensions, single batch
    test_cases.push_back(std::make_tuple(1, 15, 15, 15, 1));
    test_cases.push_back(std::make_tuple(1, 15, 31, 63, 1));
    test_cases.push_back(std::make_tuple(1, 31, 15, 197, 1));
    test_cases.push_back(std::make_tuple(1, 31, 31, 15, 2));
    // Medium aligned dimensions
    test_cases.push_back(std::make_tuple(1, 128, 128, 63, 1));
    test_cases.push_back(std::make_tuple(1, 128, 128, 197, 2));
    // Mixed dimensions
    test_cases.push_back(std::make_tuple(1, 15, 128, 197, 1));
    test_cases.push_back(std::make_tuple(1, 128, 15, 15, 2));
    test_cases.push_back(std::make_tuple(1, 31, 128, 63, 4));
    // Multi-thread
    test_cases.push_back(std::make_tuple(1, 128, 128, 128, 4));
    // Batched cases
    test_cases.push_back(std::make_tuple(2, 15, 31, 63, 1));
    test_cases.push_back(std::make_tuple(2, 128, 128, 197, 2));
    test_cases.push_back(std::make_tuple(4, 31, 31, 63, 1));
    test_cases.push_back(std::make_tuple(4, 128, 128, 128, 4));

    return test_cases;
}

std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>> GenerateMatMulDynamicQuantizedF16TestCases() {
    std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>> test_cases;

    test_cases.push_back(std::make_tuple(1, 15, 31, 63, 1));
    test_cases.push_back(std::make_tuple(1, 31, 31, 15, 2));

    return test_cases;
}

std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>>
GenerateMatMulDynamicQuantizedF16ModelSpecTestCases() {
    std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>> test_cases;

    // SigLIP2 node_MatMul_825: A=(196, batch, 768), B=(768, 1536), Y=(196, batch, 1536).
    test_cases.push_back(std::make_tuple(196, 1, 1536, 768, 4));

    return test_cases;
}

std::string GenerateMatMulTestCasesName(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>> & info) {
    auto B = std::get<0>(info.param);
    auto M = std::get<1>(info.param);
    auto N = std::get<2>(info.param);
    auto K = std::get<3>(info.param);
    auto T = std::get<4>(info.param);

    return "B" + std::to_string(B) + "_M" + std::to_string(M) + "_N" + std::to_string(N) + "_K" + std::to_string(K) +
           "_T" + std::to_string(T);
}

using FLOAT_F32F32_WithBias         = MatMulTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, true>;
using FLOAT_F32F32_NoConstantB      = MatMulTestSuite<float, float, QTypeEnum::FLOAT_ENUM, true, false>;
using FLOAT_F32F32_ConstantBatchedB = MatMulTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, false, true>;
using FLOAT_F16F16_WithBias         = MatMulTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, true>;
using FLOAT_F16F16_NoConstantB      = MatMulTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, true, false>;
using FLOAT_F16F16_ConstantBatchedB =
    MatMulTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, false, true>;
using QLINEAR_S8S8_WithBias             = MatMulTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, true>;
using QLINEAR_S8S8_NoConstantB          = MatMulTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, true, false>;
using DYNAMIC_QLINEAR_S8F32_WithBias    = MatMulTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, true>;
using DYNAMIC_QLINEAR_S8F32_NoConstantB = MatMulTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, true, false>;
using DYNAMIC_QLINEAR_S8F16_WithBias =
    MatMulTestSuite<int8_t, _spe_fp16_, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, true>;
using DYNAMIC_QLINEAR_S8F16_NoConstantB =
    MatMulTestSuite<int8_t, _spe_fp16_, QTypeEnum::DYNAMIC_QLINEAR_ENUM, true, false>;
using DYNAMIC_QLINEAR_S8F16_ModelSpec =
    MatMulTestSuite<int8_t, _spe_fp16_, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, false>;

TEST_P(FLOAT_F32F32_WithBias, _) {}

TEST_P(FLOAT_F32F32_NoConstantB, _) {}

TEST_P(FLOAT_F32F32_ConstantBatchedB, _) {}

TEST_P(FLOAT_F16F16_WithBias, _) {}

TEST_P(FLOAT_F16F16_NoConstantB, _) {}

TEST_P(FLOAT_F16F16_ConstantBatchedB, _) {}

TEST_P(QLINEAR_S8S8_WithBias, _) {}

TEST_P(QLINEAR_S8S8_NoConstantB, _) {}

TEST_P(DYNAMIC_QLINEAR_S8F32_WithBias, _) {}

TEST_P(DYNAMIC_QLINEAR_S8F32_NoConstantB, _) {}

TEST_P(DYNAMIC_QLINEAR_S8F16_WithBias, _) {}

TEST_P(DYNAMIC_QLINEAR_S8F16_NoConstantB, _) {}

TEST_P(DYNAMIC_QLINEAR_S8F16_ModelSpec, _) {}

INSTANTIATE_TEST_SUITE_P(MatMulTest,
                         FLOAT_F32F32_WithBias,
                         ::testing::ValuesIn(GenerateMatMulTestCases()),
                         GenerateMatMulTestCasesName);

INSTANTIATE_TEST_SUITE_P(MatMulTest,
                         FLOAT_F32F32_NoConstantB,
                         ::testing::ValuesIn(GenerateMatMulTestCases()),
                         GenerateMatMulTestCasesName);

INSTANTIATE_TEST_SUITE_P(MatMulTest,
                         FLOAT_F32F32_ConstantBatchedB,
                         ::testing::ValuesIn(GenerateMatMulTestCases()),
                         GenerateMatMulTestCasesName);

INSTANTIATE_TEST_SUITE_P(MatMulTest,
                         FLOAT_F16F16_WithBias,
                         ::testing::ValuesIn(GenerateMatMulTestCases()),
                         GenerateMatMulTestCasesName);

INSTANTIATE_TEST_SUITE_P(MatMulTest,
                         FLOAT_F16F16_NoConstantB,
                         ::testing::ValuesIn(GenerateMatMulTestCases()),
                         GenerateMatMulTestCasesName);

INSTANTIATE_TEST_SUITE_P(MatMulTest,
                         FLOAT_F16F16_ConstantBatchedB,
                         ::testing::ValuesIn(GenerateMatMulTestCases()),
                         GenerateMatMulTestCasesName);

INSTANTIATE_TEST_SUITE_P(MatMulTest,
                         QLINEAR_S8S8_WithBias,
                         ::testing::ValuesIn(GenerateMatMulTestCases()),
                         GenerateMatMulTestCasesName);

INSTANTIATE_TEST_SUITE_P(MatMulTest,
                         QLINEAR_S8S8_NoConstantB,
                         ::testing::ValuesIn(GenerateMatMulTestCases()),
                         GenerateMatMulTestCasesName);

INSTANTIATE_TEST_SUITE_P(MatMulTest,
                         DYNAMIC_QLINEAR_S8F32_WithBias,
                         ::testing::ValuesIn(GenerateMatMulTestCases()),
                         GenerateMatMulTestCasesName);

INSTANTIATE_TEST_SUITE_P(MatMulTest,
                         DYNAMIC_QLINEAR_S8F32_NoConstantB,
                         ::testing::ValuesIn(GenerateMatMulTestCases()),
                         GenerateMatMulTestCasesName);

INSTANTIATE_TEST_SUITE_P(MatMulTest,
                         DYNAMIC_QLINEAR_S8F16_WithBias,
                         ::testing::ValuesIn(GenerateMatMulDynamicQuantizedF16TestCases()),
                         GenerateMatMulTestCasesName);

INSTANTIATE_TEST_SUITE_P(MatMulTest,
                         DYNAMIC_QLINEAR_S8F16_NoConstantB,
                         ::testing::ValuesIn(GenerateMatMulDynamicQuantizedF16TestCases()),
                         GenerateMatMulTestCasesName);

INSTANTIATE_TEST_SUITE_P(MatMulTest,
                         DYNAMIC_QLINEAR_S8F16_ModelSpec,
                         ::testing::ValuesIn(GenerateMatMulDynamicQuantizedF16ModelSpecTestCases()),
                         GenerateMatMulTestCasesName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
