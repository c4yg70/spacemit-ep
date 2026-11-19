// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "dense_op_test.h"
#include "spe_kernel_cxx.h"
#include "test_ops.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

constexpr char kGemmOpType[]                = "Gemm";
constexpr char kBatchGemmOpType[]           = "BatchGemm";
constexpr char kGemmWithBinaryOpType[]      = "GemmWithBinary";
constexpr char kBatchGemmWithBinaryOpType[] = "BatchGemmWithBinary";

template <typename ActType, typename FilterType, typename OutputType, QTypeEnum QType>
class SpineGemmOpTester : public SpineDenseOpTesterBase {
  public:
    SpineGemmOpTester(int threads = 1) : SpineDenseOpTesterBase(threads) {}

    void SetAlpha(float alpha) { SpineDenseOpTesterBase::alpha_ = alpha; }

    void SetBeta(float beta) { SpineDenseOpTesterBase::beta_ = beta; }

    void SetTransA(bool TransA) { SpineDenseOpTesterBase::transA_ = TransA; }

    void SetTransB(bool TransB) { SpineDenseOpTesterBase::transB_ = TransB; }

    void SetWeightNotConstant() { SpineDenseOpTesterBase::weight_is_const_ = false; }

    void ComputeExpectedOutput(SpineDims & Y_shape) final {
        auto & a_shape =
            QType == QTypeEnum::FLOAT_ENUM ? SpineDenseOpTesterBase::XF_.shape_ : SpineDenseOpTesterBase::X_.shape_;
        auto & b_shape =
            QType == QTypeEnum::FLOAT_ENUM ? SpineDenseOpTesterBase::WF_.shape_ : SpineDenseOpTesterBase::W_.shape_;

        const int64_t K = a_shape[a_shape.size() - 1];
        const int64_t M = a_shape.size() > 1 ? a_shape[a_shape.size() - 2] : 1;
        const int64_t N = SpineDenseOpTesterBase::transB_ ? b_shape[b_shape.size() - 2] : b_shape[b_shape.size() - 1];

        const bool batched = SpineDenseOpTesterBase::op_type_ == kBatchGemmOpType ||
                             SpineDenseOpTesterBase::op_type_ == kBatchGemmWithBinaryOpType;
        const int64_t batch = batched ? SpineOptester::ShapeSize(a_shape) / (M * K) : 1;
        if (batched) {
            Y_shape.insert(Y_shape.end(), a_shape.begin(), a_shape.end() - 2);
        }
        Y_shape.push_back(M);
        Y_shape.push_back(N);
        AdjustExpectedOutputShape(Y_shape);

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

        auto   x_scale      = QType == QTypeEnum::FLOAT_ENUM ? 1.0f : (SpineDenseOpTesterBase::X_.scale_.get())[0];
        float  x_zp         = QType == QTypeEnum::FLOAT_ENUM ? 0 : (SpineDenseOpTesterBase::X_.zero_point_.get())[0];
        auto   y_scale      = QType == QTypeEnum::FLOAT_ENUM ? 1.0f : SpineDenseOpTesterBase::output_scale_;
        auto * w_scale_data = SpineDenseOpTesterBase::W_.scale_.get();
        auto * w_zp_data    = SpineDenseOpTesterBase::W_.zero_point_.get();
        auto   w_scale_size =
            QType == QTypeEnum::FLOAT_ENUM ? 0 : SpineDenseOpTesterBase::W_.quantize_parameter_shape_[0];

        SpineOptester::RequantizeValues<ActType> requantize_values(SpineDenseOpTesterBase::output_zero_point_);
        float                                    alpha = SpineDenseOpTesterBase::alpha_;
        float                                    beta  = SpineDenseOpTesterBase::beta_;

        for (int64_t ni = 0; ni < N; ni++) {
            float requant_bias = 0.0f;
            if constexpr (QType == QTypeEnum::FLOAT_ENUM) {
                requant_bias = Bdata != nullptr ? ((const ActType *) Bdata)[ni] : 0.0f;
            } else {
                requant_bias = Bdata != nullptr ? ((const float *) Bdata)[ni] : 0.0f;
                requant_bias = requant_bias / y_scale;
            }

            float weight_scale     = QType == QTypeEnum::FLOAT_ENUM ? 1.0f : w_scale_data[(w_scale_size == 1) ? 0 : ni];
            float weight_zp        = QType == QTypeEnum::FLOAT_ENUM ? 0 : w_zp_data[(w_scale_size == 1) ? 0 : ni];
            float requantize_scale = (x_scale * weight_scale) / y_scale;
            for (int64_t bi = 0; bi < batch; bi++) {
                for (int64_t mi = 0; mi < M; mi++) {
                    double acc = 0;
                    for (int64_t ki = 0; ki < K; ki++) {
                        float x_val = Xdata[bi * M * K + (SpineDenseOpTesterBase::transA_ ? ki * M + mi : mi * K + ki)];
                        float w_val = Wdata[SpineDenseOpTesterBase::transB_ ? ni * K + ki : ki * N + ni];

                        if constexpr (QType == QTypeEnum::FLOAT_ENUM) {
                            acc += static_cast<float>(static_cast<float>(x_val) * static_cast<float>(w_val));
                        } else {
                            acc += (x_val - x_zp) * (w_val - weight_zp);
                        }
                    }

                    const int64_t output_index = bi * M * N + mi * N + ni;
                    if constexpr (QType == QTypeEnum::DYNAMIC_QLINEAR_ENUM || QType == QTypeEnum::FLOAT_ENUM) {
                        double output_value = alpha * acc * requantize_scale + beta * requant_bias;
                        if constexpr (QType == QTypeEnum::FLOAT_ENUM) {
                            output_value = ApplyExpectedOutputEpilogue(output_value, output_index);
                        }
                        Ydata[output_index] = OutputType{ output_value };
                    } else {
                        auto output_ref_data = SpineOptester::RequantizeOutput<ActType>(
                            alpha * acc, beta * requant_bias, requantize_scale, requantize_values);
                        Ydata[output_index] = output_ref_data;
                    }
                }
            }
        }
    }

  protected:
    virtual void AdjustExpectedOutputShape(std::vector<int64_t> &) const {}

    virtual double ApplyExpectedOutputEpilogue(double value, int64_t) const { return value; }
};

class SpineGemmWithBinaryOpTester final
    : public SpineGemmOpTester<_spe_fp16_, _spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM> {
  public:
    using Base = SpineGemmOpTester<_spe_fp16_, _spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM>;

    explicit SpineGemmWithBinaryOpTester(int threads, bool is_batch_gemm = false) :
        Base(threads),
        is_batch_gemm_(is_batch_gemm) {
        SetOpType(is_batch_gemm ? kBatchGemmWithBinaryOpType : kGemmWithBinaryOpType);
    }

    void GenerateRandomResidual(const SpineDims & shape) {
        GenerateRandom(residual_, shape, -0.25f, 0.25f);
        GenerateRandom(zero_, { 1 }, 0.0f, 0.0f);
    }

  protected:
    void AppendAdditionalDenseInputs(std::vector<::spacemit::framework::SpineTensor *> & dense_inputs) override {
        SPINE_EXPECT(dense_inputs.size() == 3, "GemmWithBinary requires input, constant weight, and bias");
        residual_src_tensor_ = MakeTensor("residual_src", true, false);
        zero_tensor_         = MakeTensor("zero", true, false);
        AddlInitializers(zero_tensor_);

        auto * residual_node = MakeNode("Add", "residual_identity", { residual_src_tensor_, zero_tensor_ }, 1);
        dense_inputs.push_back(&residual_node->Output(0));
    }

    ::spacemit::framework::SpineTensor * FinalizeDenseOutput(::spacemit::framework::SpineTensor & output) override {
        auto * output_node = MakeNode("Add", "output_identity", { &output, zero_tensor_ }, 1);
        return &output_node->Output(0);
    }

    void FillAdditionalInputData(
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & input_data) override {
        input_data.emplace(residual_src_tensor_->Name(), ::spacemit::framework::OnnxTensorData(
                                                             ::spacemit::framework::OnnxTensorInfo(
                                                                 ::spacemit::core::dtype::kFloat16, residual_.shape_),
                                                             residual_.data_.get()));
        input_data.emplace(zero_tensor_->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, zero_.shape_),
                               zero_.data_.get()));
    }

    void AdjustExpectedOutputShape(SpineDims & output_shape) const override {
        SPINE_EXPECT(!output_shape.empty() && !residual_.shape_.empty() &&
                         output_shape.back() == residual_.shape_.back() &&
                         ShapeSize(output_shape) == ShapeSize(residual_.shape_),
                     "Gemm output and residual dimensions must match");
        SPINE_EXPECT(!is_batch_gemm_ || output_shape == residual_.shape_,
                     "batch Gemm output and residual shapes must match");
        output_shape = residual_.shape_;
    }

    void ValidateOutputShape(const SpineDims & actual_shape, const SpineDims & expected_shape) const override {
        EXPECT_EQ(actual_shape, expected_shape);
    }

    double ApplyExpectedOutputEpilogue(double value, int64_t output_index) const override {
        return value + static_cast<double>(residual_.data_.get()[output_index]);
    }

  private:
    FloatTensor<_spe_fp16_> residual_;
    FloatTensor<_spe_fp16_> zero_;

    ::spacemit::framework::SpineTensor * residual_src_tensor_{ nullptr };
    ::spacemit::framework::SpineTensor * zero_tensor_{ nullptr };
    bool                                 is_batch_gemm_{ false };
};

TEST(GemmWithBinaryTest, F16_2DResidual) {
    constexpr int64_t M = 34;
    constexpr int64_t N = 33;
    constexpr int64_t K = 65;

    for (int threads = 1; threads <= 8; threads *= 2) {
        SCOPED_TRACE(threads);
        SpineGemmWithBinaryOpTester test(threads);
        test.GenerateRandomWeightsF({ K, N }, -0.25f, 0.25f);
        test.GenerateRandomBiasF({ N }, -0.25f, 0.25f);
        for (int i = 0; i < 5; ++i) {
            test.GenerateRandomInputF({ M, K }, -0.25f, 0.25f);
            test.GenerateRandomResidual({ M, N });
            test.Run();
        }
    }
}

TEST(BatchGemmWithBinaryTest, F16_3DResidual) {
    constexpr int64_t B = 2;
    constexpr int64_t S = 17;
    constexpr int64_t N = 33;
    constexpr int64_t K = 65;

    for (int threads = 1; threads <= 8; threads *= 2) {
        SCOPED_TRACE(threads);
        SpineGemmWithBinaryOpTester test(threads, true);
        test.GenerateRandomWeightsF({ K, N }, -0.25f, 0.25f);
        test.GenerateRandomBiasF({ N }, -0.25f, 0.25f);
        for (int i = 0; i < 5; ++i) {
            test.GenerateRandomInputF({ B, S, K }, -0.25f, 0.25f);
            test.GenerateRandomResidual({ B, S, N });
            test.Run();
        }
    }
}

// GemmTestSuite covers Gemm, BatchGemm, and their WithBinary variants.

template <typename in_type,
          typename out_type,
          QTypeEnum qtype,
          bool      no_constant_b,
          bool      with_bias,
          bool      trans_a,
          bool      trans_b,
          bool      is_batch_gemm = false,
          bool      with_binary   = false>
class GemmTestSuite : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t M, N, K, T;
        std::tie(M, N, K, T) = GetParam();

        static_assert(!with_binary ||
                      (std::is_same_v<in_type, _spe_fp16_> && std::is_same_v<out_type, _spe_fp16_> &&
                       qtype == QTypeEnum::FLOAT_ENUM && !no_constant_b && with_bias && !trans_a && !trans_b));

        auto test = [&]() {
            if constexpr (with_binary) {
                return SpineGemmWithBinaryOpTester(T, is_batch_gemm);
            } else {
                return SpineGemmOpTester<in_type, in_type, out_type, qtype>(T);
            }
        }();
        if constexpr (!with_binary) {
            test.SetOpType(is_batch_gemm ? kBatchGemmOpType : kGemmOpType);
        }
        test.SetAlpha(1.0f);
        test.SetBeta(1.0f);
        test.SetTransA(trans_a);
        test.SetTransB(trans_b);

        auto make_input_shape = [&](std::initializer_list<int64_t> shape) {
            SpineDims input_shape(shape);
            if constexpr (is_batch_gemm) {
                input_shape.insert(input_shape.begin(), { 2, 1 });
            }
            return input_shape;
        };

        if constexpr (with_bias && no_constant_b) {
            // Skip the case where B is not 1 and no constant B
            GTEST_SKIP();
        }

        if constexpr (qtype == QTypeEnum::FLOAT_ENUM) {
            constexpr float range_min = with_binary ? -0.25f : -5.0f;
            constexpr float range_max = with_binary ? 0.25f : 5.0f;
            if constexpr (with_bias) {
                test.GenerateRandomBiasF({ N }, range_min, range_max);
            }
            if constexpr (no_constant_b) {
                test.SetWeightNotConstant();
                for (int i = 0; i < 5; i++) {
                    // Adjust weight shape based on trans_b
                    if (trans_b) {
                        test.GenerateRandomWeightsF({ N, K }, range_min, range_max);
                    } else {
                        test.GenerateRandomWeightsF({ K, N }, range_min, range_max);
                    }
                    // Adjust input shape based on trans_a
                    if (trans_a) {
                        test.GenerateRandomInputF(make_input_shape({ K, M }), range_min, range_max);
                    } else {
                        test.GenerateRandomInputF(make_input_shape({ M, K }), range_min, range_max);
                    }
                    test.Run();
                }
            } else {
                // Adjust weight shape based on trans_b
                if (trans_b) {
                    test.GenerateRandomWeightsF({ N, K }, range_min, range_max);
                } else {
                    test.GenerateRandomWeightsF({ K, N }, range_min, range_max);
                }
                for (int i = 0; i < 5; i++) {
                    // Adjust input shape based on trans_a
                    if (trans_a) {
                        test.GenerateRandomInputF(make_input_shape({ K, M }), range_min, range_max);
                    } else {
                        test.GenerateRandomInputF(make_input_shape({ M, K }), range_min, range_max);
                    }
                    if constexpr (with_binary) {
                        test.GenerateRandomResidual(make_input_shape({ M, N }));
                    }
                    test.Run();
                }
            }
        } else if constexpr (qtype == QTypeEnum::QLINEAR_ENUM) {
            if constexpr (with_bias) {
                test.GenerateRandomBias({ N });
            }
            float input_scale  = 0.125f;
            float weight_scale = 0.0625f;
            float output_scale = 0.125f;

            input_scale  = input_scale + 0.01 * input_scale * (M * K % 10 - 5);
            weight_scale = weight_scale + 0.01 * weight_scale * (N * K % 10 - 5);
            output_scale = output_scale + 0.01 * output_scale * (M * N % 10 - 5);

            test.SetInputScaleAndZeroPoint(input_scale, 12);
            test.SetWeightScaleAndZeroPoint(weight_scale, 0, N);
            test.SetOutputScaleAndZeroPoint(output_scale, 54);

            if constexpr (no_constant_b) {
                test.SetWeightNotConstant();
                for (int i = 0; i < 5; i++) {
                    // Adjust weight shape based on trans_b
                    if (trans_b) {
                        test.GenerateRandomWeights({ N, K });
                    } else {
                        test.GenerateRandomWeights({ K, N });
                    }
                    // Adjust input shape based on trans_a
                    if (trans_a) {
                        test.GenerateRandomInput(make_input_shape({ K, M }));
                    } else {
                        test.GenerateRandomInput(make_input_shape({ M, K }));
                    }
                    test.Run();
                }
            } else {
                // Adjust weight shape based on trans_b
                if (trans_b) {
                    test.GenerateRandomWeights({ N, K });
                } else {
                    test.GenerateRandomWeights({ K, N });
                }
                for (int i = 0; i < 5; i++) {
                    // Adjust input shape based on trans_a
                    if (trans_a) {
                        test.GenerateRandomInput(make_input_shape({ K, M }));
                    } else {
                        test.GenerateRandomInput(make_input_shape({ M, K }));
                    }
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
                    // Adjust weight shape based on trans_b
                    if (trans_b) {
                        test.GenerateRandomWeights({ N, K });
                    } else {
                        test.GenerateRandomWeights({ K, N });
                    }
                    test.SetWeightScaleAndZeroPoint(weight_scale + 0.0025f * (i % 2), -20 + 2 * (i % 2), 1);

                    test.SetInputScaleAndZeroPoint(input_scale + 0.0025f * (i % 2), 12 + 3 * (i % 2));
                    // Adjust input shape based on trans_a
                    if (trans_a) {
                        test.GenerateRandomInput(make_input_shape({ K, M }));
                    } else {
                        test.GenerateRandomInput(make_input_shape({ M, K }));
                    }

                    test.Run();
                }
            } else {
                // Adjust weight shape based on trans_b
                if (trans_b) {
                    test.GenerateRandomWeights({ N, K });
                } else {
                    test.GenerateRandomWeights({ K, N });
                }
                test.SetWeightScaleAndZeroPoint(weight_scale, 0, N);

                for (int i = 0; i < 5; i++) {
                    test.SetInputScaleAndZeroPoint(input_scale + 0.0025f * (i % 2), 12 + 3 * (i % 2));
                    // Adjust input shape based on trans_a
                    if (trans_a) {
                        test.GenerateRandomInput(make_input_shape({ K, M }));
                    } else {
                        test.GenerateRandomInput(make_input_shape({ M, K }));
                    }

                    test.Run();
                }
            }
        } else {
            GTEST_SKIP();
        }
    }
};

class LightGlueGemmTestSuite : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t M, N, K, T;
        std::tie(M, N, K, T) = GetParam();

        SpineGemmOpTester<_spe_fp16_, _spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM> test(T);
        test.SetOpType("Gemm");
        test.SetAlpha(1.0f);
        test.SetBeta(1.0f);
        test.SetTransA(false);
        test.SetTransB(false);

        test.GenerateRandomBiasF({ N }, -0.5f, 0.5f);
        test.GenerateRandomWeightsF({ K, N }, -0.25f, 0.25f);
        for (int i = 0; i < 5; i++) {
            test.GenerateRandomInputF({ M, K }, -0.25f, 0.25f);
            test.Run();
        }
    }
};

// Generate test cases for GEMM operations
// Each tuple: (M, N, K, Threads)
std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t>> GenerateGemmTestCases() {
    std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t>> test_cases;

    // Small odd dimensions
    test_cases.push_back(std::make_tuple(15, 15, 15, 1));
    test_cases.push_back(std::make_tuple(15, 31, 63, 1));
    test_cases.push_back(std::make_tuple(31, 15, 197, 1));
    test_cases.push_back(std::make_tuple(31, 31, 15, 2));
    // Medium aligned dimensions
    test_cases.push_back(std::make_tuple(128, 128, 63, 1));
    test_cases.push_back(std::make_tuple(128, 128, 197, 2));
    // Mixed dimensions
    test_cases.push_back(std::make_tuple(15, 128, 197, 1));
    test_cases.push_back(std::make_tuple(128, 15, 15, 2));
    test_cases.push_back(std::make_tuple(31, 128, 63, 4));
    // Multi-thread
    test_cases.push_back(std::make_tuple(128, 128, 128, 4));

    return test_cases;
}

std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t>> GenerateLightGlueGemmTestCases() {
    return {
        std::make_tuple(1024, 256, 256, 4),
        std::make_tuple(1024, 256, 512, 4),
        std::make_tuple(1024, 512, 512, 4),
        std::make_tuple(1024, 1, 256, 4),
    };
}

// Generate test case names for GEMM operations
std::string GenerateGemmTestCasesName(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t, int64_t>> & info) {
    auto M = std::get<0>(info.param);
    auto N = std::get<1>(info.param);
    auto K = std::get<2>(info.param);
    auto T = std::get<3>(info.param);

    return "M" + std::to_string(M) + "_N" + std::to_string(N) + "_K" + std::to_string(K) + "_T" + std::to_string(T);
}

// Define test suites for float types
using FLOAT_F32F32_WithBias_TransB1    = GemmTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, true, false, true>;
using FLOAT_F32F32_NoBias_TransB1      = GemmTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, false, false, true>;
using FLOAT_F32F32_WithBias_TransB0    = GemmTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, true, false, false>;
using FLOAT_F32F32_NoBias_TransB0      = GemmTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, false, false, false>;
using FLOAT_F32F32_NoConstantB_TransB1 = GemmTestSuite<float, float, QTypeEnum::FLOAT_ENUM, true, false, false, true>;
using FLOAT_F32F32_NoConstantB_TransB0 = GemmTestSuite<float, float, QTypeEnum::FLOAT_ENUM, true, false, false, false>;

using FLOAT_F16F16_WithBias_TransB1 =
    GemmTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, true, false, true>;
using FLOAT_F16F16_NoBias_TransB1 =
    GemmTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, false, false, true>;
using FLOAT_F16F16_WithBias_TransB0 =
    GemmTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, true, false, false>;
using FLOAT_F16F16_NoBias_TransB0 =
    GemmTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, false, false, false>;
using FLOAT_F16F16_NoConstantB_TransB1 =
    GemmTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, true, false, false, true>;
using FLOAT_F16F16_NoConstantB_TransB0 =
    GemmTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, true, false, false, false>;
// BatchGemm reuses Gemm case shapes with two leading batch dimensions; trans_a=1 is unsupported.
using BATCH_GEMM_F32F32_WithBias_TransB1 =
    GemmTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, true, false, true, true>;
using BATCH_GEMM_F32F32_NoBias_TransB1 =
    GemmTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, false, false, true, true>;
using BATCH_GEMM_F32F32_WithBias_TransB0 =
    GemmTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, true, false, false, true>;
using BATCH_GEMM_F32F32_NoBias_TransB0 =
    GemmTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, false, false, false, true>;
using BATCH_GEMM_F32F32_NoConstantB_TransB1 =
    GemmTestSuite<float, float, QTypeEnum::FLOAT_ENUM, true, false, false, true, true>;
using BATCH_GEMM_F32F32_NoConstantB_TransB0 =
    GemmTestSuite<float, float, QTypeEnum::FLOAT_ENUM, true, false, false, false, true>;
using BATCH_GEMM_F16F16_WithBias_TransB1 =
    GemmTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, true, false, true, true>;
using BATCH_GEMM_F16F16_NoBias_TransB1 =
    GemmTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, false, false, true, true>;
using BATCH_GEMM_F16F16_WithBias_TransB0 =
    GemmTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, true, false, false, true>;
using BATCH_GEMM_F16F16_NoBias_TransB0 =
    GemmTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, false, false, false, true>;
using BATCH_GEMM_F16F16_NoConstantB_TransB1 =
    GemmTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, true, false, false, true, true>;
using BATCH_GEMM_F16F16_NoConstantB_TransB0 =
    GemmTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, true, false, false, false, true>;
using BATCH_GEMM_QLINEAR_S8S8_WithBias_TransB1 =
    GemmTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, true, false, true, true>;
using BATCH_GEMM_QLINEAR_S8S8_NoBias_TransB1 =
    GemmTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, false, false, true, true>;
using BATCH_GEMM_QLINEAR_S8S8_WithBias_TransB0 =
    GemmTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, true, false, false, true>;
using BATCH_GEMM_QLINEAR_S8S8_NoBias_TransB0 =
    GemmTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, false, false, false, true>;
using BATCH_GEMM_QLINEAR_S8S8_NoConstantB_TransB1 =
    GemmTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, true, false, false, true, true>;
using BATCH_GEMM_QLINEAR_S8S8_NoConstantB_TransB0 =
    GemmTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, true, false, false, false, true>;
using BATCH_GEMM_DYNAMIC_QLINEAR_S8F32_WithBias_TransB1 =
    GemmTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, true, false, true, true>;
using BATCH_GEMM_DYNAMIC_QLINEAR_S8F32_NoBias_TransB1 =
    GemmTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, false, false, true, true>;
using BATCH_GEMM_DYNAMIC_QLINEAR_S8F32_WithBias_TransB0 =
    GemmTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, true, false, false, true>;
using BATCH_GEMM_DYNAMIC_QLINEAR_S8F32_NoBias_TransB0 =
    GemmTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, false, false, false, true>;
using BATCH_GEMM_DYNAMIC_QLINEAR_S8F32_NoConstantB_TransB1 =
    GemmTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, true, false, false, true, true>;
using BATCH_GEMM_DYNAMIC_QLINEAR_S8F32_NoConstantB_TransB0 =
    GemmTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, true, false, false, false, true>;
using LIGHTGLUE_FLOAT_F16F16_WithBias_TransB0 = LightGlueGemmTestSuite;
using GEMM_WITH_BINARY_F16F16 =
    GemmTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, true, false, false, false, true>;
using BATCH_GEMM_WITH_BINARY_F16F16 =
    GemmTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, true, false, false, true, true>;

// Define test suites for QLINEAR_S8S8 quantized type
using QLINEAR_S8S8_WithBias_TransB1 = GemmTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, true, false, true>;
using QLINEAR_S8S8_NoBias_TransB1   = GemmTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, false, false, true>;
using QLINEAR_S8S8_WithBias_TransB0 = GemmTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, true, false, false>;
using QLINEAR_S8S8_NoBias_TransB0 = GemmTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, false, false, false>;
using QLINEAR_S8S8_NoConstantB_TransB1 =
    GemmTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, true, false, false, true>;
using QLINEAR_S8S8_NoConstantB_TransB0 =
    GemmTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, true, false, false, false>;

// Define test suites for DYNAMIC_QLINEAR_S8F32 quantized type
using DYNAMIC_QLINEAR_S8F32_WithBias_TransB1 =
    GemmTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, true, false, true>;
using DYNAMIC_QLINEAR_S8F32_NoBias_TransB1 =
    GemmTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, false, false, true>;
using DYNAMIC_QLINEAR_S8F32_WithBias_TransB0 =
    GemmTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, true, false, false>;
using DYNAMIC_QLINEAR_S8F32_NoBias_TransB0 =
    GemmTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, false, false, false>;
using DYNAMIC_QLINEAR_S8F32_NoConstantB_TransB1 =
    GemmTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, true, false, false, true>;
using DYNAMIC_QLINEAR_S8F32_NoConstantB_TransB0 =
    GemmTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, true, false, false, false>;

// Define test cases for float types
TEST_P(FLOAT_F32F32_WithBias_TransB1, _) {}

TEST_P(FLOAT_F32F32_NoBias_TransB1, _) {}

TEST_P(FLOAT_F32F32_WithBias_TransB0, _) {}

TEST_P(FLOAT_F32F32_NoBias_TransB0, _) {}

TEST_P(FLOAT_F32F32_NoConstantB_TransB1, _) {}

TEST_P(FLOAT_F32F32_NoConstantB_TransB0, _) {}

TEST_P(FLOAT_F16F16_WithBias_TransB1, _) {}

TEST_P(FLOAT_F16F16_NoBias_TransB1, _) {}

TEST_P(FLOAT_F16F16_WithBias_TransB0, _) {}

TEST_P(FLOAT_F16F16_NoBias_TransB0, _) {}

TEST_P(FLOAT_F16F16_NoConstantB_TransB1, _) {}

TEST_P(FLOAT_F16F16_NoConstantB_TransB0, _) {}

TEST_P(BATCH_GEMM_F32F32_WithBias_TransB1, _) {}

TEST_P(BATCH_GEMM_F32F32_NoBias_TransB1, _) {}

TEST_P(BATCH_GEMM_F32F32_WithBias_TransB0, _) {}

TEST_P(BATCH_GEMM_F32F32_NoBias_TransB0, _) {}

TEST_P(BATCH_GEMM_F32F32_NoConstantB_TransB1, _) {}

TEST_P(BATCH_GEMM_F32F32_NoConstantB_TransB0, _) {}

TEST_P(BATCH_GEMM_F16F16_WithBias_TransB1, _) {}

TEST_P(BATCH_GEMM_F16F16_NoBias_TransB1, _) {}

TEST_P(BATCH_GEMM_F16F16_WithBias_TransB0, _) {}

TEST_P(BATCH_GEMM_F16F16_NoBias_TransB0, _) {}

TEST_P(BATCH_GEMM_F16F16_NoConstantB_TransB1, _) {}

TEST_P(BATCH_GEMM_F16F16_NoConstantB_TransB0, _) {}

TEST_P(GEMM_WITH_BINARY_F16F16, _) {}

TEST_P(BATCH_GEMM_WITH_BINARY_F16F16, _) {}

TEST_P(BATCH_GEMM_QLINEAR_S8S8_WithBias_TransB1, _) {}

TEST_P(BATCH_GEMM_QLINEAR_S8S8_NoBias_TransB1, _) {}

TEST_P(BATCH_GEMM_QLINEAR_S8S8_WithBias_TransB0, _) {}

TEST_P(BATCH_GEMM_QLINEAR_S8S8_NoBias_TransB0, _) {}

TEST_P(BATCH_GEMM_QLINEAR_S8S8_NoConstantB_TransB1, _) {}

TEST_P(BATCH_GEMM_QLINEAR_S8S8_NoConstantB_TransB0, _) {}

TEST_P(BATCH_GEMM_DYNAMIC_QLINEAR_S8F32_WithBias_TransB1, _) {}

TEST_P(BATCH_GEMM_DYNAMIC_QLINEAR_S8F32_NoBias_TransB1, _) {}

TEST_P(BATCH_GEMM_DYNAMIC_QLINEAR_S8F32_WithBias_TransB0, _) {}

TEST_P(BATCH_GEMM_DYNAMIC_QLINEAR_S8F32_NoBias_TransB0, _) {}

TEST_P(BATCH_GEMM_DYNAMIC_QLINEAR_S8F32_NoConstantB_TransB1, _) {}

TEST_P(BATCH_GEMM_DYNAMIC_QLINEAR_S8F32_NoConstantB_TransB0, _) {}

TEST_P(LIGHTGLUE_FLOAT_F16F16_WithBias_TransB0, _) {}

// Define test cases for QLINEAR_S8S8 quantized type
TEST_P(QLINEAR_S8S8_WithBias_TransB1, _) {}

TEST_P(QLINEAR_S8S8_NoBias_TransB1, _) {}

TEST_P(QLINEAR_S8S8_WithBias_TransB0, _) {}

TEST_P(QLINEAR_S8S8_NoBias_TransB0, _) {}

TEST_P(QLINEAR_S8S8_NoConstantB_TransB1, _) {}

TEST_P(QLINEAR_S8S8_NoConstantB_TransB0, _) {}

// Define test cases for DYNAMIC_QLINEAR_S8F32 quantized type
TEST_P(DYNAMIC_QLINEAR_S8F32_WithBias_TransB1, _) {}

TEST_P(DYNAMIC_QLINEAR_S8F32_NoBias_TransB1, _) {}

TEST_P(DYNAMIC_QLINEAR_S8F32_WithBias_TransB0, _) {}

TEST_P(DYNAMIC_QLINEAR_S8F32_NoBias_TransB0, _) {}

TEST_P(DYNAMIC_QLINEAR_S8F32_NoConstantB_TransB1, _) {}

TEST_P(DYNAMIC_QLINEAR_S8F32_NoConstantB_TransB0, _) {}

// Instantiate test suites for float types
#define INSTANTIATE_BATCH_GEMM_TEST(suite)                                                       \
    INSTANTIATE_TEST_SUITE_P(BatchGemmTest, suite, ::testing::ValuesIn(GenerateGemmTestCases()), \
                             GenerateGemmTestCasesName)

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         FLOAT_F32F32_WithBias_TransB1,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         FLOAT_F32F32_NoBias_TransB1,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         FLOAT_F32F32_WithBias_TransB0,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         FLOAT_F32F32_NoBias_TransB0,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         FLOAT_F32F32_NoConstantB_TransB1,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         FLOAT_F32F32_NoConstantB_TransB0,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         FLOAT_F16F16_WithBias_TransB1,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         FLOAT_F16F16_NoBias_TransB1,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         FLOAT_F16F16_WithBias_TransB0,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(LightGlueGemmTest,
                         LIGHTGLUE_FLOAT_F16F16_WithBias_TransB0,
                         ::testing::ValuesIn(GenerateLightGlueGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         FLOAT_F16F16_NoBias_TransB0,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         FLOAT_F16F16_NoConstantB_TransB1,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         FLOAT_F16F16_NoConstantB_TransB0,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_F32F32_WithBias_TransB1);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_F32F32_NoBias_TransB1);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_F32F32_WithBias_TransB0);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_F32F32_NoBias_TransB0);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_F32F32_NoConstantB_TransB1);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_F32F32_NoConstantB_TransB0);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_F16F16_WithBias_TransB1);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_F16F16_NoBias_TransB1);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_F16F16_WithBias_TransB0);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_F16F16_NoBias_TransB0);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_F16F16_NoConstantB_TransB1);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_F16F16_NoConstantB_TransB0);

INSTANTIATE_TEST_SUITE_P(GemmWithBinaryTest,
                         GEMM_WITH_BINARY_F16F16,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(BatchGemmWithBinaryTest,
                         BATCH_GEMM_WITH_BINARY_F16F16,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_QLINEAR_S8S8_WithBias_TransB1);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_QLINEAR_S8S8_NoBias_TransB1);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_QLINEAR_S8S8_WithBias_TransB0);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_QLINEAR_S8S8_NoBias_TransB0);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_QLINEAR_S8S8_NoConstantB_TransB1);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_QLINEAR_S8S8_NoConstantB_TransB0);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_DYNAMIC_QLINEAR_S8F32_WithBias_TransB1);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_DYNAMIC_QLINEAR_S8F32_NoBias_TransB1);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_DYNAMIC_QLINEAR_S8F32_WithBias_TransB0);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_DYNAMIC_QLINEAR_S8F32_NoBias_TransB0);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_DYNAMIC_QLINEAR_S8F32_NoConstantB_TransB1);
INSTANTIATE_BATCH_GEMM_TEST(BATCH_GEMM_DYNAMIC_QLINEAR_S8F32_NoConstantB_TransB0);

#undef INSTANTIATE_BATCH_GEMM_TEST

// Instantiate test suites for QLINEAR_S8S8 quantized type
INSTANTIATE_TEST_SUITE_P(GemmTest,
                         QLINEAR_S8S8_WithBias_TransB1,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         QLINEAR_S8S8_NoBias_TransB1,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         QLINEAR_S8S8_WithBias_TransB0,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         QLINEAR_S8S8_NoBias_TransB0,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         QLINEAR_S8S8_NoConstantB_TransB1,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         QLINEAR_S8S8_NoConstantB_TransB0,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

// Instantiate test suites for DYNAMIC_QLINEAR_S8F32 quantized type
INSTANTIATE_TEST_SUITE_P(GemmTest,
                         DYNAMIC_QLINEAR_S8F32_WithBias_TransB1,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         DYNAMIC_QLINEAR_S8F32_NoBias_TransB1,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         DYNAMIC_QLINEAR_S8F32_WithBias_TransB0,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         DYNAMIC_QLINEAR_S8F32_NoBias_TransB0,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         DYNAMIC_QLINEAR_S8F32_NoConstantB_TransB1,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

INSTANTIATE_TEST_SUITE_P(GemmTest,
                         DYNAMIC_QLINEAR_S8F32_NoConstantB_TransB0,
                         ::testing::ValuesIn(GenerateGemmTestCases()),
                         GenerateGemmTestCasesName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
