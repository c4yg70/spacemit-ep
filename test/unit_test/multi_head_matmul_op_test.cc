// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "dense_op_test.h"
#include "test_ops.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType, typename FilterType, typename OutputType, QTypeEnum QType>
class SpineMultiHeadMatMulOpTester : public SpineDenseOpTesterBase {
  public:
    SpineMultiHeadMatMulOpTester(int threads = 1) : SpineDenseOpTesterBase(threads) {}

    void SetWeightNotConstant() { SpineDenseOpTesterBase::weight_is_const_ = false; }

    void SetTransposeA(const SpineDims & transpose_a) { transpose_a_ = transpose_a; }

    void SetTransposeB(const SpineDims & transpose_b) { transpose_b_ = transpose_b; }

    void SetTransposeC(const SpineDims & transpose_c) { transpose_c_ = transpose_c; }

    void SetBatchIndexMap(const SpineDims & batch_index_map) { batch_index_map_ = batch_index_map; }

    void SetHeadCount(int64_t head_count) { head_count_ = head_count; }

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
        if (!batch_index_map_.empty()) {
            node->AddAttribute("batch_index_map", batch_index_map_);
        }
    }

    void ComputeExpectedOutput(SpineDims & Y_shape) final {
        auto & a_physical_shape =
            QType == QTypeEnum::FLOAT_ENUM ? SpineDenseOpTesterBase::XF_.shape_ : SpineDenseOpTesterBase::X_.shape_;
        auto & b_physical_shape =
            QType == QTypeEnum::FLOAT_ENUM ? SpineDenseOpTesterBase::WF_.shape_ : SpineDenseOpTesterBase::W_.shape_;

        auto a_shape = InferTransposeShape(a_physical_shape, transpose_a_);
        auto b_shape = InferTransposeShape(b_physical_shape, transpose_b_);

        const int64_t K = a_shape[a_shape.size() - 1];
        const int64_t M = a_shape.size() > 1 ? a_shape[a_shape.size() - 2] : 1;
        const int64_t N = b_shape.size() > 1 ? b_shape[b_shape.size() - 1] : 1;

        int64_t a_batch_size = SpineOptester::ShapeSize(a_shape) / (M * K);
        int64_t b_batch_size = SpineOptester::ShapeSize(b_shape) / (N * K);

        SpineDims matmul_output_shape;
        matmul_output_shape.reserve(std::max(a_shape.size(), b_shape.size()));
        for (int64_t i = 0; i < a_shape.size() - 2; i++) {
            matmul_output_shape.push_back(a_shape[i]);
        }
        matmul_output_shape.push_back(M);
        matmul_output_shape.push_back(N);

        Y_shape = InferTransposeShape(matmul_output_shape, transpose_c_);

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
                        auto x_offset =
                            GetInputOffset(bi % a_batch_size, mi, ki, a_shape, a_physical_shape, transpose_a_);
                        // Fold an axis=0 batch gather into the reference: logical batch (b,h)
                        // reads weight from source batch (batch_index_map_[b], h).
                        int64_t w_batch = bi % b_batch_size;
                        if (!batch_index_map_.empty()) {
                            // Gather folding currently only covers weight layouts whose
                            // logical batch dimension is [B, H, ...] (Identity / TB0132).
                            // If future tests add gather coverage for TB0213/TB0231, this
                            // mapping helper must be extended to match the implementation's
                            // layout-specific batch/head decomposition.
                            int64_t b_idx = w_batch / head_count_;
                            int64_t h_idx = w_batch % head_count_;
                            w_batch       = batch_index_map_[b_idx] * head_count_ + h_idx;
                        }
                        auto   w_offset = GetInputOffset(w_batch, ki, ni, b_shape, b_physical_shape, transpose_b_);
                        double x_val    = Xdata[x_offset];
                        double w_val    = Wdata[w_offset];
                        acc += (x_val - x_zp) * (w_val - weight_zp);
                    }

                    OutputType output_ref_data{};
                    if constexpr (QType == QTypeEnum::DYNAMIC_QLINEAR_ENUM || QType == QTypeEnum::FLOAT_ENUM) {
                        output_ref_data = OutputType{ acc * requantize_scale + requant_bias };
                    } else {
                        output_ref_data = SpineOptester::RequantizeOutput<ActType>(acc, requant_bias, requantize_scale,
                                                                                   requantize_values);
                    }

                    auto matmul_offset = bi * M * N + mi * N + ni;
                    auto output_offset = GetTransposeOffset(matmul_offset, matmul_output_shape, Y_shape, transpose_c_);
                    Ydata[output_offset] = output_ref_data;
                }
            }
        }
    }

  private:
    static SpineDims InferTransposeShape(const SpineDims & shape, const SpineDims & transpose) {
        if (transpose.empty()) {
            return shape;
        }

        SpineDims transposed_shape(shape.size(), 1);
        for (size_t i = 0; i < transpose.size(); ++i) {
            transposed_shape[i] = shape[transpose[i]];
        }

        return transposed_shape;
    }

    static int64_t GetTransposeOffset(int64_t           src_offset,
                                      const SpineDims & src_shape,
                                      const SpineDims & dst_shape,
                                      const SpineDims & transpose) {
        if (transpose.empty()) {
            return src_offset;
        }

        SpineDims src_indices(src_shape.size(), 0);
        for (int64_t i = src_shape.size() - 1; i >= 0; --i) {
            src_indices[i] = src_offset % src_shape[i];
            src_offset /= src_shape[i];
        }

        SpineDims dst_indices(dst_shape.size(), 0);
        for (size_t i = 0; i < transpose.size(); ++i) {
            dst_indices[i] = src_indices[transpose[i]];
        }

        int64_t dst_offset = 0;
        for (size_t i = 0; i < dst_shape.size(); ++i) {
            dst_offset = dst_offset * dst_shape[i] + dst_indices[i];
        }

        return dst_offset;
    }

    static int64_t GetInputOffset(int64_t           batch_offset,
                                  int64_t           row,
                                  int64_t           col,
                                  const SpineDims & logical_shape,
                                  const SpineDims & physical_shape,
                                  const SpineDims & transpose) {
        SpineDims logical_indices(logical_shape.size(), 0);

        int64_t batch_shape_size = static_cast<int64_t>(logical_shape.size()) - 2;
        for (int64_t i = batch_shape_size - 1; i >= 0; --i) {
            logical_indices[i] = batch_offset % logical_shape[i];
            batch_offset /= logical_shape[i];
        }
        logical_indices[batch_shape_size]     = row;
        logical_indices[batch_shape_size + 1] = col;

        SpineDims physical_indices(physical_shape.size(), 0);
        if (transpose.empty()) {
            physical_indices = logical_indices;
        } else {
            for (size_t i = 0; i < transpose.size(); ++i) {
                physical_indices[transpose[i]] = logical_indices[i];
            }
        }

        int64_t physical_offset = 0;
        for (size_t i = 0; i < physical_shape.size(); ++i) {
            physical_offset = physical_offset * physical_shape[i] + physical_indices[i];
        }

        return physical_offset;
    }

    SpineDims transpose_a_;
    SpineDims transpose_b_;
    SpineDims transpose_c_;
    SpineDims batch_index_map_;
    int64_t   head_count_{ 1 };
};

struct MultiHeadMatMulTestCase {
    std::string name;
    int64_t     B;
    int64_t     H;
    int64_t     M;
    int64_t     N;
    int64_t     K;
    int64_t     T;
    char        transpose_target;
    SpineDims   transpose;
    SpineDims   batch_index_map;
};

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

template <typename in_type, typename out_type, QTypeEnum qtype>
class MultiHeadMatMulTestSuite : public ::testing::TestWithParam<MultiHeadMatMulTestCase> {
  protected:
    void SetUp() override {
        auto & test_case = GetParam();
        auto   B         = test_case.B;
        auto   H         = test_case.H;
        auto   M         = test_case.M;
        auto   N         = test_case.N;
        auto   K         = test_case.K;
        auto   T         = test_case.T;

        SpineDims input_shape  = { B, H, M, K };
        SpineDims weight_shape = { B, H, K, N };

        SpineMultiHeadMatMulOpTester<in_type, in_type, out_type, qtype> test(T);
        test.SetOpType("MultiHeadMatMul");
        test.SetHeadCount(H);

        test.SetWeightNotConstant();
        if (test_case.transpose_target == 'A') {
            test.SetTransposeA(test_case.transpose);
            input_shape = GetPhysicalShapeForTranspose(input_shape, test_case.transpose);
        } else if (test_case.transpose_target == 'B') {
            test.SetTransposeB(test_case.transpose);
            weight_shape = GetPhysicalShapeForTranspose(weight_shape, test_case.transpose);
        } else if (test_case.transpose_target == 'C') {
            test.SetTransposeC(test_case.transpose);
        }

        if (!test_case.batch_index_map.empty()) {
            test.SetBatchIndexMap(test_case.batch_index_map);
        }

        if constexpr (qtype == QTypeEnum::FLOAT_ENUM) {
            for (int i = 0; i < 5; i++) {
                test.GenerateRandomWeightsF(weight_shape);
                test.GenerateRandomInputF(input_shape);
                test.Run();
            }
        } else if constexpr (qtype == QTypeEnum::QLINEAR_ENUM) {
            float input_scale  = 0.02306;
            float weight_scale = 0.0625f;
            float output_scale = 0.0319;

            input_scale  = input_scale + 0.01 * input_scale * (M * K % 10 - 5);
            weight_scale = weight_scale + 0.01 * weight_scale * (N * K % 10 - 5);
            output_scale = output_scale + 0.01 * output_scale * (M * N % 10 - 5);

            test.SetInputScaleAndZeroPoint(input_scale, 12);
            test.SetWeightScaleAndZeroPoint(weight_scale, 0, N);
            test.SetOutputScaleAndZeroPoint(output_scale, 54);

            for (int i = 0; i < 5; i++) {
                test.GenerateRandomWeights(weight_shape);
                test.GenerateRandomInput(input_shape);
                test.Run();
            }
        } else if constexpr (qtype == QTypeEnum::DYNAMIC_QLINEAR_ENUM) {
            float input_scale  = 0.125f;
            float weight_scale = 0.0625f;
            float output_scale = 0.125f;

            input_scale  = input_scale + 0.01 * input_scale * (M * K % 10 - 5);
            weight_scale = weight_scale + 0.01 * weight_scale * (N * K % 10 - 5);
            output_scale = output_scale + 0.01 * output_scale * (M * N % 10 - 5);

            test.GenerateRandomWeights(weight_shape);
            test.SetWeightScaleAndZeroPoint(weight_scale, 0, N);

            for (int i = 0; i < 5; i++) {
                test.SetInputScaleAndZeroPoint(input_scale + 0.0025f * (i % 2), 12 + 3 * (i % 2));
                test.GenerateRandomInput(input_shape);
                test.Run();
            }
        } else {
            GTEST_SKIP();
        }
    }
};

std::vector<MultiHeadMatMulTestCase> GenerateMultiHeadMatMulTestCases() {
    std::vector<MultiHeadMatMulTestCase> test_cases;

    // Each base shape is from the graph: (B, H, M, N, K, Threads).
    // Each case configures only one of transposeA/B/C to avoid permutation explosion.
    auto add_cases = [&](const std::string & name, int64_t B, int64_t H, int64_t M, int64_t N, int64_t K, int64_t T) {
        auto case_name = name + "_T" + std::to_string(T);
        test_cases.push_back(MultiHeadMatMulTestCase{
            case_name + "_TA0213", B, H, M, N, K, T, 'A', { 0, 2, 1, 3 }
        });
        test_cases.push_back(MultiHeadMatMulTestCase{
            case_name + "_TB0132", B, H, M, N, K, T, 'B', { 0, 1, 3, 2 }
        });
        test_cases.push_back(MultiHeadMatMulTestCase{
            case_name + "_TB0231", B, H, M, N, K, T, 'B', { 0, 2, 3, 1 }
        });
        test_cases.push_back(MultiHeadMatMulTestCase{
            case_name + "_TB0213", B, H, M, N, K, T, 'B', { 0, 2, 1, 3 }
        });
        test_cases.push_back(MultiHeadMatMulTestCase{
            case_name + "_TC0213", B, H, M, N, K, T, 'C', { 0, 2, 1, 3 }
        });
    };

    add_cases("QK", 1, 4, 32, 32, 32, 1);
    add_cases("QK", 1, 4, 32, 32, 32, 2);
    add_cases("QK", 1, 4, 32, 32, 32, 4);

    // Folded axis=0 batch Gather: weight batch dim is permuted via batch_index_map.
    auto add_gather_cases = [&](const std::string & name, int64_t B, int64_t H, int64_t M, int64_t N, int64_t K,
                                int64_t T, const SpineDims & batch_index_map) {
        auto case_name = name + "_T" + std::to_string(T);
        test_cases.push_back(
            MultiHeadMatMulTestCase{ case_name + "_Identity", B, H, M, N, K, T, 'N', {}, batch_index_map });
        test_cases.push_back(MultiHeadMatMulTestCase{
            case_name + "_TB0132", B, H, M, N, K, T, 'B', { 0, 1, 3, 2 },
                      batch_index_map
        });
    };

    add_gather_cases("GatherQK", 2, 4, 32, 32, 32, 1, { 1, 0 });
    add_gather_cases("GatherQK", 2, 4, 32, 32, 32, 4, { 1, 0 });
    add_gather_cases("GatherQK", 3, 2, 32, 32, 32, 2, { 2, 0, 1 });

    return test_cases;
}

std::string GenerateMultiHeadMatMulTestCasesName(const ::testing::TestParamInfo<MultiHeadMatMulTestCase> & info) {
    return info.param.name;
}

using FLOAT_F16F16          = MultiHeadMatMulTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM>;
using QLINEAR_S8S8          = MultiHeadMatMulTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM>;
using DYNAMIC_QLINEAR_S8F32 = MultiHeadMatMulTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM>;

TEST_P(FLOAT_F16F16, _) {}

TEST_P(QLINEAR_S8S8, _) {}

TEST_P(DYNAMIC_QLINEAR_S8F32, _) {}

INSTANTIATE_TEST_SUITE_P(MultiHeadMatMulTest,
                         FLOAT_F16F16,
                         ::testing::ValuesIn(GenerateMultiHeadMatMulTestCases()),
                         GenerateMultiHeadMatMulTestCasesName);

INSTANTIATE_TEST_SUITE_P(MultiHeadMatMulTest,
                         QLINEAR_S8S8,
                         ::testing::ValuesIn(GenerateMultiHeadMatMulTestCases()),
                         GenerateMultiHeadMatMulTestCasesName);

INSTANTIATE_TEST_SUITE_P(MultiHeadMatMulTest,
                         DYNAMIC_QLINEAR_S8F32,
                         ::testing::ValuesIn(GenerateMultiHeadMatMulTestCases()),
                         GenerateMultiHeadMatMulTestCasesName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
