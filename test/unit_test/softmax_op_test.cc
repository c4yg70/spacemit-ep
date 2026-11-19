// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "backend/default_legacy/impl/spine_compute_softmax_impl.h"
#include "backend/default_legacy/spine_softmax.h"
#include "siso_op_test.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType, QTypeEnum QType> class SpineSoftmaxOpTester : public SpineSISOOpTester<ActType, QType> {
  public:
    SpineSoftmaxOpTester(const int64_t threads) : SpineSISOOpTester<ActType, QType>(threads) {
        this->SetOpType("Softmax");
    }

    void SetAxis(int axis) { axis_ = axis; }

    template <QTypeEnum Q = QType, typename std::enable_if<Q == QTypeEnum::FLOAT_ENUM, int>::type = 0>
    void GenerateRandomInput(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        this->GenerateRandomInputF(shape, range_min, range_max);
    }

    template <QTypeEnum Q = QType, typename std::enable_if<Q == QTypeEnum::QLINEAR_ENUM, int>::type = 0>
    void GenerateRandomInput(const SpineDims & shape, float scale, ActType zero_point) {
        constexpr int32_t kHalfRange = 64;
        const int32_t     qmin       = static_cast<int32_t>(std::numeric_limits<ActType>::min());
        const int32_t     qmax       = static_cast<int32_t>(std::numeric_limits<ActType>::max());
        const int32_t     zp         = static_cast<int32_t>(zero_point);
        const int32_t     min_value  = std::max(qmin, zp - kHalfRange);
        const int32_t     max_value  = std::min(qmax, zp + kHalfRange);
        this->GenerateRandom(this->X_, shape, 1, scale, zero_point, min_value, max_value);
    }

    void SetNodeAttributes(::spacemit::framework::SpineNode * node) override { node->AddAttribute("axis", axis_); }

    void ComputeExpectedOutput(SpineDims & Y_shape) override {
        const auto & input_shape = [&]() -> const std::vector<int64_t> & {
            if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
                return this->X_.shape_;
            } else {
                return this->XF_.shape_;
            }
        }();

        Y_shape = input_shape;

        auto                 format_axis = axis_ < 0 ? axis_ + static_cast<int>(Y_shape.size()) : axis_;
        std::vector<int64_t> dim_range(3);
        dim_range[0] =
            std::accumulate(Y_shape.begin(), Y_shape.begin() + format_axis, int64_t{ 1 }, std::multiplies<int64_t>());
        dim_range[1] = Y_shape[format_axis];
        dim_range[2] =
            std::accumulate(Y_shape.begin() + format_axis + 1, Y_shape.end(), int64_t{ 1 }, std::multiplies<int64_t>());

        const int64_t output_shape_numel = this->ShapeSize(Y_shape);
        if (this->Y_Ref_size_ < static_cast<size_t>(output_shape_numel)) {
            this->Y_Ref_      = TestAllocator::MakeUniquePtr<ActType>(this->allocator_, output_shape_numel);
            this->Y_Ref_size_ = output_shape_numel;
        }

        auto get_input_value = [&](int64_t idx) -> float {
            if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
                const float   scale      = this->X_.scale_.get()[0];
                const int32_t zero_point = static_cast<int32_t>(this->X_.zero_point_.get()[0]);
                const int32_t q          = static_cast<int32_t>(this->X_.data_.get()[idx]);
                return static_cast<float>(q - zero_point) * scale;
            } else {
                return static_cast<float>(this->XF_.data_.get()[idx]);
            }
        };

        auto store_output_value = [&](int64_t idx, float value) {
            if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
                auto requantize_values = typename SpineOptester::template RequantizeValues<ActType>(
                    static_cast<int32_t>(this->output_zero_point_));
                this->Y_Ref_.get()[idx] =
                    this->template RequantizeOutput<ActType>(value, 1.0f / this->output_scale_, requantize_values);
            } else {
                this->Y_Ref_.get()[idx] = static_cast<ActType>(value);
            }
        };

        if (dim_range[2] == 1) {
            for (int64_t i = 0; i < dim_range[0]; ++i) {
                const int64_t base    = i * dim_range[1];
                float         max_val = std::numeric_limits<float>::lowest();
                for (int64_t j = 0; j < dim_range[1]; ++j) {
                    max_val = std::max(max_val, get_input_value(base + j));
                }

                float exp_sum = 0.0f;
                for (int64_t j = 0; j < dim_range[1]; ++j) {
                    exp_sum += std::exp(get_input_value(base + j) - max_val);
                }

                for (int64_t j = 0; j < dim_range[1]; ++j) {
                    const float prob = std::exp(get_input_value(base + j) - max_val) / exp_sum;
                    store_output_value(base + j, prob);
                }
            }
        } else {
            for (int64_t i = 0; i < dim_range[0]; ++i) {
                const int64_t base = i * dim_range[1] * dim_range[2];
                for (int64_t k = 0; k < dim_range[2]; ++k) {
                    float max_val = std::numeric_limits<float>::lowest();
                    for (int64_t j = 0; j < dim_range[1]; ++j) {
                        max_val = std::max(max_val, get_input_value(base + j * dim_range[2] + k));
                    }

                    float exp_sum = 0.0f;
                    for (int64_t j = 0; j < dim_range[1]; ++j) {
                        exp_sum += std::exp(get_input_value(base + j * dim_range[2] + k) - max_val);
                    }

                    for (int64_t j = 0; j < dim_range[1]; ++j) {
                        const int64_t idx  = base + j * dim_range[2] + k;
                        const float   prob = std::exp(get_input_value(idx) - max_val) / exp_sum;
                        store_output_value(idx, prob);
                    }
                }
            }
        }
    }

  private:
    int axis_{ -1 };
};

// These tests execute the Default graph executor directly: no ORT CPU or
// TileCompiler fallback can hide a missing LogSoftmax registration/dispatch.
template <typename T>
std::vector<float> RunDefaultLogSoftmax(const SpineDims &          shape,
                                        const std::vector<float> & values,
                                        std::optional<int64_t>     axis,
                                        int                        version,
                                        int                        threads,
                                        bool                       cast_boundary = false) {
    SpineOptester tester(threads);
    auto *        input     = tester.MakeTensor("input", true, false);
    auto *        log_input = input;
    if (cast_boundary) {
        auto * cast = tester.MakeNode("Cast", "widen", { input }, 1);
        cast->AddAttribute("to", ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
        log_input = &cast->Output(0);
    }
    auto * logarithmic = tester.MakeNode("LogSoftmax", "logarithmic", { log_input }, 1);
    logarithmic->SetSinceVersion(version);
    if (axis) {
        logarithmic->AddAttribute("axis", static_cast<int>(*axis));
    }
    auto * output = &logarithmic->Output(0);
    if (cast_boundary) {
        auto * cast = tester.MakeNode("Cast", "narrow", { output }, 1);
        cast->AddAttribute("to", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
        output = &cast->Output(0);
    }
    tester.AddOutputs(output);
    tester.CreateExecutor();
    const auto dtype = std::is_same_v<T, float> ? ::spacemit::core::dtype::kFloat32 : ::spacemit::core::dtype::kFloat16;
    std::vector<T> data(values.size());
    std::transform(values.begin(), values.end(), data.begin(), [](float value) { return static_cast<T>(value); });
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> feeds, outputs;
    feeds.emplace("input", ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(dtype, shape),
                                                                 data.data()));
    tester.Execute(feeds, outputs);
    auto * op = reinterpret_cast<::spacemit::operators::SpineOperator *>(logarithmic->GetOperatorHandle());
    EXPECT_NE(dynamic_cast<::spacemit::operators::SpineSoftmaxOperator *>(op), nullptr);
    if (!op) {
        return {};
    }
    EXPECT_NE(dynamic_cast<::spacemit::operators::SpineSoftmaxDispatch<false> *>(op->GetComputeDispatch()), nullptr);
    EXPECT_FALSE(op->IsStaticQuantized());
    EXPECT_EQ(op->GetInputTensor(0).tensor->tensor_info.dtype,
              cast_boundary ? ::spacemit::core::dtype::kFloat32 : dtype);
    EXPECT_EQ(op->GetOutputTensor(0).tensor->tensor_info.dtype,
              cast_boundary ? ::spacemit::core::dtype::kFloat32 : dtype);
    EXPECT_EQ(outputs.at(output->Name()).tensor_info.shape, shape);
    const auto *       actual = static_cast<const T *>(outputs.at(output->Name()).GetBufferRaw());
    std::vector<float> result(data.size());
    int64_t            reduction_axis = axis.value_or(version < 13 ? 1 : -1);
    if (reduction_axis < 0) {
        reduction_axis += shape.size();
    }
    const int64_t outer =
        std::accumulate(shape.begin(), shape.begin() + reduction_axis, int64_t{ 1 }, std::multiplies<int64_t>());
    const int64_t inner    = version < 13 ? 1 :
                                            std::accumulate(shape.begin() + reduction_axis + 1, shape.end(), int64_t{ 1 },
                                                            std::multiplies<int64_t>());
    const int64_t channels = static_cast<int64_t>(data.size()) / outer / inner;
    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t i = 0; i < inner; ++i) {
            double maximum = -std::numeric_limits<double>::infinity();
            for (int64_t c = 0; c < channels; ++c) {
                maximum = std::max(maximum, static_cast<double>(data[(o * channels + c) * inner + i]));
            }
            double sum = 0;
            for (int64_t c = 0; c < channels; ++c) {
                sum += std::exp(static_cast<double>(data[(o * channels + c) * inner + i]) - maximum);
            }
            for (int64_t c = 0; c < channels; ++c) {
                const auto index    = (o * channels + c) * inner + i;
                const T    expected = static_cast<T>(static_cast<double>(data[index]) - maximum - std::log(sum));
                result[index]       = static_cast<float>(actual[index]);
                EXPECT_TRUE(std::isfinite(result[index])) << index;
                EXPECT_NEAR(result[index], static_cast<float>(expected), (std::is_same_v<T, float> ? 2e-6f : 0.002f))
                    << "index=" << index << " version=" << version;
            }
        }
    }
    return result;
}

TEST(DefaultLogSoftmaxTest, FiniteGapsDoNotMaterializeUnderflowedProbabilities) {
    for (int threads : { 1, 4 }) {
        SCOPED_TRACE(threads);
        RunDefaultLogSoftmax<_spe_fp16_>({ 2, 3 }, { 0, -20, -40, -40, 0, -20 }, -1, 13, threads);
        RunDefaultLogSoftmax<float>({ 2, 3 }, { 0, -20, -40, -40, 0, -20 }, -1, 13, threads);
    }
}

TEST(DefaultLogSoftmaxTest, ColumnDistributionsKeepOuterSlicesAcrossWorkers) {
    const std::vector<float> values{
        0, -20, -40, 0,   -20, -40, -20, -40, 0,   -40, 0, -20, -40, 0,   -20, -20, -40, 0,
        0, -20, -40, -40, 0,   -20, 0,   -20, -40, -40, 0, -20, -20, -40, 0,   -40, -20, 0
    };
    RunDefaultLogSoftmax<_spe_fp16_>({ 2, 3, 6 }, values, -2, 13, 4);
    RunDefaultLogSoftmax<float>({ 2, 3, 6 }, values, -2, 13, 4);
}

TEST(DefaultLogSoftmaxTest, VersionedAxisDefaultsAndLegacyFlattenAreDistinct) {
    std::vector<float> values(24);
    std::iota(values.begin(), values.end(), -12.f);
    const auto legacy = RunDefaultLogSoftmax<float>({ 2, 3, 4 }, values, std::nullopt, 11, 4);
    const auto modern = RunDefaultLogSoftmax<float>({ 2, 3, 4 }, values, std::nullopt, 13, 4);
    const auto single = RunDefaultLogSoftmax<float>({ 2, 3, 4 }, values, 1, 13, 4);
    RunDefaultLogSoftmax<float>({ 2, 3, 4 }, values, -2, 11, 4);
    ASSERT_FALSE(legacy.empty());
    ASSERT_EQ(legacy.size(), modern.size());
    ASSERT_EQ(legacy.size(), single.size());
    EXPECT_GT(std::abs(legacy[0] - modern[0]), 1.f);
    EXPECT_GT(std::abs(legacy[0] - single[0]), 1.f);
}

TEST(DefaultLogSoftmaxTest, ExplicitCastBoundaryRetainsFloatComputation) {
    RunDefaultLogSoftmax<_spe_fp16_>({ 2, 3 }, { 0, -20, -40, -40, 0, -20 }, -1, 13, 4, true);
}

using SoftmaxParam = std::tuple<std::string, std::vector<int64_t>, int /*axis*/, int64_t /*threads*/>;

static std::vector<SoftmaxParam> GenerateSoftmaxTestCases() {
    std::vector<SoftmaxParam> cases;

    auto add = [&](const std::string & name, SpineDims shape, int axis, int64_t threads) {
        cases.emplace_back(name, std::move(shape), axis, threads);
    };

    // CASE0: axis = -1, shape = {B,4,200,200}
    add("Softmax_F32_CASE0_T1", { 1, 4, 200, 200 }, -1, 4);
    add("Softmax_F32_CASE0_T4", { 1, 4, 200, 200 }, -1, 4);
    add("Softmax_F32_B2CASE0_T1", { 2, 4, 200, 200 }, -1, 4);
    add("Softmax_F32_B2CASE0_T4", { 2, 4, 200, 200 }, -1, 4);
    add("Softmax_F32_B6CASE0_T4", { 6, 16, 30, 45 }, -1, 4);

    // CASE1: axis = 2, shape = {B,4,200,200}
    add("Softmax_F32_CASE1_T1", { 1, 4, 200, 200 }, 2, 1);
    add("Softmax_F32_CASE1_T4", { 1, 4, 200, 200 }, 2, 4);
    add("Softmax_F32_B2CASE1_T1", { 2, 4, 200, 200 }, 2, 1);
    add("Softmax_F32_B2CASE1_T4", { 2, 4, 200, 200 }, 2, 4);

    // CASE2: axis = 2, shape = {B,4,16,200}
    add("Softmax_F32_CASE2_T1", { 1, 4, 16, 200 }, 2, 1);
    add("Softmax_F32_CASE2_T4", { 1, 4, 16, 200 }, 2, 4);
    add("Softmax_F32_B2CASE2_T1", { 2, 4, 16, 200 }, 2, 1);
    add("Softmax_F32_B2CASE2_T4", { 2, 4, 16, 200 }, 2, 4);

    // LightGlue subnet softmax groups.
    add("Softmax_LIGHTGLUE_B2H4S512_AXIS_LAST_T4", { 2, 4, 512, 512 }, -1, 4);
    add("Softmax_LIGHTGLUE_LOG_ASSIGN_AXIS1_T4", { 1, 512, 512 }, 1, 4);
    add("Softmax_LIGHTGLUE_LOG_ASSIGN_AXIS2_T4", { 1, 512, 512 }, 2, 4);

    // Exercise the f16 NC 8-row path at a C+8 workspace alignment boundary.
    add("Softmax_NC_N8_C9_T1", { 8, 9 }, -1, 1);
    add("Softmax_NC_N32_C9_T4", { 32, 9 }, -1, 4);

    return cases;
}

static std::vector<SoftmaxParam> GenerateSoftmaxQuantizedTestCases(const std::string & prefix) {
    std::vector<SoftmaxParam> cases;

    auto add = [&](const std::string & suffix, SpineDims shape, int axis, int64_t threads) {
        cases.emplace_back(prefix + "_" + suffix, std::move(shape), axis, threads);
    };

    add("CASE0_T1", { 1, 4, 200, 200 }, -1, 1);
    add("CASE0_T4", { 1, 4, 200, 200 }, -1, 4);
    add("B2CASE1_T1", { 2, 4, 200, 200 }, 2, 1);
    add("B2CASE1_T4", { 2, 4, 200, 200 }, 2, 4);
    add("CASE2_T1", { 1, 4, 16, 200 }, 2, 1);
    add("CASE2_T4", { 1, 4, 16, 200 }, 2, 4);

    return cases;
}

static std::string GenerateSoftmaxTestCasesName(const ::testing::TestParamInfo<SoftmaxParam> & info) {
    return std::get<0>(info.param);
}

class SoftmaxTestSuiteF32 : public ::testing::TestWithParam<SoftmaxParam> {
  protected:
    void SetUp() override {
        const auto & name    = std::get<0>(GetParam());
        const auto & shape   = std::get<1>(GetParam());
        const int    axis    = std::get<2>(GetParam());
        const auto   threads = std::get<3>(GetParam());

        (void) name;

        SpineSoftmaxOpTester<float, QTypeEnum::FLOAT_ENUM> test(threads);
        test.SetAxis(axis);

        for (int i = 0; i < 10; i++) {
            test.GenerateRandomInput(shape);
            test.Run();
        }
    }
};

TEST_P(SoftmaxTestSuiteF32, _) {}

INSTANTIATE_TEST_SUITE_P(SoftmaxTest,
                         SoftmaxTestSuiteF32,
                         ::testing::ValuesIn(GenerateSoftmaxTestCases()),
                         GenerateSoftmaxTestCasesName);

class SoftmaxTestSuiteF16 : public ::testing::TestWithParam<SoftmaxParam> {
  protected:
    void SetUp() override {
        const auto & shape   = std::get<1>(GetParam());
        const int    axis    = std::get<2>(GetParam());
        const auto   threads = std::get<3>(GetParam());

        SpineSoftmaxOpTester<_spe_fp16_, QTypeEnum::FLOAT_ENUM> test(threads);
        test.SetAxis(axis);

        for (int i = 0; i < 10; i++) {
            test.GenerateRandomInput(shape);
            test.Run();
        }
    }
};

TEST_P(SoftmaxTestSuiteF16, _) {}

INSTANTIATE_TEST_SUITE_P(SoftmaxTestF16,
                         SoftmaxTestSuiteF16,
                         ::testing::ValuesIn(GenerateSoftmaxTestCases()),
                         GenerateSoftmaxTestCasesName);

class SoftmaxTestSuiteS8 : public ::testing::TestWithParam<SoftmaxParam> {
  protected:
    void SetUp() override {
        const auto & shape   = std::get<1>(GetParam());
        const int    axis    = std::get<2>(GetParam());
        const auto   threads = std::get<3>(GetParam());

        SpineSoftmaxOpTester<int8_t, QTypeEnum::QLINEAR_ENUM> test(threads);
        test.SetAxis(axis);
        test.SetOutputScaleAndZeroPoint(1.0f / 255.0f, static_cast<int8_t>(-128));

        for (int i = 0; i < 5; ++i) {
            test.GenerateRandomInput(shape, 1.0f / 32.0f, static_cast<int8_t>(0));
            test.Run();
        }
    }
};

TEST_P(SoftmaxTestSuiteS8, _) {}

INSTANTIATE_TEST_SUITE_P(SoftmaxQDQTestS8,
                         SoftmaxTestSuiteS8,
                         ::testing::ValuesIn(GenerateSoftmaxQuantizedTestCases("Softmax_S8")),
                         GenerateSoftmaxTestCasesName);

class SoftmaxTestSuiteU8 : public ::testing::TestWithParam<SoftmaxParam> {
  protected:
    void SetUp() override {
        const auto & shape   = std::get<1>(GetParam());
        const int    axis    = std::get<2>(GetParam());
        const auto   threads = std::get<3>(GetParam());

        SpineSoftmaxOpTester<uint8_t, QTypeEnum::QLINEAR_ENUM> test(threads);
        test.SetAxis(axis);
        test.SetOutputScaleAndZeroPoint(1.0f / 255.0f, static_cast<uint8_t>(0));

        for (int i = 0; i < 5; ++i) {
            test.GenerateRandomInput(shape, 1.0f / 32.0f, static_cast<uint8_t>(128));
            test.Run();
        }
    }
};

TEST_P(SoftmaxTestSuiteU8, _) {}

INSTANTIATE_TEST_SUITE_P(SoftmaxQDQTestU8,
                         SoftmaxTestSuiteU8,
                         ::testing::ValuesIn(GenerateSoftmaxQuantizedTestCases("Softmax_U8")),
                         GenerateSoftmaxTestCasesName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
