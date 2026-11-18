// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "siso_op_test.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace spacemit {
namespace test {

// ==================== Reduce Op Tester ====================

template <typename ActType, QTypeEnum QType> class SpineReduceOpTester : public SpineSISOOpTesterBase {
  public:
    SpineReduceOpTester(const std::string & op_type, int64_t threads = 1) : SpineSISOOpTesterBase(threads) {
        SpineSISOOpTesterBase::SetOpType(op_type);
        op_type_local_ = op_type;
    }

    void SetAxes(const std::vector<int> & axes) { axes_ = axes; }

    void SetKeepdims(int keepdims) { keepdims_ = keepdims; }

    void SetNodeAttributes(::spacemit::framework::SpineNode * node) override {
        if (!axes_.empty()) {
            node->AddAttribute("axes", axes_);
        }
        node->AddAttribute("keepdims", keepdims_);
    }

    void ComputeExpectedOutput(std::vector<int64_t> & Y_shape) override {
        const auto & in_shape = SpineSISOOpTesterBase::XTensor().shape_;
        int64_t      ndim     = static_cast<int64_t>(in_shape.size());

        // Normalize negative axes and sort
        std::vector<int64_t> format_axes;
        for (auto a : axes_) {
            format_axes.push_back(a < 0 ? a + ndim : a);
        }
        std::sort(format_axes.begin(), format_axes.end());

        // Compute expanded output shape (reduced dims become 1)
        std::vector<int64_t> out_shape_expand(in_shape);
        for (auto ax : format_axes) {
            out_shape_expand[ax] = 1;
        }

        if (keepdims_) {
            Y_shape = out_shape_expand;
        } else {
            Y_shape.clear();
            for (int64_t i = 0; i < ndim; ++i) {
                bool is_reduced = std::find(format_axes.begin(), format_axes.end(), i) != format_axes.end();
                if (!is_reduced) {
                    Y_shape.push_back(in_shape[i]);
                }
            }
            if (Y_shape.empty()) {
                Y_shape.push_back(1);
            }
        }

        int64_t output_numel = this->ShapeSize(Y_shape);
        if (SpineSISOOpTesterBase::Y_Ref_size_ < static_cast<size_t>(output_numel)) {
            SpineSISOOpTesterBase::Y_Ref_ =
                TestAllocator::MakeUniquePtr<ActType>(SpineSISOOpTesterBase::allocator_, output_numel);
            SpineSISOOpTesterBase::Y_Ref_size_ = output_numel;
        }

        // Build input strides
        std::vector<int64_t> in_strides(ndim);
        in_strides[ndim - 1] = 1;
        for (int64_t i = ndim - 2; i >= 0; --i) {
            in_strides[i] = in_strides[i + 1] * in_shape[i + 1];
        }

        // Build output strides (based on expanded shape)
        std::vector<int64_t> out_strides(ndim);
        out_strides[ndim - 1] = 1;
        for (int64_t i = ndim - 2; i >= 0; --i) {
            out_strides[i] = out_strides[i + 1] * out_shape_expand[i + 1];
        }

        int64_t total_input  = this->ShapeSize(in_shape);
        int64_t reduce_count = 1;
        for (auto ax : format_axes) {
            reduce_count *= in_shape[ax];
        }

        ActType * Ydata = SpineSISOOpTesterBase::Y_Ref_.get();

        if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
            ComputeExpectedOutputQLinear(Ydata, in_shape, format_axes, in_strides, out_strides, total_input,
                                         reduce_count, output_numel);
        } else {
            ComputeExpectedOutputFloat(Ydata, in_shape, format_axes, in_strides, out_strides, total_input, reduce_count,
                                       output_numel);
        }
    }

  private:
    std::string      op_type_local_;
    int              keepdims_{ 1 };
    std::vector<int> axes_;

    void ComputeExpectedOutputFloat(ActType *                    Ydata,
                                    const std::vector<int64_t> & in_shape,
                                    const std::vector<int64_t> & format_axes,
                                    const std::vector<int64_t> & in_strides,
                                    const std::vector<int64_t> & out_strides,
                                    int64_t                      total_input,
                                    int64_t                      reduce_count,
                                    int64_t                      output_numel) {
        int64_t         ndim  = static_cast<int64_t>(in_shape.size());
        const ActType * Xdata = SpineSISOOpTesterBase::XF_.data_.get();

        if (op_type_local_ == "ReduceMax") {
            for (int64_t i = 0; i < output_numel; ++i) {
                Ydata[i] = static_cast<ActType>(-std::numeric_limits<float>::infinity());
            }
        } else {
            for (int64_t i = 0; i < output_numel; ++i) {
                Ydata[i] = static_cast<ActType>(0.0f);
            }
        }

        for (int64_t idx = 0; idx < total_input; ++idx) {
            int64_t remaining  = idx;
            int64_t out_linear = 0;
            for (int64_t d = 0; d < ndim; ++d) {
                int64_t coord = remaining / in_strides[d];
                remaining %= in_strides[d];
                int64_t out_coord =
                    std::find(format_axes.begin(), format_axes.end(), d) != format_axes.end() ? 0 : coord;
                out_linear += out_coord * out_strides[d];
            }

            float x_val = static_cast<float>(Xdata[idx]);
            if (op_type_local_ == "ReduceMax") {
                float cur         = static_cast<float>(Ydata[out_linear]);
                Ydata[out_linear] = static_cast<ActType>(std::max(cur, x_val));
            } else {
                Ydata[out_linear] = static_cast<ActType>(static_cast<float>(Ydata[out_linear]) + x_val);
            }
        }

        if (op_type_local_ == "ReduceMean") {
            for (int64_t i = 0; i < output_numel; ++i) {
                Ydata[i] = static_cast<ActType>(static_cast<float>(Ydata[i]) / static_cast<float>(reduce_count));
            }
        }
    }

    void ComputeExpectedOutputQLinear(ActType *                    Ydata,
                                      const std::vector<int64_t> & in_shape,
                                      const std::vector<int64_t> & format_axes,
                                      const std::vector<int64_t> & in_strides,
                                      const std::vector<int64_t> & out_strides,
                                      int64_t                      total_input,
                                      int64_t                      reduce_count,
                                      int64_t                      output_numel) {
        int64_t         ndim  = static_cast<int64_t>(in_shape.size());
        const ActType * Xdata = SpineSISOOpTesterBase::X_.data_.get();

        // ReduceMax: EP operates directly in int8 domain (max is monotonic),
        // no dequant/requant needed.
        if (op_type_local_ == "ReduceMax") {
            for (int64_t i = 0; i < output_numel; ++i) {
                Ydata[i] = std::numeric_limits<ActType>::min();
            }
            for (int64_t idx = 0; idx < total_input; ++idx) {
                int64_t remaining  = idx;
                int64_t out_linear = 0;
                for (int64_t d = 0; d < ndim; ++d) {
                    int64_t coord = remaining / in_strides[d];
                    remaining %= in_strides[d];
                    int64_t out_coord =
                        std::find(format_axes.begin(), format_axes.end(), d) != format_axes.end() ? 0 : coord;
                    out_linear += out_coord * out_strides[d];
                }
                Ydata[out_linear] = std::max(Ydata[out_linear], Xdata[idx]);
            }
            return;
        }

        // ReduceMean/ReduceSum: dequantize -> (optional mean) -> requantize
        float   x_scale = (SpineSISOOpTesterBase::X_.scale_.get())[0];
        int32_t x_zp    = static_cast<int32_t>((SpineSISOOpTesterBase::X_.zero_point_.get())[0]);

        std::vector<float> float_output(output_numel, 0.0f);

        for (int64_t idx = 0; idx < total_input; ++idx) {
            int64_t remaining  = idx;
            int64_t out_linear = 0;
            for (int64_t d = 0; d < ndim; ++d) {
                int64_t coord = remaining / in_strides[d];
                remaining %= in_strides[d];
                int64_t out_coord =
                    std::find(format_axes.begin(), format_axes.end(), d) != format_axes.end() ? 0 : coord;
                out_linear += out_coord * out_strides[d];
            }
            float_output[out_linear] += (static_cast<int32_t>(Xdata[idx]) - x_zp) * x_scale;
        }

        if (op_type_local_ == "ReduceMean") {
            for (int64_t i = 0; i < output_numel; ++i) {
                float_output[i] /= static_cast<float>(reduce_count);
            }
        }

        // Requantize
        typename SpineOptester::template RequantizeValues<ActType> rq(SpineSISOOpTesterBase::output_zero_point_);
        float requantize_scale = 1.0f / SpineSISOOpTesterBase::output_scale_;
        for (int64_t i = 0; i < output_numel; ++i) {
            Ydata[i] = SpineSISOOpTesterBase::template RequantizeOutput<ActType>(float_output[i], requantize_scale, rq);
        }
    }
};

// ==================== Shape and Axes configurations ====================

static const std::vector<std::vector<int64_t>> & GetReduceShapes() {
    static const std::vector<std::vector<int64_t>> shapes = {
        { 1, 64,   14, 14 }, // 0
        { 1, 3072, 7,  7  }, // 1
        { 2, 128,  8,  8  }, // 2
        { 2, 64,   16, 16 }, // 3
        { 2, 256,  7,  7  }, // 4
        { 1, 4,    3,  3  }, // 5
    };
    return shapes;
}

static const std::vector<std::vector<int>> & GetReduceAxes() {
    static const std::vector<std::vector<int>> axes = {
        { 2 }, // 0
        { -1 }, // 1
        { -1, -2 }, // 2
        { 2, 3 }, // 3
    };
    return axes;
}

// ==================== QLinear Scale Configs ====================

struct ReduceS8ScaleConfig {
    float   input_scale;
    int32_t input_zero_point;
    float   output_scale;
    int32_t output_zero_point;
};

static const std::vector<ReduceS8ScaleConfig> & GetReduceS8ScaleConfigs() {
    static const std::vector<ReduceS8ScaleConfig> configs = {
        { 0.125f,     4,   0.25f,     54   }, // 0: default
        { 0.0130158f, -60, 0.019523f, -120 }, // 1: asymmetric
    };
    return configs;
}

// Param: (shape_idx, axes_idx, keepdims, scale_idx, threads)
// scale_idx unused for float (set to 0)
using ReduceTestParams = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>;

// ==================== Test case name generator ====================

static std::string GenerateReduceTestCasesName(const ::testing::TestParamInfo<ReduceTestParams> & info) {
    auto         si       = std::get<0>(info.param);
    auto         ai       = std::get<1>(info.param);
    auto         keepdims = std::get<2>(info.param);
    auto         T        = std::get<4>(info.param);
    const auto & shape    = GetReduceShapes()[si];
    const auto & axes     = GetReduceAxes()[ai];

    std::string shape_str = "S";
    for (size_t i = 0; i < shape.size(); ++i) {
        shape_str += std::to_string(shape[i]);
        if (i + 1 < shape.size()) {
            shape_str += "x";
        }
    }

    std::string axes_str = "A";
    for (size_t i = 0; i < axes.size(); ++i) {
        if (axes[i] < 0) {
            axes_str += "neg" + std::to_string(-axes[i]);
        } else {
            axes_str += std::to_string(axes[i]);
        }
        if (i + 1 < axes.size()) {
            axes_str += "_";
        }
    }

    return shape_str + "_" + axes_str + "_K" + std::to_string(keepdims) + "_T" + std::to_string(T);
}

// ==================== Tag types to select op ====================

struct ReduceMeanTag {
    static const char * OpType() { return "ReduceMean"; }
};

struct ReduceMaxTag {
    static const char * OpType() { return "ReduceMax"; }
};

struct ReduceSumTag {
    static const char * OpType() { return "ReduceSum"; }
};

// ==================== Test case generators ====================

// Float test cases: (shape_idx, axes_idx, keepdims, scale_idx=0, threads)
static std::vector<ReduceTestParams> GenerateReduceFCases() {
    std::vector<ReduceTestParams> test_cases;

    // Single axis, keepdims
    test_cases.push_back(std::make_tuple(0, 0, 1, 0, 1));
    test_cases.push_back(std::make_tuple(0, 1, 1, 0, 1));
    // Multi axes, keepdims
    test_cases.push_back(std::make_tuple(1, 2, 1, 0, 1));
    test_cases.push_back(std::make_tuple(1, 3, 1, 0, 1));
    // No keepdims
    test_cases.push_back(std::make_tuple(1, 2, 0, 0, 1));
    test_cases.push_back(std::make_tuple(2, 3, 0, 0, 1));
    test_cases.push_back(std::make_tuple(3, 1, 0, 0, 1));
    // Multi-thread
    test_cases.push_back(std::make_tuple(4, 3, 1, 0, 4));
    // Small shape
    test_cases.push_back(std::make_tuple(5, 1, 1, 0, 1));

    return test_cases;
}

// QLinear test cases: (shape_idx, axes_idx, keepdims, scale_idx, threads)
static std::vector<ReduceTestParams> GenerateReduceQCases() {
    std::vector<ReduceTestParams> test_cases;

    // scale_idx=0: default scale config
    test_cases.push_back(std::make_tuple(0, 0, 1, 0, 1));
    test_cases.push_back(std::make_tuple(0, 1, 1, 0, 1));
    test_cases.push_back(std::make_tuple(1, 2, 1, 0, 1));
    test_cases.push_back(std::make_tuple(1, 3, 1, 0, 1));
    test_cases.push_back(std::make_tuple(1, 2, 0, 0, 1));
    test_cases.push_back(std::make_tuple(2, 3, 0, 0, 1));
    // scale_idx=1: asymmetric scale config
    test_cases.push_back(std::make_tuple(3, 1, 0, 1, 1));
    test_cases.push_back(std::make_tuple(4, 3, 1, 1, 4));
    test_cases.push_back(std::make_tuple(5, 1, 1, 1, 1));

    return test_cases;
}

// ==================== Test Suites ====================

template <typename ActType, QTypeEnum qtype, typename OpTag>
class ReduceTestSuite : public ::testing::TestWithParam<ReduceTestParams> {
  protected:
    void SetUp() override {
        int64_t si, ai, keepdims, sc_idx, threads;
        std::tie(si, ai, keepdims, sc_idx, threads) = GetParam();

        const auto & shape = GetReduceShapes()[si];
        const auto & axes  = GetReduceAxes()[ai];

        SpineReduceOpTester<ActType, qtype> test(OpTag::OpType(), threads);
        test.SetAxes(axes);
        test.SetKeepdims(static_cast<int>(keepdims));

        if constexpr (qtype == QTypeEnum::FLOAT_ENUM) {
            for (int i = 0; i < 10; i++) {
                test.GenerateRandomInputF(shape);
                test.Run();
            }
        } else if constexpr (qtype == QTypeEnum::QLINEAR_ENUM) {
            const auto & sc = GetReduceS8ScaleConfigs()[sc_idx];
            test.SetOutputScaleAndZeroPoint(sc.output_scale, static_cast<ActType>(sc.output_zero_point));
            for (int i = 0; i < 10; i++) {
                test.GenerateRandomInput(shape, sc.input_scale, static_cast<ActType>(sc.input_zero_point));
                test.Run();
            }
        }
    }
};

// Float test suites
using REDUCE_FLOAT_MEAN_F32 = ReduceTestSuite<float, QTypeEnum::FLOAT_ENUM, ReduceMeanTag>;
using REDUCE_FLOAT_MEAN_F16 = ReduceTestSuite<_spe_fp16_, QTypeEnum::FLOAT_ENUM, ReduceMeanTag>;
using REDUCE_FLOAT_MAX_F32  = ReduceTestSuite<float, QTypeEnum::FLOAT_ENUM, ReduceMaxTag>;
using REDUCE_FLOAT_MAX_F16  = ReduceTestSuite<_spe_fp16_, QTypeEnum::FLOAT_ENUM, ReduceMaxTag>;
using REDUCE_FLOAT_SUM_F32  = ReduceTestSuite<float, QTypeEnum::FLOAT_ENUM, ReduceSumTag>;
using REDUCE_FLOAT_SUM_F16  = ReduceTestSuite<_spe_fp16_, QTypeEnum::FLOAT_ENUM, ReduceSumTag>;

// QLinear test suites
using QLINEAR_REDUCE_MEAN_S8 = ReduceTestSuite<int8_t, QTypeEnum::QLINEAR_ENUM, ReduceMeanTag>;
using QLINEAR_REDUCE_MAX_S8  = ReduceTestSuite<int8_t, QTypeEnum::QLINEAR_ENUM, ReduceMaxTag>;
using QLINEAR_REDUCE_SUM_S8  = ReduceTestSuite<int8_t, QTypeEnum::QLINEAR_ENUM, ReduceSumTag>;

TEST_P(REDUCE_FLOAT_MEAN_F32, _) {}

TEST_P(REDUCE_FLOAT_MEAN_F16, _) {}

TEST_P(REDUCE_FLOAT_MAX_F32, _) {}

TEST_P(REDUCE_FLOAT_MAX_F16, _) {}

TEST_P(REDUCE_FLOAT_SUM_F32, _) {}

TEST_P(REDUCE_FLOAT_SUM_F16, _) {}

TEST_P(QLINEAR_REDUCE_MEAN_S8, _) {}

TEST_P(QLINEAR_REDUCE_MAX_S8, _) {}

TEST_P(QLINEAR_REDUCE_SUM_S8, _) {}

INSTANTIATE_TEST_SUITE_P(ReduceTest,
                         REDUCE_FLOAT_MEAN_F32,
                         ::testing::ValuesIn(GenerateReduceFCases()),
                         GenerateReduceTestCasesName);

INSTANTIATE_TEST_SUITE_P(ReduceTest,
                         REDUCE_FLOAT_MEAN_F16,
                         ::testing::ValuesIn(GenerateReduceFCases()),
                         GenerateReduceTestCasesName);

INSTANTIATE_TEST_SUITE_P(ReduceTest,
                         REDUCE_FLOAT_MAX_F32,
                         ::testing::ValuesIn(GenerateReduceFCases()),
                         GenerateReduceTestCasesName);

INSTANTIATE_TEST_SUITE_P(ReduceTest,
                         REDUCE_FLOAT_MAX_F16,
                         ::testing::ValuesIn(GenerateReduceFCases()),
                         GenerateReduceTestCasesName);

INSTANTIATE_TEST_SUITE_P(ReduceTest,
                         REDUCE_FLOAT_SUM_F32,
                         ::testing::ValuesIn(GenerateReduceFCases()),
                         GenerateReduceTestCasesName);

INSTANTIATE_TEST_SUITE_P(ReduceTest,
                         REDUCE_FLOAT_SUM_F16,
                         ::testing::ValuesIn(GenerateReduceFCases()),
                         GenerateReduceTestCasesName);

INSTANTIATE_TEST_SUITE_P(ReduceTest,
                         QLINEAR_REDUCE_MEAN_S8,
                         ::testing::ValuesIn(GenerateReduceQCases()),
                         GenerateReduceTestCasesName);

INSTANTIATE_TEST_SUITE_P(ReduceTest,
                         QLINEAR_REDUCE_MAX_S8,
                         ::testing::ValuesIn(GenerateReduceQCases()),
                         GenerateReduceTestCasesName);

INSTANTIATE_TEST_SUITE_P(ReduceTest,
                         QLINEAR_REDUCE_SUM_S8,
                         ::testing::ValuesIn(GenerateReduceQCases()),
                         GenerateReduceTestCasesName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
