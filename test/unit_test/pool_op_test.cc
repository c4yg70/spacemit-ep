// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_pool.h"
#include "siso_op_test.h"
#include "spe_kernel_cxx.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace spacemit {
namespace test {

// ==================== Pool Op Enum ====================

enum class PoolOpType : int64_t {
    GlobalAveragePool = 0,
    AveragePool       = 1,
    MaxPool           = 2,
};

static const char * GetPoolOpName(PoolOpType op) {
    switch (op) {
        case PoolOpType::GlobalAveragePool:
            return "GlobalAveragePool";
        case PoolOpType::AveragePool:
            return "AveragePool";
        case PoolOpType::MaxPool:
            return "MaxPool";
        default:
            throw std::invalid_argument("Unknown pool op type");
    }
}

static const char * GetPoolOpShortName(PoolOpType op) {
    switch (op) {
        case PoolOpType::GlobalAveragePool:
            return "GAvgPool";
        case PoolOpType::AveragePool:
            return "AvgPool";
        case PoolOpType::MaxPool:
            return "MaxPool";
        default:
            return "Unknown";
    }
}

static bool IsGlobalPool(PoolOpType op) {
    return op == PoolOpType::GlobalAveragePool;
}

static bool IsAvgPool(PoolOpType op) {
    return op == PoolOpType::GlobalAveragePool || op == PoolOpType::AveragePool;
}

// ==================== Pool Op Tester ====================

template <typename ActType, QTypeEnum QType> class SpinePoolOpTester : public SpineSISOOpTesterBase {
  public:
    SpinePoolOpTester(PoolOpType pool_op, int threads = 1) : SpineSISOOpTesterBase(threads), pool_op_(pool_op) {
        SpineSISOOpTesterBase::SetOpType(GetPoolOpName(pool_op));
        if (IsAvgPool(pool_op)) {
            algorithm_ = ::spacemit::operators::SpinePoolAlgorithm::SpinePoolAvgEnum;
        } else {
            algorithm_ = ::spacemit::operators::SpinePoolAlgorithm::SpinePoolMaxEnum;
        }
        is_global_ = IsGlobalPool(pool_op);
    }

    void SetKernelShape(const std::vector<int> & kernel_shape) { kernel_shape_ = kernel_shape; }

    void SetPads(const std::vector<int> & pads) { pads_ = pads; }

    void SetStrides(const std::vector<int> & strides) { strides_ = strides; }

    void SetDilations(const std::vector<int> & dilations) { dilations_ = dilations; }

    void SetCountIncludePad(bool count_include_pad) { count_include_pad_ = count_include_pad; }

    void SetNodeAttributes(::spacemit::framework::SpineNode * node) override {
        if (!is_global_) {
            if (!pads_.empty()) {
                node->AddAttribute("pads", pads_);
            }
            if (!dilations_.empty()) {
                node->AddAttribute("dilations", dilations_);
            }
            if (!kernel_shape_.empty()) {
                node->AddAttribute("kernel_shape", kernel_shape_);
            }
            if (!strides_.empty()) {
                node->AddAttribute("strides", strides_);
            }
            if (algorithm_ == ::spacemit::operators::SpinePoolAlgorithm::SpinePoolAvgEnum) {
                node->AddAttribute("count_include_pad", count_include_pad_);
            }
        }
    }

    void ComputeExpectedOutput(std::vector<int64_t> & Y_shape) override;

  private:
    PoolOpType                                pool_op_;
    ::spacemit::operators::SpinePoolAlgorithm algorithm_{
        ::spacemit::operators::SpinePoolAlgorithm::SpinePoolNoneEnum
    };
    bool             is_global_{ false };
    std::vector<int> kernel_shape_;
    std::vector<int> pads_;
    std::vector<int> strides_;
    std::vector<int> dilations_;
    bool             count_include_pad_{ false };
};

// ==================== ComputeExpectedOutput implementation ====================

template <typename ActType, QTypeEnum QType>
void SpinePoolOpTester<ActType, QType>::ComputeExpectedOutput(std::vector<int64_t> & Y_shape) {
    const auto & x_shape = SpineSISOOpTesterBase::XTensor().shape_;

    std::vector<int64_t> kernel_shape_v;
    size_t               kernel_rank           = is_global_ ? x_shape.size() - 2 : kernel_shape_.size();
    int64_t              kernel_reduce_element = 1;

    if (is_global_) {
        for (size_t n = 0; n < kernel_rank; n++) {
            kernel_shape_v.push_back(x_shape[1 + n]);
            kernel_reduce_element *= kernel_shape_v.back();
        }
    } else {
        for (auto k : kernel_shape_) {
            kernel_shape_v.push_back(static_cast<int64_t>(k));
            kernel_reduce_element *= static_cast<int64_t>(k);
        }
    }

    const int64_t   batch_count    = x_shape[0];
    const int64_t   input_channels = x_shape[kernel_rank + 1];
    const int64_t * input_shape    = x_shape.data() + 1;
    const int64_t * kernel_shape   = kernel_shape_v.data();

    std::vector<int> pads(pads_);
    if (pads.empty()) {
        pads.resize(kernel_rank * 2, 0);
    }
    std::vector<int> dilations(dilations_);
    if (dilations.empty()) {
        dilations.resize(kernel_rank, 1);
    }
    std::vector<int> strides(strides_);
    if (strides.empty()) {
        strides.resize(kernel_rank, 1);
    }

    Y_shape.reserve(kernel_rank + 2);
    Y_shape.push_back(batch_count);

    int64_t input_reduce_numel  = 1;
    int64_t output_reduce_numel = 1;
    for (size_t n = 0; n < kernel_rank; n++) {
        input_reduce_numel *= input_shape[n];
        if (is_global_) {
            Y_shape.push_back(1);
        } else {
            Y_shape.push_back(
                ((input_shape[n] + pads[n] + pads[kernel_rank + n]) - (dilations[n] * (kernel_shape[n] - 1) + 1)) /
                    strides[n] +
                1);
        }
        output_reduce_numel *= Y_shape.back();
    }
    Y_shape.push_back(input_channels);

    const int64_t * output_shape       = Y_shape.data() + 1;
    const int64_t   output_shape_numel = this->ShapeSize(Y_shape);

    if (SpineSISOOpTesterBase::Y_Ref_size_ < static_cast<size_t>(output_shape_numel)) {
        SpineSISOOpTesterBase::Y_Ref_ =
            TestAllocator::MakeUniquePtr<ActType>(SpineSISOOpTesterBase::allocator_, output_shape_numel);
        SpineSISOOpTesterBase::Y_Ref_size_ = output_shape_numel;
    }

    int32_t X_zero_point = 0;
    float   x_scale      = 0.0f;
    if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
        X_zero_point = static_cast<int32_t>((SpineSISOOpTesterBase::X_.zero_point_.get())[0]);
        x_scale      = (SpineSISOOpTesterBase::X_.scale_.get())[0];
    }

    const ActType *                                            Xdata = SpineSISOOpTesterBase::XTensor().data_.get();
    ActType *                                                  Ydata = SpineSISOOpTesterBase::Y_Ref_.get();
    typename SpineOptester::template RequantizeValues<ActType> requantize_values(
        SpineSISOOpTesterBase::output_zero_point_);

    for (int64_t batch = 0; batch < batch_count;
         batch++, Xdata += input_reduce_numel * input_channels, Ydata += output_reduce_numel * input_channels) {
        auto * x_temp_data = Xdata;
        auto * y_temp_data = Ydata;

        for (int64_t ic = 0; ic < input_channels; ic++) {
            const ActType * input_image  = x_temp_data;
            ActType *       output_image = y_temp_data;

            if (is_global_) {
                float acc;
                if (algorithm_ == ::spacemit::operators::SpinePoolAlgorithm::SpinePoolMaxEnum) {
                    acc = -std::numeric_limits<float>::infinity();
                    for (int64_t i = 0; i < input_reduce_numel; i++) {
                        float val;
                        if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
                            val = (static_cast<int32_t>(input_image[i * input_channels]) - X_zero_point) * x_scale;
                        } else {
                            val = static_cast<float>(input_image[i * input_channels]);
                        }
                        acc = std::max(acc, val);
                    }
                } else {
                    acc = 0.0f;
                    for (int64_t i = 0; i < input_reduce_numel; i++) {
                        float val;
                        if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
                            val = (static_cast<int32_t>(input_image[i * input_channels]) - X_zero_point) * x_scale;
                        } else {
                            val = static_cast<float>(input_image[i * input_channels]);
                        }
                        acc += val;
                    }
                    acc /= static_cast<float>(kernel_reduce_element);
                }

                if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
                    float requantize_scale = 1.0f / SpineSISOOpTesterBase::output_scale_;
                    output_image[0] = SpineSISOOpTesterBase::template RequantizeOutput<ActType>(acc, requantize_scale,
                                                                                                requantize_values);
                } else {
                    output_image[0] = static_cast<ActType>(acc);
                }
            } else {
                // Local pool: iterate over output positions
                std::vector<int64_t> output_dims(kernel_rank, 0);
                int64_t              out_linear = 0;

                do {
                    // Compute kernel window and accumulate
                    float   acc   = (algorithm_ == ::spacemit::operators::SpinePoolAlgorithm::SpinePoolMaxEnum) ?
                                        -std::numeric_limits<float>::infinity() :
                                        0.0f;
                    int64_t count = 0;

                    std::vector<int64_t> kernel_dims(kernel_rank, 0);
                    do {
                        // Compute input position for this kernel element
                        bool    in_bounds = true;
                        int64_t in_linear = 0;
                        int64_t in_stride = 1;

                        for (int64_t d = static_cast<int64_t>(kernel_rank) - 1; d >= 0; d--) {
                            int64_t in_pos = output_dims[d] * strides[d] - pads[d] + kernel_dims[d] * dilations[d];
                            if (in_pos < 0 || in_pos >= input_shape[d]) {
                                in_bounds = false;
                                break;
                            }
                            in_linear += in_pos * in_stride;
                            in_stride *= input_shape[d];
                        }

                        if (in_bounds) {
                            float val;
                            if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
                                val = (static_cast<int32_t>(input_image[in_linear * input_channels]) - X_zero_point) *
                                      x_scale;
                            } else {
                                val = static_cast<float>(input_image[in_linear * input_channels]);
                            }
                            if (algorithm_ == ::spacemit::operators::SpinePoolAlgorithm::SpinePoolMaxEnum) {
                                acc = std::max(acc, val);
                            } else {
                                acc += val;
                            }
                            count++;
                        } else {
                            // MaxPool reduces only valid taps. Padding is not
                            // a real zero that may win an all-negative window.
                            if (count_include_pad_) {
                                count++;
                            }
                        }
                    } while (this->NextPosition(static_cast<int64_t>(kernel_rank), kernel_shape, kernel_dims.data()));

                    // Write output value
                    if (algorithm_ == ::spacemit::operators::SpinePoolAlgorithm::SpinePoolAvgEnum && count > 0) {
                        acc /= static_cast<float>(count);
                    }

                    if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
                        float requantize_scale = 1.0f / SpineSISOOpTesterBase::output_scale_;
                        output_image[out_linear * input_channels] =
                            SpineSISOOpTesterBase::template RequantizeOutput<ActType>(acc, requantize_scale,
                                                                                      requantize_values);
                    } else {
                        output_image[out_linear * input_channels] = static_cast<ActType>(acc);
                    }
                    out_linear++;
                } while (this->NextPosition(static_cast<int64_t>(kernel_rank), output_shape, output_dims.data()));
            }

            x_temp_data++;
            y_temp_data++;
        }
    }
}

// A nonzero zero point makes encoded real zero a plausible but incorrect
// padding value. Every real input is negative, so a border window must retain
// its negative maximum just like an interior window, for signed and unsigned.
template <typename T> void CheckQuantizedMaxPoolNegativePadding(T zero_point, T value) {
    SpinePoolOpTester<T, QTypeEnum::QLINEAR_ENUM> test(PoolOpType::MaxPool);
    test.SetKernelShape({ 3, 3 });
    test.SetStrides({ 1, 1 });
    test.SetPads({ 1, 1, 1, 1 });
    test.SetDilations({ 1, 1 });
    test.SetOutputScaleAndZeroPoint(0.125f, zero_point);
    test.GenerateRandomInput({ 1, 3, 3, 32 }, 0.125f, zero_point);
    std::fill_n(test.XTensor().data_.get(), 3 * 3 * 32, value);
    test.Run();
}

TEST(QuantizedMaxPoolPaddingTest, SignedNegativeWindowsIgnorePadding) {
    CheckQuantizedMaxPoolNegativePadding<int8_t>(3, -5);
}

TEST(QuantizedMaxPoolPaddingTest, UnsignedNegativeWindowsIgnorePadding) {
    CheckQuantizedMaxPoolNegativePadding<uint8_t>(9, 1);
}

// ==================== QLinear Scale Configs ====================

struct PoolS8ScaleConfig {
    float   input_scale;
    int32_t input_zero_point;
    float   output_scale;
    int32_t output_zero_point;
};

static const std::vector<PoolS8ScaleConfig> & GetPoolS8ScaleConfigs() {
    static const std::vector<PoolS8ScaleConfig> configs = {
        { 0.125f,     4,   0.25f,     54   }, // 0: default
        { 0.0130158f, -60, 0.019523f, -120 }, // 1: asymmetric
        { 0.5f,       0,   0.5f,      0    }, // 2: symmetric
        { 0.03125f,   10,  0.0625f,   20   }, // 3: small scale
    };
    return configs;
}

// ==================== Test Params ====================

// Param: (op, B, W, C, K, S, Pb, Pe, CIP, scale_idx, T)
using PoolTestParams =
    std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;

// ==================== Test case name generator ====================

static std::string GeneratePoolTestCasesName(const ::testing::TestParamInfo<PoolTestParams> & info) {
    auto op  = static_cast<PoolOpType>(std::get<0>(info.param));
    auto B   = std::get<1>(info.param);
    auto W   = std::get<2>(info.param);
    auto C   = std::get<3>(info.param);
    auto K   = std::get<4>(info.param);
    auto S   = std::get<5>(info.param);
    auto Pb  = std::get<6>(info.param);
    auto Pe  = std::get<7>(info.param);
    auto CIP = std::get<8>(info.param);
    auto T   = std::get<10>(info.param);

    std::string name = std::string(GetPoolOpShortName(op)) + "_B" + std::to_string(B) + "_W" + std::to_string(W) +
                       "_C" + std::to_string(C);

    if (!IsGlobalPool(op)) {
        name +=
            "_K" + std::to_string(K) + "_S" + std::to_string(S) + "_P" + std::to_string(Pb) + "_" + std::to_string(Pe);
        if (IsAvgPool(op)) {
            name += "_CIP" + std::to_string(CIP);
        }
    }

    name += "_T" + std::to_string(T);
    return name;
}

// ==================== Test case generators ====================

// Helper to make pool params
static PoolTestParams MakePoolParams(PoolOpType op,
                                     int64_t    B,
                                     int64_t    W,
                                     int64_t    C,
                                     int64_t    K,
                                     int64_t    S,
                                     int64_t    Pb,
                                     int64_t    Pe,
                                     int64_t    CIP,
                                     int64_t    scale_idx,
                                     int64_t    T) {
    return std::make_tuple(static_cast<int64_t>(op), B, W, C, K, S, Pb, Pe, CIP, scale_idx, T);
}

// Float Rank2 cases: (op, B, W, C, K, S, Pb, Pe, CIP, scale_idx=0, T)
static std::vector<PoolTestParams> GeneratePoolFCases() {
    std::vector<PoolTestParams> test_cases;

    // GlobalAveragePool
    test_cases.push_back(MakePoolParams(PoolOpType::GlobalAveragePool, 1, 7, 1024, 0, 0, 0, 0, 0, 0, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::GlobalAveragePool, 1, 14, 512, 0, 0, 0, 0, 0, 0, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::GlobalAveragePool, 2, 7, 2048, 0, 0, 0, 0, 0, 0, 4));

    // AveragePool
    test_cases.push_back(MakePoolParams(PoolOpType::AveragePool, 1, 112, 64, 3, 2, 1, 1, 0, 0, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::AveragePool, 1, 56, 256, 3, 2, 1, 1, 0, 0, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::AveragePool, 1, 28, 512, 2, 2, 0, 0, 0, 0, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::AveragePool, 2, 14, 1024, 3, 1, 1, 1, 0, 0, 4));

    // MaxPool
    test_cases.push_back(MakePoolParams(PoolOpType::MaxPool, 1, 112, 64, 3, 2, 1, 1, 0, 0, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::MaxPool, 1, 56, 256, 3, 2, 1, 1, 0, 0, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::MaxPool, 1, 28, 512, 2, 2, 0, 0, 0, 0, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::MaxPool, 2, 14, 1024, 3, 1, 1, 1, 0, 0, 4));

    return test_cases;
}

// Float Rank1 cases. Window pool is lifted to 2D (H=1) inside SpineWindowPoolDispatch.
static std::vector<PoolTestParams> GeneratePoolFCasesRank1() {
    std::vector<PoolTestParams> test_cases;

    test_cases.push_back(MakePoolParams(PoolOpType::GlobalAveragePool, 1, 128, 64, 0, 0, 0, 0, 0, 0, 1));

    // CAM++ cam_layer: global 1D avg over W=100, kernel not a multiple of kb=9.
    test_cases.push_back(MakePoolParams(PoolOpType::AveragePool, 1, 100, 128, 100, 100, 0, 0, 1, 0, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::AveragePool, 1, 100, 128, 100, 100, 0, 0, 1, 0, 4));
    test_cases.push_back(MakePoolParams(PoolOpType::AveragePool, 1, 8, 64, 8, 8, 0, 0, 0, 0, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::AveragePool, 1, 112, 64, 3, 2, 1, 1, 0, 0, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::MaxPool, 1, 112, 64, 3, 2, 1, 1, 0, 0, 1));

    return test_cases;
}

// QLinear Rank1 cases. Window pool is lifted to 2D (H=1) inside SpineWindowPoolDispatch.
static std::vector<PoolTestParams> GeneratePoolQCasesRank1() {
    std::vector<PoolTestParams> test_cases;

    test_cases.push_back(MakePoolParams(PoolOpType::GlobalAveragePool, 1, 128, 64, 0, 0, 0, 0, 0, 0, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::AveragePool, 1, 100, 128, 100, 100, 0, 0, 1, 0, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::MaxPool, 1, 28, 64, 2, 2, 0, 0, 0, 0, 1));

    return test_cases;
}

// Float Rank3 cases (only GlobalPool — window pool kernel is 2D-only)
static std::vector<PoolTestParams> GeneratePoolFCasesRank3() {
    std::vector<PoolTestParams> test_cases;

    test_cases.push_back(MakePoolParams(PoolOpType::GlobalAveragePool, 1, 8, 64, 0, 0, 0, 0, 0, 0, 1));

    return test_cases;
}

// QLinear Rank3 cases (only GlobalPool — window pool kernel is 2D-only)
static std::vector<PoolTestParams> GeneratePoolQCasesRank3() {
    std::vector<PoolTestParams> test_cases;

    test_cases.push_back(MakePoolParams(PoolOpType::GlobalAveragePool, 1, 8, 64, 0, 0, 0, 0, 0, 0, 1));

    return test_cases;
}

// QLinear Rank2 cases: (op, B, W, C, K, S, Pb, Pe, CIP, scale_idx, T)
static std::vector<PoolTestParams> GeneratePoolQCases() {
    std::vector<PoolTestParams> test_cases;

    // GlobalAveragePool
    test_cases.push_back(MakePoolParams(PoolOpType::GlobalAveragePool, 1, 7, 1024, 0, 0, 0, 0, 0, 0, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::GlobalAveragePool, 1, 14, 512, 0, 0, 0, 0, 0, 1, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::GlobalAveragePool, 2, 7, 2048, 0, 0, 0, 0, 0, 0, 4));

    // AveragePool
    test_cases.push_back(MakePoolParams(PoolOpType::AveragePool, 1, 112, 64, 3, 2, 1, 1, 0, 0, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::AveragePool, 1, 56, 256, 3, 2, 1, 1, 0, 1, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::AveragePool, 1, 28, 512, 2, 2, 0, 0, 0, 2, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::AveragePool, 2, 14, 1024, 3, 1, 1, 1, 0, 3, 4));

    // MaxPool
    test_cases.push_back(MakePoolParams(PoolOpType::MaxPool, 1, 112, 64, 3, 2, 1, 1, 0, 0, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::MaxPool, 1, 56, 256, 3, 2, 1, 1, 0, 1, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::MaxPool, 1, 28, 512, 2, 2, 0, 0, 0, 2, 1));
    test_cases.push_back(MakePoolParams(PoolOpType::MaxPool, 2, 14, 1024, 3, 1, 1, 1, 0, 3, 4));

    return test_cases;
}

// ==================== Test Suites ====================

template <typename ActType, QTypeEnum qtype, int rank>
class PoolTestSuite : public ::testing::TestWithParam<PoolTestParams> {
  protected:
    void SetUp() override {
        auto op        = static_cast<PoolOpType>(std::get<0>(GetParam()));
        auto B         = std::get<1>(GetParam());
        auto W         = std::get<2>(GetParam());
        auto C         = std::get<3>(GetParam());
        auto K         = std::get<4>(GetParam());
        auto S         = std::get<5>(GetParam());
        auto Pb        = std::get<6>(GetParam());
        auto Pe        = std::get<7>(GetParam());
        auto CIP       = std::get<8>(GetParam());
        auto scale_idx = std::get<9>(GetParam());
        auto T         = std::get<10>(GetParam());

        SpinePoolOpTester<ActType, qtype> test(op, static_cast<int>(T));

        // Build shape based on rank
        std::vector<int64_t> shape;
        if constexpr (rank == 1) {
            shape = { B, W, C };
        } else if constexpr (rank == 2) {
            shape = { B, W, W, C };
        } else if constexpr (rank == 3) {
            shape = { B, W, W, W, C };
        }

        if (!IsGlobalPool(op)) {
            if constexpr (rank == 1) {
                test.SetKernelShape({ static_cast<int>(K) });
                test.SetStrides({ static_cast<int>(S) });
                test.SetPads({ static_cast<int>(Pb), static_cast<int>(Pe) });
                test.SetDilations({ 1 });
            } else if constexpr (rank == 2) {
                test.SetKernelShape({ static_cast<int>(K), static_cast<int>(K) });
                test.SetStrides({ static_cast<int>(S), static_cast<int>(S) });
                test.SetPads(
                    { static_cast<int>(Pb), static_cast<int>(Pb), static_cast<int>(Pe), static_cast<int>(Pe) });
                test.SetDilations({ 1, 1 });
            } else if constexpr (rank == 3) {
                test.SetKernelShape({ static_cast<int>(K), static_cast<int>(K), static_cast<int>(K) });
                test.SetStrides({ static_cast<int>(S), static_cast<int>(S), static_cast<int>(S) });
                test.SetPads({ static_cast<int>(Pb), static_cast<int>(Pb), static_cast<int>(Pb), static_cast<int>(Pe),
                               static_cast<int>(Pe), static_cast<int>(Pe) });
                test.SetDilations({ 1, 1, 1 });
            }
            test.SetCountIncludePad(CIP != 0);
        }

        if constexpr (qtype == QTypeEnum::FLOAT_ENUM) {
            for (int i = 0; i < 10; i++) {
                test.GenerateRandomInputF(shape);
                test.Run();
            }
        } else if constexpr (qtype == QTypeEnum::QLINEAR_ENUM) {
            const auto & sc = GetPoolS8ScaleConfigs()[scale_idx];
            test.SetOutputScaleAndZeroPoint(sc.output_scale, static_cast<ActType>(sc.output_zero_point));
            for (int i = 0; i < 10; i++) {
                test.GenerateRandomInput(shape, sc.input_scale, static_cast<ActType>(sc.input_zero_point));
                test.Run();
            }
        }
    }
};

// ==================== Using Aliases ====================

// Float Rank2
using POOL_FLOAT_F32_Rank2 = PoolTestSuite<float, QTypeEnum::FLOAT_ENUM, 2>;
using POOL_FLOAT_F16_Rank2 = PoolTestSuite<_spe_fp16_, QTypeEnum::FLOAT_ENUM, 2>;

// Float Rank1
using POOL_FLOAT_F32_Rank1 = PoolTestSuite<float, QTypeEnum::FLOAT_ENUM, 1>;
using POOL_FLOAT_F16_Rank1 = PoolTestSuite<_spe_fp16_, QTypeEnum::FLOAT_ENUM, 1>;

// Float Rank3
using POOL_FLOAT_F32_Rank3 = PoolTestSuite<float, QTypeEnum::FLOAT_ENUM, 3>;
using POOL_FLOAT_F16_Rank3 = PoolTestSuite<_spe_fp16_, QTypeEnum::FLOAT_ENUM, 3>;

// QLinear Rank2
using POOL_QLINEAR_S8_Rank2 = PoolTestSuite<int8_t, QTypeEnum::QLINEAR_ENUM, 2>;

// QLinear Rank1
using POOL_QLINEAR_S8_Rank1 = PoolTestSuite<int8_t, QTypeEnum::QLINEAR_ENUM, 1>;

// QLinear Rank3
using POOL_QLINEAR_S8_Rank3 = PoolTestSuite<int8_t, QTypeEnum::QLINEAR_ENUM, 3>;

// ==================== TEST_P Declarations ====================

TEST_P(POOL_FLOAT_F32_Rank2, _) {}

TEST_P(POOL_FLOAT_F16_Rank2, _) {}

TEST_P(POOL_FLOAT_F32_Rank1, _) {}

TEST_P(POOL_FLOAT_F16_Rank1, _) {}

TEST_P(POOL_FLOAT_F32_Rank3, _) {}

TEST_P(POOL_FLOAT_F16_Rank3, _) {}

TEST_P(POOL_QLINEAR_S8_Rank2, _) {}

TEST_P(POOL_QLINEAR_S8_Rank1, _) {}

TEST_P(POOL_QLINEAR_S8_Rank3, _) {}

// ==================== Instantiations: Float Rank2 ====================

INSTANTIATE_TEST_SUITE_P(PoolTest,
                         POOL_FLOAT_F32_Rank2,
                         ::testing::ValuesIn(GeneratePoolFCases()),
                         GeneratePoolTestCasesName);

INSTANTIATE_TEST_SUITE_P(PoolTest,
                         POOL_FLOAT_F16_Rank2,
                         ::testing::ValuesIn(GeneratePoolFCases()),
                         GeneratePoolTestCasesName);

// ==================== Instantiations: Float Rank1 ====================

INSTANTIATE_TEST_SUITE_P(PoolTest,
                         POOL_FLOAT_F32_Rank1,
                         ::testing::ValuesIn(GeneratePoolFCasesRank1()),
                         GeneratePoolTestCasesName);

INSTANTIATE_TEST_SUITE_P(PoolTest,
                         POOL_FLOAT_F16_Rank1,
                         ::testing::ValuesIn(GeneratePoolFCasesRank1()),
                         GeneratePoolTestCasesName);

// ==================== Instantiations: Float Rank3 ====================

INSTANTIATE_TEST_SUITE_P(PoolTest,
                         POOL_FLOAT_F32_Rank3,
                         ::testing::ValuesIn(GeneratePoolFCasesRank3()),
                         GeneratePoolTestCasesName);

INSTANTIATE_TEST_SUITE_P(PoolTest,
                         POOL_FLOAT_F16_Rank3,
                         ::testing::ValuesIn(GeneratePoolFCasesRank3()),
                         GeneratePoolTestCasesName);

// ==================== Instantiations: QLinear Rank2 ====================

INSTANTIATE_TEST_SUITE_P(PoolTest,
                         POOL_QLINEAR_S8_Rank2,
                         ::testing::ValuesIn(GeneratePoolQCases()),
                         GeneratePoolTestCasesName);

// ==================== Instantiations: QLinear Rank1 ====================

INSTANTIATE_TEST_SUITE_P(PoolTest,
                         POOL_QLINEAR_S8_Rank1,
                         ::testing::ValuesIn(GeneratePoolQCasesRank1()),
                         GeneratePoolTestCasesName);

// ==================== Instantiations: QLinear Rank3 ====================

INSTANTIATE_TEST_SUITE_P(PoolTest,
                         POOL_QLINEAR_S8_Rank3,
                         ::testing::ValuesIn(GeneratePoolQCasesRank3()),
                         GeneratePoolTestCasesName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
