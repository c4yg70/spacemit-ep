// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "dense_op_test.h"
#include "test_ops.h"
#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <string_view>

namespace {
// Same semantics as ONNX Runtime's math::is_a_ge_zero_and_a_lt_b: the cast makes a negative `a`
// compare as a large unsigned value, so one comparison covers both bounds.
constexpr inline bool IsInBounds(int64_t a, int64_t b) {
    return static_cast<uint64_t>(a) < static_cast<uint64_t>(b);
}
}  // namespace

namespace onnxruntime {
namespace spacemit {
namespace test {

inline constexpr char kActivationNone[]  = "";
inline constexpr char kActivationSwish[] = "Swish";

template <typename ActType, typename FilterType, typename OutputType, QTypeEnum QType>
class SpineConvOpTester : public SpineDenseOpTesterBase {
  public:
    SpineConvOpTester(int threads = 1) : SpineDenseOpTesterBase(threads) {}

    void ComputeExpectedOutput(std::vector<int64_t> & Y_shape) final {
        SPINE_EXPECT(SpineDenseOpTesterBase::WTensor().shape_.size() > 2, "convolution weights require spatial axes");
        SPINE_EXPECT(SpineDenseOpTesterBase::XTensor().shape_.size() == SpineDenseOpTesterBase::WTensor().shape_.size(),
                     "convolution input and weight ranks must match");

        const size_t kernel_rank = SpineDenseOpTesterBase::WTensor().shape_.size() - 2;

        const int64_t batch_count     = SpineDenseOpTesterBase::XTensor().shape_[0];
        const int64_t input_channels  = SpineDenseOpTesterBase::XTensor().shape_[kernel_rank + 1];
        const int64_t output_channels = SpineDenseOpTesterBase::WTensor().shape_[0];
        const int64_t group_count     = std::max<int64_t>(SpineDenseOpTesterBase::groups_, 1LL);

        const int64_t group_input_channels  = SpineDenseOpTesterBase::WTensor().shape_[1];
        const int64_t group_output_channels = output_channels / group_count;

        SPINE_EXPECT(input_channels == group_input_channels * group_count,
                     "convolution input channels must match groups");
        SPINE_EXPECT(output_channels == group_output_channels * group_count,
                     "convolution output channels must match groups");

        const int64_t * input_shape  = SpineDenseOpTesterBase::XTensor().shape_.data() + 1;
        const int64_t * kernel_shape = SpineDenseOpTesterBase::WTensor().shape_.data() + 2;

        std::vector<int> pads(SpineDenseOpTesterBase::pads_);
        if (pads.empty()) {
            pads.resize(kernel_rank * 2, 0);
        }
        std::vector<int> dilations(SpineDenseOpTesterBase::dilations_);
        if (dilations.empty()) {
            dilations.resize(kernel_rank, 1);
        }
        std::vector<int> strides(SpineDenseOpTesterBase::strides_);
        if (strides.empty()) {
            strides.resize(kernel_rank, 1);
        }

        // Compute the expected shape of the output.
        Y_shape.reserve(kernel_rank + 2);
        Y_shape.push_back(batch_count);
        for (size_t n = 0; n < kernel_rank; n++) {
            Y_shape.push_back(
                ((input_shape[n] + pads[n] + pads[kernel_rank + n]) - (dilations[n] * (kernel_shape[n] - 1) + 1)) /
                    strides[n] +
                1);
        }
        Y_shape.push_back(output_channels);

        const int64_t * output_shape = Y_shape.data() + 1;

        const int64_t output_shape_numel = SpineOptester::ShapeSize(Y_shape);
        if (SpineDenseOpTesterBase::Y_Ref_size_ < output_shape_numel) {
            SpineDenseOpTesterBase::Y_Ref_ =
                TestAllocator::MakeUniquePtr<OutputType>(SpineDenseOpTesterBase::allocator_, output_shape_numel);
            SpineDenseOpTesterBase::Y_Ref_size_ = output_shape_numel;
        }

        const int64_t input_image_size =
            std::accumulate(input_shape, input_shape + kernel_rank, 1LL, std::multiplies<int64_t>());
        const int64_t output_image_size =
            std::accumulate(output_shape, output_shape + kernel_rank, 1LL, std::multiplies<int64_t>());
        const int64_t kernel_size =
            std::accumulate(kernel_shape, kernel_shape + kernel_rank, 1LL, std::multiplies<int64_t>());

        const int32_t X_zero_point = SpineDenseOpTesterBase::GetZeropoint(SpineDenseOpTesterBase::XTensor(), 0);

        const ActType *    Xdata_base = SpineDenseOpTesterBase::XTensor().data_.get();
        OutputType *       Ydata_base = SpineDenseOpTesterBase::Y_Ref_.get();
        const FilterType * Wdata_base = SpineDenseOpTesterBase::WTensor().data_.get();

        SpineOptester::RequantizeValues<ActType> requantize_values(SpineDenseOpTesterBase::output_zero_point_);

        const int64_t X_batch_stride = input_channels * input_image_size;
        const int64_t Y_batch_stride = output_channels * output_image_size;
        const int64_t W_group_stride = group_output_channels * group_input_channels * kernel_size;
        const bool    fuse_swish     = SpineDenseOpTesterBase::activation_type_ == "Swish";

        for (int64_t batch = 0; batch < batch_count; batch++) {
            const ActType * Xdata_batch = Xdata_base + batch * X_batch_stride;
            OutputType *    Ydata_batch = Ydata_base + batch * Y_batch_stride;

            for (int64_t group = 0; group < group_count; group++) {
                const FilterType * Wdata_group = Wdata_base + group * W_group_stride;

                const int64_t group_input_offset  = group * group_input_channels;
                const int64_t group_output_offset = group * group_output_channels;

                for (int64_t oc = 0; oc < group_output_channels; oc++) {
                    int64_t channel_index = group_output_offset + oc;
                    float   requant_bias =
                        SpineDenseOpTesterBase::BTensor().data_ == nullptr ?
                              0.0f :
                              static_cast<float>(SpineDenseOpTesterBase::BTensor().data_.get()[channel_index]);
                    requant_bias = requant_bias / SpineDenseOpTesterBase::output_scale_;

                    float weight_scale =
                        SpineDenseOpTesterBase::GetScale(SpineDenseOpTesterBase::WTensor(), channel_index);
                    float requantize_scale = SpineDenseOpTesterBase::GetScale(SpineDenseOpTesterBase::XTensor(), 0) *
                                             weight_scale / SpineDenseOpTesterBase::output_scale_;

                    const int32_t W_zero_point =
                        SpineDenseOpTesterBase::GetZeropoint(SpineDenseOpTesterBase::WTensor(), channel_index);

                    std::vector<int64_t> d_output(kernel_rank, 0);
                    std::vector<int64_t> d_kernel(kernel_rank, 0);

                    do {
                        if constexpr (QType == QTypeEnum::FLOAT_ENUM) {
                            float              sum         = 0.0f;
                            const ActType *    input_image = Xdata_batch + group_input_offset;
                            const FilterType * weight_row  = Wdata_group + oc * group_input_channels * kernel_size;

                            for (int64_t ic = 0; ic < group_input_channels; ic++) {
                                const FilterType * weight_data = weight_row + ic * kernel_size;
                                do {
                                    int64_t input_offset = 0;
                                    bool    is_padding   = false;
                                    for (size_t axis = 0; axis < kernel_rank; ++axis) {
                                        int64_t input_dim = d_kernel[axis] * dilations[axis] +
                                                            d_output[axis] * strides[axis] - pads[axis];
                                        is_padding |= !IsInBounds(input_dim, input_shape[axis]);
                                        input_offset *= input_shape[axis];
                                        input_offset += input_dim;
                                    }

                                    if (!is_padding) {
                                        float x_val = static_cast<float>(input_image[input_offset * input_channels]);
                                        float w_val = static_cast<float>(*weight_data);
                                        sum += x_val * w_val;
                                    }
                                    weight_data++;
                                } while (
                                    SpineDenseOpTesterBase::NextPosition(kernel_rank, kernel_shape, d_kernel.data()));
                                input_image++;
                            }

                            int64_t output_offset = 0;
                            for (size_t axis = 0; axis < kernel_rank; ++axis) {
                                output_offset *= output_shape[axis];
                                output_offset += d_output[axis];
                            }

                            float y = sum + requant_bias;
                            if (fuse_swish) {
                                y = y / (1.0f + std::exp(-y));
                            }

                            Ydata_batch[output_offset * output_channels + channel_index] = static_cast<OutputType>(y);
                        } else {
                            int32_t            sum         = 0;
                            const ActType *    input_image = Xdata_batch + group_input_offset;
                            const FilterType * weight_row  = Wdata_group + oc * group_input_channels * kernel_size;

                            for (int64_t ic = 0; ic < group_input_channels; ic++) {
                                const FilterType * weight_data = weight_row + ic * kernel_size;
                                do {
                                    int64_t input_offset = 0;
                                    bool    is_padding   = false;
                                    for (size_t axis = 0; axis < kernel_rank; ++axis) {
                                        int64_t input_dim = d_kernel[axis] * dilations[axis] +
                                                            d_output[axis] * strides[axis] - pads[axis];
                                        is_padding |= !IsInBounds(input_dim, input_shape[axis]);
                                        input_offset *= input_shape[axis];
                                        input_offset += input_dim;
                                    }

                                    int32_t w_value = static_cast<int32_t>(*weight_data++) - W_zero_point;
                                    if (!is_padding) {
                                        int32_t x_value =
                                            static_cast<int32_t>(input_image[input_offset * input_channels]) -
                                            X_zero_point;
                                        sum += x_value * w_value;
                                    }
                                } while (
                                    SpineDenseOpTesterBase::NextPosition(kernel_rank, kernel_shape, d_kernel.data()));
                                input_image++;
                            }

                            int64_t output_offset = 0;
                            for (size_t axis = 0; axis < kernel_rank; ++axis) {
                                output_offset *= output_shape[axis];
                                output_offset += d_output[axis];
                            }

                            if constexpr (QType == QTypeEnum::DYNAMIC_QLINEAR_ENUM) {
                                Ydata_batch[output_offset * output_channels + channel_index] =
                                    OutputType{ sum * requantize_scale + requant_bias };
                            } else {
                                auto output_ref_data = OutputType{};
                                if (fuse_swish) {
                                    const float conv_scaled = sum * requantize_scale + requant_bias;
                                    const float conv_real   = conv_scaled * SpineDenseOpTesterBase::output_scale_;
                                    const float swish_real  = conv_real / (1.0f + std::exp(-conv_real));
                                    output_ref_data         = SpineOptester::RequantizeOutput<ActType>(
                                        swish_real, 1.0f / SpineDenseOpTesterBase::output_scale_, requantize_values);
                                } else {
                                    output_ref_data = SpineOptester::RequantizeOutput<ActType>(
                                        sum, requant_bias, requantize_scale, requantize_values);
                                }
                                Ydata_batch[output_offset * output_channels + channel_index] = output_ref_data;
                            }
                        }
                    } while (SpineDenseOpTesterBase::NextPosition(kernel_rank, output_shape, d_output.data()));
                }
            }
        }
    }
};

template <typename in_type, typename out_type, QTypeEnum qtype, bool with_bias, const char * activation, int rank>
class ConvTestSuite
    : public ::testing::TestWithParam<
          std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t B, IC, OC, H, W, K, T, G, S, P;
        std::tie(B, IC, OC, H, W, K, T, G, S, P) = GetParam();

        SpineConvOpTester<in_type, in_type, out_type, qtype> test(T);
        test.SetOpType("Conv");
        if (!std::string_view(activation).empty()) {
            test.SetActivationType(activation);
        }
        test.SetGroups(G);

        if constexpr (rank == 1) {
            test.SetKernelShape({ K });
            test.SetStrides({ S });
            test.SetPads(P ? std::vector<int>{ (K - 1) / 2, (K - 1) / 2 } : std::vector<int>{ 0, 0 });
            test.SetDilations({ 1 });
        } else if constexpr (rank == 2) {
            test.SetKernelShape({ K, K });
            test.SetStrides({ S, S });
            test.SetPads(P ? std::vector<int>{ (K - 1) / 2, (K - 1) / 2, (K - 1) / 2, (K - 1) / 2 } :
                             std::vector<int>{ 0, 0, 0, 0 });
            test.SetDilations({ 1, 1 });
        } else if constexpr (rank == 3) {
            test.SetKernelShape({ K, K, K });
            test.SetStrides({ S, S, S });
            test.SetPads(
                P ? std::vector<int>{ (K - 1) / 2, (K - 1) / 2, (K - 1) / 2, (K - 1) / 2, (K - 1) / 2, (K - 1) / 2 } :
                    std::vector<int>{ 0, 0, 0, 0, 0, 0 });
            test.SetDilations({ 1, 1, 1 });
        }

        if constexpr (qtype == QTypeEnum::FLOAT_ENUM) {
            if constexpr (with_bias) {
                test.GenerateRandomBiasF({ OC });
            }
            if constexpr (rank == 1) {
                test.GenerateRandomWeightsF({ OC, IC / G, K });
            } else if constexpr (rank == 2) {
                test.GenerateRandomWeightsF({ OC, IC / G, K, K });
            } else {
                test.GenerateRandomWeightsF({ OC, IC / G, K, K, K });
            }

            for (int i = 0; i < 5; i++) {
                if constexpr (rank == 1) {
                    test.GenerateRandomInputF({ B, W, IC });
                } else if constexpr (rank == 2) {
                    test.GenerateRandomInputF({ B, H, W, IC });
                } else {
                    test.GenerateRandomInputF({ B, W, W, W, IC });
                }
                test.Run();
            }
        } else if constexpr (qtype == QTypeEnum::QLINEAR_ENUM) {
            if constexpr (with_bias) {
                test.GenerateRandomBias({ OC });
            }

            float input_scale  = 0.125f;
            float weight_scale = 0.0625f;
            float output_scale = 0.125f;

            input_scale  = input_scale + 0.01f * input_scale * (IC % 10 - 5);
            weight_scale = weight_scale + 0.01f * weight_scale * (OC % 10 - 5);
            output_scale = output_scale + 0.01f * output_scale * ((IC * OC) % 10 - 5);

            test.SetInputScaleAndZeroPoint(input_scale, 12);
            test.SetWeightScaleAndZeroPoint(weight_scale, 0, OC);
            test.SetOutputScaleAndZeroPoint(output_scale, 54);

            if constexpr (rank == 1) {
                test.GenerateRandomWeights({ OC, IC / G, K });
            } else if constexpr (rank == 2) {
                test.GenerateRandomWeights({ OC, IC / G, K, K });
            } else {
                test.GenerateRandomWeights({ OC, IC / G, K, K, K });
            }

            for (int i = 0; i < 5; i++) {
                if constexpr (rank == 1) {
                    test.GenerateRandomInput({ B, W, IC });
                } else if constexpr (rank == 2) {
                    test.GenerateRandomInput({ B, H, W, IC });
                } else {
                    test.GenerateRandomInput({ B, W, W, W, IC });
                }
                test.Run();
            }
        } else if constexpr (qtype == QTypeEnum::DYNAMIC_QLINEAR_ENUM) {
            if constexpr (with_bias) {
                test.GenerateRandomBias({ OC });
            }

            float input_scale  = 0.125f;
            float weight_scale = 0.0625f;

            input_scale  = input_scale + 0.01f * input_scale * (IC % 10 - 5);
            weight_scale = weight_scale + 0.01f * weight_scale * (OC % 10 - 5);

            test.SetWeightScaleAndZeroPoint(weight_scale, 0, OC);

            if constexpr (rank == 1) {
                test.GenerateRandomWeights({ OC, IC / G, K });
            } else if constexpr (rank == 2) {
                test.GenerateRandomWeights({ OC, IC / G, K, K });
            } else {
                test.GenerateRandomWeights({ OC, IC / G, K, K, K });
            }

            for (int i = 0; i < 5; i++) {
                test.SetInputScaleAndZeroPoint(input_scale + 0.0025f * (i % 2), 12 + 3 * (i % 2));
                if constexpr (rank == 1) {
                    test.GenerateRandomInput({ B, W, IC });
                } else if constexpr (rank == 2) {
                    test.GenerateRandomInput({ B, H, W, IC });
                } else {
                    test.GenerateRandomInput({ B, W, W, W, IC });
                }
                test.Run();
            }
        } else {
            GTEST_SKIP();
        }
    }
};

// B, IC, OC, H, W, K, T, G, S, P
using ConvTestParams =
    std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;

std::vector<ConvTestParams> GenerateConvTestCasesRank1() {
    std::vector<ConvTestParams> test_cases;
    // basic: small/medium channels, various kernels, strides, padding
    test_cases.push_back(std::make_tuple(1, 11, 11, 11, 11, 1, 1, 1, 1, 0));
    test_cases.push_back(std::make_tuple(1, 11, 11, 11, 11, 1, 1, 1, 1, 1));  // padding=same (K=1 trivial)
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 31, 3, 1, 1, 1, 0));
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 31, 3, 1, 1, 1, 1));
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 31, 3, 1, 1, 2, 1));  // stride=2
    test_cases.push_back(std::make_tuple(1, 32, 64, 31, 31, 5, 1, 1, 1, 1));
    test_cases.push_back(std::make_tuple(1, 32, 64, 31, 31, 5, 1, 1, 2, 1));  // stride=2, K=5
    test_cases.push_back(std::make_tuple(1, 63, 63, 11, 11, 3, 1, 1, 1, 0));
    test_cases.push_back(std::make_tuple(1, 63, 63, 11, 11, 3, 1, 1, 1, 1));
    // batch > 1
    test_cases.push_back(std::make_tuple(2, 32, 32, 31, 31, 3, 1, 1, 1, 1));
    test_cases.push_back(std::make_tuple(2, 11, 63, 11, 11, 5, 1, 1, 1, 1));
    // multi-thread
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 31, 3, 4, 1, 1, 1));
    test_cases.push_back(std::make_tuple(2, 63, 63, 31, 31, 5, 4, 1, 2, 1));
    // direct conv1d dynamic quant kernel targets: 1x3/1x7/1x11, s1, d1
    test_cases.push_back(std::make_tuple(1, 64, 64, 31, 31, 3, 4, 1, 1, 1));
    test_cases.push_back(std::make_tuple(1, 64, 64, 31, 31, 7, 4, 1, 1, 1));
    test_cases.push_back(std::make_tuple(1, 64, 64, 31, 31, 11, 4, 1, 1, 1));
    // depthwise (G=OC=IC)
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 31, 3, 1, 32, 1, 1));
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 31, 5, 1, 32, 2, 1));
    test_cases.push_back(std::make_tuple(2, 11, 11, 11, 11, 3, 4, 11, 1, 1));
    test_cases.push_back(std::make_tuple(1, 192, 192, 31, 31, 16, 4, 192, 1, 0));
    test_cases.push_back(std::make_tuple(1, 192, 192, 16, 16, 31, 4, 192, 1, 15));
    // grouped conv (G>1 but not depthwise)
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 31, 3, 1, 4, 1, 1));  // G=4
    test_cases.push_back(std::make_tuple(1, 63, 63, 11, 11, 3, 1, 7, 1, 0));  // G=7 (63/7=9)
    // no padding, various
    test_cases.push_back(std::make_tuple(1, 11, 32, 31, 31, 5, 1, 1, 1, 0));
    test_cases.push_back(std::make_tuple(2, 32, 11, 11, 11, 3, 4, 1, 2, 0));
    // large kernel
    test_cases.push_back(std::make_tuple(1, 31, 31, 16, 16, 7, 1, 1, 1, 1));
    test_cases.push_back(std::make_tuple(1, 31, 31, 16, 16, 11, 1, 1, 1, 1));
    test_cases.push_back(std::make_tuple(4, 31, 31, 15, 15, 7, 1, 1, 1, 1));
    test_cases.push_back(std::make_tuple(4, 31, 31, 15, 15, 11, 1, 1, 1, 1));
    // large kernel depthwise
    test_cases.push_back(std::make_tuple(1, 31, 31, 16, 16, 7, 1, 31, 1, 1));
    test_cases.push_back(std::make_tuple(1, 31, 31, 16, 16, 11, 1, 31, 1, 1));
    test_cases.push_back(std::make_tuple(4, 31, 31, 15, 15, 7, 1, 31, 1, 1));
    test_cases.push_back(std::make_tuple(4, 31, 31, 15, 15, 11, 1, 31, 1, 1));
    return test_cases;
}

std::vector<ConvTestParams> GenerateConvTestCasesRank2() {
    std::vector<ConvTestParams> test_cases;
    // basic: K=1
    test_cases.push_back(std::make_tuple(1, 11, 11, 11, 11, 1, 1, 1, 1, 0));
    test_cases.push_back(std::make_tuple(1, 32, 64, 31, 31, 1, 1, 1, 1, 0));
    test_cases.push_back(std::make_tuple(1, 16, 48, 120, 160, 1, 1, 1, 1, 0));
    test_cases.push_back(std::make_tuple(1, 16, 1, 120, 143, 1, 1, 1, 1, 0));
    test_cases.push_back(std::make_tuple(1, 16, 1, 120, 143, 1, 4, 1, 1, 0));
    // K=3 various channels
    test_cases.push_back(std::make_tuple(1, 11, 11, 11, 11, 3, 1, 1, 1, 0));
    test_cases.push_back(std::make_tuple(1, 11, 11, 11, 11, 3, 1, 1, 1, 1));
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 31, 3, 1, 1, 1, 1));
    test_cases.push_back(std::make_tuple(1, 32, 64, 31, 31, 3, 1, 1, 1, 1));
    test_cases.push_back(std::make_tuple(1, 63, 63, 11, 11, 3, 1, 1, 1, 0));
    test_cases.push_back(std::make_tuple(1, 63, 63, 11, 11, 3, 1, 1, 1, 1));
    test_cases.push_back(std::make_tuple(1, 16, 16, 160, 160, 3, 4, 1, 1, 1));
    test_cases.push_back(std::make_tuple(1, 192, 256, 16, 16, 3, 1, 1, 1, 1));
    // K=5
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 31, 5, 1, 1, 1, 1));
    test_cases.push_back(std::make_tuple(1, 32, 64, 11, 11, 5, 1, 1, 1, 0));
    // stride=2
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 31, 3, 1, 1, 2, 1));
    test_cases.push_back(std::make_tuple(1, 32, 64, 31, 31, 5, 1, 1, 2, 1));
    test_cases.push_back(std::make_tuple(1, 63, 63, 31, 31, 3, 1, 1, 2, 0));
    // batch > 1
    test_cases.push_back(std::make_tuple(2, 32, 32, 31, 31, 3, 1, 1, 1, 1));
    test_cases.push_back(std::make_tuple(2, 11, 63, 11, 11, 5, 1, 1, 1, 1));
    test_cases.push_back(std::make_tuple(2, 63, 32, 31, 31, 3, 1, 1, 2, 1));
    // multi-thread
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 31, 3, 4, 1, 1, 1));
    test_cases.push_back(std::make_tuple(2, 63, 63, 31, 31, 5, 4, 1, 2, 1));
    // depthwise
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 31, 3, 1, 32, 1, 1));
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 31, 5, 1, 32, 2, 1));
    test_cases.push_back(std::make_tuple(2, 11, 11, 11, 11, 3, 4, 11, 1, 1));
    // grouped conv
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 31, 3, 1, 4, 1, 1));
    test_cases.push_back(std::make_tuple(1, 63, 63, 11, 11, 3, 1, 7, 1, 0));
    // large kernel
    test_cases.push_back(std::make_tuple(1, 31, 31, 16, 16, 7, 1, 1, 1, 1));
    test_cases.push_back(std::make_tuple(1, 31, 31, 16, 16, 11, 1, 1, 1, 1));
    test_cases.push_back(std::make_tuple(4, 31, 31, 15, 15, 7, 1, 1, 1, 1));
    test_cases.push_back(std::make_tuple(4, 31, 31, 15, 15, 11, 1, 1, 1, 1));
    // large kernel depthwise
    test_cases.push_back(std::make_tuple(1, 31, 31, 16, 16, 7, 1, 31, 1, 1));
    test_cases.push_back(std::make_tuple(1, 31, 31, 16, 16, 11, 1, 31, 1, 1));
    test_cases.push_back(std::make_tuple(4, 31, 31, 15, 15, 7, 1, 31, 1, 1));
    return test_cases;
}

std::vector<ConvTestParams> GenerateConvTestCasesRank3() {
    std::vector<ConvTestParams> test_cases;
    // K=1 basic
    test_cases.push_back(std::make_tuple(1, 11, 11, 11, 11, 1, 1, 1, 1, 0));
    // K=3 with/without padding
    test_cases.push_back(std::make_tuple(1, 32, 32, 11, 11, 3, 1, 1, 1, 1));
    test_cases.push_back(std::make_tuple(1, 32, 32, 11, 11, 3, 1, 1, 1, 0));
    // depthwise K=3
    test_cases.push_back(std::make_tuple(1, 32, 32, 11, 11, 3, 1, 32, 1, 1));
    return test_cases;
}

std::vector<ConvTestParams> GenerateConvActivationTestCasesRank1() {
    std::vector<ConvTestParams> test_cases;
    // basic: small/medium channels, various kernels, strides, padding
    test_cases.push_back(std::make_tuple(1, 11, 11, 11, 11, 1, 1, 1, 1, 0));
    return test_cases;
}

struct ModelConvRank1TestParams {
    int64_t B;
    int64_t IC;
    int64_t OC;
    int64_t model_W;
    int64_t test_W;
    int64_t K;
    int64_t T;
    int64_t G;
    int64_t S;
    int64_t P;
    int64_t D;
};

struct DirectConv1DControlTestParams {
    int64_t B;
    int64_t IC;
    int64_t OC;
    int64_t W;
    int64_t K;
    int64_t D;
    int64_t T;
    int64_t G;
    bool    bias_zero;
    bool    input_zp_zero;
    int8_t  x_min;
    int8_t  x_max;
    int8_t  w_min;
    int8_t  w_max;
    float   input_scale;
    float   weight_scale;
};

inline ModelConvRank1TestParams MakeModelConvRank1TestParams(int64_t B,
                                                             int64_t IC,
                                                             int64_t OC,
                                                             int64_t model_W,
                                                             int64_t test_W,
                                                             int64_t K,
                                                             int64_t T,
                                                             int64_t G,
                                                             int64_t S,
                                                             int64_t P,
                                                             int64_t D) {
    return ModelConvRank1TestParams{ B, IC, OC, model_W, test_W, K, T, G, S, P, D };
}

inline DirectConv1DControlTestParams MakeDirectConv1DControlTestParams(int64_t B,
                                                                       int64_t IC,
                                                                       int64_t OC,
                                                                       int64_t W,
                                                                       int64_t K,
                                                                       int64_t D,
                                                                       int64_t T,
                                                                       int64_t G,
                                                                       bool    bias_zero,
                                                                       bool    input_zp_zero,
                                                                       int8_t  x_min,
                                                                       int8_t  x_max,
                                                                       int8_t  w_min,
                                                                       int8_t  w_max,
                                                                       float   input_scale,
                                                                       float   weight_scale) {
    return DirectConv1DControlTestParams{
        B, IC, OC, W, K, D, T, G, bias_zero, input_zp_zero, x_min, x_max, w_min, w_max, input_scale, weight_scale
    };
}

void AppendModelRank1ResblockCases(std::vector<ModelConvRank1TestParams> & test_cases,
                                   int64_t                                 channels,
                                   int64_t                                 model_W,
                                   int64_t                                 test_W,
                                   int64_t                                 threads) {
    constexpr std::array<int64_t, 3> kernels{ 3, 7, 11 };
    constexpr std::array<int64_t, 3> dilations{ 1, 3, 5 };

    for (const auto kernel : kernels) {
        for (const auto dilation : dilations) {
            test_cases.push_back(MakeModelConvRank1TestParams(1, channels, channels, model_W, test_W, kernel, threads,
                                                              1, 1, ((kernel - 1) / 2) * dilation, dilation));
        }
    }
}

std::vector<ModelConvRank1TestParams> GenerateModelConvTestCasesRank1WithBias() {
    std::vector<ModelConvRank1TestParams> test_cases;

    // Model-derived rank1 dynamic-quant convs from convertfixed_5s.dyq.onnx.
    // Widths are reduced to keep the naive reference path tractable while preserving
    // the model's IC/OC/K/S/D/P/group combinations and representative tile tails.
    test_cases.push_back(MakeModelConvRank1TestParams(1, 192, 512, 427, 43, 7, 4, 1, 1, 3, 1));  // /dec/conv_pre
    AppendModelRank1ResblockCases(test_cases, 256, 3416, 56, 4);
    AppendModelRank1ResblockCases(test_cases, 128, 27328, 64, 4);
    AppendModelRank1ResblockCases(test_cases, 64, 54656, 64, 4);
    AppendModelRank1ResblockCases(test_cases, 32, 109312, 64, 4);

    return test_cases;
}

std::vector<ModelConvRank1TestParams> GenerateModelConvTestCasesRank1NoBias() {
    std::vector<ModelConvRank1TestParams> test_cases;

    test_cases.push_back(MakeModelConvRank1TestParams(1, 32, 1, 109312, 64, 7, 4, 1, 1, 3, 1));  // /dec/conv_post

    return test_cases;
}

std::vector<DirectConv1DControlTestParams> GenerateDirectConv1DControlTestCasesRank1() {
    std::vector<DirectConv1DControlTestParams> test_cases;

    constexpr std::array<int64_t, 3> kernels{ 3, 7, 11 };
    constexpr std::array<int64_t, 3> dilations{ 1, 3, 5 };
    constexpr std::array<bool, 2>    zero_options{ true, false };

    for (const auto kernel : kernels) {
        for (const auto dilation : dilations) {
            for (const auto bias_zero : zero_options) {
                for (const auto input_zp_zero : zero_options) {
                    test_cases.push_back(MakeDirectConv1DControlTestParams(1, 64, 64, 31, kernel, dilation, 4, 1,
                                                                           bias_zero, input_zp_zero, -128, 127, -128,
                                                                           127, 0.25f, 0.125f));
                }
            }
        }
    }

    return test_cases;
}

struct DilatedConv2DTestParams {
    int64_t B;
    int64_t IC;
    int64_t OC;
    int64_t H;
    int64_t W;
    int64_t K;
    int64_t T;
    int64_t G;
    int64_t S;
    int64_t D;
    int32_t input_zp;
    int32_t output_zp;
};

std::vector<DilatedConv2DTestParams> GenerateDilatedConv2DTestCases() {
    std::vector<DilatedConv2DTestParams> test_cases;
    // DeepLabV3+ MobileNet ASPP: 5x5 depthwise, dilation 2.
    test_cases.push_back({ 1, 8, 8, 8, 8, 5, 1, 8, 1, 2, 0, 0 });
    // DeepLabV3+ ResNet ASPP: 3x3 depthwise, dilation 6/12.
    test_cases.push_back({ 1, 8, 8, 8, 8, 3, 1, 8, 1, 6, 0, 0 });
    test_cases.push_back({ 1, 8, 8, 8, 8, 3, 1, 8, 1, 12, 0, 0 });
    // ResNet res5: group=1 dilated 3x3.
    test_cases.push_back({ 1, 8, 8, 8, 8, 3, 1, 1, 1, 2, 0, 0 });
    // Multi-thread depthwise dilation 2.
    test_cases.push_back({ 1, 8, 8, 8, 8, 3, 4, 8, 1, 2, 0, 0 });
    // deeplabv3plus_resnet50.q ASPP: feature/output zp=-128, large pad vs 32x32.
    test_cases.push_back({ 1, 8, 8, 8, 8, 3, 1, 8, 1, 12, -128, -128 });
    test_cases.push_back({ 1, 8, 8, 32, 32, 3, 1, 8, 1, 6, -128, -128 });
    test_cases.push_back({ 1, 8, 8, 32, 32, 3, 1, 8, 1, 18, -128, -128 });
    test_cases.push_back({ 1, 8, 8, 32, 32, 3, 1, 1, 1, 2, -128, -128 });
    // Wider DW to stress MMT4D group tiling with zp=-128.
    test_cases.push_back({ 1, 64, 64, 32, 32, 3, 1, 64, 1, 18, -128, -128 });
    return test_cases;
}

std::string GenerateDilatedConv2DTestCasesName(const ::testing::TestParamInfo<DilatedConv2DTestParams> & info) {
    const auto & param  = info.param;
    auto         zp_tag = param.input_zp < 0 ? "m" + std::to_string(-param.input_zp) : std::to_string(param.input_zp);
    return "B" + std::to_string(param.B) + "_IC" + std::to_string(param.IC) + "_OC" + std::to_string(param.OC) + "_H" +
           std::to_string(param.H) + "_W" + std::to_string(param.W) + "_K" + std::to_string(param.K) + "_T" +
           std::to_string(param.T) + "_G" + std::to_string(param.G) + "_S" + std::to_string(param.S) + "_D" +
           std::to_string(param.D) + "_ZP" + zp_tag;
}

template <typename in_type, typename out_type, QTypeEnum qtype>
class DilatedConv2DTestSuite : public ::testing::TestWithParam<DilatedConv2DTestParams> {
  protected:
    void SetUp() override {
        const auto & param = GetParam();
        const int    pad   = static_cast<int>(((param.K - 1) / 2) * param.D);

        SpineConvOpTester<in_type, in_type, out_type, qtype> test(param.T);
        test.SetOpType("Conv");
        test.SetGroups(param.G);
        test.SetKernelShape({ static_cast<int>(param.K), static_cast<int>(param.K) });
        test.SetStrides({ static_cast<int>(param.S), static_cast<int>(param.S) });
        test.SetPads({ pad, pad, pad, pad });
        test.SetDilations({ static_cast<int>(param.D), static_cast<int>(param.D) });

        if constexpr (qtype == QTypeEnum::FLOAT_ENUM) {
            test.GenerateRandomBiasF({ param.OC });
            test.GenerateRandomWeightsF({ param.OC, param.IC / param.G, param.K, param.K });
            for (int i = 0; i < 3; i++) {
                test.GenerateRandomInputF({ param.B, param.H, param.W, param.IC });
                test.Run();
            }
        } else if constexpr (qtype == QTypeEnum::QLINEAR_ENUM) {
            test.GenerateRandomBias({ param.OC });
            test.SetInputScaleAndZeroPoint(0.125f, static_cast<in_type>(param.input_zp));
            test.SetWeightScaleAndZeroPoint(0.0625f, 0, param.OC);
            test.SetOutputScaleAndZeroPoint(0.125f, static_cast<in_type>(param.output_zp));
            test.GenerateRandomWeights({ param.OC, param.IC / param.G, param.K, param.K });
            for (int i = 0; i < 3; i++) {
                test.GenerateRandomInput({ param.B, param.H, param.W, param.IC });
                test.Run();
            }
        }
    }
};

std::string GenerateConvTestCasesName(const ::testing::TestParamInfo<ConvTestParams> & info) {
    auto B  = std::get<0>(info.param);
    auto IC = std::get<1>(info.param);
    auto OC = std::get<2>(info.param);
    auto H  = std::get<3>(info.param);
    auto W  = std::get<4>(info.param);
    auto K  = std::get<5>(info.param);
    auto T  = std::get<6>(info.param);
    auto G  = std::get<7>(info.param);
    auto S  = std::get<8>(info.param);
    auto P  = std::get<9>(info.param);

    return "B" + std::to_string(B) + "_IC" + std::to_string(IC) + "_OC" + std::to_string(OC) + "_H" +
           std::to_string(H) + "_W" + std::to_string(W) + "_K" + std::to_string(K) + "_T" + std::to_string(T) + "_G" +
           std::to_string(G) + "_S" + std::to_string(S) + "_P" + std::to_string(P);
}

std::string GenerateModelConvTestCasesName(const ::testing::TestParamInfo<ModelConvRank1TestParams> & info) {
    const auto & param = info.param;

    return "B" + std::to_string(param.B) + "_IC" + std::to_string(param.IC) + "_OC" + std::to_string(param.OC) +
           "_ModelW" + std::to_string(param.model_W) + "_W" + std::to_string(param.test_W) + "_K" +
           std::to_string(param.K) + "_T" + std::to_string(param.T) + "_G" + std::to_string(param.G) + "_S" +
           std::to_string(param.S) + "_P" + std::to_string(param.P) + "_D" + std::to_string(param.D);
}

std::string GenerateDirectConv1DControlTestCasesName(
    const ::testing::TestParamInfo<DirectConv1DControlTestParams> & info) {
    const auto & param = info.param;

    return "B" + std::to_string(param.B) + "_IC" + std::to_string(param.IC) + "_OC" + std::to_string(param.OC) + "_W" +
           std::to_string(param.W) + "_K" + std::to_string(param.K) + "_D" + std::to_string(param.D) + "_T" +
           std::to_string(param.T) + "_G" + std::to_string(param.G) + (param.bias_zero ? "_BiasZ" : "_BiasNZ") +
           (param.input_zp_zero ? "_XzpZ" : "_XzpNZ");
}

template <bool with_bias>
class ConvModelDynamicQLinearRank1Suite : public ::testing::TestWithParam<ModelConvRank1TestParams> {
  protected:
    void SetUp() override {
        const auto & param = GetParam();

        SpineConvOpTester<int8_t, int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM> test(param.T);
        test.SetOpType("Conv");
        test.SetGroups(param.G);
        test.SetKernelShape({ param.K });
        test.SetStrides({ param.S });
        test.SetPads({ param.P, param.P });
        test.SetDilations({ param.D });

        if constexpr (with_bias) {
            test.GenerateRandomBias({ param.OC });
        }

        float input_scale  = 0.125f;
        float weight_scale = 0.0625f;

        input_scale  = input_scale + 0.01f * input_scale * (param.IC % 10 - 5);
        weight_scale = weight_scale + 0.01f * weight_scale * (param.OC % 10 - 5);

        test.SetWeightScaleAndZeroPoint(weight_scale, 0, param.OC);
        test.GenerateRandomWeights({ param.OC, param.IC / param.G, param.K });

        for (int i = 0; i < 5; i++) {
            test.SetInputScaleAndZeroPoint(input_scale + 0.0025f * (i % 2), 12 + 3 * (i % 2));
            test.GenerateRandomInput({ param.B, param.test_W, param.IC });
            test.Run();
        }
    }
};

class ConvDirectConv1DControlDynamicQLinearRank1Suite : public ::testing::TestWithParam<DirectConv1DControlTestParams> {
  protected:
    void SetUp() override {
        const auto & param = GetParam();

        SpineConvOpTester<int8_t, int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM> test(param.T);
        test.SetOpType("Conv");
        test.SetGroups(param.G);
        test.SetKernelShape({ static_cast<int>(param.K) });
        test.SetStrides({ 1 });
        test.SetPads(
            { static_cast<int>(((param.K - 1) / 2) * param.D), static_cast<int>(((param.K - 1) / 2) * param.D) });
        test.SetDilations({ static_cast<int>(param.D) });

        if (param.bias_zero) {
            test.GenerateRandomBias({ param.OC }, 0.0f, 0.0f);
        } else {
            test.GenerateRandomBias({ param.OC }, -32.0f, 32.0f);
        }

        const int8_t input_zp = param.input_zp_zero ? int8_t{ 0 } : int8_t{ 12 };
        test.SetInputScaleAndZeroPoint(param.input_scale, input_zp);
        test.SetWeightScaleAndZeroPoint(param.weight_scale, 0, param.OC);
        test.GenerateRandom(test.WTensor(), { param.OC, param.IC / param.G, param.K }, param.w_min, param.w_max);
        test.GenerateRandom(test.XTensor(), { param.B, param.W, param.IC }, param.x_min, param.x_max);
        test.Run();
    }
};

// FLOAT_F32F32 with RANK1/2/3
template class ConvTestSuite<float, float, QTypeEnum::FLOAT_ENUM, true, kActivationNone, 1>;
template class ConvTestSuite<float, float, QTypeEnum::FLOAT_ENUM, true, kActivationNone, 2>;
template class ConvTestSuite<float, float, QTypeEnum::FLOAT_ENUM, true, kActivationNone, 3>;
template class ConvTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, kActivationNone, 1>;
template class ConvTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, kActivationNone, 2>;
template class ConvTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, kActivationNone, 3>;

// FLOAT_F16F16 with RANK1/2/3
template class ConvTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, true, kActivationNone, 1>;
template class ConvTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, true, kActivationNone, 2>;
template class ConvTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, true, kActivationNone, 3>;
template class ConvTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, kActivationNone, 1>;
template class ConvTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, kActivationNone, 2>;
template class ConvTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, kActivationNone, 3>;

// QLINEAR_S8S8 with RANK1/2/3
template class ConvTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, true, kActivationNone, 1>;
template class ConvTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, true, kActivationNone, 2>;
template class ConvTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, true, kActivationNone, 3>;
template class ConvTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, kActivationNone, 1>;
template class ConvTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, kActivationNone, 2>;
template class ConvTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, kActivationNone, 3>;

// DYNAMIC_QLINEAR_S8F32 with RANK1/2/3
template class ConvTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, true, kActivationNone, 1>;
template class ConvTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, true, kActivationNone, 2>;
template class ConvTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, true, kActivationNone, 3>;
template class ConvTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, kActivationNone, 1>;
template class ConvTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, kActivationNone, 2>;
template class ConvTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, kActivationNone, 3>;

// ConvSwish QLINEAR_S8S8 with RANK1/2/3
template class ConvTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, true, kActivationSwish, 1>;

template class DilatedConv2DTestSuite<float, float, QTypeEnum::FLOAT_ENUM>;
template class DilatedConv2DTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM>;
template class DilatedConv2DTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM>;

using CONV_DILATED_FLOAT_F32F32_Rank2 = DilatedConv2DTestSuite<float, float, QTypeEnum::FLOAT_ENUM>;
using CONV_DILATED_FLOAT_F16F16_Rank2 = DilatedConv2DTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM>;
using CONV_DILATED_QLINEAR_S8S8_Rank2 = DilatedConv2DTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM>;

using CONV_FLOAT_F32F32_WithBias_Rank1 = ConvTestSuite<float, float, QTypeEnum::FLOAT_ENUM, true, kActivationNone, 1>;
using CONV_FLOAT_F32F32_WithBias_Rank2 = ConvTestSuite<float, float, QTypeEnum::FLOAT_ENUM, true, kActivationNone, 2>;
using CONV_FLOAT_F32F32_WithBias_Rank3 = ConvTestSuite<float, float, QTypeEnum::FLOAT_ENUM, true, kActivationNone, 3>;
using CONV_FLOAT_F32F32_NoBias_Rank1   = ConvTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, kActivationNone, 1>;
using CONV_FLOAT_F32F32_NoBias_Rank2   = ConvTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, kActivationNone, 2>;
using CONV_FLOAT_F32F32_NoBias_Rank3   = ConvTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, kActivationNone, 3>;

using CONV_FLOAT_F16F16_WithBias_Rank1 =
    ConvTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, true, kActivationNone, 1>;
using CONV_FLOAT_F16F16_WithBias_Rank2 =
    ConvTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, true, kActivationNone, 2>;
using CONV_FLOAT_F16F16_WithBias_Rank3 =
    ConvTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, true, kActivationNone, 3>;
using CONV_FLOAT_F16F16_NoBias_Rank1 =
    ConvTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, kActivationNone, 1>;
using CONV_FLOAT_F16F16_NoBias_Rank2 =
    ConvTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, kActivationNone, 2>;
using CONV_FLOAT_F16F16_NoBias_Rank3 =
    ConvTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, kActivationNone, 3>;

using QLINEARCONV_S8S8_WithBias_Rank1 =
    ConvTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, true, kActivationNone, 1>;
using QLINEARCONV_S8S8_WithBias_Rank2 =
    ConvTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, true, kActivationNone, 2>;
using QLINEARCONV_S8S8_WithBias_Rank3 =
    ConvTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, true, kActivationNone, 3>;
using QLINEARCONV_S8S8_NoBias_Rank1 = ConvTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, kActivationNone, 1>;
using QLINEARCONV_S8S8_NoBias_Rank2 = ConvTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, kActivationNone, 2>;
using QLINEARCONV_S8S8_NoBias_Rank3 = ConvTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, kActivationNone, 3>;

using CONV_DYNAMIC_QLINEAR_S8F32_WithBias_Rank1 =
    ConvTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, true, kActivationNone, 1>;
using CONV_DYNAMIC_QLINEAR_S8F32_WithBias_Rank2 =
    ConvTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, true, kActivationNone, 2>;
using CONV_DYNAMIC_QLINEAR_S8F32_WithBias_Rank3 =
    ConvTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, true, kActivationNone, 3>;
using CONV_DYNAMIC_QLINEAR_S8F32_NoBias_Rank1 =
    ConvTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, kActivationNone, 1>;
using CONV_DYNAMIC_QLINEAR_S8F32_NoBias_Rank2 =
    ConvTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, kActivationNone, 2>;
using CONV_DYNAMIC_QLINEAR_S8F32_NoBias_Rank3 =
    ConvTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, kActivationNone, 3>;
using CONV_DYNAMIC_QLINEAR_S8F32_Model_WithBias_Rank1       = ConvModelDynamicQLinearRank1Suite<true>;
using CONV_DYNAMIC_QLINEAR_S8F32_Model_NoBias_Rank1         = ConvModelDynamicQLinearRank1Suite<false>;
using CONV_DYNAMIC_QLINEAR_S8F32_DirectConv1D_Control_Rank1 = ConvDirectConv1DControlDynamicQLinearRank1Suite;

using QLINEARCONV_SWISH_S8S8_WithBias_Rank1 =
    ConvTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, true, kActivationSwish, 1>;

TEST_P(CONV_FLOAT_F32F32_WithBias_Rank1, _) {}

TEST_P(CONV_FLOAT_F32F32_WithBias_Rank2, _) {}

TEST_P(CONV_FLOAT_F32F32_WithBias_Rank3, _) {}

TEST_P(CONV_FLOAT_F32F32_NoBias_Rank1, _) {}

TEST_P(CONV_FLOAT_F32F32_NoBias_Rank2, _) {}

TEST_P(CONV_FLOAT_F16F16_WithBias_Rank1, _) {}

TEST_P(CONV_FLOAT_F16F16_WithBias_Rank2, _) {}

TEST_P(CONV_FLOAT_F16F16_WithBias_Rank3, _) {}

TEST_P(CONV_FLOAT_F16F16_NoBias_Rank1, _) {}

TEST_P(CONV_FLOAT_F16F16_NoBias_Rank2, _) {}

TEST_P(QLINEARCONV_S8S8_WithBias_Rank1, _) {}

TEST_P(QLINEARCONV_S8S8_WithBias_Rank2, _) {}

TEST_P(QLINEARCONV_S8S8_WithBias_Rank3, _) {}

TEST_P(QLINEARCONV_S8S8_NoBias_Rank1, _) {}

TEST_P(QLINEARCONV_S8S8_NoBias_Rank2, _) {}

TEST_P(CONV_DYNAMIC_QLINEAR_S8F32_WithBias_Rank1, _) {}

TEST_P(CONV_DYNAMIC_QLINEAR_S8F32_WithBias_Rank2, _) {}

TEST_P(CONV_DYNAMIC_QLINEAR_S8F32_WithBias_Rank3, _) {}

TEST_P(CONV_DYNAMIC_QLINEAR_S8F32_NoBias_Rank1, _) {}

TEST_P(CONV_DYNAMIC_QLINEAR_S8F32_NoBias_Rank2, _) {}

TEST_P(CONV_DYNAMIC_QLINEAR_S8F32_Model_WithBias_Rank1, _) {}

TEST_P(CONV_DYNAMIC_QLINEAR_S8F32_Model_NoBias_Rank1, _) {}

TEST_P(CONV_DYNAMIC_QLINEAR_S8F32_DirectConv1D_Control_Rank1, _) {}

TEST_P(QLINEARCONV_SWISH_S8S8_WithBias_Rank1, _) {}

TEST_P(CONV_DILATED_FLOAT_F32F32_Rank2, _) {}

TEST_P(CONV_DILATED_FLOAT_F16F16_Rank2, _) {}

TEST_P(CONV_DILATED_QLINEAR_S8S8_Rank2, _) {}

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_FLOAT_F32F32_WithBias_Rank1,
                         ::testing::ValuesIn(GenerateConvTestCasesRank1()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_FLOAT_F32F32_WithBias_Rank2,
                         ::testing::ValuesIn(GenerateConvTestCasesRank2()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_FLOAT_F32F32_NoBias_Rank1,
                         ::testing::ValuesIn(GenerateConvTestCasesRank1()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_FLOAT_F32F32_NoBias_Rank2,
                         ::testing::ValuesIn(GenerateConvTestCasesRank2()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_FLOAT_F16F16_WithBias_Rank1,
                         ::testing::ValuesIn(GenerateConvTestCasesRank1()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_FLOAT_F16F16_WithBias_Rank2,
                         ::testing::ValuesIn(GenerateConvTestCasesRank2()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_FLOAT_F16F16_NoBias_Rank1,
                         ::testing::ValuesIn(GenerateConvTestCasesRank1()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_FLOAT_F16F16_NoBias_Rank2,
                         ::testing::ValuesIn(GenerateConvTestCasesRank2()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_FLOAT_F32F32_WithBias_Rank3,
                         ::testing::ValuesIn(GenerateConvTestCasesRank3()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_FLOAT_F16F16_WithBias_Rank3,
                         ::testing::ValuesIn(GenerateConvTestCasesRank3()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         QLINEARCONV_S8S8_WithBias_Rank1,
                         ::testing::ValuesIn(GenerateConvTestCasesRank1()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         QLINEARCONV_S8S8_WithBias_Rank2,
                         ::testing::ValuesIn(GenerateConvTestCasesRank2()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         QLINEARCONV_S8S8_NoBias_Rank1,
                         ::testing::ValuesIn(GenerateConvTestCasesRank1()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         QLINEARCONV_S8S8_NoBias_Rank2,
                         ::testing::ValuesIn(GenerateConvTestCasesRank2()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         QLINEARCONV_S8S8_WithBias_Rank3,
                         ::testing::ValuesIn(GenerateConvTestCasesRank3()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_DYNAMIC_QLINEAR_S8F32_WithBias_Rank1,
                         ::testing::ValuesIn(GenerateConvTestCasesRank1()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_DYNAMIC_QLINEAR_S8F32_WithBias_Rank2,
                         ::testing::ValuesIn(GenerateConvTestCasesRank2()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_DYNAMIC_QLINEAR_S8F32_WithBias_Rank3,
                         ::testing::ValuesIn(GenerateConvTestCasesRank3()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_DYNAMIC_QLINEAR_S8F32_NoBias_Rank1,
                         ::testing::ValuesIn(GenerateConvTestCasesRank1()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_DYNAMIC_QLINEAR_S8F32_NoBias_Rank2,
                         ::testing::ValuesIn(GenerateConvTestCasesRank2()),
                         GenerateConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_DYNAMIC_QLINEAR_S8F32_Model_WithBias_Rank1,
                         ::testing::ValuesIn(GenerateModelConvTestCasesRank1WithBias()),
                         GenerateModelConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_DYNAMIC_QLINEAR_S8F32_Model_NoBias_Rank1,
                         ::testing::ValuesIn(GenerateModelConvTestCasesRank1NoBias()),
                         GenerateModelConvTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_DYNAMIC_QLINEAR_S8F32_DirectConv1D_Control_Rank1,
                         ::testing::ValuesIn(GenerateDirectConv1DControlTestCasesRank1()),
                         GenerateDirectConv1DControlTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_DILATED_FLOAT_F32F32_Rank2,
                         ::testing::ValuesIn(GenerateDilatedConv2DTestCases()),
                         GenerateDilatedConv2DTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_DILATED_FLOAT_F16F16_Rank2,
                         ::testing::ValuesIn(GenerateDilatedConv2DTestCases()),
                         GenerateDilatedConv2DTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTest,
                         CONV_DILATED_QLINEAR_S8S8_Rank2,
                         ::testing::ValuesIn(GenerateDilatedConv2DTestCases()),
                         GenerateDilatedConv2DTestCasesName);

// TODO: wait for conv-swish-fusion.
// INSTANTIATE_TEST_SUITE_P(ConvTest,
//                          QLINEARCONV_SWISH_S8S8_WithBias_Rank1,
//                          ::testing::ValuesIn(GenerateConvActivationTestCasesRank1()),
//                          GenerateConvTestCasesName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
