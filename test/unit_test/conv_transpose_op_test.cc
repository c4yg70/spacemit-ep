// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "dense_op_test.h"
#include "test_ops.h"
#include "gtest/gtest.h"

#include <algorithm>

namespace onnxruntime {
namespace spacemit {
namespace test {

// data_col => [height * width, kernel_h * kernel_w, channels]
template <typename T, size_t rank>
void Col2im(const T * data_col,
            int64_t   channels,
            int64_t   height,
            int64_t   width,
            int64_t   kernel_h,
            int64_t   kernel_w,
            int64_t   dilation_h,
            int64_t   dilation_w,
            int64_t   pad_t,
            int64_t   pad_l,
            int64_t   pad_b,
            int64_t   pad_r,
            int64_t   stride_h,
            int64_t   stride_w,
            T *       data_im) {
    if constexpr (rank == 1) {
        const int64_t dkernel_w = dilation_w * (kernel_w - 1) + 1;
        const int64_t hwc       = width * channels;

        int64_t width_col = (width + pad_l + pad_r - dkernel_w) / stride_w + 1;

        int64_t w_pad = -pad_l;
        for (int64_t w = 0; w < width_col; ++w) {
            for (int64_t iw = w_pad; iw < w_pad + dkernel_w; iw += dilation_w) {
                if (iw >= 0 && iw < width) {
                    auto * data_im_patch = data_im + iw * channels;
                    for (int64_t c = 0; c < channels; ++c) {
                        data_im_patch[c] += data_col[c];
                    }
                }
                data_col += channels;
            }
            w_pad += stride_w;
        }

    } else if constexpr (rank == 2) {
        const int64_t dkernel_h = dilation_h * (kernel_h - 1) + 1;
        const int64_t dkernel_w = dilation_w * (kernel_w - 1) + 1;

        const int64_t hwc = height * width * channels;

        int64_t height_col = (height + pad_t + pad_b - dkernel_h) / stride_h + 1;
        int64_t width_col  = (width + pad_l + pad_r - dkernel_w) / stride_w + 1;

        int64_t h_pad = -pad_t;
        for (int64_t h = 0; h < height_col; ++h) {
            int64_t w_pad = -pad_l;
            for (int64_t w = 0; w < width_col; ++w) {
                for (int64_t ih = h_pad; ih < h_pad + dkernel_h; ih += dilation_h) {
                    for (int64_t iw = w_pad; iw < w_pad + dkernel_w; iw += dilation_w) {
                        if (ih >= 0 && ih < height && iw >= 0 && iw < width) {
                            auto * data_im_patch = data_im + (ih * width + iw) * channels;
                            for (int64_t c = 0; c < channels; ++c) {
                                data_im_patch[c] += data_col[c];
                            }
                        }
                        data_col += channels;
                    }
                }
                w_pad += stride_w;
            }
            h_pad += stride_h;
        }
    }
}

template <typename ActType, typename FilterType, typename OutputType, QTypeEnum QType>
class SpineConvTransposeOpTester : public SpineDenseOpTesterBase {
  public:
    SpineConvTransposeOpTester(int threads = 1) : SpineDenseOpTesterBase(threads) {}

    void SetOutputPads(const std::vector<int> & pads) { output_pads_ = pads; }

    void SetNodeAttributes(::spacemit::framework::SpineNode * node) final {
        SpineDenseOpTesterBase::SetNodeAttributes(node);
    }

    void ComputeExpectedOutput(std::vector<int64_t> & Y_shape) final {
        const size_t kernel_rank = SpineDenseOpTesterBase::WTensor().shape_.size() - 2;

        const int64_t batch_count     = SpineDenseOpTesterBase::XTensor().shape_[0];
        const int64_t input_channels  = SpineDenseOpTesterBase::XTensor().shape_[kernel_rank + 1];
        const int64_t group_count     = std::max<int64_t>(SpineDenseOpTesterBase::groups_, 1LL);
        const int64_t output_channels = SpineDenseOpTesterBase::WTensor().shape_[1] * group_count;

        SPINE_EXPECT(input_channels % group_count == 0, "input channels must be divisible by group count");

        const int64_t group_input_channels  = input_channels / group_count;
        const int64_t group_output_channels = SpineDenseOpTesterBase::WTensor().shape_[1];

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
        std::vector<int> output_pads(output_pads_);
        if (output_pads.empty()) {
            output_pads.resize(kernel_rank, 0);
        }

        // Compute the expected shape of the output.
        Y_shape.reserve(kernel_rank + 2);
        Y_shape.push_back(batch_count);
        for (size_t n = 0; n < kernel_rank; n++) {
            Y_shape.push_back((input_shape[n] - 1) * strides[n] + output_pads[n] +
                              (kernel_shape[n] - 1) * dilations[n] + 1 - pads[n] - pads[kernel_rank + n]);
        }
        Y_shape.push_back(output_channels);

        const int64_t * output_shape = Y_shape.data() + 1;

        const int64_t output_shape_numel = SpineOptester::ShapeSize(Y_shape);
        if (SpineDenseOpTesterBase::Y_Ref_size_ < output_shape_numel) {
            SpineDenseOpTesterBase::Y_Ref_ =
                TestAllocator::MakeUniquePtr<OutputType>(SpineDenseOpTesterBase::allocator_, output_shape_numel);
            SpineDenseOpTesterBase::Y_Ref_size_ = output_shape_numel;
        }

        // W [I, O / G, KH, KW]
        const int64_t input_image_size =
            std::accumulate(input_shape, input_shape + kernel_rank, 1LL, std::multiplies<int64_t>());
        const int64_t output_image_size =
            std::accumulate(output_shape, output_shape + kernel_rank, 1LL, std::multiplies<int64_t>());
        const int64_t kernel_size =
            std::accumulate(kernel_shape, kernel_shape + kernel_rank, 1LL, std::multiplies<int64_t>());
        const int64_t kernel_dim = group_output_channels * kernel_size;

        const int64_t col2im_buffer_size = input_image_size * kernel_dim;
        if (col_buffer_size_ < col2im_buffer_size) {
            col_buffer_ = TestAllocator::MakeUniquePtr<float>(SpineDenseOpTesterBase::allocator_, col2im_buffer_size);
            col_buffer_size_ = col2im_buffer_size;
        }

        const int64_t im_buffer_size = output_image_size * group_output_channels;
        if (im_buffer_size_ < im_buffer_size) {
            im_buffer_      = TestAllocator::MakeUniquePtr<float>(SpineDenseOpTesterBase::allocator_, im_buffer_size);
            im_buffer_size_ = im_buffer_size;
        }

        const int32_t X_zero_point = SpineDenseOpTesterBase::GetZeropoint(SpineDenseOpTesterBase::XTensor(), 0);
        const int32_t W_zero_point = SpineDenseOpTesterBase::GetZeropoint(SpineDenseOpTesterBase::WTensor(), 0);

        const ActType *    Xdata_base = SpineDenseOpTesterBase::XTensor().data_.get();
        OutputType *       Ydata_base = SpineDenseOpTesterBase::Y_Ref_.get();
        const FilterType * Wdata_base = SpineDenseOpTesterBase::WTensor().data_.get();
        float *            Coldata    = col_buffer_.get();
        float *            Imdata     = im_buffer_.get();

        SpineOptester::RequantizeValues<ActType> requantize_values(SpineDenseOpTesterBase::output_zero_point_);

        const int64_t X_batch_stride = input_channels * input_image_size;
        const int64_t Y_batch_stride = output_channels * output_image_size;
        const int64_t W_group_stride = group_input_channels * kernel_dim;

        for (int64_t batch = 0; batch < batch_count; batch++) {
            const ActType * Xdata_batch = Xdata_base + batch * X_batch_stride;
            OutputType *    Ydata_batch = Ydata_base + batch * Y_batch_stride;

            for (int64_t group = 0; group < group_count; group++) {
                std::fill_n(Imdata, im_buffer_size, 0.0f);

                const FilterType * Wdata_group = Wdata_base + group * W_group_stride;

                const int64_t group_input_offset  = group * group_input_channels;
                const int64_t group_output_offset = group * group_output_channels;

                // group_input_channels, group_output_channels * kernel_size = K, N
                // H * W, group_input_channels = M, K
                // => H * W, kernel_size, group_output_channels
                for (int64_t i = 0; i < input_image_size; i++) {
                    for (int64_t j = 0; j < kernel_dim; j++) {
                        float acc = 0.0f;

                        int64_t oc_index = j / kernel_size;
                        int64_t im_index = j % kernel_size;

                        for (int64_t k = 0; k < group_input_channels; k++) {
                            int64_t input_idx = i * input_channels + group_input_offset + k;
                            float   x_val     = Xdata_batch[input_idx];
                            float   w_val     = Wdata_group[k * kernel_dim + j];

                            acc = acc + (x_val - X_zero_point) * (w_val - W_zero_point);
                        }

                        Coldata[i * kernel_dim + im_index * group_output_channels + oc_index] = acc;
                    }
                }

                if (kernel_rank == 2) {
                    Col2im<float, 2>(Coldata, group_output_channels, output_shape[0], output_shape[1], kernel_shape[0],
                                     kernel_shape[1], dilations[0], dilations[1], pads[0], pads[1], pads[2], pads[3],
                                     strides[0], strides[1], Imdata);
                } else if (kernel_rank == 1) {
                    Col2im<float, 1>(Coldata, group_output_channels, 0, output_shape[0], 0, kernel_shape[0], 0,
                                     dilations[0], 0, pads[0], 0, pads[1], 0, strides[0], Imdata);
                } else {
                    throw std::runtime_error("kernel_rank must be 1 or 2");
                }

                for (int64_t j = 0; j < group_output_channels; j++) {
                    int64_t channel_index = group_output_offset + j;
                    float   requant_bias =
                        SpineDenseOpTesterBase::BTensor().data_ == nullptr ?
                              0.0f :
                              static_cast<float>(SpineDenseOpTesterBase::BTensor().data_.get()[channel_index]);
                    requant_bias = requant_bias / SpineDenseOpTesterBase::output_scale_;
                    float weight_scale =
                        SpineDenseOpTesterBase::GetScale(SpineDenseOpTesterBase::WTensor(), channel_index);
                    float requantize_scale = SpineDenseOpTesterBase::GetScale(SpineDenseOpTesterBase::XTensor(), 0) *
                                             weight_scale / SpineDenseOpTesterBase::output_scale_;

                    for (int64_t i = 0; i < output_image_size; i++) {
                        auto    im_val     = Imdata[i * group_output_channels + j];
                        int64_t output_idx = i * output_channels + channel_index;

                        if constexpr (QType == QTypeEnum::DYNAMIC_QLINEAR_ENUM || QType == QTypeEnum::FLOAT_ENUM) {
                            Ydata_batch[output_idx] = OutputType{ im_val * requantize_scale + requant_bias };
                        } else {
                            auto output_ref_data = SpineOptester::RequantizeOutput<ActType>(
                                im_val, requant_bias, requantize_scale, requantize_values);
                            Ydata_batch[output_idx] = output_ref_data;
                        }
                    }
                }
            }
        }
    }

  private:
    std::vector<int> output_pads_;

    IAllocatorUniquePtr<float> col_buffer_;
    size_t                     col_buffer_size_{ 0 };

    IAllocatorUniquePtr<float> im_buffer_;
    size_t                     im_buffer_size_{ 0 };
};

template <typename in_type, typename out_type, QTypeEnum qtype, bool with_bias, int rank>
class ConvTransposeTestSuite : public ::testing::TestWithParam<
                                   std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t B, IC, OC, W, K, T, G, S;
        std::tie(B, IC, OC, W, K, T, G, S) = GetParam();

        SpineConvTransposeOpTester<in_type, in_type, out_type, qtype> test(T);
        test.SetOpType("ConvTranspose");
        test.SetGroups(G);

        // Set kernel shape and strides based on rank
        if constexpr (rank == 1) {
            test.SetKernelShape({ K });
            test.SetStrides({ S });
            test.SetPads({ 0, 0 });
        } else if constexpr (rank == 2) {
            test.SetKernelShape({ K, K });
            test.SetStrides({ S, S });
            test.SetPads({ 0, 0, 0, 0 });
        }

        if constexpr (qtype == QTypeEnum::FLOAT_ENUM) {
            if constexpr (with_bias) {
                test.GenerateRandomBiasF({ OC });
            }
            test.GenerateRandomWeightsF(rank == 1 ? std::vector<int64_t>{ IC, OC / G, K } :
                                                    std::vector<int64_t>{ IC, OC / G, K, K });
            for (int i = 0; i < 5; i++) {
                if constexpr (rank == 1) {
                    test.GenerateRandomInputF({ B, W, IC });
                } else {
                    test.GenerateRandomInputF({ B, W, W, IC });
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

            input_scale  = input_scale + 0.01 * input_scale * (IC % 10 - 5);
            weight_scale = weight_scale + 0.01 * weight_scale * (OC % 10 - 5);
            output_scale = output_scale + 0.01 * output_scale * ((IC * OC) % 10 - 5);

            test.SetInputScaleAndZeroPoint(input_scale, 12);
            test.SetWeightScaleAndZeroPoint(weight_scale, 0, OC);
            test.SetOutputScaleAndZeroPoint(output_scale, 54);

            test.GenerateRandomWeights(rank == 1 ? std::vector<int64_t>{ IC, OC / G, K } :
                                                   std::vector<int64_t>{ IC, OC / G, K, K });
            for (int i = 0; i < 5; i++) {
                if constexpr (rank == 1) {
                    test.GenerateRandomInput({ B, W, IC });
                } else {
                    test.GenerateRandomInput({ B, W, W, IC });
                }
                test.Run();
            }
        } else if constexpr (qtype == QTypeEnum::DYNAMIC_QLINEAR_ENUM) {
            if constexpr (with_bias) {
                test.GenerateRandomBias({ OC });
            }
            float input_scale  = 0.125f;
            float weight_scale = 0.0625f;
            float output_scale = 0.125f;

            input_scale  = input_scale + 0.01 * input_scale * (IC % 10 - 5);
            weight_scale = weight_scale + 0.01 * weight_scale * (OC % 10 - 5);
            output_scale = output_scale + 0.01 * output_scale * ((IC * OC) % 10 - 5);

            test.GenerateRandomWeights(rank == 1 ? std::vector<int64_t>{ IC, OC / G, K } :
                                                   std::vector<int64_t>{ IC, OC / G, K, K });
            test.SetWeightScaleAndZeroPoint(weight_scale, 0, OC);

            for (int i = 0; i < 5; i++) {
                test.SetInputScaleAndZeroPoint(input_scale + 0.0025f * (i % 2), 12 + 3 * (i % 2));
                if constexpr (rank == 1) {
                    test.GenerateRandomInput({ B, W, IC });
                } else {
                    test.GenerateRandomInput({ B, W, W, IC });
                }
                test.Run();
            }
        } else {
            GTEST_SKIP();
        }
    }
};

// B, IC, OC, W, K, T, G, S
using ConvTransposeTestParams = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;

std::vector<ConvTransposeTestParams> GenerateConvTransposeTestCasesRank1() {
    std::vector<ConvTransposeTestParams> test_cases;
    // basic: small/medium channels, various kernels and strides
    test_cases.push_back(std::make_tuple(1, 11, 11, 11, 2, 1, 1, 2));
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 2, 1, 1, 2));
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 4, 1, 1, 2));
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 4, 1, 1, 4));
    test_cases.push_back(std::make_tuple(1, 32, 64, 31, 2, 1, 1, 2));
    test_cases.push_back(std::make_tuple(1, 32, 64, 31, 4, 1, 1, 4));
    test_cases.push_back(std::make_tuple(1, 63, 63, 11, 2, 1, 1, 2));
    test_cases.push_back(std::make_tuple(1, 63, 63, 11, 4, 1, 1, 4));
    // large kernel
    test_cases.push_back(std::make_tuple(1, 32, 32, 11, 8, 1, 1, 4));
    test_cases.push_back(std::make_tuple(1, 32, 32, 11, 8, 1, 1, 8));
    // batch > 1
    test_cases.push_back(std::make_tuple(2, 32, 32, 31, 2, 1, 1, 2));
    test_cases.push_back(std::make_tuple(2, 11, 63, 11, 4, 1, 1, 2));
    test_cases.push_back(std::make_tuple(2, 63, 32, 31, 4, 1, 1, 4));
    // multi-thread
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 4, 4, 1, 2));
    test_cases.push_back(std::make_tuple(2, 63, 63, 31, 4, 4, 1, 4));
    // depthwise (G=OC=IC)
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 2, 1, 32, 2));
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 4, 1, 32, 4));
    test_cases.push_back(std::make_tuple(2, 11, 11, 11, 2, 4, 11, 2));
    // grouped conv (G>1 but not depthwise)
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 4, 1, 4, 2));
    test_cases.push_back(std::make_tuple(1, 63, 63, 11, 4, 1, 7, 4));
    return test_cases;
}

std::vector<ConvTransposeTestParams> GenerateConvTransposeTestCasesRank2() {
    std::vector<ConvTransposeTestParams> test_cases;
    // basic: K=2
    test_cases.push_back(std::make_tuple(1, 11, 11, 11, 2, 1, 1, 2));
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 2, 1, 1, 2));
    test_cases.push_back(std::make_tuple(1, 32, 64, 31, 2, 1, 1, 2));
    // K=4 various channels
    test_cases.push_back(std::make_tuple(1, 11, 11, 11, 4, 1, 1, 2));
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 4, 1, 1, 2));
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 4, 1, 1, 4));
    test_cases.push_back(std::make_tuple(1, 32, 64, 31, 4, 1, 1, 4));
    test_cases.push_back(std::make_tuple(1, 63, 63, 11, 4, 1, 1, 2));
    test_cases.push_back(std::make_tuple(1, 63, 63, 11, 4, 1, 1, 4));
    // large kernel K=8
    test_cases.push_back(std::make_tuple(1, 32, 32, 11, 8, 1, 1, 4));
    test_cases.push_back(std::make_tuple(1, 32, 32, 11, 8, 1, 1, 8));
    // batch > 1
    test_cases.push_back(std::make_tuple(2, 32, 32, 31, 2, 1, 1, 2));
    test_cases.push_back(std::make_tuple(2, 11, 63, 11, 4, 1, 1, 2));
    test_cases.push_back(std::make_tuple(2, 63, 32, 31, 4, 1, 1, 4));
    // multi-thread
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 4, 4, 1, 2));
    test_cases.push_back(std::make_tuple(2, 63, 63, 31, 4, 4, 1, 4));
    // depthwise
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 2, 1, 32, 2));
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 4, 1, 32, 4));
    test_cases.push_back(std::make_tuple(2, 11, 11, 11, 2, 4, 11, 2));
    // grouped conv
    test_cases.push_back(std::make_tuple(1, 32, 32, 31, 4, 1, 4, 2));
    test_cases.push_back(std::make_tuple(1, 63, 63, 11, 4, 1, 7, 4));
    return test_cases;
}

std::string GenerateConvTransposeTestCasesName(const ::testing::TestParamInfo<ConvTransposeTestParams> & info) {
    auto B  = std::get<0>(info.param);
    auto IC = std::get<1>(info.param);
    auto OC = std::get<2>(info.param);
    auto W  = std::get<3>(info.param);
    auto K  = std::get<4>(info.param);
    auto T  = std::get<5>(info.param);
    auto G  = std::get<6>(info.param);
    auto S  = std::get<7>(info.param);

    return "B" + std::to_string(B) + "_IC" + std::to_string(IC) + "_OC" + std::to_string(OC) + "_W" +
           std::to_string(W) + "_K" + std::to_string(K) + "_T" + std::to_string(T) + "_G" + std::to_string(G) + "_S" +
           std::to_string(S);
}

// FLOAT_F32F32 with RANK1 and RANK2
template class ConvTransposeTestSuite<float, float, QTypeEnum::FLOAT_ENUM, true, 1>;
template class ConvTransposeTestSuite<float, float, QTypeEnum::FLOAT_ENUM, true, 2>;
template class ConvTransposeTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, 1>;
template class ConvTransposeTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, 2>;

// FLOAT_F16F16 with RANK1 and RANK2
template class ConvTransposeTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, true, 1>;
template class ConvTransposeTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, true, 2>;
template class ConvTransposeTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, 1>;
template class ConvTransposeTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, 2>;

// QLINEAR_S8S8 with RANK1 and RANK2
template class ConvTransposeTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, true, 1>;
template class ConvTransposeTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, true, 2>;
template class ConvTransposeTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, 1>;
template class ConvTransposeTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, 2>;

// DYNAMIC_QLINEAR_S8F32 with RANK1 and RANK2
template class ConvTransposeTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, true, 1>;
template class ConvTransposeTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, true, 2>;
template class ConvTransposeTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, 1>;
template class ConvTransposeTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, 2>;

// Define test suite types
using FLOAT_F32F32_WithBias_Rank1 = ConvTransposeTestSuite<float, float, QTypeEnum::FLOAT_ENUM, true, 1>;
using FLOAT_F32F32_WithBias_Rank2 = ConvTransposeTestSuite<float, float, QTypeEnum::FLOAT_ENUM, true, 2>;
using FLOAT_F32F32_NoBias_Rank1   = ConvTransposeTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, 1>;
using FLOAT_F32F32_NoBias_Rank2   = ConvTransposeTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false, 2>;

using FLOAT_F16F16_WithBias_Rank1 = ConvTransposeTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, true, 1>;
using FLOAT_F16F16_WithBias_Rank2 = ConvTransposeTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, true, 2>;
using FLOAT_F16F16_NoBias_Rank1   = ConvTransposeTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, 1>;
using FLOAT_F16F16_NoBias_Rank2   = ConvTransposeTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false, 2>;

using QLINEAR_S8S8_WithBias_Rank1 = ConvTransposeTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, true, 1>;
using QLINEAR_S8S8_WithBias_Rank2 = ConvTransposeTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, true, 2>;
using QLINEAR_S8S8_NoBias_Rank1   = ConvTransposeTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, 1>;
using QLINEAR_S8S8_NoBias_Rank2   = ConvTransposeTestSuite<int8_t, int8_t, QTypeEnum::QLINEAR_ENUM, false, 2>;

using DYNAMIC_QLINEAR_S8F32_WithBias_Rank1 =
    ConvTransposeTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, true, 1>;
using DYNAMIC_QLINEAR_S8F32_WithBias_Rank2 =
    ConvTransposeTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, true, 2>;
using DYNAMIC_QLINEAR_S8F32_NoBias_Rank1 =
    ConvTransposeTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, 1>;
using DYNAMIC_QLINEAR_S8F32_NoBias_Rank2 =
    ConvTransposeTestSuite<int8_t, float, QTypeEnum::DYNAMIC_QLINEAR_ENUM, false, 2>;

// Test cases
TEST_P(FLOAT_F32F32_WithBias_Rank1, _) {}

TEST_P(FLOAT_F32F32_WithBias_Rank2, _) {}

TEST_P(FLOAT_F32F32_NoBias_Rank1, _) {}

TEST_P(FLOAT_F32F32_NoBias_Rank2, _) {}

TEST_P(FLOAT_F16F16_WithBias_Rank1, _) {}

TEST_P(FLOAT_F16F16_WithBias_Rank2, _) {}

TEST_P(FLOAT_F16F16_NoBias_Rank1, _) {}

TEST_P(FLOAT_F16F16_NoBias_Rank2, _) {}

TEST_P(QLINEAR_S8S8_WithBias_Rank1, _) {}

TEST_P(QLINEAR_S8S8_WithBias_Rank2, _) {}

TEST_P(QLINEAR_S8S8_NoBias_Rank1, _) {}

TEST_P(QLINEAR_S8S8_NoBias_Rank2, _) {}

TEST_P(DYNAMIC_QLINEAR_S8F32_WithBias_Rank1, _) {}

TEST_P(DYNAMIC_QLINEAR_S8F32_WithBias_Rank2, _) {}

TEST_P(DYNAMIC_QLINEAR_S8F32_NoBias_Rank1, _) {}

TEST_P(DYNAMIC_QLINEAR_S8F32_NoBias_Rank2, _) {}

// Instantiate test suites
INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         FLOAT_F32F32_WithBias_Rank1,
                         ::testing::ValuesIn(GenerateConvTransposeTestCasesRank1()),
                         GenerateConvTransposeTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         FLOAT_F32F32_WithBias_Rank2,
                         ::testing::ValuesIn(GenerateConvTransposeTestCasesRank2()),
                         GenerateConvTransposeTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         FLOAT_F32F32_NoBias_Rank1,
                         ::testing::ValuesIn(GenerateConvTransposeTestCasesRank1()),
                         GenerateConvTransposeTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         FLOAT_F32F32_NoBias_Rank2,
                         ::testing::ValuesIn(GenerateConvTransposeTestCasesRank2()),
                         GenerateConvTransposeTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         FLOAT_F16F16_WithBias_Rank1,
                         ::testing::ValuesIn(GenerateConvTransposeTestCasesRank1()),
                         GenerateConvTransposeTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         FLOAT_F16F16_WithBias_Rank2,
                         ::testing::ValuesIn(GenerateConvTransposeTestCasesRank2()),
                         GenerateConvTransposeTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         FLOAT_F16F16_NoBias_Rank1,
                         ::testing::ValuesIn(GenerateConvTransposeTestCasesRank1()),
                         GenerateConvTransposeTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         FLOAT_F16F16_NoBias_Rank2,
                         ::testing::ValuesIn(GenerateConvTransposeTestCasesRank2()),
                         GenerateConvTransposeTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         QLINEAR_S8S8_WithBias_Rank1,
                         ::testing::ValuesIn(GenerateConvTransposeTestCasesRank1()),
                         GenerateConvTransposeTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         QLINEAR_S8S8_WithBias_Rank2,
                         ::testing::ValuesIn(GenerateConvTransposeTestCasesRank2()),
                         GenerateConvTransposeTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         QLINEAR_S8S8_NoBias_Rank1,
                         ::testing::ValuesIn(GenerateConvTransposeTestCasesRank1()),
                         GenerateConvTransposeTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         QLINEAR_S8S8_NoBias_Rank2,
                         ::testing::ValuesIn(GenerateConvTransposeTestCasesRank2()),
                         GenerateConvTransposeTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         DYNAMIC_QLINEAR_S8F32_WithBias_Rank1,
                         ::testing::ValuesIn(GenerateConvTransposeTestCasesRank1()),
                         GenerateConvTransposeTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         DYNAMIC_QLINEAR_S8F32_WithBias_Rank2,
                         ::testing::ValuesIn(GenerateConvTransposeTestCasesRank2()),
                         GenerateConvTransposeTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         DYNAMIC_QLINEAR_S8F32_NoBias_Rank1,
                         ::testing::ValuesIn(GenerateConvTransposeTestCasesRank1()),
                         GenerateConvTransposeTestCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         DYNAMIC_QLINEAR_S8F32_NoBias_Rank2,
                         ::testing::ValuesIn(GenerateConvTransposeTestCasesRank2()),
                         GenerateConvTransposeTestCasesName);

// ============================================================================
// Non-square depthwise ConvTranspose (rank 2 only): exercises the exact geometry
// used by the robot afc_rd model decoders (non-square kernel, non-uniform stride,
// asymmetric pads) that the square-kernel suites above cannot express. Kept under
// the same "ConvTransposeTest" INSTANTIATE prefix so the ConvTransposeTest*
// GTest filter selects these cases.
//
// Params: B, C, H, W, KH, KW, SH, SW, PT, PL, PB, PR, T, G
// (depthwise cases set G == C == IC == OC).
using ConvTransposeNonSquareParams = std::tuple<int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t>;

template <typename in_type, typename out_type, QTypeEnum qtype, bool with_bias>
class ConvTransposeNonSquareTestSuite : public ::testing::TestWithParam<ConvTransposeNonSquareParams> {
  protected:
    void SetUp() override {
        int64_t B, C, H, W, KH, KW, SH, SW, PT, PL, PB, PR, T, G;
        std::tie(B, C, H, W, KH, KW, SH, SW, PT, PL, PB, PR, T, G) = GetParam();

        const int64_t IC = C;
        const int64_t OC = C;

        SpineConvTransposeOpTester<in_type, in_type, out_type, qtype> test(T);
        test.SetOpType("ConvTranspose");
        test.SetGroups(G);
        test.SetKernelShape({ static_cast<int>(KH), static_cast<int>(KW) });
        test.SetStrides({ static_cast<int>(SH), static_cast<int>(SW) });
        test.SetPads({ static_cast<int>(PT), static_cast<int>(PL), static_cast<int>(PB), static_cast<int>(PR) });

        if constexpr (qtype == QTypeEnum::FLOAT_ENUM) {
            if constexpr (with_bias) {
                test.GenerateRandomBiasF({ OC });
            }
            // weight layout [IC, OC / G, KH, KW]
            test.GenerateRandomWeightsF({ IC, OC / G, KH, KW });
            for (int i = 0; i < 5; i++) {
                test.GenerateRandomInputF({ B, H, W, IC });  // NHWC
                test.Run();
            }
        } else {
            GTEST_SKIP();
        }
    }
};

std::vector<ConvTransposeNonSquareParams> GenerateConvTransposeNonSquareDepthwiseCases() {
    std::vector<ConvTransposeNonSquareParams> test_cases;
    // afc_rd decoder geometry: KH=5 KW=2, SH=2 SW=1, pads {2,0,2,0}, depthwise G=C.
    // B, C, H, W, KH, KW, SH, SW, PT, PL, PB, PR, T, G
    test_cases.push_back(std::make_tuple(1, 64, 8, 64, 5, 2, 2, 1, 2, 0, 2, 0, 1, 64));
    test_cases.push_back(std::make_tuple(1, 64, 64, 64, 5, 2, 2, 1, 2, 0, 2, 0, 1, 64));
    test_cases.push_back(std::make_tuple(1, 2, 64, 64, 5, 2, 2, 1, 2, 0, 2, 0, 1, 2));
    // multi-thread
    test_cases.push_back(std::make_tuple(1, 64, 16, 64, 5, 2, 2, 1, 2, 0, 2, 0, 4, 64));
    // batch > 1
    test_cases.push_back(std::make_tuple(2, 32, 16, 32, 5, 2, 2, 1, 2, 0, 2, 0, 1, 32));
    return test_cases;
}

std::string GenerateConvTransposeNonSquareCasesName(
    const ::testing::TestParamInfo<ConvTransposeNonSquareParams> & info) {
    auto B  = std::get<0>(info.param);
    auto C  = std::get<1>(info.param);
    auto H  = std::get<2>(info.param);
    auto W  = std::get<3>(info.param);
    auto KH = std::get<4>(info.param);
    auto KW = std::get<5>(info.param);
    auto SH = std::get<6>(info.param);
    auto SW = std::get<7>(info.param);
    auto PT = std::get<8>(info.param);
    auto PL = std::get<9>(info.param);
    auto PB = std::get<10>(info.param);
    auto PR = std::get<11>(info.param);
    auto T  = std::get<12>(info.param);
    auto G  = std::get<13>(info.param);

    return "B" + std::to_string(B) + "_C" + std::to_string(C) + "_H" + std::to_string(H) + "_W" + std::to_string(W) +
           "_KH" + std::to_string(KH) + "_KW" + std::to_string(KW) + "_SH" + std::to_string(SH) + "_SW" +
           std::to_string(SW) + "_PT" + std::to_string(PT) + "_PL" + std::to_string(PL) + "_PB" + std::to_string(PB) +
           "_PR" + std::to_string(PR) + "_T" + std::to_string(T) + "_G" + std::to_string(G);
}

template class ConvTransposeNonSquareTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, true>;
template class ConvTransposeNonSquareTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false>;
template class ConvTransposeNonSquareTestSuite<float, float, QTypeEnum::FLOAT_ENUM, true>;
template class ConvTransposeNonSquareTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false>;

using FLOAT_F16F16_NonSquareDW_WithBias =
    ConvTransposeNonSquareTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, true>;
using FLOAT_F16F16_NonSquareDW_NoBias =
    ConvTransposeNonSquareTestSuite<_spe_fp16_, _spe_fp16_, QTypeEnum::FLOAT_ENUM, false>;
using FLOAT_F32F32_NonSquareDW_WithBias = ConvTransposeNonSquareTestSuite<float, float, QTypeEnum::FLOAT_ENUM, true>;
using FLOAT_F32F32_NonSquareDW_NoBias   = ConvTransposeNonSquareTestSuite<float, float, QTypeEnum::FLOAT_ENUM, false>;

TEST_P(FLOAT_F16F16_NonSquareDW_WithBias, _) {}

TEST_P(FLOAT_F16F16_NonSquareDW_NoBias, _) {}

TEST_P(FLOAT_F32F32_NonSquareDW_WithBias, _) {}

TEST_P(FLOAT_F32F32_NonSquareDW_NoBias, _) {}

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         FLOAT_F16F16_NonSquareDW_WithBias,
                         ::testing::ValuesIn(GenerateConvTransposeNonSquareDepthwiseCases()),
                         GenerateConvTransposeNonSquareCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         FLOAT_F16F16_NonSquareDW_NoBias,
                         ::testing::ValuesIn(GenerateConvTransposeNonSquareDepthwiseCases()),
                         GenerateConvTransposeNonSquareCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         FLOAT_F32F32_NonSquareDW_WithBias,
                         ::testing::ValuesIn(GenerateConvTransposeNonSquareDepthwiseCases()),
                         GenerateConvTransposeNonSquareCasesName);

INSTANTIATE_TEST_SUITE_P(ConvTransposeTest,
                         FLOAT_F32F32_NonSquareDW_NoBias,
                         ::testing::ValuesIn(GenerateConvTransposeNonSquareDepthwiseCases()),
                         GenerateConvTransposeNonSquareCasesName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
