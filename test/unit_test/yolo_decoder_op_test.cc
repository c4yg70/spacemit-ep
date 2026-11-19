// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#include "test_ops.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

struct YoloDecoderTestParam {
    int64_t threads;
    int64_t batch;
    int64_t num_class;
    int64_t reg_max;
    int64_t width;
};

void PrintTo(const YoloDecoderTestParam & param, std::ostream * os) {
    *os << "YoloDecoderTestParam{";
    *os << "threads=" << param.threads;
    *os << ", batch=" << param.batch;
    *os << ", num_class=" << param.num_class;
    *os << ", reg_max=" << param.reg_max;
    *os << ", width=" << param.width;
    *os << '}';
}

template <typename ActType> class SpineYoloDecoderOpTester : public SpineOptester {
  public:
    explicit SpineYoloDecoderOpTester(int64_t threads) : SpineOptester(threads) {}

    void SetShape(int64_t batch, int64_t num_class, int64_t reg_max, int64_t width) {
        batch_     = batch;
        num_class_ = num_class;
        reg_max_   = reg_max;
        width_     = width;
    }

    void GenerateInputs() {
        GenerateRandom(class_bbox_raw_, { batch_, num_class_ + 4 * reg_max_, width_ }, static_cast<ActType>(-2.0f),
                       static_cast<ActType>(2.0f));
        GenerateRandom(dfl_decode_weight_, { reg_max_ }, static_cast<ActType>(0.0f),
                       static_cast<ActType>(reg_max_ - 1));
        GenerateRandom(left_top_offset_, { 1, 2, width_ }, static_cast<ActType>(0.0f), static_cast<ActType>(32.0f));
        GenerateRandom(right_bottom_offset_, { 1, 2, width_ }, static_cast<ActType>(0.0f), static_cast<ActType>(32.0f));
        GenerateRandom(grid_restore_scale_, { 1, width_ }, static_cast<ActType>(0.5f), static_cast<ActType>(4.0f));
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * class_bbox_raw_tensor      = MakeTensor("class_bbox_raw", true, false);
            auto * dfl_decode_weight_tensor   = MakeTensor("dfl_decode_weight", true, false);
            auto * left_top_offset_tensor     = MakeTensor("left_top_offset", true, false);
            auto * right_bottom_offset_tensor = MakeTensor("right_bottom_offset", true, false);
            auto * grid_restore_scale_tensor  = MakeTensor("grid_restore_scale", true, false);

            auto * yolo_decoder_node =
                MakeNode("YoloDecode", "YoloDecoderNode",
                         { class_bbox_raw_tensor, dfl_decode_weight_tensor, left_top_offset_tensor,
                           right_bottom_offset_tensor, grid_restore_scale_tensor },
                         1);
            yolo_decoder_node->AddAttribute("num_class", static_cast<int>(num_class_));
            yolo_decoder_node->AddAttribute("reg_max", static_cast<int>(reg_max_));

            auto & output_tensor = yolo_decoder_node->Output(0);
            AddOutputs(&output_tensor);
            output_tensors_.push_back(&output_tensor);
            input_tensors_ = { class_bbox_raw_tensor, dfl_decode_weight_tensor, left_top_offset_tensor,
                               right_bottom_offset_tensor, grid_restore_scale_tensor };

            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;
        DLDataType                                                                            dtype =
            std::is_same_v<ActType, float> ? ::spacemit::core::dtype::kFloat32 : ::spacemit::core::dtype::kFloat16;
        input_data.emplace(
            input_tensors_[0]->Name(),
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(dtype, class_bbox_raw_.shape_),
                                                  class_bbox_raw_.data_.get()));
        input_data.emplace(input_tensors_[1]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(dtype, dfl_decode_weight_.shape_),
                               dfl_decode_weight_.data_.get()));
        input_data.emplace(
            input_tensors_[2]->Name(),
            ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(dtype, left_top_offset_.shape_),
                                                  left_top_offset_.data_.get()));
        input_data.emplace(input_tensors_[3]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(dtype, right_bottom_offset_.shape_),
                               right_bottom_offset_.data_.get()));
        input_data.emplace(input_tensors_[4]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(dtype, grid_restore_scale_.shape_),
                               grid_restore_scale_.data_.get()));

        ComputeExpectedOutput();
        Execute(input_data, output_data);

        auto & output_name = output_tensors_[0]->Name();
        ASSERT_TRUE(output_data.find(output_name) != output_data.end());
        auto & output_tensor = output_data.find(output_name)->second;
        ASSERT_EQ(output_tensor.tensor_info.shape, output_shape_);

        auto * output_pred = reinterpret_cast<ActType *>(output_tensor.GetBufferRaw());
        CheckOutput<ActType>(output_pred, output_ref_.get(), ShapeSize(output_shape_), ShapeSize(output_shape_));
    }

  private:
    int64_t batch_{ 1 };
    int64_t num_class_{ 80 };
    int64_t reg_max_{ 16 };
    int64_t width_{ 8400 };

    FloatTensor<ActType>                              class_bbox_raw_;
    FloatTensor<ActType>                              dfl_decode_weight_;
    FloatTensor<ActType>                              left_top_offset_;
    FloatTensor<ActType>                              right_bottom_offset_;
    FloatTensor<ActType>                              grid_restore_scale_;
    IAllocatorUniquePtr<ActType>                      output_ref_;
    SpineDims                                         output_shape_;
    std::vector<::spacemit::framework::SpineTensor *> input_tensors_;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors_;

    int64_t InputOffset(int64_t batch, int64_t channel, int64_t w) const {
        return (batch * (num_class_ + 4 * reg_max_) + channel) * width_ + w;
    }

    int64_t OutputOffset(int64_t batch, int64_t channel, int64_t w) const {
        return (batch * (num_class_ + 4) + channel) * width_ + w;
    }

    void ComputeExpectedOutput() {
        output_shape_              = { batch_, num_class_ + 4, width_ };
        const int64_t output_numel = ShapeSize(output_shape_);
        output_ref_                = TestAllocator::MakeUniquePtr<ActType>(allocator_, output_numel);

        std::vector<float> decoded(4);
        const ActType *    class_bbox_raw_data      = class_bbox_raw_.data_.get();
        const ActType *    dfl_decode_weight_data   = dfl_decode_weight_.data_.get();
        const ActType *    left_top_offset_data     = left_top_offset_.data_.get();
        const ActType *    right_bottom_offset_data = right_bottom_offset_.data_.get();
        const ActType *    grid_restore_scale_data  = grid_restore_scale_.data_.get();
        ActType *          output_ref_data          = output_ref_.get();
        for (int64_t b = 0; b < batch_; ++b) {
            for (int64_t w = 0; w < width_; ++w) {
                for (int64_t side = 0; side < 4; ++side) {
                    float max_value = -std::numeric_limits<float>::infinity();
                    for (int64_t r = 0; r < reg_max_; ++r) {
                        const int64_t channel = side * reg_max_ + r;
                        max_value =
                            std::max(max_value, static_cast<float>(class_bbox_raw_data[InputOffset(b, channel, w)]));
                    }

                    float exp_sum     = 0.0f;
                    float decoded_tmp = 0.0f;
                    for (int64_t r = 0; r < reg_max_; ++r) {
                        const int64_t channel = side * reg_max_ + r;
                        const float   prob =
                            std::exp(static_cast<float>(class_bbox_raw_data[InputOffset(b, channel, w)]) - max_value);
                        exp_sum += prob;
                        decoded_tmp += prob * static_cast<float>(dfl_decode_weight_data[r]);
                    }
                    decoded[side] = decoded_tmp / exp_sum;
                }

                // x86 _spe_fp16_ member ops vs implicit float conversion are
                // ambiguous on GCC 13; keep the golden bbox math in float.
                const float sub0 = static_cast<float>(left_top_offset_data[w]) - static_cast<float>(decoded[0]);
                const float sub1 =
                    static_cast<float>(left_top_offset_data[width_ + w]) - static_cast<float>(decoded[1]);
                const float add0 = static_cast<float>(right_bottom_offset_data[w]) + static_cast<float>(decoded[2]);
                const float add1 =
                    static_cast<float>(right_bottom_offset_data[width_ + w]) + static_cast<float>(decoded[3]);
                const float scale                      = static_cast<float>(grid_restore_scale_data[w]);
                output_ref_data[OutputOffset(b, 0, w)] = static_cast<ActType>(((sub0 + add0) * 0.5f) * scale);
                output_ref_data[OutputOffset(b, 1, w)] = static_cast<ActType>(((sub1 + add1) * 0.5f) * scale);
                output_ref_data[OutputOffset(b, 2, w)] = static_cast<ActType>((add0 - sub0) * scale);
                output_ref_data[OutputOffset(b, 3, w)] = static_cast<ActType>((add1 - sub1) * scale);

                for (int64_t c = 0; c < num_class_; ++c) {
                    const int64_t channel = 4 * reg_max_ + c;
                    const float   value   = static_cast<float>(class_bbox_raw_data[InputOffset(b, channel, w)]);
                    output_ref_data[OutputOffset(b, 4 + c, w)] = static_cast<ActType>(1.0f / (1.0f + std::exp(-value)));
                }
            }
        }
    }
};

class YoloDecoderTest : public ::testing::TestWithParam<YoloDecoderTestParam> {};

template <typename ActType> class SpineYoloDecoderTypedTest : public ::testing::TestWithParam<YoloDecoderTestParam> {
  protected:
    void RunCase() {
        const auto &                      param = this->GetParam();
        SpineYoloDecoderOpTester<ActType> tester(param.threads);
        tester.SetShape(param.batch, param.num_class, param.reg_max, param.width);
        tester.GenerateInputs();
        tester.Run();
    }
};

class YoloDecoderF32Test : public SpineYoloDecoderTypedTest<float> {};

TEST_P(YoloDecoderF32Test, Cases) {
    RunCase();
}

INSTANTIATE_TEST_SUITE_P(YoloDecoderParameterizedCases,
                         YoloDecoderF32Test,
                         ::testing::Values(YoloDecoderTestParam{ 4, 1, 80, 16, 8400 },
                                           YoloDecoderTestParam{ 4, 4, 80, 16, 8400 }));

class YoloDecoderF16Test : public SpineYoloDecoderTypedTest<_spe_fp16_> {};

TEST_P(YoloDecoderF16Test, Cases) {
    RunCase();
}

INSTANTIATE_TEST_SUITE_P(YoloDecoderParameterizedCases,
                         YoloDecoderF16Test,
                         ::testing::Values(YoloDecoderTestParam{ 4, 1, 80, 16, 8400 },
                                           YoloDecoderTestParam{ 4, 4, 80, 16, 8400 }));

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
