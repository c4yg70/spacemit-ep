// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <vector>

#include "test_ops.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType> class SpineGridSampleOpTester : public SpineOptester {
  public:
    SpineGridSampleOpTester(int threads = 1) : SpineOptester(threads) { op_type_ = "GridSample"; }

    void SetMode(const std::string & mode) { mode_ = mode; }

    void SetAlignCorners(int64_t align_corners) { align_corners_ = align_corners; }

    void SetGridDataType(DLDataType grid_dtype) { grid_dtype_ = grid_dtype; }

    void SetInput(const SpineDims & shape, const std::vector<float> & values) {
        input_shape_ = shape;
        input_values_.resize(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            input_values_[i] = static_cast<ActType>(values[i]);
        }
    }

    void SetGrid(const SpineDims & shape, const std::vector<float> & values) {
        grid_shape_  = shape;
        grid_values_ = values;
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * x_tensor    = MakeTensor("X", true, false);
            auto * grid_tensor = MakeTensor("grid", true, false);
            input_tensors_.push_back(x_tensor);
            input_tensors_.push_back(grid_tensor);

            auto * node = MakeNode(op_type_, "GridSampleNode", { x_tensor, grid_tensor }, 1);
            node->AddAttribute("mode", mode_);
            node->AddAttribute("padding_mode", std::string("zeros"));
            node->AddAttribute("align_corners", static_cast<int>(align_corners_));

            auto & y_tensor = node->Output(0);
            output_tensors_.push_back(&y_tensor);
            AddOutputs(&y_tensor);

            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        auto input_dtype =
            std::is_same_v<ActType, float> ? ::spacemit::core::dtype::kFloat32 : ::spacemit::core::dtype::kFloat16;
        input_data.emplace(input_tensors_[0]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(input_dtype, input_shape_), input_values_.data()));
        if (grid_dtype_ == ::spacemit::core::dtype::kFloat16) {
            grid_values_f16_.resize(grid_values_.size());
            for (size_t i = 0; i < grid_values_.size(); ++i) {
                grid_values_f16_[i] = static_cast<_spe_fp16_>(grid_values_[i]);
            }
            input_data.emplace(
                input_tensors_[1]->Name(),
                ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(grid_dtype_, grid_shape_),
                                                      grid_values_f16_.data()));
        } else {
            input_data.emplace(
                input_tensors_[1]->Name(),
                ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(grid_dtype_, grid_shape_),
                                                      grid_values_.data()));
        }

        std::vector<ActType> expected;
        SpineDims            expected_shape;
        ComputeExpected(expected, expected_shape);

        Execute(input_data, output_data);

        auto & output_tensor = output_data.find(output_tensors_[0]->Name())->second;
        auto * pred          = reinterpret_cast<ActType *>(output_tensor.GetBufferRaw());
        CheckOutput<ActType>(pred, expected.data(), ShapeSize(output_tensor.tensor_info.shape),
                             ShapeSize(expected_shape), std::is_same_v<ActType, float> ? 1e-5 : 2e-2,
                             std::is_same_v<ActType, float> ? 1e-4 : 5e-2);
    }

  private:
    void ComputeExpected(std::vector<ActType> & expected, SpineDims & expected_shape) {
        expected_shape = { input_shape_[0], grid_shape_[1], grid_shape_[2], input_shape_[3] };
        expected.resize(static_cast<size_t>(ShapeSize(expected_shape)));

        const int64_t batch    = input_shape_[0];
        const int64_t input_h  = input_shape_[1];
        const int64_t input_w  = input_shape_[2];
        const int64_t channels = input_shape_[3];
        const int64_t output_h = expected_shape[1];
        const int64_t output_w = expected_shape[2];

        for (int64_t n = 0; n < batch; ++n) {
            for (int64_t h = 0; h < output_h; ++h) {
                for (int64_t w = 0; w < output_w; ++w) {
                    const int64_t grid_offset = ((n * output_h + h) * output_w + w) * 2;
                    const float   x_normal    = grid_values_[grid_offset + 0];
                    const float   y_normal    = grid_values_[grid_offset + 1];
                    float         x           = 0.0f;
                    float         y           = 0.0f;
                    if (align_corners_ != 0) {
                        x = ((x_normal + 1.0f) * 0.5f) * static_cast<float>(input_w - 1);
                        y = ((y_normal + 1.0f) * 0.5f) * static_cast<float>(input_h - 1);
                    } else {
                        x = ((x_normal + 1.0f) * static_cast<float>(input_w) - 1.0f) * 0.5f;
                        y = ((y_normal + 1.0f) * static_cast<float>(input_h) - 1.0f) * 0.5f;
                    }

                    for (int64_t c = 0; c < channels; ++c) {
                        float value = 0.0f;
                        if (mode_ == "nearest") {
                            const int64_t nearest_x = static_cast<int64_t>(std::nearbyint(x));
                            const int64_t nearest_y = static_cast<int64_t>(std::nearbyint(y));
                            if (nearest_y >= 0 && nearest_y < input_h && nearest_x >= 0 && nearest_x < input_w) {
                                const int64_t input_offset =
                                    ((n * input_h + nearest_y) * input_w + nearest_x) * channels + c;
                                value = static_cast<float>(input_values_[input_offset]);
                            }
                        } else {
                            const int64_t x0  = static_cast<int64_t>(std::floor(x));
                            const int64_t y0  = static_cast<int64_t>(std::floor(y));
                            const int64_t x1  = x0 + 1;
                            const int64_t y1  = y0 + 1;
                            const float   wx1 = x - static_cast<float>(x0);
                            const float   wy1 = y - static_cast<float>(y0);
                            const float   wx0 = 1.0f - wx1;
                            const float   wy0 = 1.0f - wy1;

                            auto sample = [&](int64_t sample_y, int64_t sample_x, float weight) {
                                if (sample_y < 0 || sample_y >= input_h || sample_x < 0 || sample_x >= input_w) {
                                    return;
                                }
                                const int64_t input_offset =
                                    ((n * input_h + sample_y) * input_w + sample_x) * channels + c;
                                value += static_cast<float>(input_values_[input_offset]) * weight;
                            };

                            sample(y0, x0, wy0 * wx0);
                            sample(y0, x1, wy0 * wx1);
                            sample(y1, x0, wy1 * wx0);
                            sample(y1, x1, wy1 * wx1);
                        }

                        const int64_t output_offset = ((n * output_h + h) * output_w + w) * channels + c;
                        expected[output_offset]     = static_cast<ActType>(value);
                    }
                }
            }
        }
    }

    std::string                                       op_type_;
    std::string                                       mode_{ "bilinear" };
    int64_t                                           align_corners_{ 0 };
    DLDataType                                        grid_dtype_{ ::spacemit::core::dtype::kFloat32 };
    SpineDims                                         input_shape_;
    SpineDims                                         grid_shape_;
    std::vector<ActType>                              input_values_;
    std::vector<float>                                grid_values_;
    std::vector<_spe_fp16_>                           grid_values_f16_;
    std::vector<::spacemit::framework::SpineTensor *> input_tensors_;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors_;
};

TEST(GridSampleTest, Float32Basic) {
    SpineGridSampleOpTester<float> tester;
    tester.SetAlignCorners(1);
    tester.SetInput({ 1, 2, 2, 1 }, { 1.0f, 2.0f, 3.0f, 4.0f });
    tester.SetGrid({ 1, 2, 2, 2 }, { -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 0.0f, 0.0f });
    tester.Run();
}

TEST(GridSampleTest, Float32ZeroPadding) {
    SpineGridSampleOpTester<float> tester;
    tester.SetAlignCorners(1);
    tester.SetInput({ 1, 2, 2, 1 }, { 1.0f, 2.0f, 3.0f, 4.0f });
    tester.SetGrid({ 1, 1, 3, 2 }, { -2.0f, -2.0f, 0.0f, 0.0f, 2.0f, 2.0f });
    tester.Run();
}

TEST(GridSampleTest, Float16MultiChannel) {
    SpineGridSampleOpTester<_spe_fp16_> tester;
    tester.SetAlignCorners(1);
    tester.SetGridDataType(::spacemit::core::dtype::kFloat16);
    tester.SetInput({ 1, 2, 2, 2 }, { 1.0f, 10.0f, 2.0f, 20.0f, 3.0f, 30.0f, 4.0f, 40.0f });
    tester.SetGrid({ 1, 1, 2, 2 }, { -1.0f, -1.0f, 0.5f, 0.5f });
    tester.Run();
}

TEST(GridSampleTest, Float32NearestAlignCorners0) {
    SpineGridSampleOpTester<float> tester;
    tester.SetMode("nearest");
    tester.SetAlignCorners(0);
    tester.SetInput({ 1, 2, 2, 1 }, { 1.0f, 2.0f, 3.0f, 4.0f });
    tester.SetGrid({ 1, 1, 3, 2 }, { -1.0f, -1.0f, 0.1f, 0.1f, 0.9f, 0.9f });
    tester.Run();
}

TEST(GridSampleTest, Float32BilinearAlignCorners0) {
    SpineGridSampleOpTester<float> tester;
    tester.SetAlignCorners(0);
    tester.SetInput({ 1, 2, 2, 1 }, { 1.0f, 2.0f, 3.0f, 4.0f });
    tester.SetGrid({ 1, 1, 2, 2 }, { -0.5f, -0.5f, 0.5f, 0.5f });
    tester.Run();
}

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
