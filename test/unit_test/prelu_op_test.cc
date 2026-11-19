// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_ops.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType> class SpinePReluOpTester : public SpineOptester {
  public:
    explicit SpinePReluOpTester(int64_t threads = 1) : SpineOptester(threads) {}

    void GenerateRandomInputX(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        GenerateRandom(X_, shape, static_cast<ActType>(range_min), static_cast<ActType>(range_max));
    }

    void GenerateRandomInputSlope(const SpineDims & shape, float range_min = 0.01f, float range_max = 1.0f) {
        GenerateRandom(Slope_, shape, static_cast<ActType>(range_min), static_cast<ActType>(range_max));
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * x_tensor     = MakeTensor("x", true, false);
            auto * slope_tensor = MakeTensor("slope", true, false);
            input_tensors_      = { x_tensor, slope_tensor };

            auto * prelu_node = MakeNode("PRelu", "prelu_node", input_tensors_, 1);
            auto & y_tensor   = prelu_node->Output(0);
            output_tensors_   = { &y_tensor };

            AddOutputs(&y_tensor);
            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        DLDataType dtype =
            std::is_same_v<ActType, float> ? ::spacemit::core::dtype::kFloat32 : ::spacemit::core::dtype::kFloat16;
        input_data.emplace(input_tensors_[0]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(dtype, X_.shape_), X_.data_.get()));
        input_data.emplace(input_tensors_[1]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(dtype, Slope_.shape_), Slope_.data_.get()));

        SpineDims y_shape;
        ComputeExpectedOutput(y_shape);

        Execute(input_data, output_data);

        auto & output_name = output_tensors_[0]->Name();
        ASSERT_TRUE(output_data.find(output_name) != output_data.end())
            << "output name " << output_name << " not found";

        auto & output_tensor = output_data.find(output_name)->second;
        auto * output_pred   = reinterpret_cast<ActType *>(output_tensor.GetBufferRaw());
        auto * output_ref    = Y_Ref_.get();

        auto output_numel = ShapeSize(y_shape);
        auto pred_numel   = ShapeSize(output_tensor.tensor_info.shape);
        CheckOutput<ActType>(output_pred, output_ref, pred_numel, output_numel);
    }

  private:
    FloatTensor<ActType>         X_;
    FloatTensor<ActType>         Slope_;
    IAllocatorUniquePtr<ActType> Y_Ref_;
    size_t                       Y_Ref_size_{ 0 };

    std::vector<::spacemit::framework::SpineTensor *> input_tensors_;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors_;

    static SpineDims BroadcastShape(const SpineDims & x_shape, const SpineDims & slope_shape) {
        size_t    rank = std::max(x_shape.size(), slope_shape.size());
        SpineDims y_shape(rank, 1);

        for (size_t i = 0; i < rank; ++i) {
            int64_t x_dim     = (i < x_shape.size()) ? x_shape[x_shape.size() - 1 - i] : 1;
            int64_t slope_dim = (i < slope_shape.size()) ? slope_shape[slope_shape.size() - 1 - i] : 1;
            if (x_dim != slope_dim && x_dim != 1 && slope_dim != 1) {
                SPINE_THROW_EX("PRelu test broadcast shape invalid at dim {0}: x={1}, slope={2}", i, x_dim, slope_dim);
            }
            y_shape[rank - 1 - i] = std::max(x_dim, slope_dim);
        }
        return y_shape;
    }

    static SpineDims ComputeExpandShapeStride(const SpineDims & input_shape, const SpineDims & output_shape) {
        auto      rank = output_shape.size();
        SpineDims input_expand_shape(rank, 1);

        size_t in_rank = input_shape.size();
        for (size_t i = 0; i < in_rank; ++i) {
            input_expand_shape[rank - in_rank + i] = input_shape[i];
        }

        std::vector<int64_t> input_expand_stride(rank, 1);
        for (int64_t i = static_cast<int64_t>(rank) - 2; i >= 0; --i) {
            input_expand_stride[i] = input_expand_stride[i + 1] * input_expand_shape[i + 1];
        }

        SpineDims expand_shape_stride(rank, 0);
        for (size_t i = 0; i < rank; ++i) {
            expand_shape_stride[i] = (input_expand_shape[i] == output_shape[i]) ? input_expand_stride[i] : 0;
        }

        return expand_shape_stride;
    }

    static int64_t ComputeInputIndex(int64_t           output_index,
                                     const SpineDims & output_shape,
                                     const SpineDims & input_shape,
                                     const SpineDims & expand_shape_stride) {
        int64_t input_index = 0;
        int64_t temp_index  = output_index;

        for (int64_t i = static_cast<int64_t>(output_shape.size()) - 1; i >= 0; --i) {
            int64_t dim = output_shape[i];
            int64_t pos = temp_index % dim;
            temp_index /= dim;
            input_index += pos * expand_shape_stride[i];
        }

        return input_index % ShapeSize(input_shape);
    }

    void ComputeExpectedOutput(SpineDims & y_shape) {
        y_shape = BroadcastShape(X_.shape_, Slope_.shape_);

        const int64_t output_numel = ShapeSize(y_shape);
        if (Y_Ref_size_ < static_cast<size_t>(output_numel)) {
            Y_Ref_      = TestAllocator::MakeUniquePtr<ActType>(allocator_, output_numel);
            Y_Ref_size_ = output_numel;
        }

        auto x_stride     = ComputeExpandShapeStride(X_.shape_, y_shape);
        auto slope_stride = ComputeExpandShapeStride(Slope_.shape_, y_shape);

        const ActType * x_data     = X_.data_.get();
        const ActType * slope_data = Slope_.data_.get();
        ActType *       y_ref      = Y_Ref_.get();

        for (int64_t i = 0; i < output_numel; ++i) {
            const int64_t x_idx     = ComputeInputIndex(i, y_shape, X_.shape_, x_stride);
            const int64_t slope_idx = ComputeInputIndex(i, y_shape, Slope_.shape_, slope_stride);

            ActType xv = x_data[x_idx];
            ActType sv = slope_data[slope_idx];
            y_ref[i]   = (xv >= static_cast<ActType>(0)) ? xv : static_cast<ActType>(xv * sv);
        }
    }
};

struct PReluCase {
    std::string name;
    int64_t     threads;
    SpineDims   x_shape;
    SpineDims   slope_shape;
    int         iters;
};

static std::vector<PReluCase> GeneratePReluCases() {
    return {
        // base
        { "Base_FullShape_T1",     1, { 1, 16, 16, 32 }, { 1, 16, 16, 32 }, 5 },
        // scalar slope broadcast
        { "Broadcast_Scalar_T1",   1, { 1, 16, 16, 32 }, { 1 },             5 },
        // channel slope broadcast NHWC
        { "Broadcast_ChannelC_T1", 1, { 1, 16, 16, 32 }, { 32 },            5 },
        // multithread + channel slope
        { "Broadcast_ChannelC_T4", 4, { 1, 32, 32, 64 }, { 64 },            5 },
        { "Broadcast_ChannelC_T8", 8, { 2, 32, 32, 64 }, { 64 },            5 },
    };
}

static std::string GeneratePReluCaseName(const ::testing::TestParamInfo<PReluCase> & info) {
    return info.param.name;
}

class PReluF32TestSuite : public ::testing::TestWithParam<PReluCase> {
  protected:
    void SetUp() override {
        const auto & c = GetParam();

        SpinePReluOpTester<float> test(c.threads);
        for (int i = 0; i < c.iters; ++i) {
            test.GenerateRandomInputX(c.x_shape);
            test.GenerateRandomInputSlope(c.slope_shape);
            test.Run();
        }
    }
};

TEST_P(PReluF32TestSuite, _) {}

INSTANTIATE_TEST_SUITE_P(PReluOp, PReluF32TestSuite, ::testing::ValuesIn(GeneratePReluCases()), GeneratePReluCaseName);

class PReluF16TestSuite : public ::testing::TestWithParam<PReluCase> {
  protected:
    void SetUp() override {
        const auto & c = GetParam();

        SpinePReluOpTester<_spe_fp16_> test(c.threads);
        for (int i = 0; i < c.iters; ++i) {
            test.GenerateRandomInputX(c.x_shape);
            test.GenerateRandomInputSlope(c.slope_shape);
            test.Run();
        }
    }
};

TEST_P(PReluF16TestSuite, _) {}

INSTANTIATE_TEST_SUITE_P(PReluOp, PReluF16TestSuite, ::testing::ValuesIn(GeneratePReluCases()), GeneratePReluCaseName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
