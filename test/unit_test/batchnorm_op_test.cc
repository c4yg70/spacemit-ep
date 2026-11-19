// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_batchnorm.h"
#include "test_ops.h"
#include "gtest/gtest.h"
#include <cmath>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType> class SpineBatchNormTester : public SpineOptester {
  public:
    SpineBatchNormTester(int64_t threads = 1) : SpineOptester(threads) {}

    void SetEpsilon(float epsilon) { epsilon_ = epsilon; }

    void GenerateRandomInput(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        GenerateRandom(X_, shape, static_cast<ActType>(range_min), static_cast<ActType>(range_max));

        // For NHWC layout, channel is the last dimension
        int64_t channels = shape[shape.size() - 1];

        // Generate scale (gamma), bias (beta), mean, and var
        GenerateRandom(scale_, { channels }, static_cast<ActType>(0.5f), static_cast<ActType>(1.5f));
        GenerateRandom(bias_, { channels }, static_cast<ActType>(-0.5f), static_cast<ActType>(0.5f));
        GenerateRandom(mean_, { channels }, static_cast<ActType>(-1.0f), static_cast<ActType>(1.0f));
        // Variance must be positive
        GenerateRandom(var_, { channels }, static_cast<ActType>(0.1f), static_cast<ActType>(2.0f));
    }

    void Run() {
        if (!IsExecutorCreated()) {
            // Create input tensors
            auto * input_tensor = MakeTensor("input", true, false);
            auto * scale_tensor = MakeTensor("scale", true, false);
            auto * bias_tensor  = MakeTensor("bias", true, false);
            auto * mean_tensor  = MakeTensor("mean", true, false);
            auto * var_tensor   = MakeTensor("var", true, false);

            input_tensors.push_back(input_tensor);
            input_tensors.push_back(scale_tensor);
            input_tensors.push_back(bias_tensor);
            input_tensors.push_back(mean_tensor);
            input_tensors.push_back(var_tensor);

            AddlInitializers(scale_tensor);
            AddlInitializers(bias_tensor);
            AddlInitializers(mean_tensor);
            AddlInitializers(var_tensor);

            // Create BatchNormalization node
            auto * batchnorm_node = MakeNode(op_type_, "batchnorm_node",
                                             { input_tensor, scale_tensor, bias_tensor, mean_tensor, var_tensor }, 1);

            batchnorm_node->AddAttribute("epsilon", epsilon_);

            auto & output_tensor = batchnorm_node->Output(0);
            output_tensors.push_back(&output_tensor);
            AddOutputs(&output_tensor);

            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        // Prepare input data
        if constexpr (std::is_same_v<ActType, float>) {
            input_data.emplace(input_tensors[0]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, X_.shape_),
                                   X_.data_.get()));
            input_data.emplace(input_tensors[1]->Name(), ::spacemit::framework::OnnxTensorData(
                                                             ::spacemit::framework::OnnxTensorInfo(
                                                                 ::spacemit::core::dtype::kFloat32, scale_.shape_),
                                                             scale_.data_.get()));
            input_data.emplace(input_tensors[2]->Name(), ::spacemit::framework::OnnxTensorData(
                                                             ::spacemit::framework::OnnxTensorInfo(
                                                                 ::spacemit::core::dtype::kFloat32, bias_.shape_),
                                                             bias_.data_.get()));
            input_data.emplace(input_tensors[3]->Name(), ::spacemit::framework::OnnxTensorData(
                                                             ::spacemit::framework::OnnxTensorInfo(
                                                                 ::spacemit::core::dtype::kFloat32, mean_.shape_),
                                                             mean_.data_.get()));
            input_data.emplace(input_tensors[4]->Name(), ::spacemit::framework::OnnxTensorData(
                                                             ::spacemit::framework::OnnxTensorInfo(
                                                                 ::spacemit::core::dtype::kFloat32, var_.shape_),
                                                             var_.data_.get()));
        } else if constexpr (std::is_same_v<ActType, _spe_fp16_>) {
            input_data.emplace(input_tensors[0]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, X_.shape_),
                                   X_.data_.get()));
            input_data.emplace(input_tensors[1]->Name(), ::spacemit::framework::OnnxTensorData(
                                                             ::spacemit::framework::OnnxTensorInfo(
                                                                 ::spacemit::core::dtype::kFloat16, scale_.shape_),
                                                             scale_.data_.get()));
            input_data.emplace(input_tensors[2]->Name(), ::spacemit::framework::OnnxTensorData(
                                                             ::spacemit::framework::OnnxTensorInfo(
                                                                 ::spacemit::core::dtype::kFloat16, bias_.shape_),
                                                             bias_.data_.get()));
            input_data.emplace(input_tensors[3]->Name(), ::spacemit::framework::OnnxTensorData(
                                                             ::spacemit::framework::OnnxTensorInfo(
                                                                 ::spacemit::core::dtype::kFloat16, mean_.shape_),
                                                             mean_.data_.get()));
            input_data.emplace(input_tensors[4]->Name(), ::spacemit::framework::OnnxTensorData(
                                                             ::spacemit::framework::OnnxTensorInfo(
                                                                 ::spacemit::core::dtype::kFloat16, var_.shape_),
                                                             var_.data_.get()));
        } else {
            throw std::invalid_argument("Unsupported data type");
        }

        // Run inference
        Execute(input_data, output_data);

        SpineDims Y_shape;
        ComputeReference(Y_shape);

        auto & output_name = output_tensors[0]->Name();
        ASSERT_TRUE(output_data.find(output_name) != output_data.end())
            << "output name " << output_name << " not found";

        auto & output_tensor = output_data.find(output_name)->second;

        auto   output_numel      = ShapeSize(Y_shape);
        auto   pred_output_numel = ShapeSize(output_tensor.tensor_info.shape);
        auto * output_pred       = reinterpret_cast<ActType *>(output_tensor.GetBufferRaw());
        auto * output_ref        = reinterpret_cast<ActType *>(Y_Ref_.get());

        CheckOutput<ActType>(output_pred, output_ref, output_numel, pred_output_numel);
    }

  private:
    void ComputeReference(SpineDims & Y_shape) {
        // Compute reference output using the BatchNormalization formula (inference mode)
        // y = scale * (x - mean) / sqrt(var + epsilon) + bias

        auto &  input_shape = X_.shape_;
        int64_t input_rank  = input_shape.size();

        // For NHWC layout
        int64_t batch_size = input_shape[0];
        int64_t channels   = input_shape[input_rank - 1];

        // Calculate spatial size
        int64_t spatial_size = 1;
        for (size_t i = 1; i < input_rank - 1; ++i) {
            spatial_size *= input_shape[i];
        }

        Y_shape                    = input_shape;
        int64_t output_shape_numel = ShapeSize(input_shape);
        if (Y_Ref_size_ < output_shape_numel) {
            Y_Ref_      = TestAllocator::MakeUniquePtr<ActType>(allocator_, output_shape_numel);
            Y_Ref_size_ = output_shape_numel;
        }

        ActType * X_data     = X_.data_.get();
        ActType * Y_ref_data = Y_Ref_.get();
        ActType * scale_data = scale_.data_.get();
        ActType * bias_data  = bias_.data_.get();
        ActType * mean_data  = mean_.data_.get();
        ActType * var_data   = var_.data_.get();

        // Precompute alpha and beta for each channel
        // alpha = scale / sqrt(var + epsilon)
        // beta = bias - scale * mean / sqrt(var + epsilon)
        std::vector<float> alpha(channels);
        std::vector<float> beta(channels);

        for (int64_t c = 0; c < channels; ++c) {
            float scale_val = static_cast<float>(scale_data[c]);
            float bias_val  = static_cast<float>(bias_data[c]);
            float mean_val  = static_cast<float>(mean_data[c]);
            float var_val   = static_cast<float>(var_data[c]);
            float inv_std   = 1.0f / std::sqrt(var_val + epsilon_);
            alpha[c]        = scale_val * inv_std;
            beta[c]         = bias_val - scale_val * mean_val * inv_std;
        }

        // Apply BatchNorm: y = alpha * x + beta
        // In NHWC layout, data is organized as: [batch][spatial_pos][channel]
        for (int64_t n = 0; n < batch_size; ++n) {
            for (int64_t s = 0; s < spatial_size; ++s) {
                int64_t base_offset = n * spatial_size * channels + s * channels;
                for (int64_t c = 0; c < channels; ++c) {
                    int64_t idx     = base_offset + c;
                    float   x_val   = static_cast<float>(X_data[idx]);
                    Y_ref_data[idx] = static_cast<ActType>(alpha[c] * x_val + beta[c]);
                }
            }
        }
    }

    FloatTensor<ActType>         X_;
    FloatTensor<ActType>         scale_;
    FloatTensor<ActType>         bias_;
    FloatTensor<ActType>         mean_;
    FloatTensor<ActType>         var_;
    IAllocatorUniquePtr<ActType> Y_Ref_;
    size_t                       Y_Ref_size_{ 0 };
    float                        epsilon_{ 1e-5f };

    std::string                                       op_type_ = "BatchNormalization";
    std::vector<::spacemit::framework::SpineTensor *> input_tensors;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors;
};

// Generate test cases for BatchNormalization
// Each tuple: (shape_idx, epsilon_idx, threads)
using BatchNormParam = std::tuple<int64_t, int64_t, int64_t>;

static const std::vector<std::vector<int64_t>> & GetBatchNormShapes() {
    static const std::vector<std::vector<int64_t>> shapes = {
        { 2, 4, 4, 3 }, // Basic NHWC
        { 1, 8, 8, 16 }, // Single batch
        { 4, 7, 7, 32 }, // Multi-batch odd spatial
        { 2, 5, 5, 64 }, // Large channel
        { 2, 14, 14, 128 }, // Large spatial and channel
        { 2, 2, 2, 8 }, // Small spatial
        { 2, 1, 1, 64 }, // 1x1 spatial (like after global pooling)
        { 2, 10, 16 }, // 3D input
        { 1, 1, 1, 256 }, // Minimal spatial large channel
        { 4, 3, 5, 53 }, // Odd dimensions
        { 2, 5, 5, 256 }, // Large channel fp16 friendly
    };
    return shapes;
}

static const std::vector<float> & GetBatchNormEpsilons() {
    static const std::vector<float> epsilons = { 1e-5f, 1e-3f };
    return epsilons;
}

static std::vector<BatchNormParam> GenerateBatchNormTestCases() {
    std::vector<BatchNormParam> test_cases;
    const auto &                shapes   = GetBatchNormShapes();
    const auto &                epsilons = GetBatchNormEpsilons();
    const std::vector<int64_t>  T_RANGE  = { 1, 2, 4 };

    for (int64_t si = 0; si < static_cast<int64_t>(shapes.size()); ++si) {
        for (int64_t ei = 0; ei < static_cast<int64_t>(epsilons.size()); ++ei) {
            for (auto T : T_RANGE) {
                test_cases.emplace_back(si, ei, T);
            }
        }
    }

    return test_cases;
}

static std::string GenerateBatchNormTestCasesName(const ::testing::TestParamInfo<BatchNormParam> & info) {
    auto         si    = std::get<0>(info.param);
    auto         ei    = std::get<1>(info.param);
    auto         T     = std::get<2>(info.param);
    const auto & shape = GetBatchNormShapes()[si];

    std::string shape_str = "S";
    for (size_t i = 0; i < shape.size(); ++i) {
        shape_str += std::to_string(shape[i]);
        if (i + 1 < shape.size()) {
            shape_str += "x";
        }
    }

    return shape_str + "_Eps" + std::to_string(ei) + "_T" + std::to_string(T);
}

template <typename ActType> class BatchNormTestSuite : public ::testing::TestWithParam<BatchNormParam> {
  protected:
    void SetUp() override {
        int64_t si, ei, threads;
        std::tie(si, ei, threads) = GetParam();

        const auto & shape   = GetBatchNormShapes()[si];
        float        epsilon = GetBatchNormEpsilons()[ei];

        SpineBatchNormTester<ActType> tester(threads);
        tester.SetEpsilon(epsilon);

        for (int i = 0; i < 5; i++) {
            tester.GenerateRandomInput(shape);
            tester.Run();
        }
    }
};

// Define test suites for float32 and float16
using BATCHNORM_F32 = BatchNormTestSuite<float>;
using BATCHNORM_F16 = BatchNormTestSuite<_spe_fp16_>;

TEST_P(BATCHNORM_F32, _) {}

TEST_P(BATCHNORM_F16, _) {}

INSTANTIATE_TEST_SUITE_P(BatchNormTest,
                         BATCHNORM_F32,
                         ::testing::ValuesIn(GenerateBatchNormTestCases()),
                         GenerateBatchNormTestCasesName);

INSTANTIATE_TEST_SUITE_P(BatchNormTest,
                         BATCHNORM_F16,
                         ::testing::ValuesIn(GenerateBatchNormTestCases()),
                         GenerateBatchNormTestCasesName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
