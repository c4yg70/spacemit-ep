// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_group_normalization.h"
#include "test_ops.h"
#include "gtest/gtest.h"
#include <cmath>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType> class SpineGroupNormalizationTester : public SpineOptester {
  public:
    SpineGroupNormalizationTester(int64_t threads = 1) : SpineOptester(threads) {}

    void SetEpsilon(float epsilon) { epsilon_ = epsilon; }

    void SetNumGroups(int64_t num_groups) { num_groups_ = num_groups; }

    /// When per_group_scale_bias is true, scale/bias shape is [num_groups] (opset 18 style);
    /// otherwise [C] (opset 21 style, default).
    void SetPerGroupScaleBias(bool per_group) { per_group_scale_bias_ = per_group; }

    void GenerateRandomInput(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        GenerateRandom(X_, shape, static_cast<ActType>(range_min), static_cast<ActType>(range_max));

        // For NHWC layout, channel is the last dimension
        int64_t channels = shape[shape.size() - 1];

        // Generate scale and bias
        if (per_group_scale_bias_) {
            // opset 18: scale/bias shape is [num_groups]
            GenerateRandom(scale_, { num_groups_ }, static_cast<ActType>(0.5f), static_cast<ActType>(1.5f));
            GenerateRandom(bias_, { num_groups_ }, static_cast<ActType>(-0.5f), static_cast<ActType>(0.5f));
        } else {
            // opset 21: scale/bias shape is [C]
            GenerateRandom(scale_, { channels }, static_cast<ActType>(0.5f), static_cast<ActType>(1.5f));
            GenerateRandom(bias_, { channels }, static_cast<ActType>(-0.5f), static_cast<ActType>(0.5f));
        }
    }

    void Run() {
        if (!IsExecutorCreated()) {
            // Create input tensors
            auto * input_tensor = MakeTensor("input", true, false);
            auto * scale_tensor = MakeTensor("scale", true, false);
            auto * bias_tensor  = MakeTensor("bias", true, false);

            input_tensors.push_back(input_tensor);
            input_tensors.push_back(scale_tensor);
            input_tensors.push_back(bias_tensor);

            AddlInitializers(scale_tensor);
            AddlInitializers(bias_tensor);

            // Create GroupNormalization node
            auto * group_norm_node =
                MakeNode(op_type_, "group_norm_node", { input_tensor, scale_tensor, bias_tensor }, 1);

            group_norm_node->AddAttribute("epsilon", epsilon_);
            group_norm_node->AddAttribute("num_groups", static_cast<int>(num_groups_));

            auto & output_tensor = group_norm_node->Output(0);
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
        // Compute reference output using the GroupNormalization formula:
        // For each group g in each batch n:
        //   mean_g = mean of all elements in group g
        //   var_g  = variance of all elements in group g
        //   y_{n,c,s} = scale_c * (x_{n,c,s} - mean_g) / sqrt(var_g + epsilon) + bias_c
        //
        // Each group contains (C / num_groups) channels.
        // The normalization is performed over all spatial positions and all channels within the group.

        auto &  input_shape = X_.shape_;
        int64_t input_rank  = input_shape.size();

        // For NHWC layout
        int64_t batch_size = input_shape[0];
        int64_t channels   = input_shape[input_rank - 1];

        // Calculate spatial size (product of all dims except batch and channel)
        int64_t spatial_size = 1;
        for (size_t i = 1; i < static_cast<size_t>(input_rank) - 1; ++i) {
            spatial_size *= input_shape[i];
        }

        int64_t channels_per_group = channels / num_groups_;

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

        // Process each batch and group independently
        // In NHWC layout, data is organized as: [batch][spatial_pos][channel]
        for (int64_t n = 0; n < batch_size; ++n) {
            for (int64_t g = 0; g < num_groups_; ++g) {
                int64_t c_start = g * channels_per_group;
                int64_t c_end   = c_start + channels_per_group;

                // Step 1: Calculate mean over all channels in this group and all spatial positions
                float   sum         = 0.0f;
                int64_t group_count = channels_per_group * spatial_size;
                for (int64_t s = 0; s < spatial_size; ++s) {
                    for (int64_t c = c_start; c < c_end; ++c) {
                        int64_t idx = n * spatial_size * channels + s * channels + c;
                        sum += static_cast<float>(X_data[idx]);
                    }
                }
                float mean = sum / static_cast<float>(group_count);

                // Step 2: Calculate variance
                float var_sum = 0.0f;
                for (int64_t s = 0; s < spatial_size; ++s) {
                    for (int64_t c = c_start; c < c_end; ++c) {
                        int64_t idx  = n * spatial_size * channels + s * channels + c;
                        float   diff = static_cast<float>(X_data[idx]) - mean;
                        var_sum += diff * diff;
                    }
                }
                float variance = var_sum / static_cast<float>(group_count);

                // Step 3: Normalize and apply per-channel (or per-group) scale and bias
                float inv_std = 1.0f / std::sqrt(variance + epsilon_);
                for (int64_t s = 0; s < spatial_size; ++s) {
                    for (int64_t c = c_start; c < c_end; ++c) {
                        int64_t idx = n * spatial_size * channels + s * channels + c;

                        // Determine scale/bias index based on mode
                        int64_t sb_idx    = per_group_scale_bias_ ? g : c;
                        float   scale_val = static_cast<float>(scale_data[sb_idx]);
                        float   bias_val  = static_cast<float>(bias_data[sb_idx]);

                        float normalized = (static_cast<float>(X_data[idx]) - mean) * inv_std;
                        Y_ref_data[idx]  = static_cast<ActType>(scale_val * normalized + bias_val);
                    }
                }
            }
        }
    }

    FloatTensor<ActType>         X_;
    FloatTensor<ActType>         scale_;
    FloatTensor<ActType>         bias_;
    IAllocatorUniquePtr<ActType> Y_Ref_;
    size_t                       Y_Ref_size_{ 0 };
    float                        epsilon_{ 1e-5f };
    int64_t                      num_groups_{ 1 };
    bool                         per_group_scale_bias_{ false };

    std::string                                       op_type_ = "GroupNormalization";
    std::vector<::spacemit::framework::SpineTensor *> input_tensors;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors;
};

// ============================================================================
// Test parameters: (shape_idx, param_idx, threads)
//   param_idx indexes into a (epsilon, num_groups) combination table.
// ============================================================================
using GroupNormParam = std::tuple<int64_t, int64_t, int64_t>;

// Shapes where channel dimension (last dim) is divisible by common num_groups values.
// We test num_groups in {1, 2, 4, C} — all shapes must have C divisible by at least 4.
static const std::vector<std::vector<int64_t>> & GetGroupNormShapes() {
    static const std::vector<std::vector<int64_t>> shapes = {
        { 2, 4, 4, 4 }, // Basic NHWC, C=4
        { 1, 8, 8, 16 }, // Single batch, C=16
        { 4, 7, 7, 32 }, // Multi-batch odd spatial, C=32
        { 2, 5, 5, 64 }, // Large channel, C=64
        { 2, 2, 2, 8 }, // Small spatial, C=8
        { 2, 8, 8, 128 }, // Large channel, C=128
        { 2, 10, 16 }, // 3D input, C=16
        { 2, 14, 14, 32 }, // Large spatial, C=32
        { 1, 1, 1, 256 }, // Minimal spatial, C=256
        { 4, 3, 5, 12 }, // Odd spatial, C=12
    };
    return shapes;
}

struct GroupNormParamEntry {
    float   epsilon;
    int64_t num_groups;
};

static const std::vector<GroupNormParamEntry> & GetGroupNormParams() {
    static const std::vector<GroupNormParamEntry> params = {
        { 1e-5f, 1 }, // Single group (equivalent to LayerNorm over spatial+channel)
        { 1e-5f, 2 }, // 2 groups
        { 1e-5f, 4 }, // 4 groups
        { 1e-3f, 1 }, // Larger epsilon, single group
        { 1e-3f, 4 }, // Larger epsilon, 4 groups
    };
    return params;
}

static std::vector<GroupNormParam> GenerateGroupNormTestCases() {
    std::vector<GroupNormParam> test_cases;
    const auto &                shapes  = GetGroupNormShapes();
    const auto &                params  = GetGroupNormParams();
    const std::vector<int64_t>  T_RANGE = { 1, 2, 4 };

    for (int64_t si = 0; si < static_cast<int64_t>(shapes.size()); ++si) {
        int64_t channels = shapes[si][shapes[si].size() - 1];
        for (int64_t pi = 0; pi < static_cast<int64_t>(params.size()); ++pi) {
            // Skip if num_groups doesn't divide channels
            if (channels % params[pi].num_groups != 0) {
                continue;
            }
            for (auto T : T_RANGE) {
                test_cases.emplace_back(si, pi, T);
            }
        }
    }

    return test_cases;
}

static std::string GenerateGroupNormTestCasesName(const ::testing::TestParamInfo<GroupNormParam> & info) {
    auto         si    = std::get<0>(info.param);
    auto         pi    = std::get<1>(info.param);
    auto         T     = std::get<2>(info.param);
    const auto & shape = GetGroupNormShapes()[si];
    const auto & param = GetGroupNormParams()[pi];

    std::string shape_str = "S";
    for (size_t i = 0; i < shape.size(); ++i) {
        shape_str += std::to_string(shape[i]);
        if (i + 1 < shape.size()) {
            shape_str += "x";
        }
    }

    return shape_str + "_G" + std::to_string(param.num_groups) + "_Eps" + std::to_string(pi) + "_T" + std::to_string(T);
}

// ============================================================================
// Per-channel scale/bias tests (opset 21 style, default)
// ============================================================================
template <typename ActType> class GroupNormTestSuite : public ::testing::TestWithParam<GroupNormParam> {
  protected:
    void SetUp() override {
        int64_t si, pi, threads;
        std::tie(si, pi, threads) = GetParam();

        const auto & shape = GetGroupNormShapes()[si];
        const auto & param = GetGroupNormParams()[pi];

        SpineGroupNormalizationTester<ActType> tester(threads);
        tester.SetEpsilon(param.epsilon);
        tester.SetNumGroups(param.num_groups);

        for (int i = 0; i < 5; i++) {
            tester.GenerateRandomInput(shape);
            tester.Run();
        }
    }
};

using GROUP_NORM_F32 = GroupNormTestSuite<float>;
using GROUP_NORM_F16 = GroupNormTestSuite<_spe_fp16_>;

TEST_P(GROUP_NORM_F32, _) {}

TEST_P(GROUP_NORM_F16, _) {}

INSTANTIATE_TEST_SUITE_P(GroupNormTest,
                         GROUP_NORM_F32,
                         ::testing::ValuesIn(GenerateGroupNormTestCases()),
                         GenerateGroupNormTestCasesName);

INSTANTIATE_TEST_SUITE_P(GroupNormTest,
                         GROUP_NORM_F16,
                         ::testing::ValuesIn(GenerateGroupNormTestCases()),
                         GenerateGroupNormTestCasesName);

// ============================================================================
// Per-group scale/bias tests (opset 18 style)
// ============================================================================
static const std::vector<GroupNormParamEntry> & GetGroupNormPerGroupParams() {
    static const std::vector<GroupNormParamEntry> params = {
        { 1e-5f, 2 }, // 2 groups
        { 1e-5f, 4 }, // 4 groups
        { 1e-3f, 4 }, // Larger epsilon, 4 groups
    };
    return params;
}

static std::vector<GroupNormParam> GenerateGroupNormPerGroupTestCases() {
    std::vector<GroupNormParam> test_cases;
    const auto &                shapes  = GetGroupNormShapes();
    const auto &                params  = GetGroupNormPerGroupParams();
    const std::vector<int64_t>  T_RANGE = { 1, 2 };

    for (int64_t si = 0; si < static_cast<int64_t>(shapes.size()); ++si) {
        int64_t channels = shapes[si][shapes[si].size() - 1];
        for (int64_t pi = 0; pi < static_cast<int64_t>(params.size()); ++pi) {
            if (channels % params[pi].num_groups != 0) {
                continue;
            }
            for (auto T : T_RANGE) {
                test_cases.emplace_back(si, pi, T);
            }
        }
    }

    return test_cases;
}

static std::string GenerateGroupNormPerGroupTestCasesName(const ::testing::TestParamInfo<GroupNormParam> & info) {
    auto         si    = std::get<0>(info.param);
    auto         pi    = std::get<1>(info.param);
    auto         T     = std::get<2>(info.param);
    const auto & shape = GetGroupNormShapes()[si];
    const auto & param = GetGroupNormPerGroupParams()[pi];

    std::string shape_str = "S";
    for (size_t i = 0; i < shape.size(); ++i) {
        shape_str += std::to_string(shape[i]);
        if (i + 1 < shape.size()) {
            shape_str += "x";
        }
    }

    return shape_str + "_G" + std::to_string(param.num_groups) + "_Eps" + std::to_string(pi) + "_T" +
           std::to_string(T) + "_PerGroup";
}

template <typename ActType> class GroupNormPerGroupTestSuite : public ::testing::TestWithParam<GroupNormParam> {
  protected:
    void SetUp() override {
        int64_t si, pi, threads;
        std::tie(si, pi, threads) = GetParam();

        const auto & shape = GetGroupNormShapes()[si];
        const auto & param = GetGroupNormPerGroupParams()[pi];

        SpineGroupNormalizationTester<ActType> tester(threads);
        tester.SetEpsilon(param.epsilon);
        tester.SetNumGroups(param.num_groups);
        tester.SetPerGroupScaleBias(true);

        for (int i = 0; i < 5; i++) {
            tester.GenerateRandomInput(shape);
            tester.Run();
        }
    }
};

using GROUP_NORM_PERGROUP_F32 = GroupNormPerGroupTestSuite<float>;
using GROUP_NORM_PERGROUP_F16 = GroupNormPerGroupTestSuite<_spe_fp16_>;

TEST_P(GROUP_NORM_PERGROUP_F32, _) {}

TEST_P(GROUP_NORM_PERGROUP_F16, _) {}

INSTANTIATE_TEST_SUITE_P(GroupNormTest,
                         GROUP_NORM_PERGROUP_F32,
                         ::testing::ValuesIn(GenerateGroupNormPerGroupTestCases()),
                         GenerateGroupNormPerGroupTestCasesName);

INSTANTIATE_TEST_SUITE_P(GroupNormTest,
                         GROUP_NORM_PERGROUP_F16,
                         ::testing::ValuesIn(GenerateGroupNormPerGroupTestCases()),
                         GenerateGroupNormPerGroupTestCasesName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
