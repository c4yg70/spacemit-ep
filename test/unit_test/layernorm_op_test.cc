// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <limits>
#include <type_traits>

#include "backend/default_legacy/spine_layernorm.h"
#include "test_ops.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType, bool with_skip> class SpineLayerNormOpTester : public SpineOptester {
  public:
    SpineLayerNormOpTester(const std::string & op_type, int threads = 1) : SpineOptester(threads) {
        op_type_      = op_type;
        Bias_.data_   = nullptr;
        Beta_.data_   = nullptr;
        saveIn        = false;
        saveMean      = false;
        saveInvStdDev = false;
        data_type_ =
            std::is_same_v<ActType, _spe_fp16_> ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
        if (op_type_.find("Simplified") != std::string::npos) {
            simplified_ = true;
        }
    }

    void setTestParam(const SpineDims & shape,
                      const SpineDims & scale_shape,
                      bool              bstore_in,
                      bool              bmean,
                      bool              binv_mean_square,
                      bool              bbias,
                      bool              bbeta) {
        saveIn        = bstore_in;
        saveMean      = bmean;
        saveInvStdDev = binv_mean_square;
        GenerateRandomSkipIn(shape, -5.0f, 5.0f);

        GenerateRandomScale(scale_shape, -5.0f, 5.0f);

        if (!with_skip && simplified_ && (bbias || bbeta)) {
            GTEST_SKIP();
        }

        if (bbias) {
            GenerateRandomBias(scale_shape, -5.0f, 5.0f);
        }
        if (with_skip) {
            if (bbeta) {
                GenerateRandomBeta(scale_shape, -5.0f, 5.0f);
            }
        }
    }

    void SetAxis(int axis) { axis_ = axis; }

    void SetEpsilon(float epsilon) { epsilon_ = epsilon; }

    void SetTolerance(double tolerance) { tolerance_ = tolerance; }

    void GenerateRandomInput(const SpineDims & shape, float range_min, float range_max) {
        GenerateRandom(Input_, shape, range_min, range_max);
    }

    void GenerateRandomSkipIn(const SpineDims & shape, float range_min, float range_max) {
        GenerateRandom(SkipIn_, shape, range_min, range_max);
    }

    void GenerateRandomScale(const SpineDims & shape, float range_min, float range_max) {
        GenerateRandom(Scale_, shape, range_min, range_max);
    }

    void GenerateRandomBias(const SpineDims & shape, float range_min, float range_max) {
        GenerateRandom(Bias_, shape, range_min, range_max);
    }

    void GenerateRandomBeta(const SpineDims & shape, float range_min, float range_max) {
        GenerateRandom(Beta_, shape, range_min, range_max);
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * X_in_tensor = MakeTensor("X", true, false);
            int    outcount    = 1;

            input_tensors.push_back(X_in_tensor);
            if constexpr (with_skip) {
                auto * skip_tensor = MakeTensor("skip", true, false);
                input_tensors.push_back(skip_tensor);
                AddlInitializers(skip_tensor);
                auto * gamma_tensor = MakeTensor("gamma", true, false);
                input_tensors.push_back(gamma_tensor);
                AddlInitializers(gamma_tensor);
                if (!simplified_) {
                    auto * beta_tensor = MakeTensor("beta", true, false);
                    input_tensors.push_back(beta_tensor);
                    AddlInitializers(beta_tensor);
                }
                if (Bias_.data_ != nullptr) {
                    auto * bias_tensor = MakeTensor("bias", true, false);
                    input_tensors.push_back(bias_tensor);
                    AddlInitializers(bias_tensor);
                }
                if (saveMean) {
                    outcount = 2;
                }
                if (saveInvStdDev) {
                    outcount = 3;
                }
                if (saveIn) {
                    outcount = 4;
                }
            } else {
                auto * Scale_in_tensor = MakeTensor("Scale", true, false);
                input_tensors.push_back(Scale_in_tensor);
                AddlInitializers(Scale_in_tensor);
                if (simplified_) {
                    if (Bias_.data_ != nullptr || Beta_.data_ != nullptr) {
                        auto * Bias_in_tensor = MakeTensor("Bias", true, false);
                        input_tensors.push_back(Bias_in_tensor);
                        AddlInitializers(Bias_in_tensor);
                    }
                } else {
                    if (Beta_.data_ != nullptr) {
                        auto * Beta_in_tensor = MakeTensor("Beta", true, false);
                        input_tensors.push_back(Beta_in_tensor);
                        AddlInitializers(Beta_in_tensor);
                    }
                }

                if (saveMean) {
                    outcount = 2;
                }
                if (saveInvStdDev) {
                    outcount = 3;
                }
            }

            auto * layernorm_node = MakeNode(op_type_, "LayerNormNode", input_tensors, outcount);
            layernorm_node->AddAttribute("axis", axis_);
            layernorm_node->AddAttribute("epsilon", epsilon_);

            for (int i = 0; i < layernorm_node->OutputCount(); i += 1) {
                auto & out_tensor = layernorm_node->Output(i);
                output_tensors.push_back(&out_tensor);
                AddOutputs(&out_tensor);
            }

            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;
        input_data.emplace(input_tensors[0]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(data_type_, Input_.shape_), Input_.data_.get()));

        if constexpr (with_skip) {
            input_data.emplace(
                input_tensors[1]->Name(),
                ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(data_type_, SkipIn_.shape_),
                                                      SkipIn_.data_.get()));

            input_data.emplace(
                input_tensors[2]->Name(),
                ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(data_type_, Scale_.shape_),
                                                      Scale_.data_.get()));
            int index = 3;
            if (!simplified_) {
                input_data.emplace(
                    input_tensors[index++]->Name(),
                    ::spacemit::framework::OnnxTensorData(
                        ::spacemit::framework::OnnxTensorInfo(data_type_, Beta_.shape_), Beta_.data_.get()));
            }
            if (input_tensors.size() > index && nullptr != Bias_.data_) {
                input_data.emplace(
                    input_tensors[index++]->Name(),
                    ::spacemit::framework::OnnxTensorData(
                        ::spacemit::framework::OnnxTensorInfo(data_type_, Bias_.shape_), Bias_.data_.get()));
            }
        } else {
            input_data.emplace(
                input_tensors[1]->Name(),
                ::spacemit::framework::OnnxTensorData(::spacemit::framework::OnnxTensorInfo(data_type_, Scale_.shape_),
                                                      Scale_.data_.get()));
            if (simplified_) {
                if (input_tensors.size() > 2 && nullptr != Bias_.data_) {
                    input_data.emplace(
                        input_tensors[2]->Name(),
                        ::spacemit::framework::OnnxTensorData(
                            ::spacemit::framework::OnnxTensorInfo(data_type_, Bias_.shape_), Bias_.data_.get()));
                }
            } else {
                if (input_tensors.size() > 2 && nullptr != Beta_.data_) {
                    input_data.emplace(
                        input_tensors[2]->Name(),
                        ::spacemit::framework::OnnxTensorData(
                            ::spacemit::framework::OnnxTensorInfo(data_type_, Beta_.shape_), Beta_.data_.get()));
                }
            }
        }

        SpineDims Y_shape;

        ComputeExpectedOutput(Y_shape);
        Execute(input_data, output_data);

        auto & output_name = output_tensors[0]->Name();
        ASSERT_TRUE(output_data.find(output_name) != output_data.end())
            << "output name " << output_name << " not found";

        auto & output_tensor = output_data.find(output_name)->second;

        auto output_numel      = ShapeSize(Y_shape);
        auto pred_output_numel = ShapeSize(output_tensor.tensor_info.shape);
        ASSERT_TRUE(output_numel == pred_output_numel)
            << "output shape mismatch, expected: " << output_numel << ", actual: " << pred_output_numel;
        auto * output_pred = reinterpret_cast<ActType *>(output_tensor.GetBufferRaw());
        auto * output_ref  = reinterpret_cast<ActType *>(Y_Ref_.get());

        size_t error_count = 0;
        for (size_t i = 0; i < output_numel; ++i) {
            double diff = fabs(static_cast<double>(output_pred[i]) - static_cast<double>(output_ref[i]));
            EXPECT_TRUE(diff <= tolerance_)
                << "value mismatch at index " << i << "; expected: " << (float) output_ref[i]
                << ", actual: " << (float) output_pred[i] << ";";
            if (diff > tolerance_) {
                ++error_count;
                std::cout << "error [" << i << "]   self=" << (float) output_pred[i] << " ref=" << (float) output_ref[i]
                          << std::endl;
            }
            ASSERT_TRUE(error_count <= 5) << "Too many errors";
        }
        if (output_data.size() > 1) {
            auto & Mean_out_tensor = output_data.find(output_tensors[1]->Name())->second;
            auto * Mean_pred       = reinterpret_cast<ActType *>(Mean_out_tensor.GetBufferRaw());
            auto * mean_ref        = reinterpret_cast<ActType *>(Mean_Ref_.get());
            size_t error_count     = 0;
            for (size_t i = 0; i < Y_shape[0]; ++i) {
                double diff = fabs(static_cast<double>(Mean_pred[i]) - static_cast<double>(mean_ref[i]));
                EXPECT_TRUE(diff <= tolerance_)
                    << "saveIn value mismatch at index " << i << "; expected: " << (float) mean_ref[i]
                    << ", actual: " << (float) Mean_pred[i] << ";";
                if (diff > tolerance_) {
                    ++error_count;
                    std::cout << "error [" << i << "]   self=" << (float) Mean_pred[i] << " ref=" << (float) mean_ref[i]
                              << std::endl;
                }
                ASSERT_TRUE(error_count <= 5) << "Too many errors";
            }
        }
        if (output_data.size() > 2) {
            auto & InvMeanSquare_out_tensor = output_data.find(output_tensors[2]->Name())->second;
            auto * InvMeanSquare_pred       = reinterpret_cast<ActType *>(InvMeanSquare_out_tensor.GetBufferRaw());
            auto * InvMeanSquare_ref        = reinterpret_cast<ActType *>(Inv_Mean_Square_Ref_.get());
            size_t error_count              = 0;
            for (size_t i = 0; i < Y_shape[0]; ++i) {
                double diff =
                    fabs(static_cast<double>(InvMeanSquare_pred[i]) - static_cast<double>(InvMeanSquare_ref[i]));
                EXPECT_TRUE(diff <= tolerance_)
                    << "saveIn value mismatch at index " << i << "; expected: " << (float) InvMeanSquare_ref[i]
                    << ", actual: " << (float) InvMeanSquare_pred[i] << ";";
                if (diff > tolerance_) {
                    ++error_count;
                    std::cout << "error [" << i << "]   self=" << (float) InvMeanSquare_pred[i]
                              << " ref=" << (float) InvMeanSquare_ref[i] << std::endl;
                }
                ASSERT_TRUE(error_count <= 5) << "Too many errors";
            }
        }
        if (output_data.size() > 3) {
            auto & inSkipSum_tensor = output_data.find(output_tensors[3]->Name())->second;
            auto * inSkipSum_pred   = reinterpret_cast<ActType *>(inSkipSum_tensor.GetBufferRaw());
            auto * inSkipSum_ref    = reinterpret_cast<ActType *>(input_skip_bias_sum_Ref_.get());
            size_t error_count      = 0;
            for (size_t i = 0; i < output_numel; ++i) {
                double diff = fabs(static_cast<double>(inSkipSum_pred[i]) - static_cast<double>(inSkipSum_ref[i]));
                EXPECT_TRUE(diff <= tolerance_)
                    << "saveIn value mismatch at index " << i << "; expected: " << (float) inSkipSum_ref[i]
                    << ", actual: " << (float) inSkipSum_pred[i] << ";";
                if (diff > tolerance_) {
                    ++error_count;
                    std::cout << "error [" << i << "]   self=" << (float) inSkipSum_pred[i]
                              << " ref=" << (float) inSkipSum_ref[i] << std::endl;
                }
                ASSERT_TRUE(error_count <= 5) << "Too many errors";
            }
        }
    }

  private:
    std::string                  op_type_;
    bool                         simplified_{ false };
    bool                         saveIn;
    bool                         saveMean;
    bool                         saveInvStdDev;
    DLDataType                   data_type_;
    FloatTensor<ActType>         Input_;
    FloatTensor<ActType>         SkipIn_;
    FloatTensor<ActType>         Scale_;
    FloatTensor<ActType>         Bias_;
    FloatTensor<ActType>         Beta_;
    IAllocatorUniquePtr<ActType> Y_Ref_;
    IAllocatorUniquePtr<float>   Mean_Ref_;
    IAllocatorUniquePtr<float>   Inv_Mean_Square_Ref_;
    IAllocatorUniquePtr<ActType> input_skip_bias_sum_Ref_;
    size_t                       Y_Ref_size_{ 0 };

    std::vector<::spacemit::framework::SpineTensor *> input_tensors;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors;

    int    axis_{ -1 };
    float  epsilon_{ 1e-5 };
    double tolerance_{ 1e-3 };

    template <typename in_type, bool simplified>
    void ref_layernorm(void *  in,
                       int64_t in_offset,
                       void *  gamma,
                       int64_t gamma_offset,
                       void *  beta,
                       int64_t beta_offset,
                       void *  out,
                       int64_t out_offset,
                       int64_t size,
                       float   epsilon,
                       float * mean_out,
                       float * inv_mean_square_out

    ) {
        const in_type * p_input      = reinterpret_cast<in_type *>((intptr_t) in + in_offset);
        in_type *       p_output     = reinterpret_cast<in_type *>((intptr_t) out + out_offset);
        in_type *       p_gamma_data = reinterpret_cast<in_type *>((intptr_t) gamma + gamma_offset);
        in_type * p_beta_data = beta == nullptr ? nullptr : reinterpret_cast<in_type *>((intptr_t) beta + beta_offset);

        float mean(0.0f);
        float inv_mean_square(0.0f);

        for (int64_t h = 0; h < size; h++) {
            p_output[h] = p_input[h];
            mean += static_cast<float>(p_input[h]);
            inv_mean_square += static_cast<float>(p_input[h]) * static_cast<float>(p_input[h]);
        }

        mean            = mean / size;
        inv_mean_square = inv_mean_square / size;
        if (simplified) {
            inv_mean_square = static_cast<float>(sqrt(inv_mean_square + epsilon));
        } else {
            inv_mean_square = static_cast<float>(sqrt(inv_mean_square - mean * mean + epsilon));
        }
        inv_mean_square = 1.0 / inv_mean_square;
        // Compute the offset of gamma and beta to support broadcasting.
        for (int64_t h = 0; h < size; h++) {
            if (simplified) {
                p_output[h] = static_cast<in_type>(static_cast<float>(p_output[h]) * inv_mean_square *
                                                   static_cast<float>(p_gamma_data[h]));
            } else if (nullptr == p_beta_data) {
                p_output[h] = static_cast<in_type>((static_cast<float>(p_output[h]) - mean) * inv_mean_square *
                                                   static_cast<float>(p_gamma_data[h]));
            } else {
                p_output[h] = static_cast<in_type>((static_cast<float>(p_output[h]) - mean) * inv_mean_square *
                                                       static_cast<float>(p_gamma_data[h]) +
                                                   static_cast<float>(p_beta_data[h]));
            }
        }

        if (mean_out != nullptr) {
            *mean_out = mean;
        }

        if (inv_mean_square_out != nullptr) {
            *inv_mean_square_out = inv_mean_square;
        }
    }

    template <typename in_type, bool simplified>
    void ref_skip_layernorm(void *  in,
                            int64_t in_offset,
                            void *  skip_in,
                            int64_t skip_in_offset,
                            void *  gamma,
                            int64_t gamma_offset,
                            void *  beta,
                            int64_t beta_offset,
                            void *  bias,
                            int64_t bias_offset,
                            void *  out,
                            int64_t out_offset,
                            void *  skip_out,
                            int64_t skip_out_offset,
                            int64_t size,
                            float   epsilon,
                            float * mean_out,
                            float * inv_mean_square_out) {
        auto * p_input = reinterpret_cast<in_type *>((intptr_t) in + in_offset);
        auto * p_skip  = reinterpret_cast<in_type *>((intptr_t) skip_in + skip_in_offset);

        auto *    p_output = reinterpret_cast<in_type *>((intptr_t) out + out_offset);
        in_type * p_skip_input_bias_add_output_data =
            skip_out == nullptr ? p_output : reinterpret_cast<in_type *>((intptr_t) skip_out + skip_out_offset);
        auto * p_temp_output = p_skip_input_bias_add_output_data;
        auto * p_gamma_data  = reinterpret_cast<in_type *>((intptr_t) gamma + gamma_offset);
        auto * p_beta_data   = beta == nullptr ? nullptr : reinterpret_cast<in_type *>((intptr_t) beta + beta_offset);
        auto * p_bias_data   = bias == nullptr ? nullptr : reinterpret_cast<in_type *>((intptr_t) bias + bias_offset);

        float sum    = 0.0;
        float sum_sq = 0.0;
        for (int64_t ii = 0; ii < size; ii += 1) {
            float src_data  = static_cast<float>(p_input[ii]);
            float skip_data = static_cast<float>(p_skip[ii]);
            src_data        = src_data + skip_data;
            if (nullptr != p_bias_data) {
                float bias_data_v = static_cast<float>(p_bias_data[ii]);
                src_data          = src_data + bias_data_v;
            }
            if constexpr (!simplified) {
                sum = sum + src_data;
            }
            sum_sq                                = sum_sq + src_data * src_data;
            p_skip_input_bias_add_output_data[ii] = static_cast<in_type>(src_data);
        }

        float zero_v = 0.0;
        float mean   = 0.f;
        if constexpr (!simplified) {
            mean = sum / size;
        }

        if (nullptr != mean_out) {
            *mean_out = mean;
        }

        float inv_mean_square = sum_sq / size;

        if constexpr (simplified) {
            inv_mean_square = sqrt(inv_mean_square + epsilon);
        } else {
            inv_mean_square = sqrt(inv_mean_square - mean * mean + epsilon);
        }

        inv_mean_square = 1.0f / inv_mean_square;
        if (nullptr != inv_mean_square_out) {
            *inv_mean_square_out = inv_mean_square;
        }

        for (int64_t ii = 0; ii < size; ii += 1) {
            if constexpr (simplified) {
                p_output[ii] = static_cast<in_type>((static_cast<float>(p_temp_output[ii])) * inv_mean_square *
                                                    static_cast<float>(p_gamma_data[ii]));
            } else if (nullptr == p_beta_data) {
                p_output[ii] = static_cast<in_type>((static_cast<float>(p_temp_output[ii]) - mean) * inv_mean_square *
                                                    static_cast<float>(p_gamma_data[ii]));
            } else {
                p_output[ii] = static_cast<in_type>((static_cast<float>(p_temp_output[ii]) - mean) * inv_mean_square *
                                                        static_cast<float>(p_gamma_data[ii]) +
                                                    static_cast<float>(p_beta_data[ii]));
            }
        }
    }

    void ComputeExpectedOutput(SpineDims & Y_shape) {
        int64_t in_rank = Input_.shape_.size();
        int     axis    = axis_ < 0 ? in_rank + axis_ : axis_;
        Y_shape.resize(2);
        Y_shape[0] =
            std::accumulate(Input_.shape_.begin(), Input_.shape_.begin() + axis, 1, std::multiplies<int64_t>());
        Y_shape[1] = std::accumulate(Input_.shape_.begin() + axis, Input_.shape_.end(), 1, std::multiplies<int64_t>());
        const int64_t output_shape_numel = ShapeSize(Y_shape);
        Y_Ref_                           = TestAllocator::MakeUniquePtr<ActType>(allocator_, output_shape_numel);
        Mean_Ref_                        = TestAllocator::MakeUniquePtr<float>(allocator_, Y_shape[0]);
        Inv_Mean_Square_Ref_             = TestAllocator::MakeUniquePtr<float>(allocator_, Y_shape[0]);
        input_skip_bias_sum_Ref_         = TestAllocator::MakeUniquePtr<ActType>(allocator_, output_shape_numel);

        ActType * Ydata_ref               = Y_Ref_.get();
        int64_t   in_offset               = 0;
        ActType * in_ptr                  = Input_.data_.get();
        ActType * skipIn_ptr              = SkipIn_.data_.get();
        ActType * scale_ptr               = Scale_.data_.get();
        ActType * ref_skip_out_ptr        = input_skip_bias_sum_Ref_.get();
        ActType * bias_ptr                = Bias_.data_.get();
        ActType * beta_ptr                = Beta_.data_.get();
        float *   ref_mean_ptr            = Mean_Ref_.get();
        float *   ref_inv_mean_square_ptr = Inv_Mean_Square_Ref_.get();
        int64_t   c_stride                = Y_shape[1] * sizeof(ActType);

        for (int batch = 0; batch < Y_shape[0]; batch += 1) {
            in_offset = batch * c_stride;
            if (op_type_.find("Simplified") != std::string::npos) {
                if constexpr (with_skip) {
                    ref_skip_layernorm<ActType, true>(in_ptr, in_offset, skipIn_ptr, in_offset, scale_ptr, 0, beta_ptr,
                                                      0, bias_ptr, 0, Ydata_ref, in_offset, ref_skip_out_ptr, in_offset,
                                                      Y_shape[1], epsilon_, ref_mean_ptr, ref_inv_mean_square_ptr);
                } else {
                    ref_layernorm<ActType, true>(in_ptr, in_offset, scale_ptr, 0, bias_ptr, 0, Ydata_ref, in_offset,
                                                 Y_shape[1], epsilon_, ref_mean_ptr, ref_inv_mean_square_ptr);
                }
            } else {
                if constexpr (with_skip) {
                    ref_skip_layernorm<ActType, false>(in_ptr, in_offset, skipIn_ptr, in_offset, scale_ptr, 0, beta_ptr,
                                                       0, bias_ptr, 0, Ydata_ref, in_offset, ref_skip_out_ptr,
                                                       in_offset, Y_shape[1], epsilon_, ref_mean_ptr,
                                                       ref_inv_mean_square_ptr);
                } else {
                    ref_layernorm<ActType, false>(in_ptr, in_offset, scale_ptr, 0, beta_ptr, 0, Ydata_ref, in_offset,
                                                  Y_shape[1], epsilon_, ref_mean_ptr, ref_inv_mean_square_ptr);
                }
            }
            if (ref_mean_ptr) {
                ref_mean_ptr += 1;
            }
            if (ref_inv_mean_square_ptr) {
                ref_inv_mean_square_ptr += 1;
            }
        }
    }
};

struct LayerNormParam {
    SpineDims shape;
    bool      bstore_in{ false };
    bool      bmean{ false };
    bool      binv_mean_square{ false };
    bool      bbias{ false };
    bool      bbeta{ false };
    int64_t   threads{ 1 };
    int64_t   axis{ -1 };
    double    tolerance{ 1e-3 };
};

// Shape configurations for LayerNorm tests
static const std::vector<std::vector<int64_t>> & GetLayerNormShapes() {
    static const std::vector<std::vector<int64_t>> shapes = {
        { 2, 2, 4, 256 }, // Standard 4D
        { 1, 1, 1, 128 }, // Minimal spatial
        { 4, 8, 8, 64 }, // Multi-batch large spatial
        { 2, 3, 5, 197 }, // Odd dimensions
        { 1, 16, 512 }, // 3D input (sequence-like)
        { 2, 1, 1024 }, // 3D large hidden
    };
    return shapes;
}

static std::vector<LayerNormParam> GenerateLayerNormTestCases() {
    std::vector<LayerNormParam> test_cases;

    const auto &               shapes  = GetLayerNormShapes();
    const std::vector<int64_t> T_RANGE = { 1, 2, 4 };

    for (const auto & shape : shapes) {
        for (bool bstore_in : { false, true }) {
            for (bool bmean : { false, true }) {
                for (bool binv : { false, true }) {
                    for (bool bbias : { false, true }) {
                        for (bool bbeta : { false, true }) {
                            for (auto T : T_RANGE) {
                                test_cases.push_back({ shape, bstore_in, bmean, binv, bbias, bbeta, T });
                            }
                        }
                    }
                }
            }
        }
    }

    // Add explicit axis coverage for the NC/CN split with shapes that do not
    // overlap the general pool, so the split remains easy to spot in logs.
    test_cases.push_back({
        { 2, 3, 5, 7 },
        false, false, false, false, false, 1, -1
    });
    test_cases.push_back({
        { 2, 3, 5, 7 },
        false, false, false, false, false, 1, 1
    });

    return test_cases;
}

static SpineDims GetLayerNormScaleShape(const SpineDims & shape, int64_t axis) {
    const auto real_axis = axis < 0 ? static_cast<int64_t>(shape.size()) + axis : axis;
    return std::vector<int64_t>(shape.begin() + real_axis, shape.end());
}

static std::string FormatLayerNormShapeName(const SpineDims & shape) {
    std::string shape_str = "S";
    for (size_t i = 0; i < shape.size(); ++i) {
        shape_str += std::to_string(shape[i]);
        if (i + 1 < shape.size()) {
            shape_str += "x";
        }
    }
    return shape_str;
}

static std::string FormatLayerNormAxisName(int64_t axis) {
    return std::string("_Axis") + (axis < 0 ? "Neg" : "") + std::to_string(axis < 0 ? -axis : axis);
}

static std::string GenerateLayerNormTestCasesName(const ::testing::TestParamInfo<LayerNormParam> & info) {
    const auto & param = info.param;

    return FormatLayerNormShapeName(param.shape) + FormatLayerNormAxisName(param.axis) + "_StoreIn" +
           (param.bstore_in ? "1" : "0") + "_Mean" + (param.bmean ? "1" : "0") + "_Inv" +
           (param.binv_mean_square ? "1" : "0") + "_Bias" + (param.bbias ? "1" : "0") + "_Beta" +
           (param.bbeta ? "1" : "0") + "_T" + std::to_string(param.threads);
}

// Tag types to select op_type
struct LayerNormalizationTag {
    static const char * OpType() { return "LayerNormalization"; }
};

struct SimplifiedLayerNormalizationTag {
    static const char * OpType() { return "SimplifiedLayerNormalization"; }
};

struct SkipLayerNormalizationTag {
    static const char * OpType() { return "SkipLayerNormalization"; }
};

struct SkipSimplifiedLayerNormalizationTag {
    static const char * OpType() { return "SkipSimplifiedLayerNormalization"; }
};

template <typename ActType, bool with_skip, typename OpTag, int RepeatCount = 5>
class LayerNormTestSuite : public ::testing::TestWithParam<LayerNormParam> {
  protected:
    void SetUp() override {
        const auto & param       = GetParam();
        const auto & shape       = param.shape;
        SpineDims    scale_shape = GetLayerNormScaleShape(shape, param.axis);

        SpineLayerNormOpTester<ActType, with_skip> test(OpTag::OpType(), static_cast<int>(param.threads));
        test.SetAxis(static_cast<int>(param.axis));
        test.SetTolerance(param.tolerance);
        test.setTestParam(shape, scale_shape, param.bstore_in, param.bmean, param.binv_mean_square, param.bbias,
                          param.bbeta);

        for (int i = 0; i < RepeatCount; i++) {
            test.GenerateRandomInput(shape, -5.0f, 5.0f);
            test.Run();
        }
    }
};

static LayerNormParam MakeLayerNormBenchmarkParam(int64_t batch,
                                                  int64_t seq,
                                                  int64_t hidden,
                                                  int64_t axis,
                                                  int64_t threads,
                                                  double  tolerance = 1e-3) {
    SpineDims shape{ batch, seq };
    if (hidden > 0) {
        shape.push_back(hidden);
    }
    return { shape, false, false, false, false, true, threads, axis, tolerance };
}

static std::vector<LayerNormParam> GenerateLayerNormBenchmarkCases(double tolerance = 1e-3) {
    return {
        MakeLayerNormBenchmarkParam(2, 512, 512, -1, 1, tolerance),
        MakeLayerNormBenchmarkParam(2, 512, 512, -1, 2, tolerance),
        MakeLayerNormBenchmarkParam(2, 512, 512, -1, 4, tolerance),
        MakeLayerNormBenchmarkParam(2, 512, 1024, -1, 1, tolerance),
        MakeLayerNormBenchmarkParam(2, 512, 1024, -1, 2, tolerance),
        MakeLayerNormBenchmarkParam(2, 512, 1024, -1, 4, tolerance),
        MakeLayerNormBenchmarkParam(2, 256, 2048, -1, 1, tolerance),
        MakeLayerNormBenchmarkParam(2, 256, 4096, -1, 1, tolerance),
        MakeLayerNormBenchmarkParam(1, 128, 512, -1, 1, tolerance),
        MakeLayerNormBenchmarkParam(4, 512, 512, -1, 1, tolerance),
        MakeLayerNormBenchmarkParam(8, 256, 512, -1, 1, tolerance),
        MakeLayerNormBenchmarkParam(2, 512, 512, 1, 1, tolerance),
        MakeLayerNormBenchmarkParam(2, 512, 1024, 1, 1, tolerance),
        MakeLayerNormBenchmarkParam(16, 256, 0, -1, 1, tolerance),
        MakeLayerNormBenchmarkParam(32, 512, 0, -1, 1, tolerance),
        MakeLayerNormBenchmarkParam(64, 1024, 0, -1, 1, tolerance),
    };
}

static std::string GenerateLayerNormBenchmarkCasesName(const ::testing::TestParamInfo<LayerNormParam> & info) {
    const auto & param  = info.param;
    const auto   hidden = param.shape.size() > 2 ? param.shape[2] : 0;
    return "B" + std::to_string(param.shape[0]) + "_S" + std::to_string(param.shape[1]) + "_H" +
           std::to_string(hidden) + FormatLayerNormAxisName(param.axis) + "_T" + std::to_string(param.threads);
}

template <typename ActType> class SpineLayerNormQDQOpTester : public SpineOptester {
  public:
    SpineLayerNormQDQOpTester(int threads = 1) : SpineOptester(threads) {}

    void SetAxis(int axis) { axis_ = axis; }

    void SetEpsilon(float epsilon) { epsilon_ = epsilon; }

    void SetOutputScaleAndZeroPoint(float output_scale, ActType output_zero_point) {
        output_scale_      = output_scale;
        output_zero_point_ = output_zero_point;
    }

    void SetHasBeta(bool has_beta) { has_beta_ = has_beta; }

    void GenerateRandomInput(const SpineDims & shape, float scale, ActType zero_point) {
        constexpr int32_t kHalfRange = 64;
        const int32_t     qmin       = static_cast<int32_t>(std::numeric_limits<ActType>::min());
        const int32_t     qmax       = static_cast<int32_t>(std::numeric_limits<ActType>::max());
        const int32_t     zp         = static_cast<int32_t>(zero_point);
        const int32_t     min_value  = std::max(qmin, zp - kHalfRange);
        const int32_t     max_value  = std::min(qmax, zp + kHalfRange);

        GenerateRandom(Input_, shape, 1, scale, zero_point, min_value, max_value);
    }

    void GenerateRandomScale(const SpineDims & shape, float range_min, float range_max) {
        GenerateRandom(Scale_, shape, range_min, range_max);
    }

    void GenerateRandomBeta(const SpineDims & shape, float range_min, float range_max) {
        GenerateRandom(Beta_, shape, range_min, range_max);
    }

    void Run() {
        if (!IsExecutorCreated()) {
            BuildGraph();
        }
        FeedAndExecute();
    }

  private:
    void BuildGraph() {
        auto * q_in_tensor  = MakeTensor("q_in", true, false);
        auto * q_in_scale   = MakeTensor("q_in_scale", true, false);
        auto * q_in_zp      = MakeTensor("q_in_zp", true, false);
        auto * scale_tensor = MakeTensor("scale", true, false);

        AddlInitializers(q_in_scale);
        AddlInitializers(q_in_zp);
        AddlInitializers(scale_tensor);

        auto * dq_in_node = MakeNode("DequantizeLinear", "q_in_node", { q_in_tensor, q_in_scale, q_in_zp }, 1);
        auto & dq_out     = dq_in_node->Output(0);

        std::vector<::spacemit::framework::SpineTensor *> op_inputs{ &dq_out, scale_tensor };
        if (has_beta_) {
            auto * beta_tensor = MakeTensor("beta", true, false);
            AddlInitializers(beta_tensor);
            op_inputs.push_back(beta_tensor);
        }

        auto * layernorm_node = MakeNode("LayerNormalization", "LayerNormNode", op_inputs, 1);
        layernorm_node->AddAttribute("axis", axis_);
        layernorm_node->AddAttribute("epsilon", epsilon_);

        auto & layernorm_out = layernorm_node->Output(0);

        auto * q_out_scale = MakeTensor("q_out_scale", true, false);
        auto * q_out_zp    = MakeTensor("q_out_zp", true, false);
        AddlInitializers(q_out_scale);
        AddlInitializers(q_out_zp);

        auto * q_out_node = MakeNode("QuantizeLinear", "q_out_node", { &layernorm_out, q_out_scale, q_out_zp }, 1);
        auto & q_out      = q_out_node->Output(0);
        AddOutputs(&q_out);

        input_tensors_ = { q_in_tensor, q_in_scale, q_in_zp, scale_tensor };
        if (has_beta_) {
            input_tensors_.push_back(op_inputs.back());
        }
        input_tensors_.push_back(q_out_scale);
        input_tensors_.push_back(q_out_zp);
        output_tensors_.push_back(&q_out);

        CreateExecutor();
    }

    void FeedAndExecute() {
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        auto data_type = ::spacemit::core::dtype::kInt8;
        if constexpr (std::is_same_v<ActType, uint8_t>) {
            data_type = ::spacemit::core::dtype::kUInt8;
        }

        size_t input_idx = 0;
        input_data.emplace(input_tensors_[input_idx++]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(data_type, Input_.shape_), Input_.data_.get()));
        input_data.emplace(
            input_tensors_[input_idx++]->Name(),
            ::spacemit::framework::OnnxTensorData(
                ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }), Input_.scale_.get()));
        input_data.emplace(input_tensors_[input_idx++]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(data_type, { 1 }), Input_.zero_point_.get()));
        input_data.emplace(input_tensors_[input_idx++]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, Scale_.shape_),
                               Scale_.data_.get()));
        if (has_beta_) {
            input_data.emplace(
                input_tensors_[input_idx++]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, Beta_.shape_),
                    Beta_.data_.get()));
        }
        input_data.emplace(
            input_tensors_[input_idx++]->Name(),
            ::spacemit::framework::OnnxTensorData(
                ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }), &output_scale_));
        input_data.emplace(input_tensors_[input_idx++]->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(data_type, { 1 }), &output_zero_point_));

        SpineDims Y_shape;
        ComputeExpectedOutput(Y_shape);
        Execute(input_data, output_data);

        auto & output_name = output_tensors_[0]->Name();
        ASSERT_TRUE(output_data.find(output_name) != output_data.end())
            << "output name " << output_name << " not found";

        auto & output_tensor     = output_data.find(output_name)->second;
        auto   output_numel      = ShapeSize(Y_shape);
        auto   pred_output_numel = ShapeSize(output_tensor.tensor_info.shape);
        auto * output_pred       = reinterpret_cast<ActType *>(output_tensor.GetBufferRaw());
        auto * output_ref        = reinterpret_cast<ActType *>(Y_Ref_.get());
        CheckOutput<ActType>(output_pred, output_ref, pred_output_numel, output_numel, 1, 0);
    }

    void ComputeExpectedOutput(SpineDims & Y_shape) {
        Y_shape                   = Input_.shape_;
        const int64_t rank        = static_cast<int64_t>(Y_shape.size());
        const int64_t format_axis = axis_ < 0 ? rank + axis_ : axis_;
        const int64_t batch_size =
            std::accumulate(Y_shape.begin(), Y_shape.begin() + format_axis, int64_t{ 1 }, std::multiplies<int64_t>());
        const int64_t reduce_size =
            std::accumulate(Y_shape.begin() + format_axis, Y_shape.end(), int64_t{ 1 }, std::multiplies<int64_t>());
        const int64_t output_numel = ShapeSize(Y_shape);

        Y_Ref_ = TestAllocator::MakeUniquePtr<ActType>(allocator_, output_numel);

        const float   input_scale = Input_.scale_.get()[0];
        const int32_t input_zp    = static_cast<int32_t>(Input_.zero_point_.get()[0]);
        auto          rq = SpineOptester::template RequantizeValues<ActType>(static_cast<int32_t>(output_zero_point_));

        for (int64_t bi = 0; bi < batch_size; ++bi) {
            const int64_t base   = bi * reduce_size;
            float         mean   = 0.0f;
            float         sq_sum = 0.0f;

            for (int64_t i = 0; i < reduce_size; ++i) {
                const float x =
                    static_cast<float>(static_cast<int32_t>(Input_.data_.get()[base + i]) - input_zp) * input_scale;
                mean += x;
                sq_sum += x * x;
            }

            mean /= static_cast<float>(reduce_size);
            const float inv_std = 1.0f / std::sqrt(sq_sum / static_cast<float>(reduce_size) - mean * mean + epsilon_);

            for (int64_t i = 0; i < reduce_size; ++i) {
                const float x =
                    static_cast<float>(static_cast<int32_t>(Input_.data_.get()[base + i]) - input_zp) * input_scale;
                float y = (x - mean) * inv_std * Scale_.data_.get()[i];
                if (has_beta_) {
                    y += Beta_.data_.get()[i];
                }
                Y_Ref_.get()[base + i] = RequantizeOutput<ActType>(y, 1.0f / output_scale_, rq);
            }
        }
    }

  private:
    QuantizedTensor<ActType>                          Input_;
    FloatTensor<float>                                Scale_;
    FloatTensor<float>                                Beta_;
    IAllocatorUniquePtr<ActType>                      Y_Ref_;
    std::vector<::spacemit::framework::SpineTensor *> input_tensors_;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors_;
    bool                                              has_beta_{ false };
    int                                               axis_{ -1 };
    float                                             epsilon_{ 1e-5f };
    float                                             output_scale_{ 1.0f / 32.0f };
    ActType                                           output_zero_point_{ 0 };
};

using LayerNormQDQParam = std::tuple<int64_t, bool, int64_t>;

static std::vector<LayerNormQDQParam> GenerateLayerNormQDQTestCases() {
    std::vector<LayerNormQDQParam> test_cases;
    const SpineDims                shape_indices = { 0, 3, 4, 5 };

    for (auto si : shape_indices) {
        for (bool has_beta : { false, true }) {
            for (int64_t threads : { 1, 4 }) {
                test_cases.emplace_back(si, has_beta, threads);
            }
        }
    }

    return test_cases;
}

static std::string GenerateLayerNormQDQTestCasesName(const ::testing::TestParamInfo<LayerNormQDQParam> & info) {
    auto         si       = std::get<0>(info.param);
    auto         has_beta = std::get<1>(info.param);
    auto         threads  = std::get<2>(info.param);
    const auto & shape    = GetLayerNormShapes()[si];

    std::string shape_str = "S";
    for (size_t i = 0; i < shape.size(); ++i) {
        shape_str += std::to_string(shape[i]);
        if (i + 1 < shape.size()) {
            shape_str += "x";
        }
    }

    return shape_str + "_Beta" + (has_beta ? "1" : "0") + "_T" + std::to_string(threads);
}

template <typename ActType> class LayerNormQDQTestSuite : public ::testing::TestWithParam<LayerNormQDQParam> {
  protected:
    void SetUp() override {
        auto         si       = std::get<0>(GetParam());
        auto         has_beta = std::get<1>(GetParam());
        auto         threads  = std::get<2>(GetParam());
        const auto & shape    = GetLayerNormShapes()[si];

        SpineLayerNormQDQOpTester<ActType> test(static_cast<int>(threads));
        test.SetHasBeta(has_beta);
        test.SetOutputScaleAndZeroPoint(1.0f / 32.0f, static_cast<ActType>(std::is_same_v<ActType, uint8_t> ? 127 : 0));
        test.GenerateRandomScale({ shape.back() }, 0.5f, 1.5f);
        if (has_beta) {
            test.GenerateRandomBeta({ shape.back() }, -0.5f, 0.5f);
        }

        for (int i = 0; i < 5; ++i) {
            test.GenerateRandomInput(shape, 1.0f / 16.0f,
                                     static_cast<ActType>(std::is_same_v<ActType, uint8_t> ? 127 : 0));
            test.Run();
        }
    }
};

using LAYERNORM_QDQ_S8 = LayerNormQDQTestSuite<int8_t>;
using LAYERNORM_QDQ_U8 = LayerNormQDQTestSuite<uint8_t>;

// Float32 test suites
using LAYERNORM_F32            = LayerNormTestSuite<float, false, LayerNormalizationTag>;
using LAYERNORM_F32_SIMPLIFIED = LayerNormTestSuite<float, false, SimplifiedLayerNormalizationTag>;
using SKIPLAYERNORM_F32        = LayerNormTestSuite<float, true, SkipLayerNormalizationTag>;
using SKIPLAYERNORM_F32_SIMPLE = LayerNormTestSuite<float, true, SkipSimplifiedLayerNormalizationTag>;

// Float16 test suites
using LAYERNORM_F16            = LayerNormTestSuite<_spe_fp16_, false, LayerNormalizationTag>;
using LAYERNORM_F16_SIMPLIFIED = LayerNormTestSuite<_spe_fp16_, false, SimplifiedLayerNormalizationTag>;
using SKIPLAYERNORM_F16        = LayerNormTestSuite<_spe_fp16_, true, SkipLayerNormalizationTag>;
using SKIPLAYERNORM_F16_SIMPLE = LayerNormTestSuite<_spe_fp16_, true, SkipSimplifiedLayerNormalizationTag>;

using LAYERNORM_BENCH_F32 = LayerNormTestSuite<float, false, LayerNormalizationTag, 1>;
using LAYERNORM_BENCH_F16 = LayerNormTestSuite<_spe_fp16_, false, LayerNormalizationTag, 1>;

// Float32 TEST_P
TEST_P(LAYERNORM_F32, _) {}

TEST_P(LAYERNORM_F32_SIMPLIFIED, _) {}

TEST_P(SKIPLAYERNORM_F32, _) {}

TEST_P(SKIPLAYERNORM_F32_SIMPLE, _) {}

// Float16 TEST_P
TEST_P(LAYERNORM_F16, _) {}

TEST_P(LAYERNORM_F16_SIMPLIFIED, _) {}

TEST_P(SKIPLAYERNORM_F16, _) {}

TEST_P(SKIPLAYERNORM_F16_SIMPLE, _) {}

TEST_P(LAYERNORM_QDQ_S8, _) {}

TEST_P(LAYERNORM_QDQ_U8, _) {}

TEST_P(LAYERNORM_BENCH_F32, _) {}

TEST_P(LAYERNORM_BENCH_F16, _) {}

// Float32 instantiation
INSTANTIATE_TEST_SUITE_P(LayerNormTest,
                         LAYERNORM_F32,
                         ::testing::ValuesIn(GenerateLayerNormTestCases()),
                         GenerateLayerNormTestCasesName);

INSTANTIATE_TEST_SUITE_P(LayerNormTest,
                         LAYERNORM_F32_SIMPLIFIED,
                         ::testing::ValuesIn(GenerateLayerNormTestCases()),
                         GenerateLayerNormTestCasesName);

INSTANTIATE_TEST_SUITE_P(LayerNormTest,
                         SKIPLAYERNORM_F32,
                         ::testing::ValuesIn(GenerateLayerNormTestCases()),
                         GenerateLayerNormTestCasesName);

INSTANTIATE_TEST_SUITE_P(LayerNormTest,
                         SKIPLAYERNORM_F32_SIMPLE,
                         ::testing::ValuesIn(GenerateLayerNormTestCases()),
                         GenerateLayerNormTestCasesName);

// Float16 instantiation
// INSTANTIATE_TEST_SUITE_P(LayerNormTest,
//                          LAYERNORM_F16,
//                          ::testing::ValuesIn(GenerateLayerNormTestCases()),
//                          GenerateLayerNormTestCasesName);

// INSTANTIATE_TEST_SUITE_P(LayerNormTest,
//                          LAYERNORM_F16_SIMPLIFIED,
//                          ::testing::ValuesIn(GenerateLayerNormTestCases()),
//                          GenerateLayerNormTestCasesName);

// INSTANTIATE_TEST_SUITE_P(LayerNormTest,
//                          SKIPLAYERNORM_F16,
//                          ::testing::ValuesIn(GenerateLayerNormTestCases()),
//                          GenerateLayerNormTestCasesName);

// INSTANTIATE_TEST_SUITE_P(LayerNormTest,
//                          SKIPLAYERNORM_F16_SIMPLE,
//                          ::testing::ValuesIn(GenerateLayerNormTestCases()),
//                          GenerateLayerNormTestCasesName);

INSTANTIATE_TEST_SUITE_P(LayerNormBenchmarkTest,
                         LAYERNORM_BENCH_F32,
                         ::testing::ValuesIn(GenerateLayerNormBenchmarkCases()),
                         GenerateLayerNormBenchmarkCasesName);

INSTANTIATE_TEST_SUITE_P(LayerNormBenchmarkTest,
                         LAYERNORM_BENCH_F16,
                         ::testing::ValuesIn(GenerateLayerNormBenchmarkCases(1e-2)),
                         GenerateLayerNormBenchmarkCasesName);

INSTANTIATE_TEST_SUITE_P(LayerNormTest,
                         LAYERNORM_QDQ_S8,
                         ::testing::ValuesIn(GenerateLayerNormQDQTestCases()),
                         GenerateLayerNormQDQTestCasesName);

INSTANTIATE_TEST_SUITE_P(LayerNormTest,
                         LAYERNORM_QDQ_U8,
                         ::testing::ValuesIn(GenerateLayerNormQDQTestCases()),
                         GenerateLayerNormQDQTestCasesName);

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
