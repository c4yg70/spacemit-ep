// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cassert>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/core.h"
#include "core/env.h"
#include "core/profiling.h"
#include "executor/spine_onnx_graph_executor.h"
#include "framework/spine_graph.h"
#include "spe_kernel_cxx_helper.h"
#include "utils/utils.h"

#ifndef SPINE_BENCHMARK_TEST
#include "gtest/gtest.h"
#endif

namespace onnxruntime {
namespace spacemit {
namespace test {

/// Host-side allocator used by the operator tests.
///
/// The tests only need aligned host memory plus a unique pointer that releases through it.
/// Keep that contract local so executor tests do not depend on ONNX Runtime's private allocators.
struct TestAllocatorDeleter;

class TestAllocator {
  public:
    virtual ~TestAllocator()          = default;
    virtual void * Alloc(size_t size) = 0;
    virtual void   Free(void * p)     = 0;

    /// Allocates `count` objects of `T`, aligned to 64 bytes so kernels using vector loads stay valid.
    template <typename T>
    static std::unique_ptr<T, TestAllocatorDeleter> MakeUniquePtr(const std::shared_ptr<TestAllocator> & allocator,
                                                                  size_t                                 count) {
        constexpr size_t kAlignment = 64;
        const size_t     bytes      = count * sizeof(T);
        if (bytes == 0) {
            return std::unique_ptr<T, TestAllocatorDeleter>();
        }

        // Room for the alignment shift plus the two-word header described above.
        const size_t overhead = kAlignment + 2 * sizeof(void *);
        void *       base     = allocator->Alloc(bytes + overhead);
        if (base == nullptr) {
            throw std::bad_alloc();
        }

        uintptr_t raw     = reinterpret_cast<uintptr_t>(base) + 2 * sizeof(void *);
        uintptr_t aligned = (raw + kAlignment - 1) & ~(static_cast<uintptr_t>(kAlignment) - 1);

        void ** header = reinterpret_cast<void **>(aligned) - 2;
        header[0]      = base;
        header[1]      = allocator.get();

        return std::unique_ptr<T, TestAllocatorDeleter>(reinterpret_cast<T *>(aligned));
    }
};

/// Releases blocks handed out by `TestAllocator::MakeUniquePtr`. Stateless so the pointer type stays
/// default-constructible — several tensors in these tests are default-initialised then filled in.
struct TestAllocatorDeleter {
    void operator()(void * aligned) const noexcept {
        if (aligned == nullptr) {
            return;
        }
        void ** header    = reinterpret_cast<void **>(aligned) - 2;
        void *  base      = header[0];
        auto *  allocator = static_cast<TestAllocator *>(header[1]);
        allocator->Free(base);
    }
};

/// Host allocator backed by the C runtime, matching `onnxruntime::CPUAllocator` for these tests.
class TestCpuAllocator : public TestAllocator {
  public:
    void * Alloc(size_t size) override {
        if (size == 0) {
            return nullptr;
        }
        void * p = std::malloc(size);
        if (p == nullptr) {
            throw std::bad_alloc();
        }
        return p;
    }

    void Free(void * p) override { std::free(p); }
};

/// Keeps the name the operator tests already use, so they did not need to change.
template <typename T> using IAllocatorUniquePtr = std::unique_ptr<T, TestAllocatorDeleter>;

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime

namespace onnxruntime {
namespace spacemit {
namespace test {

#ifndef SPINE_BENCHMARK_TEST
using ::testing::Combine;
using ::testing::TestWithParam;
using ::testing::Values;
using ::testing::ValuesIn;
#endif

enum QTypeEnum : size_t { FLOAT_ENUM, QLINEAR_ENUM, DYNAMIC_QLINEAR_ENUM };

class SpineOptester {
  public:
    SpineOptester(int num_threads = 1);

    ~SpineOptester();

    ::spacemit::framework::SpineTensor * MakeTensor(std::string tensor_name,
                                                    bool        is_input  = false,
                                                    bool        is_output = false);

    ::spacemit::framework::SpineNode * MakeNode(std::string                                       op_type,
                                                std::string                                       op_name,
                                                std::vector<::spacemit::framework::SpineTensor *> input_tensors,
                                                size_t                                            output_count);

    void SetName(const std::string & name) { spine_graph_->SetName(name); }

    void AddInputs(::spacemit::framework::SpineTensor * tensor) { spine_graph_->AddGraphInputs(tensor); }

    void AddlInitializers(::spacemit::framework::SpineTensor * tensor) { spine_graph_->AddGraphInitializers(tensor); }

    void AddOutputs(::spacemit::framework::SpineTensor * tensor) { spine_graph_->AddGraphOutputs(tensor); }

    void CreateExecutor();

    ::spacemit::framework::SpineGraph & GetSpineGraph() { return *spine_graph_; }

    void Execute(::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & input_data,  //
                 ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & output_data);

    void PrepareForPredict(
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & input_data,  //
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & output_data);

    void RunPredictOnly(
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & input_data);

    void SetDisableFp16Epilogue(bool disable_float16_epilogue_in) {
        disable_float16_epilogue_in_ = disable_float16_epilogue_in;
    }

    bool GetDisableFp16Epilogue() { return disable_float16_epilogue_in_; }

    bool IsExecutorCreated() { return spine_graph_executor_ != nullptr; }

    ::spacemit::framework::SpineGraph & GetGraph() { return *spine_graph_; }

    static int64_t ShapeSize(const std::vector<int64_t> & shape) {
        return static_cast<int64_t>(
            std::accumulate(shape.cbegin(), shape.cend(), int64_t{ 1 }, std::multiplies<int64_t>()));
    }

    static bool NextPosition(int64_t N, const int64_t * shape, int64_t * dims) {
        // Loop over spatial axes in reverse order to choose an index, like counting.
        bool incremented = false;
        for (int64_t d_i = N - 1; d_i >= 0; --d_i) {
            int64_t d_max = shape[d_i];
            SPINE_EXPECT(dims[d_i] < d_max, "spatial index exceeds dimension");
            if (dims[d_i] == d_max - 1) {
                dims[d_i] = 0;
            } else {  // dims[d_i] < d_max - 1
                ++dims[d_i];
                incremented = true;
                break;
            }
        }
        return incremented;
    }

  public:
    template <typename T> struct QuantizedTensor {
        IAllocatorUniquePtr<T>     data_;
        IAllocatorUniquePtr<float> scale_;
        IAllocatorUniquePtr<T>     zero_point_;
        std::vector<int64_t>       shape_;
        std::vector<int64_t>       quantize_parameter_shape_;
    };

    template <typename T> struct FloatTensor {
        IAllocatorUniquePtr<T> data_;
        std::vector<int64_t>   shape_;
    };

    template <typename T> struct RequantizeValues {
        RequantizeValues(int32_t zero_point) {
            min_value_  = static_cast<double>(mlir::speir::numeric_limits_min<T>());
            max_value_  = static_cast<double>(mlir::speir::numeric_limits_max<T>());
            zero_point_ = static_cast<double>(zero_point);
        }

        double min_value_;
        double max_value_;
        double zero_point_;
    };

    template <typename T, typename SumT, typename BiasT, typename ScaleT>
    T RequantizeOutput(SumT sum, BiasT bias, ScaleT scale, RequantizeValues<T> & requantize_values) {
        float f = std::nearbyintf(static_cast<float>(sum) * static_cast<float>(scale) + static_cast<float>(bias));
        if constexpr (std::is_integral_v<T>) {
            int32_t f_i32 = static_cast<int32_t>(f) + static_cast<int32_t>(requantize_values.zero_point_);
            f_i32         = std::min(f_i32, static_cast<int32_t>(requantize_values.max_value_));
            f_i32         = std::max(f_i32, static_cast<int32_t>(requantize_values.min_value_));
            return static_cast<T>(f_i32);
        } else {
            f = f + static_cast<float>(requantize_values.zero_point_);
            f = std::min(f, static_cast<float>(requantize_values.max_value_));
            f = std::max(f, static_cast<float>(requantize_values.min_value_));
            return static_cast<T>(f);
        }
    }

    template <typename T, typename ValueT, typename ScaleT>
    T RequantizeOutput(ValueT val, ScaleT scale, RequantizeValues<T> & requantize_values) {
        float f = std::nearbyintf(static_cast<float>(val) * static_cast<float>(scale));
        if constexpr (std::is_integral_v<T>) {
            int32_t f_i32 = static_cast<int32_t>(f) + static_cast<int32_t>(requantize_values.zero_point_);
            f_i32         = std::min(f_i32, static_cast<int32_t>(requantize_values.max_value_));
            f_i32         = std::max(f_i32, static_cast<int32_t>(requantize_values.min_value_));
            return static_cast<T>(f_i32);
        } else {
            f = f + static_cast<float>(requantize_values.zero_point_);
            f = std::min(f, static_cast<float>(requantize_values.max_value_));
            f = std::max(f, static_cast<float>(requantize_values.min_value_));
            return static_cast<T>(f);
        }
    }

#ifndef SPINE_BENCHMARK_TEST
    template <typename T> double kahan_sum(const T * data, int64_t size) {
        double sum   = 0.0;
        double error = 0.0;

        for (int64_t i = 0; i < size; ++i) {
            double val = static_cast<double>(data[i]);
            double y   = val - error;
            double t   = sum + y;
            error      = (t - sum) - y;
            sum        = t;
        }

        return sum;
    }

    template <typename T> double CheckOutputCosine(const T * output, const T * expected_output, int64_t size) {
        double dot_product      = 0.0;
        double norm_output_sq   = 0.0;
        double norm_expected_sq = 0.0;
        double error_dot        = 0.0;
        double error_out        = 0.0;
        double error_exp        = 0.0;

        for (int64_t i = 0; i < size; ++i) {
            double val_out = static_cast<double>(output[i]);
            double val_exp = static_cast<double>(expected_output[i]);

            double product = val_out * val_exp;
            double y_dot   = product - error_dot;
            double t_dot   = dot_product + y_dot;
            error_dot      = (t_dot - dot_product) - y_dot;
            dot_product    = t_dot;

            double y_out   = val_out * val_out - error_out;
            double t_out   = norm_output_sq + y_out;
            error_out      = (t_out - norm_output_sq) - y_out;
            norm_output_sq = t_out;

            double y_exp     = val_exp * val_exp - error_exp;
            double t_exp     = norm_expected_sq + y_exp;
            error_exp        = (t_exp - norm_expected_sq) - y_exp;
            norm_expected_sq = t_exp;
        }

        double norm_output   = std::sqrt(norm_output_sq);
        double norm_expected = std::sqrt(norm_expected_sq);

        const double epsilon = 1e-12;
        if (norm_output < epsilon || norm_expected < epsilon) {
            return (norm_output < epsilon && norm_expected < epsilon) ? 1.0 : 0.0;
        }

        double similarity = dot_product / (norm_output * norm_expected);

        return std::max(-1.0, std::min(1.0, similarity));
    }

    template <typename T>
    void CheckOutput(const T * output,
                     const T * expected_output,
                     int64_t   size,
                     int64_t   ref_size,
                     double    atol = 1e-5f,
                     double    rtol = 1e-3f) {
        GTEST_ASSERT_TRUE(size == ref_size) << "output shape mismatch, expected: " << ref_size << ", actual: " << size;
        std::vector<std::tuple<int64_t, T, T, double>> error_pair;
        double                                         max_diff_rate = 0.0f;
        double                                         max_diff      = 0.0f;
        for (size_t i = 0; i < size; ++i) {
            T      output_val          = output[i];
            T      expected_output_val = expected_output[i];
            double diff                = fabs((double) output_val - (double) expected_output_val);
            double round_diff =
                fabs((double) output_val - (double) expected_output_val) / fabs((double) expected_output_val + 1e-8f);

            max_diff_rate = fmax(round_diff, max_diff_rate);

            if (diff > atol && round_diff > rtol && diff > max_diff) {
                max_diff = fmax(diff, max_diff);
                error_pair.emplace_back(std::make_tuple<int64_t, T, T, double>(
                    std::move(i), std::move(output_val), std::move(expected_output_val), std::move(diff)));
            }
        }

        if (error_pair.size() > 0) {
            std::sort(error_pair.begin(), error_pair.end(),
                      [](const std::tuple<int64_t, T, T, double> & a, const std::tuple<int64_t, T, T, double> & b) {
                          return std::get<3>(a) > std::get<3>(b);
                      });
            auto consine_diff = CheckOutputCosine(output, expected_output, size);
            for (size_t i = 0; i < std::min(error_pair.size(), size_t(5)); ++i) {
                int64_t idx                 = std::get<0>(error_pair[i]);
                T       output_val          = std::get<1>(error_pair[i]);
                T       expected_output_val = std::get<2>(error_pair[i]);
                double  diff                = std::get<3>(error_pair[i]);
                std::cout << "output[" << idx << "] mismatch, expected: " << static_cast<float>(expected_output_val)
                          << ", actual: " << static_cast<float>(output_val) << ", diff: " << diff << std::endl;
            }
            double error_rate = ((double) error_pair.size()) / size;

            if (disable_float16_epilogue_in_) {
                if constexpr (std::is_same<T, float>::value || std::is_same<T, _spe_fp16_>::value) {
                    if (consine_diff >= 0.9999 && max_diff <= 0.5f) {
                        std::cout << "[WARNING] cosine_diff: " << consine_diff << ", check passed" << std::endl;
                    } else {
                        ADD_FAILURE() << "cosine_diff: " << consine_diff << ", max_diff: " << max_diff
                                      << ", show top5 error";
                    }
                } else {
                    if (consine_diff >= 0.9999 && error_pair.size() <= 5) {
                        std::cout << "[WARNING] cosine_diff: " << consine_diff << ", check passed" << std::endl;
                    } else {
                        ADD_FAILURE() << "cosine_diff: " << consine_diff << ", max_diff: " << max_diff
                                      << ", show top5 error";
                    }
                }
            } else {
                if constexpr (std::is_same<T, float>::value || std::is_same<T, _spe_fp16_>::value) {
                    if (consine_diff >= 0.9999 && max_diff <= 1.0f && error_rate <= 0.01) {
                        std::cout << "[WARNING] cosine_diff: " << consine_diff << ", check passed" << std::endl;
                    } else {
                        ADD_FAILURE() << "cosine_diff: " << consine_diff << ", max_diff: " << max_diff
                                      << ", show top5 error";
                    }
                } else {
                    if (consine_diff >= 0.9999 && max_diff <= 1.0f && error_rate <= 0.01) {
                        std::cout << "[WARNING] cosine_diff: " << consine_diff << ", check passed" << std::endl;
                    } else {
                        ADD_FAILURE() << "cosine_diff: " << consine_diff << ", max_diff: " << max_diff
                                      << ", show top5 error";
                    }
                }
            }
        }
    }
#endif

    void EnableProfiling(std::string profile_file_prefix);

    bool ExchangeProfilingEnabledForWarmup(bool enabled) {
        bool old          = enable_profiling_;
        enable_profiling_ = enabled;
        return old;
    }

    std::shared_ptr<TestAllocator> allocator_;
    std::default_random_engine     generator_{ 1234 };

  private:
    void PrepareForRun(
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & input_data);
    void PrepareOutputData(
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & output_data,
        std::vector<uint64_t *> *                                                               magic_number_ptr);

    std::unique_ptr<::spacemit::framework::SpineGraph>             spine_graph_;
    std::unique_ptr<::spacemit::framework::SpineONNXGraphExecutor> spine_graph_executor_;
    std::vector<::spacemit::framework::SpineNode *>                spine_nodes_;
    std::vector<::spacemit::framework::SpineTensor *>              spine_tensors_;
    std::vector<::spacemit::framework::SpineTensor *>              dnnl_inputs_;
    std::vector<::spacemit::framework::SpineTensor *>              dnnl_outputs_;
    std::vector<IAllocatorUniquePtr<int8_t>>                       output_alloc_data_;
    int64_t                                                        op_version_{ 15 };
    int64_t                                                        num_threads_{ 1 };

    std::unique_ptr<::spacemit::core::SpineProfile> spine_profile_{ nullptr };
    ::spacemit::core::SpineTimePoint                spine_profile_start_points_;
    bool                                            enable_profiling_{ false };
    bool                                            disable_float16_epilogue_in_{ true };
    bool                                            predict_only_prepared_{ false };
    std::string                                     debug_profile_prefix_;

  public:
    template <typename T>
    void GenerateRandom(FloatTensor<T> & tensor, const std::vector<int64_t> & shape, float min_value, float max_value) {
        int64_t shape_size = ShapeSize(shape);

        if (tensor.data_ == nullptr) {
            tensor.data_ = std::move(TestAllocator::MakeUniquePtr<T>(allocator_, shape_size));
        }

        tensor.shape_      = shape;
        auto * tensor_data = tensor.data_.get();

        if constexpr (std::is_same<T, float>::value) {
            std::uniform_real_distribution<float> distribution(min_value, max_value);
            for (size_t n = 0; n < shape_size; n++) {
                tensor_data[n] = static_cast<T>(distribution(generator_));
            }
        } else if constexpr (std::is_same<T, _spe_fp16_>::value) {
            std::uniform_real_distribution<float> distribution(static_cast<float>(min_value),
                                                               static_cast<float>(max_value));
            for (size_t n = 0; n < shape_size; n++) {
                tensor_data[n] = static_cast<T>(distribution(generator_));
            }
        } else {
            std::uniform_int_distribution<int32_t> distribution(min_value, max_value);
            for (size_t n = 0; n < shape_size; n++) {
                tensor_data[n] = static_cast<T>(distribution(generator_));
            }
        }
    }

    template <typename T>
    void GenerateRandom(QuantizedTensor<T> & tensor, const std::vector<int64_t> & shape, T min_value, T max_value) {
        int64_t shape_size = ShapeSize(shape);

        if (tensor.data_ == nullptr) {
            tensor.data_ = std::move(TestAllocator::MakeUniquePtr<T>(allocator_, shape_size));
        }

        tensor.shape_      = shape;
        auto * tensor_data = tensor.data_.get();

        if constexpr (std::is_same<T, float>::value) {
            std::uniform_real_distribution<float> distribution(min_value, max_value);
            for (size_t n = 0; n < shape_size; n++) {
                tensor_data[n] = static_cast<T>(distribution(generator_));
            }
        } else {
            std::uniform_int_distribution<int32_t> distribution(min_value, max_value);
            for (size_t n = 0; n < shape_size; n++) {
                tensor_data[n] = static_cast<T>(distribution(generator_));
            }
        }
    }

    template <typename T>
    void GenerateRandom(QuantizedTensor<T> &         tensor,
                        const std::vector<int64_t> & shape,
                        const int64_t                quantize_parameter_size,
                        float                        scale,
                        T                            zero_point,
                        int32_t                      min_value,
                        int32_t                      max_value) {
        std::uniform_int_distribution<int32_t> distribution(min_value, max_value);
        int64_t                                shape_size                   = ShapeSize(shape);
        bool                                   need_init_quantize_parameter = false;

        if (tensor.data_ == nullptr) {
            tensor.data_ = std::move(TestAllocator::MakeUniquePtr<T>(allocator_, shape_size));
        }

        if (tensor.scale_ == nullptr) {
            need_init_quantize_parameter = true;
            tensor.scale_ = std::move(TestAllocator::MakeUniquePtr<float>(allocator_, quantize_parameter_size));
        }

        if (tensor.zero_point_ == nullptr) {
            tensor.zero_point_ = std::move(TestAllocator::MakeUniquePtr<T>(allocator_, quantize_parameter_size));
        }

        auto * tensor_data     = tensor.data_.get();
        auto * scale_data      = tensor.scale_.get();
        auto * zero_point_data = tensor.zero_point_.get();

        tensor.shape_                    = shape;
        tensor.quantize_parameter_shape_ = { quantize_parameter_size };

        if (need_init_quantize_parameter) {
            for (size_t n = 0; n < quantize_parameter_size; n++) {
                scale_data[n]      = scale + 0.1 * scale * (n % 2);
                zero_point_data[n] = zero_point;
            }
        }

        if constexpr (std::is_same_v<T, float>) {
            for (size_t n = 0; n < shape_size; n++) {
                tensor_data[n] = (static_cast<T>(distribution(generator_)) - zero_point) * scale;
            }
        } else {
            for (size_t n = 0; n < shape_size; n++) {
                tensor_data[n] = static_cast<T>(distribution(generator_));
            }
        }
    }
};

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
