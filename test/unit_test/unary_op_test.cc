// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/spine_unary.h"
#include "spe_kernel_cxx.h"
#include "test_ops.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

template <typename ActType> class SpineUnaryOpTester : public SpineOptester {
  public:
    SpineUnaryOpTester(const std::string & op_type, bool is_quantize = false, int64_t threads = 1) :
        SpineOptester(threads) {
        op_type_ = op_type;
        if (op_type_ == "Relu") {
        } else if (op_type_ == "LeakyRelu") {
            // https://onnx.ai/onnx/operators/onnx__LeakyRelu.html#attributes
            alpha_ = 0.01f;
        } else if (op_type_ == "Tanh") {
        } else if (op_type_ == "Neg") {
        } else if (op_type_ == "Sigmoid") {
        } else if (op_type_ == "Clip") {
            // https://onnx.ai/onnx/operators/onnx__Clip.html#attributes
            max_ = static_cast<ActType>(mlir::speir::numeric_limits_max<ActType>());
            min_ = static_cast<ActType>(mlir::speir::numeric_limits_min<ActType>());
        } else if (op_type_ == "HardSigmoid") {
            // https://onnx.ai/onnx/operators/onnx__HardSigmoid.html#attributes
            alpha_ = 0.2f;
            beta_  = 0.5f;
        } else if (op_type_ == "HardSwish") {
            // https://onnx.ai/onnx/operators/onnx__HardSwish.html#attributes
            alpha_ = 1.0f / 6.0f;
            beta_  = 0.5f;
        } else if (op_type_ == "Swish") {
            alpha_ = 1.0f;
        } else if (op_type_ == "Elu") {
            alpha_ = 1.0f;
        } else if (op_type_ == "Selu") {
            // https://onnx.ai/onnx/operators/onnx__Selu.html#attributes
            alpha_ = 1.67326f;
            beta_  = 1.05070f;
        } else if (op_type_ == "Gelu") {
            // https://onnx.ai/onnx/operators/onnx__Gelu.html#attributes
            approximate_ = "none";
        } else {
            throw std::invalid_argument("Unsupported op type " + op_type_);
        }
        is_quantized_ = is_quantize;
    }

    void SetOutputScaleAndZeroPoint(float output_scale, ActType output_zero_point) {
        output_scale_      = output_scale;
        output_zero_point_ = output_zero_point;
    }

    void SetAlpha(float alpha) { alpha_ = alpha; }

    void SetBeta(float beta) { beta_ = beta; }

    void SetMax(ActType max) { max_ = static_cast<ActType>(max); }

    void SetMin(ActType min) { min_ = static_cast<ActType>(min); }

    void SetApproximate(std::string approximate) { approximate_ = approximate; }

    void GenerateRandomInputF(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        GenerateRandom(X_F_, shape, static_cast<ActType>(range_min), static_cast<ActType>(range_max));
    }

    void GenerateRandomInput(const SpineDims & shape, float scale, ActType zero_point) {
        GenerateRandom(X_, shape, 1, scale, zero_point, std::numeric_limits<ActType>::min(),
                       std::numeric_limits<ActType>::max());
    }

    void Run() {
        if (!IsExecutorCreated()) {
            auto * q_in_tensor = MakeTensor("q_in", true, false);
            input_tensors.push_back(q_in_tensor);

            std::vector<::spacemit::framework::SpineTensor *> unary_input_tensors;

            if (is_quantized_) {
                auto * q_in_scale_tensor = MakeTensor("q_in_scale", true, false);
                AddlInitializers(q_in_scale_tensor);
                auto * q_in_zp_tensor = MakeTensor("q_in_zp", true, false);
                AddlInitializers(q_in_zp_tensor);
                auto * q_in_node =
                    MakeNode("DequantizeLinear", "q_in_node", { q_in_tensor, q_in_scale_tensor, q_in_zp_tensor }, 1);
                auto & dq_in_tensor = q_in_node->Output(0);

                input_tensors.push_back(q_in_scale_tensor);
                input_tensors.push_back(q_in_zp_tensor);
                unary_input_tensors.push_back(&dq_in_tensor);
            } else {
                unary_input_tensors.push_back(q_in_tensor);
            }

            if (op_type_ == "Clip") {
                auto * clip_min_tensor = MakeTensor("clip_min", true, false);
                AddlInitializers(clip_min_tensor);
                auto * clip_max_tensor = MakeTensor("clip_max", true, false);
                AddlInitializers(clip_max_tensor);

                unary_input_tensors.push_back(clip_min_tensor);
                unary_input_tensors.push_back(clip_max_tensor);

                input_tensors.push_back(clip_min_tensor);
                input_tensors.push_back(clip_max_tensor);
            }

            auto * unary_node = MakeNode(op_type_, "unary_node", unary_input_tensors, 1);

            if (op_type_ == "Gelu") {
                unary_node->AddAttribute("approximate", approximate_);
            }

            if (op_type_ == "LeakyRelu" || op_type_ == "HardSigmoid" ||  //
                op_type_ == "HardSwish" || op_type_ == "Elu" ||          //
                op_type_ == "Selu" || op_type_ == "Swish"                //
            ) {
                unary_node->AddAttribute("alpha", alpha_);
            }

            if (op_type_ == "HardSigmoid" || op_type_ == "HardSwish") {
                unary_node->AddAttribute("beta", beta_);
            } else if (op_type_ == "Selu") {
                unary_node->AddAttribute("gamma", beta_);
            }

            auto & dq_out_tensor = unary_node->Output(0);

            if (is_quantized_) {
                auto * q_out_scale_tensor = MakeTensor("q_out_scale", true, false);
                AddlInitializers(q_out_scale_tensor);
                auto * q_out_zp_tensor = MakeTensor("q_out_zp", true, false);
                AddlInitializers(q_out_zp_tensor);
                input_tensors.push_back(q_out_scale_tensor);
                input_tensors.push_back(q_out_zp_tensor);
                auto * q_out_node   = MakeNode("QuantizeLinear", "q_out_node",
                                               { &dq_out_tensor, q_out_scale_tensor, q_out_zp_tensor }, 1);
                auto & q_out_tensor = q_out_node->Output(0);
                output_tensors.push_back(&q_out_tensor);
                AddOutputs(&q_out_tensor);
            } else {
                output_tensors.push_back(&dq_out_tensor);
                AddOutputs(&dq_out_tensor);
            }

            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        size_t input_data_idx = 0;
        if constexpr (std::is_same_v<ActType, float>) {
            input_data.emplace(
                input_tensors[input_data_idx]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, X_F_.shape_),
                    X_F_.data_.get()));
        } else if constexpr (std::is_same_v<ActType, int8_t>) {
            input_data.emplace(
                input_tensors[input_data_idx]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, X_.shape_), X_.data_.get()));
        } else if constexpr (std::is_same_v<ActType, uint8_t>) {
            input_data.emplace(
                input_tensors[input_data_idx]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kUInt8, X_.shape_), X_.data_.get()));
        } else if constexpr (std::is_same_v<ActType, _spe_fp16_>) {
            input_data.emplace(
                input_tensors[input_data_idx]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, X_F_.shape_),
                    X_F_.data_.get()));
        } else {
            throw std::invalid_argument("Unsupported data type");
        }
        input_data_idx += 1;

        if (is_quantized_) {
            if constexpr (std::is_same_v<ActType, int8_t>) {
                input_data.emplace(input_tensors[input_data_idx]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }),
                                       X_.scale_.get()));
                input_data.emplace(input_tensors[input_data_idx + 1]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, { 1 }),
                                       X_.zero_point_.get()));
            } else if constexpr (std::is_same_v<ActType, uint8_t>) {
                input_data.emplace(input_tensors[input_data_idx]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }),
                                       X_.scale_.get()));
                input_data.emplace(input_tensors[input_data_idx + 1]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kUInt8, { 1 }),
                                       X_.zero_point_.get()));
            } else {
                throw std::invalid_argument("Unsupported data type");
            }
            input_data_idx += 2;
        }

        if (op_type_ == "Clip") {
            if constexpr (std::is_same_v<ActType, float>) {
                input_data.emplace(
                    input_tensors[input_data_idx]->Name(),
                    ::spacemit::framework::OnnxTensorData(
                        ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }), &min_));
                input_data.emplace(
                    input_tensors[input_data_idx + 1]->Name(),
                    ::spacemit::framework::OnnxTensorData(
                        ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }), &max_));
            } else if constexpr (std::is_same_v<ActType, int8_t>) {
                input_data.emplace(
                    input_tensors[input_data_idx]->Name(),
                    ::spacemit::framework::OnnxTensorData(
                        ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, { 1 }), &min_));
                input_data.emplace(
                    input_tensors[input_data_idx + 1]->Name(),
                    ::spacemit::framework::OnnxTensorData(
                        ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, { 1 }), &max_));
            } else if constexpr (std::is_same_v<ActType, uint8_t>) {
                input_data.emplace(
                    input_tensors[input_data_idx]->Name(),
                    ::spacemit::framework::OnnxTensorData(
                        ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kUInt8, { 1 }), &min_));
                input_data.emplace(
                    input_tensors[input_data_idx + 1]->Name(),
                    ::spacemit::framework::OnnxTensorData(
                        ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kUInt8, { 1 }), &max_));
            } else if constexpr (std::is_same_v<ActType, _spe_fp16_>) {
                input_data.emplace(
                    input_tensors[input_data_idx]->Name(),
                    ::spacemit::framework::OnnxTensorData(
                        ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, { 1 }), &min_));
                input_data.emplace(
                    input_tensors[input_data_idx + 1]->Name(),
                    ::spacemit::framework::OnnxTensorData(
                        ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat16, { 1 }), &max_));
            } else {
                throw std::invalid_argument("Unsupported data type");
            }
            input_data_idx += 2;
        }

        if (is_quantized_) {
            if constexpr (std::is_same_v<ActType, int8_t>) {
                input_data.emplace(input_tensors[input_data_idx]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }),
                                       &output_scale_));
                input_data.emplace(input_tensors[input_data_idx + 1]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt8, { 1 }),
                                       &output_zero_point_));
            } else if constexpr (std::is_same_v<ActType, uint8_t>) {
                input_data.emplace(input_tensors[input_data_idx]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }),
                                       &output_scale_));
                input_data.emplace(input_tensors[input_data_idx + 1]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kUInt8, { 1 }),
                                       &output_zero_point_));
            } else {
                throw std::invalid_argument("Unsupported data type");
            }
            input_data_idx += 2;
        }

        SpineDims Y_shape;
        ComputeExpectedOutput(Y_shape);
        Execute(input_data, output_data);

        auto & output_name = output_tensors[0]->Name();
        ASSERT_TRUE(output_data.find(output_name) != output_data.end())
            << "output name " << output_name << " not found";

        auto & output_tensor = output_data.find(output_name)->second;

        auto   output_numel      = ShapeSize(Y_shape);
        auto   pred_output_numel = ShapeSize(output_tensor.tensor_info.shape);
        auto * output_pred       = reinterpret_cast<ActType *>(output_tensor.GetBufferRaw());
        auto * output_ref        = reinterpret_cast<ActType *>(Y_Ref_.get());

        if (is_quantized_) {
            CheckOutput<ActType>(output_pred, output_ref, pred_output_numel, output_numel, 1, 0);
        } else {
            CheckOutput<ActType>(output_pred, output_ref, pred_output_numel, output_numel);
        }
    }

  private:
    std::string op_type_;
    bool        is_quantized_{ false };

    QuantizedTensor<ActType>     X_;
    FloatTensor<ActType>         X_F_;
    IAllocatorUniquePtr<ActType> Y_Ref_;
    size_t                       Y_Ref_size_{ 0 };

    std::vector<::spacemit::framework::SpineTensor *> input_tensors;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors;

    float   output_scale_{ 1.0f };
    ActType output_zero_point_{ 0 };

    ActType     min_;
    ActType     max_;
    float       alpha_;
    float       beta_;
    std::string approximate_{ "none" };

    void ComputeExpectedOutput(SpineDims & Y_shape) {
        auto in_rank = is_quantized_ ? X_.shape_.size() : X_F_.shape_.size();
        Y_shape.resize(in_rank);

        for (size_t i = 0; i < in_rank; ++i) {
            Y_shape[i] = is_quantized_ ? X_.shape_[i] : X_F_.shape_[i];
        }

        const int64_t output_shape_numel = ShapeSize(Y_shape);
        if (Y_Ref_size_ < output_shape_numel) {
            Y_Ref_      = TestAllocator::MakeUniquePtr<ActType>(allocator_, output_shape_numel);
            Y_Ref_size_ = output_shape_numel;
        }

        const ActType * Xdata       = is_quantized_ ? X_.data_.get() : X_F_.data_.get();
        const float     Xscale      = is_quantized_ ? (X_.scale_.get())[0] : 1.0f;
        const int32_t   Xzero_point = is_quantized_ ? (X_.zero_point_.get())[0] : 0;

        ActType * Ydata = Y_Ref_.get();

        RequantizeValues<ActType> requantize_values(output_zero_point_);
        float                     requantize_scale = 1.0f / output_scale_;

        std::function<float(float)> unary_func;
        if (op_type_ == "Relu") {
            unary_func = [&](float value) {
                return std::max(float{ 0 }, value);
            };
        } else if (op_type_ == "LeakyRelu") {
            unary_func = [&](float value) {
                return std::max(float{ 0 }, value) + alpha_ * std::min(float{ 0 }, value);
            };
        } else if (op_type_ == "Tanh") {
            unary_func = [&](float value) {
                return std::tanh(value);
            };
        } else if (op_type_ == "Neg") {
            unary_func = [&](float value) {
                return -1.0f * value;
            };
        } else if (op_type_ == "Sigmoid") {
            unary_func = [&](float value) {
                return 1.0f / (1.0f + std::exp(-value));
            };
        } else if (op_type_ == "Clip") {
            unary_func = [&](float value) {
                return std::max(std::min(value, (float) max_), (float) min_);
            };
        } else if (op_type_ == "HardSigmoid") {
            unary_func = [&](float value) {
                return std::max(0.0f, std::min(1.0f, alpha_ * value + beta_));
            };
        } else if (op_type_ == "Swish") {
            // alpha_ = 1.0 = SiLU
            unary_func = [&](float value) {
                return value / (1.0f + std::exp(-alpha_ * value));
            };
        } else if (op_type_ == "HardSwish") {
            unary_func = [&](float value) {
                return std::max(0.0f, std::min(1.0f, alpha_ * value + beta_)) * value;
            };
        } else if (op_type_ == "Elu") {
            unary_func = [&](float value) {
                return value >= 0 ? value : alpha_ * (std::exp(value) - 1);
            };
        } else if (op_type_ == "Selu") {
            unary_func = [&](float value) {
                return value > 0.0f ? beta_ * value : beta_ * (alpha_ * std::exp(value) - alpha_);
            };
        } else if (op_type_ == "Gelu") {
            if (approximate_ == "none") {
                unary_func = [&](float value) {
                    return 0.5f * value * (1.0f + std::erf(value / std::sqrt(2.0f)));
                };
            } else if (approximate_ == "tanh") {
                unary_func = [&](float value) {
                    return 0.5f * value *
                           (1.0f + std::tanh(std::sqrt(2.0f / M_PI) * (value + 0.044715f * std::pow(value, 3.0f))));
                };
            }
        } else {
            throw std::invalid_argument("Unsupported op type " + op_type_);
        }

        for (size_t i = 0; i < output_shape_numel; ++i) {
            float Xdequant =
                is_quantized_ ? static_cast<float>(static_cast<int32_t>(Xdata[i]) - Xzero_point) * Xscale : Xdata[i];
            float output_f32 = unary_func(Xdequant);
            if (is_quantized_) {
                Ydata[i] = RequantizeOutput<ActType>(output_f32, requantize_scale, requantize_values);
            } else {
                Ydata[i] = static_cast<ActType>(output_f32);
            }
        }
    }
};

struct UnaryFloatCase {
    std::string name;
    std::string op_type;
    int64_t     threads{ 1 };
    SpineDims   shape;
    float       range_min{ -5.0f };
    float       range_max{ 5.0f };

    bool  set_clip_minmax{ false };
    float clip_min{ 0.0f };
    float clip_max{ 0.0f };

    bool        set_approximate{ false };
    std::string approximate{ "none" };

    int iters{ 10 };
};

static std::string UnaryFloatCaseName(const ::testing::TestParamInfo<UnaryFloatCase> & info) {
    return info.param.name;
}

template <typename DType> class UnaryFloatTestSuite : public ::testing::TestWithParam<UnaryFloatCase> {
  protected:
    void SetUp() override {
        const auto &              c = GetParam();
        SpineUnaryOpTester<DType> test(c.op_type, /*is_quantize=*/false, c.threads);

        if (c.op_type == "Clip" && c.set_clip_minmax) {
            test.SetMin(static_cast<DType>(c.clip_min));
            test.SetMax(static_cast<DType>(c.clip_max));
        }

        if (c.op_type == "Gelu" && c.set_approximate) {
            test.SetApproximate(c.approximate);
        }

        for (int i = 0; i < c.iters; i++) {
            test.GenerateRandomInputF(c.shape, c.range_min, c.range_max);
            test.Run();
        }
    }
};

struct FloatOpSpec {
    const char * base_name;  // 用于拼测试名（如 "Relu", "Tanh"）
    const char * op_type;    // 传给 SpineUnaryOpTester 的 op_type
    float        rmin;
    float        rmax;
    bool         is_clip;
    bool         is_gelu;
};

static void AppendUnaryFloatCases(std::vector<UnaryFloatCase> & out,
                                  const std::string &           dtype_tag,         // "F16" / "F32"
                                  bool                          relu_has_t4_cases  // 仅 F32 需要 true
) {
    const FloatOpSpec ops[] = {
        { "Relu",        "Relu",        -5.0f,   5.0f,   false, false },
        { "LeakyRelu",   "LeakyRelu",   -5.0f,   5.0f,   false, false },
        { "Sigmoid",     "Sigmoid",     -5.0f,   5.0f,   false, false },

        { "Tanh",        "Tanh",        -256.0f, 256.0f, false, false },
        { "Neg",         "Neg",         -256.0f, 256.0f, false, false },
        { "Clip",        "Clip",        -256.0f, 256.0f, true,  false },
        { "HardSigmoid", "HardSigmoid", -256.0f, 256.0f, false, false },
        { "Swish",       "Swish",       -256.0f, 256.0f, false, false },
        { "HardSwish",   "HardSwish",   -256.0f, 256.0f, false, false },
        { "Elu",         "Elu",         -256.0f, 256.0f, false, false },
        { "Selu",        "Selu",        -256.0f, 256.0f, false, false },

        // Gelu：用 is_gelu=true 触发 variants 展开成 GeluTanh/GeluErf（与原用例一致）
        { "Gelu",        "Gelu",        -256.0f, 256.0f, false, true  },
    };

    const int batches[] = { 1, 2 };

    for (int b : batches) {
        const SpineDims shape = { b, 32, 32, 32 };
        const bool      is_b2 = (b == 2);

        for (const auto & op : ops) {
            std::vector<int64_t> threads_list = { 1 };
            if (relu_has_t4_cases && std::string(op.base_name) == "Relu") {
                threads_list = { 1, 4 };
            }

            struct GeluVar {
                const char * name;
                const char * approximate;
            };

            const GeluVar gelu_vars[] = {
                { "GeluTanh", "tanh" },
                { "GeluErf",  "none" },
            };

            for (auto t : threads_list) {
                if (op.is_gelu) {
                    for (const auto & gv : gelu_vars) {
                        UnaryFloatCase c;
                        c.op_type         = op.op_type;
                        c.threads         = t;
                        c.shape           = shape;
                        c.range_min       = op.rmin;
                        c.range_max       = op.rmax;
                        c.set_approximate = true;
                        c.approximate     = gv.approximate;
                        c.iters           = 10;
                        c.name            = std::string(gv.name) + "_" + dtype_tag + (is_b2 ? "B2" : "");
                        out.push_back(c);
                    }
                } else {
                    UnaryFloatCase c;
                    c.op_type   = op.op_type;
                    c.threads   = t;
                    c.shape     = shape;
                    c.range_min = op.rmin;
                    c.range_max = op.rmax;
                    c.iters     = 10;

                    if (op.is_clip) {
                        c.set_clip_minmax = true;
                        c.clip_min        = 0.0f;
                        c.clip_max        = 5.0f;
                    }

                    c.name = std::string(op.base_name) + "_" + dtype_tag + (is_b2 ? "B2" : "");
                    if (t != 1) {
                        c.name += "_T" + std::to_string(t);
                    }

                    out.push_back(c);
                }
            }
        }
    }
}

static std::vector<UnaryFloatCase> GenerateUnaryF16Cases() {
    std::vector<UnaryFloatCase> cases;
    AppendUnaryFloatCases(cases, "F16", /*relu_has_t4_cases=*/false);
    return cases;
}

static std::vector<UnaryFloatCase> GenerateUnaryF32Cases() {
    std::vector<UnaryFloatCase> cases;
    AppendUnaryFloatCases(cases, "F32", /*relu_has_t4_cases=*/true);
    return cases;
}

// ---------------- QLinear（量化）----------------

struct UnaryQLinearCase {
    std::string name;
    std::string op_type;
    int64_t     threads{ 1 };
    SpineDims   shape;

    float   input_scale{ 1.0f };
    int32_t input_zero_point{ 0 };

    float   output_scale{ 1.0f };
    int32_t output_zero_point{ 0 };

    bool        set_approximate{ false };
    std::string approximate{ "none" };

    int iters{ 10 };
};

static std::string UnaryQLinearCaseName(const ::testing::TestParamInfo<UnaryQLinearCase> & info) {
    return info.param.name;
}

template <typename QDType> class QLinearUnaryTestSuite : public ::testing::TestWithParam<UnaryQLinearCase> {
  protected:
    void SetUp() override {
        const auto &               c = GetParam();
        SpineUnaryOpTester<QDType> test(c.op_type, /*is_quantize=*/true, c.threads);

        test.SetOutputScaleAndZeroPoint(c.output_scale, static_cast<QDType>(c.output_zero_point));

        if (c.op_type == "Gelu" && c.set_approximate) {
            test.SetApproximate(c.approximate);
        }

        for (int i = 0; i < c.iters; i++) {
            test.GenerateRandomInput(c.shape, c.input_scale, static_cast<QDType>(c.input_zero_point));
            test.Run();
        }
    }
};

static void AppendQLinearUnaryCases(std::vector<UnaryQLinearCase> & out, const std::string & tag /*"S8"/"U8"*/) {
    const float   in_scale  = 0.2873435914516449f;
    const int32_t in_zp     = 90;
    const float   out_scale = 0.13942963f;
    const int32_t out_zp    = -126;

    const int64_t threads_list[] = { 1, 4 };
    const int     batches[]      = { 1, 2 };

    const char * ops_no_gelu[] = { "Relu",        "LeakyRelu", "Tanh",      "Sigmoid", "Clip",
                                   "HardSigmoid", "Swish",     "HardSwish", "Elu" };

    for (auto op : ops_no_gelu) {
        const std::string base = std::string(op) + "_" + tag;

        for (int b : batches) {
            const SpineDims shape = { b, 64, 16, 32 };
            const bool      is_mb = (b == 2);

            for (auto t : threads_list) {
                UnaryQLinearCase c;
                c.op_type           = op;
                c.threads           = t;
                c.shape             = shape;
                c.input_scale       = in_scale;
                c.input_zero_point  = in_zp;
                c.output_scale      = out_scale;
                c.output_zero_point = out_zp;
                c.iters             = 10;

                c.name = base + (is_mb ? "MultiBatch" : "") + "_T" + std::to_string(t);
                out.push_back(c);
            }
        }
    }

    struct GeluVar {
        const char * suffix;
        const char * approximate;
        bool         set_appr;
    };

    const GeluVar gelu_vars[] = {
        { "GeluTanh", "tanh", true  },
        { "GeluErf",  "none", false },
    };

    for (int b : batches) {
        const SpineDims shape = { b, 64, 16, 32 };
        const bool      is_mb = (b == 2);

        for (auto gv : gelu_vars) {
            for (auto t : threads_list) {
                UnaryQLinearCase c;
                c.op_type           = "Gelu";
                c.threads           = t;
                c.shape             = shape;
                c.input_scale       = in_scale;
                c.input_zero_point  = in_zp;
                c.output_scale      = out_scale;
                c.output_zero_point = out_zp;
                c.set_approximate   = gv.set_appr;
                c.approximate       = gv.approximate;
                c.iters             = 10;

                if (!is_mb) {
                    c.name = tag + std::string("_") + gv.suffix + "_T" + std::to_string(t);
                } else {
                    c.name = tag + std::string("_MultiBatch_") + gv.suffix + "_T" + std::to_string(t);
                }

                out.push_back(c);
            }
        }
    }
}

static std::vector<UnaryQLinearCase> GenerateQLinearUnaryCases_S8() {
    std::vector<UnaryQLinearCase> cases;
    AppendQLinearUnaryCases(cases, "S8");
    return cases;
}

static std::vector<UnaryQLinearCase> GenerateQLinearUnaryCases_U8() {
    std::vector<UnaryQLinearCase> cases;
    AppendQLinearUnaryCases(cases, "U8");
    return cases;
}

// -------- 实例化：UnaryTest（浮点/半精度）--------
using UnaryF16TestSuite = UnaryFloatTestSuite<_spe_fp16_>;
using UnaryF32TestSuite = UnaryFloatTestSuite<float>;

TEST_P(UnaryF16TestSuite, _) {}

TEST_P(UnaryF32TestSuite, _) {}

INSTANTIATE_TEST_SUITE_P(UnaryTest,
                         UnaryF16TestSuite,
                         ::testing::ValuesIn(GenerateUnaryF16Cases()),
                         UnaryFloatCaseName);

INSTANTIATE_TEST_SUITE_P(UnaryTest,
                         UnaryF32TestSuite,
                         ::testing::ValuesIn(GenerateUnaryF32Cases()),
                         UnaryFloatCaseName);

// -------- 实例化：QLinearUnaryTest（量化 S8/U8）--------
using QLinearUnaryS8TestSuite = QLinearUnaryTestSuite<int8_t>;
using QLinearUnaryU8TestSuite = QLinearUnaryTestSuite<uint8_t>;

TEST_P(QLinearUnaryS8TestSuite, _) {}

TEST_P(QLinearUnaryU8TestSuite, _) {}

INSTANTIATE_TEST_SUITE_P(QLinearUnaryTest,
                         QLinearUnaryS8TestSuite,
                         ::testing::ValuesIn(GenerateQLinearUnaryCases_S8()),
                         UnaryQLinearCaseName);

INSTANTIATE_TEST_SUITE_P(QLinearUnaryTest,
                         QLinearUnaryU8TestSuite,
                         ::testing::ValuesIn(GenerateQLinearUnaryCases_U8()),
                         UnaryQLinearCaseName);
}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
