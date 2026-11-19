// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "test_ops.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

#define SpineDenseOpTesterBase SpineDenseOpTester<ActType, FilterType, OutputType, QType>

template <typename ActType, typename FilterType, typename OutputType, QTypeEnum QType>
class SpineDenseOpTester : public SpineOptester {
  public:
    SpineDenseOpTester(int threads = 1) : SpineOptester(threads) {}

    void SetKernelShape(const std::vector<int> & kernel_shape) { kernel_shape_ = kernel_shape; }

    void SetPads(const std::vector<int> & pads) { pads_ = pads; }

    void SetStrides(const std::vector<int> & strides) { strides_ = strides; }

    void SetDilations(const std::vector<int> & dilations) { dilations_ = dilations; }

    void SetGroups(int groups) { groups_ = groups; }

    void SetOpType(std::string op_type) { op_type_ = op_type; }

    void SetActivationType(std::string activation_type) { activation_type_ = activation_type; }

    void SetUseDynamicQuantizeInput(bool use_dynamic_quantize_input = true) {
        use_dynamic_quantize_input_ = use_dynamic_quantize_input;
    }

    template <QTypeEnum Q = QType, typename std::enable_if<Q == QTypeEnum::QLINEAR_ENUM, int>::type = 0>
    void SetOutputScaleAndZeroPoint(float   output_scale,
                                    ActType output_zero_point,
                                    int64_t quantize_parameter_size = 1) {
        output_scale_      = output_scale;
        output_zero_point_ = output_zero_point;
    }

    template <
        QTypeEnum Q = QType,
        typename std::enable_if<Q == QTypeEnum::QLINEAR_ENUM || Q == QTypeEnum::DYNAMIC_QLINEAR_ENUM, int>::type = 0>
    void SetInputScaleAndZeroPoint(float input_scale, ActType input_zero_point, int64_t quantize_parameter_size = 1) {
        if (X_.scale_ == nullptr) {
            X_.scale_      = std::move(TestAllocator::MakeUniquePtr<float>(allocator_, quantize_parameter_size));
            X_.zero_point_ = std::move(TestAllocator::MakeUniquePtr<ActType>(allocator_, quantize_parameter_size));
            X_.quantize_parameter_shape_ = { quantize_parameter_size };
        }
        auto * scale      = X_.scale_.get();
        auto * zero_point = X_.zero_point_.get();
        for (int64_t i = 0; i < quantize_parameter_size; i++) {
            scale[i]      = input_scale + 0.1 * input_scale * (i % 2);
            zero_point[i] = input_zero_point;
        }
    }

    template <
        QTypeEnum Q = QType,
        typename std::enable_if<Q == QTypeEnum::QLINEAR_ENUM || Q == QTypeEnum::DYNAMIC_QLINEAR_ENUM, int>::type = 0>
    void SetWeightScaleAndZeroPoint(float input_scale, ActType input_zero_point, int64_t quantize_parameter_size = 1) {
        if (W_.scale_ == nullptr) {
            W_.scale_      = std::move(TestAllocator::MakeUniquePtr<float>(allocator_, quantize_parameter_size));
            W_.zero_point_ = std::move(TestAllocator::MakeUniquePtr<ActType>(allocator_, quantize_parameter_size));
            W_.quantize_parameter_shape_ = { quantize_parameter_size };
        }
        auto * scale      = W_.scale_.get();
        auto * zero_point = W_.zero_point_.get();
        for (int64_t i = 0; i < quantize_parameter_size; i++) {
            scale[i]      = input_scale + 0.1 * input_scale * (i % 2);
            zero_point[i] = input_zero_point;
        }
    }

    template <
        QTypeEnum Q = QType,
        typename std::enable_if<Q == QTypeEnum::QLINEAR_ENUM || Q == QTypeEnum::DYNAMIC_QLINEAR_ENUM, int>::type = 0>
    void GenerateRandomInput(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        if constexpr (QType == QTypeEnum::DYNAMIC_QLINEAR_ENUM) {
            if (use_dynamic_quantize_input_) {
                GenerateRandom(dynamic_q_input_, shape, range_min, range_max);
                BuildDynamicQuantizedInputReference();
                return;
            }
        }

        if (std::is_floating_point<ActType>::value) {
            GenerateRandom(X_, shape, (ActType) range_min, (ActType) range_max);
        } else {
            GenerateRandom(X_, shape, ActType{ mlir::speir::numeric_limits_min<ActType>() / 2 },
                           ActType{ mlir::speir::numeric_limits_max<ActType>() / 2 });
        }
    }

    template <QTypeEnum Q = QType, typename std::enable_if<Q == QTypeEnum::FLOAT_ENUM, int>::type = 0>
    void GenerateRandomInputF(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        GenerateRandom(XF_, shape, (ActType) range_min, (ActType) range_max);
    }

    template <
        QTypeEnum Q = QType,
        typename std::enable_if<Q == QTypeEnum::QLINEAR_ENUM || Q == QTypeEnum::DYNAMIC_QLINEAR_ENUM, int>::type = 0>
    void GenerateRandomWeights(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        if (std::is_floating_point<FilterType>::value) {
            GenerateRandom(W_, shape, (FilterType) range_min, (FilterType) range_max);
        } else {
            GenerateRandom(W_, shape, FilterType{ mlir::speir::numeric_limits_min<ActType>() / 2 },
                           FilterType{ mlir::speir::numeric_limits_max<ActType>() / 2 });
        }
    }

    template <QTypeEnum Q = QType, typename std::enable_if<Q == QTypeEnum::FLOAT_ENUM, int>::type = 0>
    void GenerateRandomWeightsF(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        GenerateRandom(WF_, shape, (ActType) range_min, (ActType) range_max);
    }

    template <
        QTypeEnum Q = QType,
        typename std::enable_if<Q == QTypeEnum::QLINEAR_ENUM || Q == QTypeEnum::DYNAMIC_QLINEAR_ENUM, int>::type = 0>
    void GenerateRandomBias(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        GenerateRandom(B_, shape, range_min, range_max);
    }

    template <QTypeEnum Q = QType, typename std::enable_if<Q == QTypeEnum::FLOAT_ENUM, int>::type = 0>
    void GenerateRandomBiasF(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        GenerateRandom(BF_, shape, (ActType) range_min, (ActType) range_max);
    }

    void Run() {
        if (!IsExecutorCreated()) {
            std::vector<::spacemit::framework::SpineTensor *> dense_input = {};

            if constexpr (QType == QTypeEnum::DYNAMIC_QLINEAR_ENUM) {
                if (use_dynamic_quantize_input_) {
                    auto * dynamic_q_input_tensor = MakeTensor("dynamic_q_in", true, false);
                    auto   dynamic_q_input_type   = ::spacemit::core::dtype::kFloat32;
                    if constexpr (std::is_same_v<OutputType, _spe_fp16_>) {
                        dynamic_q_input_type = ::spacemit::core::dtype::kFloat16;
                    }
                    dynamic_q_input_tensor->SetType(dynamic_q_input_type);

                    auto * dynamic_q_node =
                        MakeNode("DynamicQuantizeLinear", "dynamic_q_in_node", { dynamic_q_input_tensor }, 3);
                    if constexpr (std::is_same_v<ActType, uint8_t>) {
                        dynamic_q_node->AddAttribute("dtype", ONNX_NAMESPACE::TensorProto_DataType_UINT8);
                    } else {
                        dynamic_q_node->AddAttribute("dtype", ONNX_NAMESPACE::TensorProto_DataType_INT8);
                    }

                    auto * q_in_node = MakeNode(
                        "DequantizeLinear", "q_in_node",
                        { &(dynamic_q_node->Output(0)), &(dynamic_q_node->Output(1)), &(dynamic_q_node->Output(2)) },
                        1);
                    auto & dq_in_tensor = q_in_node->Output(0);

                    input_tensors.push_back(dynamic_q_input_tensor);
                    dense_input.push_back(&dq_in_tensor);
                } else {
                    auto * q_in_tensor       = MakeTensor("q_in", true, false);
                    auto * q_in_scale_tensor = MakeTensor("q_in_scale", true, false);
                    auto * q_in_zp_tensor    = MakeTensor("q_in_zp", true, false);
                    auto * q_in_node         = MakeNode("DequantizeLinear", "q_in_node",
                                                        { q_in_tensor, q_in_scale_tensor, q_in_zp_tensor }, 1);
                    auto & dq_in_tensor      = q_in_node->Output(0);

                    input_tensors.push_back(q_in_tensor);
                    input_tensors.push_back(q_in_scale_tensor);
                    input_tensors.push_back(q_in_zp_tensor);
                    dense_input.push_back(&dq_in_tensor);
                }
            } else if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
                auto * q_in_tensor       = MakeTensor("q_in", true, false);
                auto * q_in_scale_tensor = MakeTensor("q_in_scale", true, false);
                auto * q_in_zp_tensor    = MakeTensor("q_in_zp", true, false);
                auto * q_in_node =
                    MakeNode("DequantizeLinear", "q_in_node", { q_in_tensor, q_in_scale_tensor, q_in_zp_tensor }, 1);
                auto & dq_in_tensor = q_in_node->Output(0);

                if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
                    AddlInitializers(q_in_zp_tensor);
                    AddlInitializers(q_in_scale_tensor);
                }

                input_tensors.push_back(q_in_tensor);
                input_tensors.push_back(q_in_scale_tensor);
                input_tensors.push_back(q_in_zp_tensor);
                dense_input.push_back(&dq_in_tensor);
            } else {
                auto * q_in_tensor = MakeTensor("q_in", true, false);
                input_tensors.push_back(q_in_tensor);
                dense_input.push_back(q_in_tensor);
            }

            auto * q_w_tensor = MakeTensor("q_w", true, false);
            if (weight_is_const_) {
                AddlInitializers(q_w_tensor);
            }
            if constexpr (QType == QTypeEnum::QLINEAR_ENUM || QType == QTypeEnum::DYNAMIC_QLINEAR_ENUM) {
                auto * q_w_scale_tensor = MakeTensor("q_w_scale", true, false);
                auto * q_w_zp_tensor    = MakeTensor("q_w_zp", true, false);
                auto * q_w_node =
                    MakeNode("DequantizeLinear", "q_w_node", { q_w_tensor, q_w_scale_tensor, q_w_zp_tensor }, 1);
                auto & dq_w_tensor = q_w_node->Output(0);

                if (weight_is_const_) {
                    AddlInitializers(q_w_scale_tensor);
                    AddlInitializers(q_w_zp_tensor);
                }

                input_tensors.push_back(q_w_tensor);
                input_tensors.push_back(q_w_scale_tensor);
                input_tensors.push_back(q_w_zp_tensor);
                dense_input.push_back(&dq_w_tensor);
            } else {
                input_tensors.push_back(q_w_tensor);
                dense_input.push_back(q_w_tensor);
            }

            if (B_.data_) {
                auto * q_b_tensor = MakeTensor("q_b", true, false);
                AddlInitializers(q_b_tensor);
                dense_input.push_back(q_b_tensor);
                bias_tensors.push_back(q_b_tensor);
            } else if (BF_.data_) {
                auto * b_tensor = MakeTensor("b", true, false);
                AddlInitializers(b_tensor);
                dense_input.push_back(b_tensor);
                bias_tensors.push_back(b_tensor);
            }

            AppendAdditionalDenseInputs(dense_input);

            auto * dense_node    = MakeNode(op_type_, "dense_node", dense_input, 1);
            auto & dq_out_tensor = dense_node->Output(0);
            if constexpr (QType == QTypeEnum::DYNAMIC_QLINEAR_ENUM && std::is_same_v<OutputType, _spe_fp16_>) {
                dq_out_tensor.SetType(::spacemit::core::dtype::kFloat16);
            }

            SetNodeAttributes(dense_node);
            auto * dense_output_tensor = FinalizeDenseOutput(dq_out_tensor);

            if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
                auto * q_out_scale_tensor = MakeTensor("q_out_scale", true, false);
                auto * q_out_zp_tensor    = MakeTensor("q_out_zp", true, false);
                input_tensors.push_back(q_out_scale_tensor);
                input_tensors.push_back(q_out_zp_tensor);
                auto * q_out_node   = MakeNode("QuantizeLinear", "q_out_node",
                                               { dense_output_tensor, q_out_scale_tensor, q_out_zp_tensor }, 1);
                auto & q_out_tensor = q_out_node->Output(0);

                AddlInitializers(q_out_zp_tensor);
                AddlInitializers(q_out_scale_tensor);

                output_tensors.push_back(&q_out_tensor);

                AddOutputs(&q_out_tensor);
            } else {
                output_tensors.push_back(dense_output_tensor);
                AddOutputs(dense_output_tensor);
            }

            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;
        FillInputData(input_data);

        SpineDims Y_shape;
        ComputeExpectedOutput(Y_shape);

        Execute(input_data, output_data);
#ifndef SPINE_BENCHMARK_TEST
        auto & output_name = output_tensors[0]->Name();

        ASSERT_TRUE(output_data.find(output_name) != output_data.end())
            << "output name " << output_name << " not found";

        auto & output_tensor = output_data.find(output_name)->second;
        ValidateOutputShape(output_tensor.tensor_info.shape, Y_shape);

        auto   output_numel      = ShapeSize(Y_shape);
        auto   pred_output_numel = ShapeSize(output_tensor.tensor_info.shape);
        auto * output_pred       = reinterpret_cast<OutputType *>(output_tensor.GetBufferRaw());
        auto * output_ref        = reinterpret_cast<OutputType *>(Y_Ref_.get());

        if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
            CheckOutput<ActType>(output_pred, output_ref, pred_output_numel, output_numel, 0, 0);
        } else {
            CheckOutput<OutputType>(output_pred, output_ref, pred_output_numel, output_numel);
        }
#endif
    }

    void PrepareForPredictOnly() {
        if (!IsExecutorCreated()) {
            bool enable_profiling = this->ExchangeProfilingEnabledForWarmup(false);
            Run();
            this->ExchangeProfilingEnabledForWarmup(enable_profiling);
        }

        prepared_input_data_.clear();
        prepared_output_data_.clear();
        FillInputData(prepared_input_data_);

        SpineOptester::PrepareForPredict(prepared_input_data_, prepared_output_data_);
    }

    void RunPredictOnly() { SpineOptester::RunPredictOnly(prepared_input_data_); }

    virtual void ComputeExpectedOutput(SpineDims & Y_shape) {};

    virtual void SetNodeAttributes(::spacemit::framework::SpineNode * node) {
        if (pads_.size() > 0) {
            node->AddAttribute("pads", pads_);
        }
        if (dilations_.size() > 0) {
            node->AddAttribute("dilations", dilations_);
        }
        if (groups_ > 1) {
            node->AddAttribute("group", groups_);
        }
        if (kernel_shape_.size() > 0) {
            node->AddAttribute("kernel_shape", kernel_shape_);
        }
        if (strides_.size() > 0) {
            node->AddAttribute("strides", strides_);
        }
        if (transA_) {
            node->AddAttribute("transA", static_cast<const int>(transA_));
        }
        if (transB_) {
            node->AddAttribute("transB", static_cast<const int>(transB_));
        }
        if (alpha_ != 1.0) {
            node->AddAttribute("alpha", alpha_);
        }
        if (beta_ != 1.0) {
            node->AddAttribute("beta", beta_);
        }
        if (!activation_type_.empty()) {
            node->AddAttribute("activation", activation_type_);
        }
    }

    void FillInputData(
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & input_data) {
        input_data.reserve(input_tensors.size() + bias_tensors.size());

        // input
        size_t input_index = 0;
        if constexpr (QType == QTypeEnum::DYNAMIC_QLINEAR_ENUM) {
            if (use_dynamic_quantize_input_) {
                auto data_type = ::spacemit::core::dtype::kFloat32;
                if constexpr (std::is_same_v<OutputType, _spe_fp16_>) {
                    data_type = ::spacemit::core::dtype::kFloat16;
                }
                input_data.emplace(input_tensors[input_index]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(data_type, dynamic_q_input_.shape_),
                                       dynamic_q_input_.data_.get()));
                input_index += 1;
            } else {
                auto data_type = ::spacemit::core::dtype::kInt8;
                if constexpr (std::is_same_v<ActType, uint8_t>) {
                    data_type = ::spacemit::core::dtype::kUInt8;
                }

                input_data.emplace(input_tensors[input_index]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(data_type, X_.shape_), X_.data_.get()));
                input_data.emplace(input_tensors[input_index + 1]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                             X_.quantize_parameter_shape_),
                                       X_.scale_.get()));
                input_data.emplace(input_tensors[input_index + 2]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(data_type, X_.quantize_parameter_shape_),
                                       X_.zero_point_.get()));
                input_index += 3;
            }
        } else if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
            auto data_type = ::spacemit::core::dtype::kInt8;
            if constexpr (std::is_same_v<ActType, uint8_t>) {
                data_type = ::spacemit::core::dtype::kUInt8;
            }

            input_data.emplace(input_tensors[input_index]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(data_type, X_.shape_), X_.data_.get()));
            input_data.emplace(input_tensors[input_index + 1]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                         X_.quantize_parameter_shape_),
                                   X_.scale_.get()));
            input_data.emplace(input_tensors[input_index + 2]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(data_type, X_.quantize_parameter_shape_),
                                   X_.zero_point_.get()));
            input_index += 3;
        } else {
            auto data_type = ::spacemit::core::dtype::kFloat32;
            if constexpr (std::is_same_v<ActType, _spe_fp16_>) {
                data_type = ::spacemit::core::dtype::kFloat16;
            }
            input_data.emplace(input_tensors[input_index]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(data_type, XF_.shape_), XF_.data_.get()));
            input_index += 1;
        }

        // weight
        if constexpr (QType == QTypeEnum::QLINEAR_ENUM || QType == QTypeEnum::DYNAMIC_QLINEAR_ENUM) {
            auto data_type = ::spacemit::core::dtype::kInt8;
            if constexpr (std::is_same_v<FilterType, uint8_t>) {
                data_type = ::spacemit::core::dtype::kUInt8;
            }

            input_data.emplace(input_tensors[input_index]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(data_type, W_.shape_), W_.data_.get()));
            input_data.emplace(input_tensors[input_index + 1]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32,
                                                                         W_.quantize_parameter_shape_),
                                   W_.scale_.get()));
            input_data.emplace(input_tensors[input_index + 2]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(data_type, W_.quantize_parameter_shape_),
                                   W_.zero_point_.get()));
            input_index += 3;
        } else {
            auto data_type = ::spacemit::core::dtype::kFloat32;
            if constexpr (std::is_same_v<FilterType, _spe_fp16_>) {
                data_type = ::spacemit::core::dtype::kFloat16;
            }
            input_data.emplace(input_tensors[input_index]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(data_type, WF_.shape_), WF_.data_.get()));
            input_index += 1;
        }

        // bias
        if (bias_tensors.size()) {
            if constexpr (QType == QTypeEnum::QLINEAR_ENUM || QType == QTypeEnum::DYNAMIC_QLINEAR_ENUM) {
                input_data.emplace(bias_tensors[0]->Name(), ::spacemit::framework::OnnxTensorData(
                                                                ::spacemit::framework::OnnxTensorInfo(
                                                                    ::spacemit::core::dtype::kFloat32, B_.shape_),
                                                                B_.data_.get()));
            } else {
                auto data_type = ::spacemit::core::dtype::kFloat32;
                if constexpr (std::is_same_v<ActType, _spe_fp16_>) {
                    data_type = ::spacemit::core::dtype::kFloat16;
                }
                input_data.emplace(bias_tensors[0]->Name(),
                                   ::spacemit::framework::OnnxTensorData(
                                       ::spacemit::framework::OnnxTensorInfo(data_type, BF_.shape_), BF_.data_.get()));
            }
        }

        // output
        if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
            auto data_type = ::spacemit::core::dtype::kInt8;
            if constexpr (std::is_same_v<OutputType, uint8_t>) {
                data_type = ::spacemit::core::dtype::kUInt8;
            }
            input_data.emplace(
                input_tensors[input_index]->Name(),
                ::spacemit::framework::OnnxTensorData(
                    ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, { 1 }), &output_scale_));
            input_data.emplace(input_tensors[input_index + 1]->Name(),
                               ::spacemit::framework::OnnxTensorData(
                                   ::spacemit::framework::OnnxTensorInfo(data_type, { 1 }), &output_zero_point_));
            input_index += 2;
        }

        if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
            assert(input_index == (3 + 3 + 2));
        } else if (QType == QTypeEnum::DYNAMIC_QLINEAR_ENUM) {
            assert(input_index == (use_dynamic_quantize_input_ ? (1 + 3) : (3 + 3)));
        } else {
            assert(input_index == (1 + 1));
        }

        FillAdditionalInputData(input_data);
    }

    auto & XTensor() {
        if constexpr (QType == QTypeEnum::FLOAT_ENUM) {
            return XF_;
        } else {
            return X_;
        }
    }

    auto & WTensor() {
        if constexpr (QType == QTypeEnum::FLOAT_ENUM) {
            return WF_;
        } else {
            return W_;
        }
    }

    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> prepared_input_data_;
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> prepared_output_data_;

    auto & BTensor() {
        if constexpr (QType == QTypeEnum::FLOAT_ENUM) {
            return BF_;
        } else {
            return B_;
        }
    }

    template <typename TensorT> int32_t GetZeropoint(TensorT & tensor, int64_t idx) {
        if constexpr (QType == QTypeEnum::FLOAT_ENUM) {
            return 0;
        } else {
            return (tensor.zero_point_.get())[idx];
        }
    }

    template <typename TensorT> float GetScale(TensorT & tensor, int64_t idx) {
        if constexpr (QType == QTypeEnum::FLOAT_ENUM) {
            return 1.0f;
        } else {
            if (tensor.quantize_parameter_shape_[0] > idx) {
                return (tensor.scale_.get())[idx];
            } else {
                return (tensor.scale_.get())[0];
            }
        }
    }

  protected:
    virtual void AppendAdditionalDenseInputs(std::vector<::spacemit::framework::SpineTensor *> &) {}

    virtual ::spacemit::framework::SpineTensor * FinalizeDenseOutput(::spacemit::framework::SpineTensor & output) {
        return &output;
    }

    virtual void FillAdditionalInputData(
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> &) {}

    virtual void ValidateOutputShape(const SpineDims &, const SpineDims &) const {}

    float RoundHalfToEven(float input) {
        if (!std::isfinite(input)) {
            return input;
        }
        return input - std::remainderf(input, 1.0f);
    }

    void BuildDynamicQuantizedInputReference() {
        constexpr int32_t quant_min = static_cast<int32_t>(std::numeric_limits<ActType>::min());
        constexpr int32_t quant_max = static_cast<int32_t>(std::numeric_limits<ActType>::max());

        const auto input_numel = ShapeSize(dynamic_q_input_.shape_);
        if (X_.data_ == nullptr) {
            X_.data_ = std::move(TestAllocator::MakeUniquePtr<ActType>(allocator_, input_numel));
        }
        if (X_.scale_ == nullptr) {
            X_.scale_                    = std::move(TestAllocator::MakeUniquePtr<float>(allocator_, 1));
            X_.zero_point_               = std::move(TestAllocator::MakeUniquePtr<ActType>(allocator_, 1));
            X_.quantize_parameter_shape_ = { 1 };
        }
        X_.shape_ = dynamic_q_input_.shape_;

        float min_value = std::numeric_limits<float>::infinity();
        float max_value = -std::numeric_limits<float>::infinity();
        for (int64_t i = 0; i < input_numel; ++i) {
            const float value = static_cast<float>(dynamic_q_input_.data_.get()[i]);
            min_value         = std::min(min_value, value);
            max_value         = std::max(max_value, value);
        }
        min_value = std::min(min_value, 0.0f);
        max_value = std::max(max_value, 0.0f);

        const float scale =
            max_value == min_value ? 1.0f : (max_value - min_value) / static_cast<float>(quant_max - quant_min);
        float zero_point = static_cast<float>(quant_min) - min_value / scale;
        zero_point       = std::max(static_cast<float>(quant_min), std::min(static_cast<float>(quant_max), zero_point));

        X_.scale_.get()[0]      = scale;
        X_.zero_point_.get()[0] = static_cast<ActType>(RoundHalfToEven(zero_point));

        for (int64_t i = 0; i < input_numel; ++i) {
            const float value = static_cast<float>(dynamic_q_input_.data_.get()[i]);
            int32_t     q =
                static_cast<int32_t>(std::nearbyintf(value / scale + static_cast<float>(X_.zero_point_.get()[0])));
            q                 = std::max(quant_min, std::min(quant_max, q));
            X_.data_.get()[i] = static_cast<ActType>(q);
        }
    }

    QuantizedTensor<ActType>        X_;
    QuantizedTensor<FilterType>     W_;
    QuantizedTensor<float>          B_;
    FloatTensor<OutputType>         dynamic_q_input_;
    FloatTensor<ActType>            XF_;
    FloatTensor<ActType>            WF_;
    FloatTensor<ActType>            BF_;
    IAllocatorUniquePtr<OutputType> Y_Ref_;
    size_t                          Y_Ref_size_{ 0 };

    std::vector<::spacemit::framework::SpineTensor *> input_tensors;
    std::vector<::spacemit::framework::SpineTensor *> bias_tensors;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors;

    float   output_scale_{ 1.0f };
    ActType output_zero_point_{ 0 };

    std::string      op_type_{ "Conv" };
    std::vector<int> pads_;
    std::vector<int> strides_;
    std::vector<int> dilations_;
    std::vector<int> kernel_shape_;
    std::string      activation_type_{ "" };
    int              groups_{ 0 };
    bool             transA_{ false };
    bool             transB_{ false };
    bool             use_dynamic_quantize_input_{ false };
    float            alpha_ = 1.0;
    float            beta_  = 1.0;

    bool weight_is_const_{ true };
};

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
