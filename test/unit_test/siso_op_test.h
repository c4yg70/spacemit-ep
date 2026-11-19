// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "test_ops.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

#define SpineSISOOpTesterBase SpineSISOOpTester<ActType, QType>

template <typename ActType, QTypeEnum QType> class SpineSISOOpTester : public SpineOptester {
  public:
    SpineSISOOpTester(int threads = 1) : SpineOptester(threads) {}

    void SetOpType(std::string op_type) { op_type_ = op_type; }

    // QLINEAR: generate quantized input
    template <QTypeEnum Q = QType, typename std::enable_if<Q == QTypeEnum::QLINEAR_ENUM, int>::type = 0>
    void GenerateRandomInput(const SpineDims & shape, float scale, ActType zero_point) {
        GenerateRandom(X_, shape, 1, scale, zero_point, std::numeric_limits<ActType>::min(),
                       std::numeric_limits<ActType>::max());
    }

    // FLOAT: generate float input
    template <QTypeEnum Q = QType, typename std::enable_if<Q == QTypeEnum::FLOAT_ENUM, int>::type = 0>
    void GenerateRandomInputF(const SpineDims & shape, float range_min = -5.0f, float range_max = 5.0f) {
        GenerateRandom(XF_, shape, static_cast<ActType>(range_min), static_cast<ActType>(range_max));
    }

    // QLINEAR: set output quantization parameters
    template <QTypeEnum Q = QType, typename std::enable_if<Q == QTypeEnum::QLINEAR_ENUM, int>::type = 0>
    void SetOutputScaleAndZeroPoint(float output_scale, ActType output_zero_point) {
        output_scale_      = output_scale;
        output_zero_point_ = output_zero_point;
    }

    auto & XTensor() {
        if constexpr (QType == QTypeEnum::FLOAT_ENUM) {
            return XF_;
        } else {
            return X_;
        }
    }

    void Run() {
        if (!IsExecutorCreated()) {
            BuildGraph();
        }
        FeedAndExecute();
    }

    virtual void ComputeExpectedOutput(SpineDims & Y_shape) = 0;

    virtual void SetNodeAttributes(::spacemit::framework::SpineNode * node) {}

  protected:
    QuantizedTensor<ActType>     X_;
    FloatTensor<ActType>         XF_;
    IAllocatorUniquePtr<ActType> Y_Ref_;
    size_t                       Y_Ref_size_{ 0 };

    std::vector<::spacemit::framework::SpineTensor *> input_tensors;
    std::vector<::spacemit::framework::SpineTensor *> output_tensors;

    float       output_scale_{ 1.0f };
    ActType     output_zero_point_{ 0 };
    std::string op_type_;

  private:
    void BuildGraph() {
        auto * q_in_tensor = MakeTensor("q_in", true, false);
        input_tensors.push_back(q_in_tensor);

        std::vector<::spacemit::framework::SpineTensor *> op_input;

        if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
            auto * q_in_scale_tensor = MakeTensor("q_in_scale", true, false);
            AddlInitializers(q_in_scale_tensor);
            auto * q_in_zp_tensor = MakeTensor("q_in_zp", true, false);
            AddlInitializers(q_in_zp_tensor);
            auto * q_in_node =
                MakeNode("DequantizeLinear", "q_in_node", { q_in_tensor, q_in_scale_tensor, q_in_zp_tensor }, 1);
            auto & dq_in_tensor = q_in_node->Output(0);
            input_tensors.push_back(q_in_scale_tensor);
            input_tensors.push_back(q_in_zp_tensor);
            op_input.push_back(&dq_in_tensor);
        } else {
            op_input.push_back(q_in_tensor);
        }

        auto * op_node       = MakeNode(op_type_, "op_node", op_input, 1);
        auto & op_out_tensor = op_node->Output(0);

        SetNodeAttributes(op_node);

        if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
            auto * q_out_scale_tensor = MakeTensor("q_out_scale", true, false);
            AddlInitializers(q_out_scale_tensor);
            auto * q_out_zp_tensor = MakeTensor("q_out_zp", true, false);
            AddlInitializers(q_out_zp_tensor);
            input_tensors.push_back(q_out_scale_tensor);
            input_tensors.push_back(q_out_zp_tensor);
            auto * q_out_node =
                MakeNode("QuantizeLinear", "q_out_node", { &op_out_tensor, q_out_scale_tensor, q_out_zp_tensor }, 1);
            auto & q_out_tensor = q_out_node->Output(0);
            output_tensors.push_back(&q_out_tensor);
            AddOutputs(&q_out_tensor);
        } else {
            output_tensors.push_back(&op_out_tensor);
            AddOutputs(&op_out_tensor);
        }

        CreateExecutor();
    }

    void FeedAndExecute() {
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;

        size_t input_index = 0;
        if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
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

        if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
            auto data_type = ::spacemit::core::dtype::kInt8;
            if constexpr (std::is_same_v<ActType, uint8_t>) {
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

        SpineDims Y_shape;
        ComputeExpectedOutput(Y_shape);

        Execute(input_data, output_data);

#ifndef SPINE_BENCHMARK_TEST
        auto & output_name = output_tensors[0]->Name();
        ASSERT_TRUE(output_data.find(output_name) != output_data.end())
            << "output name " << output_name << " not found";

        auto & output_tensor     = output_data.find(output_name)->second;
        auto   output_numel      = this->ShapeSize(Y_shape);
        auto   pred_output_numel = this->ShapeSize(output_tensor.tensor_info.shape);
        auto * output_pred       = reinterpret_cast<ActType *>(output_tensor.GetBufferRaw());
        auto * output_ref        = reinterpret_cast<ActType *>(Y_Ref_.get());

        if constexpr (QType == QTypeEnum::QLINEAR_ENUM) {
            CheckOutput<ActType>(output_pred, output_ref, pred_output_numel, output_numel, 1, 0);
        } else {
            CheckOutput<ActType>(output_pred, output_ref, pred_output_numel, output_numel);
        }
#endif
    }
};

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime
