// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "optimizer/spine_graph_transformer.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::framework::SpineTensor;

using ::spacemit::core::SpineDType;

void SpineGraphTransformer::DynamicQuantizationLeaglization(  //
    SpineGraph & subgraph) {
    static const std::unordered_set<std::string> dynamic_q_node_set = { "Conv", "ConvTranspose", "MatMul", "Gemm" };
    // Superset of dynamic_q_node_set: the weight-only scan below must cover every
    // dense-like op that can consume a DequantizeLinear-produced weight, not just
    // the ops this pass rewrites.
    static const std::unordered_set<std::string> dense_op_set       = { "MatMul",         "Gemm",           "BatchGemm",
                                                                        "Conv",           "ConvWithBinary", "ConvTranspose",
                                                                        "MultiHeadMatMul" };
    size_t                                       max_index          = subgraph.GetMaxNodeIndex();
    if (!is_qdq_model_) {
        return;
    }

    // Legalizing weight-only subgraphs makes EP run int8 while ORT CPU stays
    // float (centerpoint accuracy regression), so skip them -- but only real
    // weight-only ones: no activation quant in the ORIGINAL ONNX (checked on
    // the viewer: DecomposeDynamicQuantizeMatMul already rewrote DQMatMul
    // into DQ+MatMul on the spine graph, so dynq subgraphs look weight-only
    // there) AND some dense-like op with a float activation and DQ-produced
    // weight.
    const bool original_has_activation_quant = subgraph.Source().has_activation_quant;
    if (!original_has_activation_quant) {
        bool has_weight_only_dense = false;
        for (auto * node : subgraph.GetSpineNodes()) {
            if (node == nullptr) {
                continue;
            }
            const auto & op_type = node->OpType();
            if (dense_op_set.count(op_type) == 0) {
                continue;
            }
            if (node->InputCount() < 2) {
                continue;
            }
            auto & act          = node->Input(0);
            auto * act_producer = act.Exists() ? act.GetProducer().GetNode() : nullptr;
            if (act_producer != nullptr) {
                const auto & act_producer_type = act_producer->OpType();
                if (act_producer_type == "DequantizeLinear" || act_producer_type == "DynamicQuantizeLinear") {
                    continue;  // activation already quantized -> not weight-only
                }
            }
            auto & weight     = node->Input(1);
            auto * w_producer = weight.Exists() ? weight.GetProducer().GetNode() : nullptr;
            if (w_producer != nullptr && w_producer->OpType() == "DequantizeLinear") {
                has_weight_only_dense = true;
                break;
            }
        }
        if (has_weight_only_dense) {
            return;
        }
    }

    for (size_t index = 0; index < max_index; index++) {
        auto node        = subgraph.GetSpineNode(index);
        bool cast_to_f16 = false;

        if (node == nullptr) {
            continue;
        }

        if (dynamic_q_node_set.count(node->OpType()) == 0) {
            continue;
        }

        int dynamic_q_node_dype = ONNX_NAMESPACE::TensorProto_DataType_INT8;

        auto pre_node_0   = node->Input(0).GetProducer().GetNode();
        auto pre_node_1   = node->Input(1).GetProducer().GetNode();
        bool check_dq_rhs = true;

        if (node->OpType() != "MatMul") {
            if (pre_node_1 == nullptr || pre_node_1->OpType() != "DequantizeLinear") {
                continue;
            }
        }

        if (pre_node_0 && pre_node_0->OpType() == "DequantizeLinear") {
            continue;
        }

        if (pre_node_1 == nullptr || pre_node_1->OpType() != "DequantizeLinear") {
            check_dq_rhs = false;
        }

        if (node->OpType() != "MatMul" && check_dq_rhs) {
            const ONNX_NAMESPACE::TensorProto * tensor_proto = nullptr;
            if (!subgraph.GetInitializedTensor(pre_node_1->Input(0).Name(), tensor_proto)) {
                continue;
            }
            if (!subgraph.GetInitializedTensor(pre_node_1->Input(1).Name(), tensor_proto)) {
                continue;
            }

            const auto weight_data_type = pre_node_1->Input(0).Type();

            if (weight_data_type == SpineDType::kInt8) {
                ;
            } else if (weight_data_type == SpineDType::kUInt8) {
                dynamic_q_node_dype = ONNX_NAMESPACE::TensorProto_DataType_UINT8;
            } else {
                continue;
            }
        }

        int64_t add_dyn_qdq_count  = 0;
        auto    add_dynamic_q_node = [&](SpineTensor * matmul_node_input) {
            auto dynamic_q_node = std::make_unique<SpineNode>();
            auto dq_node        = std::make_unique<SpineNode>();

            dynamic_q_node->Name()   = node->Name() + "_dynamic_q_" + std::to_string(add_dyn_qdq_count);
            dynamic_q_node->OpType() = "DynamicQuantizeLinear";
            dynamic_q_node->Inputs().push_back(matmul_node_input);
            dynamic_q_node->AddAttribute("dtype", dynamic_q_node_dype);
            matmul_node_input->AddConsumer(SpineNodeArg(dynamic_q_node.get(), 0, false));
            add_dyn_qdq_count++;

            auto dynamic_q_output       = std::make_unique<SpineTensor>(dynamic_q_node->Name() + "_output");
            auto dynamic_q_output_scale = std::make_unique<SpineTensor>(dynamic_q_node->Name() + "_output_scale");
            auto dynamic_q_output_zero_point =
                std::make_unique<SpineTensor>(dynamic_q_node->Name() + "_output_zero_point");

            dynamic_q_output->SetType(SpineTensor::ConvertToSpineDType(dynamic_q_node_dype));
            dynamic_q_output_scale->SetType(SpineDType::kFloat32);
            dynamic_q_output_zero_point->SetType(SpineTensor::ConvertToSpineDType(dynamic_q_node_dype));

            dynamic_q_output->SetProducer(SpineNodeArg(dynamic_q_node.get(), 0, true));
            dynamic_q_output_scale->SetProducer(SpineNodeArg(dynamic_q_node.get(), 1, true));
            dynamic_q_output_zero_point->SetProducer(SpineNodeArg(dynamic_q_node.get(), 2, true));

            dynamic_q_node->Outputs().push_back(dynamic_q_output.get());
            dynamic_q_node->Outputs().push_back(dynamic_q_output_scale.get());
            dynamic_q_node->Outputs().push_back(dynamic_q_output_zero_point.get());

            dq_node->Name()   = node->Name() + "_dynamic_dq_" + std::to_string(add_dyn_qdq_count);
            dq_node->OpType() = "DequantizeLinear";
            dq_node->Inputs().push_back(dynamic_q_output.get());
            dq_node->Inputs().push_back(dynamic_q_output_scale.get());
            dq_node->Inputs().push_back(dynamic_q_output_zero_point.get());

            dynamic_q_output->AddConsumer(SpineNodeArg(dq_node.get(), 0, false));
            dynamic_q_output_scale->AddConsumer(SpineNodeArg(dq_node.get(), 1, false));
            dynamic_q_output_zero_point->AddConsumer(SpineNodeArg(dq_node.get(), 2, false));

            auto dq_output = std::make_unique<SpineTensor>(dq_node->Name() + "_output");
            dq_output->SetType(SpineDType::kFloat32);
            dq_output->SetProducer(SpineNodeArg(dq_node.get(), 0, true));
            dq_node->Outputs().push_back(dq_output.get());

            std::vector<SpineNodeArg> post_matmul_consumers;
            for (auto & consumer : matmul_node_input->GetConsumers()) {
                auto consumer_node = consumer.GetNode();
                if (consumer_node && dynamic_q_node_set.find(consumer_node->OpType()) != dynamic_q_node_set.end()) {
                    post_matmul_consumers.push_back(consumer);
                }
            }

            for (auto & consumer : post_matmul_consumers) {
                auto * post_matmul_node                      = consumer.GetNode();
                auto   post_input_index                      = consumer.GetIndex();
                post_matmul_node->Inputs()[post_input_index] = dq_output.get();
                dq_output->AddConsumer(SpineNodeArg(post_matmul_node, post_input_index, false));
                matmul_node_input->RemoveConsumer(SpineNodeArg(post_matmul_node, post_input_index, false));
            }

            subgraph.AddTensor(std::move(dynamic_q_output));
            subgraph.AddTensor(std::move(dynamic_q_output_scale));
            subgraph.AddTensor(std::move(dynamic_q_output_zero_point));
            subgraph.AddTensor(std::move(dq_output));
            subgraph.AddNode(std::move(dynamic_q_node));
            subgraph.AddNode(std::move(dq_node));
        };

        int64_t add_cast_count                      = 0;
        auto    add_cast_to_f16_before_matmul_input = [&](int64_t matmul_input_index) {
            SpineTensor * src = node->Inputs()[matmul_input_index];

            auto cast_node    = std::make_unique<SpineNode>();
            cast_node->Name() = node->Name() + "_cast_to_f16_in" + std::to_string(matmul_input_index) + "_" +
                                std::to_string(add_cast_count++);
            cast_node->OpType() = "Cast";
            cast_node->Inputs().push_back(src);
            cast_node->AddAttribute("to", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);

            src->AddConsumer(SpineNodeArg(cast_node.get(), 0, false));
            src->RemoveConsumer(SpineNodeArg(node, matmul_input_index, false));

            auto cast_out = std::make_unique<SpineTensor>(cast_node->Name() + "_output");
            cast_out->SetProducer(SpineNodeArg(cast_node.get(), 0, true));
            cast_node->Outputs().push_back(cast_out.get());
            cast_out->SetType(SpineDType::kFloat16);
            node->Inputs()[matmul_input_index] = cast_out.get();
            cast_out->AddConsumer(SpineNodeArg(node, matmul_input_index, false));

            subgraph.AddTensor(std::move(cast_out));
            subgraph.AddNode(std::move(cast_node));
        };

        auto add_cast_to_f32_after_matmul_output = [&]() {
            if (node->Outputs().empty() || node->Outputs()[0] == nullptr) {
                return;
            }

            SpineTensor * original_out = node->Outputs()[0];

            auto matmul_f16_out = std::make_unique<SpineTensor>(original_out->Name() + "_f16");
            matmul_f16_out->SetProducer(SpineNodeArg(node, 0, true));
            matmul_f16_out->SetType(SpineDType::kFloat16);
            node->Outputs()[0] = matmul_f16_out.get();

            auto cast_node      = std::make_unique<SpineNode>();
            cast_node->Name()   = node->Name() + "_cast_to_f32_out_" + std::to_string(add_cast_count++);
            cast_node->OpType() = "Cast";
            cast_node->Inputs().push_back(matmul_f16_out.get());
            cast_node->AddAttribute("to", ONNX_NAMESPACE::TensorProto_DataType_FLOAT);

            matmul_f16_out->AddConsumer(SpineNodeArg(cast_node.get(), 0, false));
            original_out->SetProducer(SpineNodeArg(cast_node.get(), 0, true));
            cast_node->Outputs().push_back(original_out);

            subgraph.AddTensor(std::move(matmul_f16_out));
            subgraph.AddNode(std::move(cast_node));
        };
        switch (accuracy_level_) {
            case 1:
                if (node->OpType() == "MatMul" && !check_dq_rhs) {
                    cast_to_f16 = true;
                }
                break;
            case 2:
                if (node->OpType() == "MatMul" && !check_dq_rhs) {
                    continue;
                }
                break;
            default:
                break;
        }
        if (cast_to_f16) {
            add_cast_to_f16_before_matmul_input(0);
            add_cast_to_f16_before_matmul_input(1);
            add_cast_to_f32_after_matmul_output();
        } else {
            add_dynamic_q_node(node->Inputs()[0]);

            if (!check_dq_rhs) {
                add_dynamic_q_node(node->Inputs()[1]);
            }
        }
    }
}

}  // namespace spacemit::optimizer
