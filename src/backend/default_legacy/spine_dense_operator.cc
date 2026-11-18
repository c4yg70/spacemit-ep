// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/spine_dense_operator.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_qlinear.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::operators::OnnxTensorInfo;

void SpineDenseOperator::CheckQDQDense(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type = GetNode()->OpType();

    auto check_deqlinear_scale_constant = [&](SpineNodeArg & producer_node_arg) {
        if (!CheckIsDeqLinear(producer_node_arg)) {
            return false;
        }

        auto * deqlinear_node = producer_node_arg.GetNode();
        auto * scale_memory   = subgraph_executor.GetMemory(deqlinear_node->Input(1));
        return scale_memory != nullptr && scale_memory->GetBufferRaw() != nullptr;
    };

    auto & input_desc        = GetNode()->Input(0);
    auto & input_weight_desc = GetNode()->Input(1);
    auto & output_desc       = GetNode()->Output(0);

    auto update_dynamic_q_output_type = [&](SpineNode * deqlinear_node) {
        auto * dynamic_q_node = deqlinear_node->Input(0).GetProducer().GetNode();
        if (dynamic_q_node == nullptr || dynamic_q_node->OpType() != "DynamicQuantizeLinear") {
            return;
        }

        auto * input_memory  = subgraph_executor.GetMemory(dynamic_q_node->Input(0));
        auto * output_memory = output_tensors_[0].tensor;
        SPINE_EXPECT(input_memory != nullptr && output_memory != nullptr,
                     "dynamic quantized dense expects valid input/output memory");
        auto output_type           = input_memory->tensor_info.data_type;
        output_memory->tensor_info = OnnxTensorInfo(output_type, output_memory->tensor_info.shape);
        output_desc.SetRuntimeMeta(output_memory->tensor_info.shape, output_type);
    };

    auto & feature_producer_node_arg = input_desc.GetProducer();
    auto & weight_producer_node_arg  = input_weight_desc.GetProducer();
    auto & output_consumer_node_args = output_desc.GetConsumers();

    auto feature_is_deqlinear = CheckIsDeqLinear(feature_producer_node_arg);
    auto weight_is_deqlinear  = CheckIsDeqLinear(weight_producer_node_arg);

    is_static_quantized_ = feature_is_deqlinear && weight_is_deqlinear &&
                           check_deqlinear_scale_constant(feature_producer_node_arg) &&
                           check_deqlinear_scale_constant(weight_producer_node_arg) &&
                           (output_consumer_node_args.size() == 1) && CheckIsQLinear(output_consumer_node_args[0]);
    is_dynamic_quantized_ = feature_is_deqlinear && weight_is_deqlinear && (!is_static_quantized_);

    if (is_static_quantized_) {
        auto * feature_producer_node = feature_producer_node_arg.GetNode();
        auto * weight_producer_node  = weight_producer_node_arg.GetNode();
        auto * output_consumer_node  = output_consumer_node_args[0].GetNode();

        auto feature_producer_operator =
            static_cast<SpineOperator *>(subgraph_executor.GetOperator(*feature_producer_node));
        auto weight_producer_operator =
            static_cast<SpineOperator *>(subgraph_executor.GetOperator(*weight_producer_node));
        auto output_consumer_operator =
            static_cast<SpineOperator *>(subgraph_executor.GetOperator(*output_consumer_node));
        feature_producer_operator->delete_use();
        weight_producer_operator->delete_use();

        if (output_consumer_operator == nullptr) {
            post_operators_.push_back(std::unique_ptr<SpineOperator>(
                new SpineQuantizeLinearOperator(subgraph_executor, *output_consumer_node)));
            subgraph_executor.SetOperator(*output_consumer_node, post_operators_.back().get());
            output_consumer_operator = post_operators_.back().get();
        }
        output_consumer_operator->set_overlap();

        input_tensors_[0].GetScaleAndZeroPoint(subgraph_executor, feature_producer_node);
        input_tensors_[0].tensor = subgraph_executor.GetMemory(feature_producer_node->Input(0));

        input_tensors_[1].GetScaleAndZeroPoint(subgraph_executor, weight_producer_node);
        input_tensors_[1].tensor = subgraph_executor.GetMemory(weight_producer_node->Input(0));

        auto quantized_output_memory = subgraph_executor.GetMemory(output_consumer_node->Output(0));
        output_tensors_[0].tensor->SetDominator(quantized_output_memory);
        output_tensors_[0].tensor = quantized_output_memory;
        output_tensors_[0].GetScaleAndZeroPoint(subgraph_executor, output_consumer_node);
    } else if (is_dynamic_quantized_) {
        auto * feature_producer_node = feature_producer_node_arg.GetNode();
        auto * weight_producer_node  = weight_producer_node_arg.GetNode();
        auto   feature_producer_operator =
            static_cast<SpineOperator *>(subgraph_executor.GetOperator(*feature_producer_node));
        auto weight_producer_operator =
            static_cast<SpineOperator *>(subgraph_executor.GetOperator(*weight_producer_node));
        feature_producer_operator->delete_use();
        weight_producer_operator->delete_use();

        input_tensors_[0].tensor = subgraph_executor.GetMemory(feature_producer_node->Input(0));
        input_tensors_[0].GetScaleAndZeroPoint(subgraph_executor, feature_producer_node);

        input_tensors_[1].tensor = subgraph_executor.GetMemory(weight_producer_node->Input(0));
        input_tensors_[1].GetScaleAndZeroPoint(subgraph_executor, weight_producer_node);

        update_dynamic_q_output_type(feature_producer_node);
    }

    if (GetNode()->InputCount() >= 3 && (is_static_quantized_ || is_dynamic_quantized_)) {
        auto & input_bias_desc        = GetNode()->Input(2);
        auto & bias_producer_node_arg = input_bias_desc.GetProducer();
        if (CheckIsDeqLinear(bias_producer_node_arg)) {
            auto * bias_producer_node = bias_producer_node_arg.GetNode();
            auto   bias_producer_operator =
                static_cast<SpineOperator *>(subgraph_executor.GetOperator(*bias_producer_node));
            bias_producer_operator->delete_use();

            input_tensors_[2].tensor = bias_producer_operator->GetOutputTensor(0).tensor;
        }
    }

    if (GetNode()->InputCount() >= 4) {
        if (node_type == "ConvWithBinary" && (is_static_quantized_)) {
            auto & input_binary_desc        = GetNode()->Input(3);
            auto & binary_producer_node_arg = input_binary_desc.GetProducer();
            if (CheckIsDeqLinear(binary_producer_node_arg)) {
                auto * binary_producer_node = binary_producer_node_arg.GetNode();
                auto   binary_producer_operator =
                    static_cast<SpineOperator *>(subgraph_executor.GetOperator(*binary_producer_node));
                binary_producer_operator->delete_use();

                auto quantized_output_memory = subgraph_executor.GetMemory(binary_producer_node->Input(0));
                input_tensors_[3].tensor     = quantized_output_memory;
                input_tensors_[3].GetScaleAndZeroPoint(subgraph_executor, binary_producer_node);
                // inplace binary
                quantized_output_memory->SetDominator(output_tensors_[0].tensor);
            }
        } else {
            SPINE_THROW_EX("{0} expects 4 inputs only for static quantized ConvWithBinary", this->GetNode()->Name());
        }
    }
};

void SpineDenseOperator::GetFusionMode(SpineNode * node) {
    if (node->OpType() == "ConvWithBinary" || node->OpType() == "GemmWithBinary" ||
        node->OpType() == "BatchGemmWithBinary") {
        fused_with_binary_ = 1;
    }

    auto activation_attr = node->Attributes().find("activation");
    if (activation_attr != node->Attributes().end()) {
        activation_type_ = activation_attr->second.s();
    }
    return;
}

}  // namespace spacemit::operators
