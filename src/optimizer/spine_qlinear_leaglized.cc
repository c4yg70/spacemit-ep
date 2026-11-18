// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "optimizer/spine_graph_transformer.h"
#include "utils/node_helper.h"
#include "utils/spine_node_attributes.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::utils::SpineNodeAttributes;

void SpineGraphTransformer::QLinearLeaglization(  //
    SpineGraph & subgraph) {
    size_t max_index = subgraph.GetMaxNodeIndex();
    for (size_t index = 0; index < max_index; index++) {
#if 1
        auto node = subgraph.GetSpineNode(index);

        if (node == nullptr) {
            continue;
        }

        if (node->OpType() != "DynamicQuantizeLinear") {
            continue;
        }

        auto out_dtype = SpineNodeAttributes::GetAttributes(
            node, "dtype", std::optional<int64_t>(ONNX_NAMESPACE::TensorProto_DataType_UINT8));
        if (out_dtype != ONNX_NAMESPACE::TensorProto_DataType_INT8) {
            node->Attributes().erase("dtype");
            node->AddAttribute("dtype", ONNX_NAMESPACE::TensorProto_DataType_INT8);
        }
#else
        auto node = subgraph.GetSpineNode(index);

        if (node == nullptr) {
            continue;
        }

        if (node->OpType() != "Concat") {
            continue;
        }

        size_t limit_post_q_size = 1;
        size_t limit_pre_q_size  = node->InputCount();

        auto & post_q_nodes = node->Output(0).GetConsumers();
        if (post_q_nodes.size() != 1) {
            continue;
        }

        auto post_q_node = post_q_nodes[0].GetNode();
        if (post_q_node->OpType() != "QuantizeLinear") {
            continue;
        }

        auto & post_dq_nodes = post_q_node->Output(0).GetConsumers();
        if (post_dq_nodes.size() != 1) {
            continue;
        }
        auto post_dq_node = post_dq_nodes[0].GetNode();
        if (post_dq_node->OpType() != "DequantizeLinear") {
            continue;
        }

        auto * post_scale_input = post_q_node->Inputs()[1];
        auto * post_zp_input    = post_q_node->InputCount() > 2 ? post_q_node->Inputs()[2] : nullptr;

        std::vector<SpineNode *> pre_dq_nodes;
        std::vector<SpineNode *> pre_q_nodes;
        for (size_t i = 0; i < node->InputCount(); i++) {
            auto pre_dq_node = node->Input(i).GetProducer().GetNode();
            if (pre_dq_node && pre_dq_node->OpType() == "DequantizeLinear") {
                pre_dq_nodes.push_back(pre_dq_node);
            }
        }

        if (pre_dq_nodes.size() != node->InputCount()) {
            continue;
        }

        for (auto * pre_dq_node : pre_dq_nodes) {
            auto pre_q_node = pre_dq_node->Input(0).GetProducer().GetNode();
            if (pre_q_node && pre_q_node->OpType() == "QuantizeLinear") {
                pre_q_nodes.push_back(pre_q_node);
            }
        }

        if (pre_q_nodes.size() != node->InputCount()) {
            continue;
        }

        auto update_qdq_node_input = [&](SpineNode * qdq_node) {
            auto & qdq_inputs          = qdq_node->Inputs();
            auto * old_qdq_scale_input = qdq_inputs[1];
            auto * old_qdq_zp_input    = qdq_inputs.size() > 2 ? qdq_inputs[2] : nullptr;

            if (old_qdq_scale_input != post_scale_input) {
                old_qdq_scale_input->RemoveConsumer(SpineNodeArg(qdq_node, 1, false));
                post_scale_input->AddConsumer(SpineNodeArg(qdq_node, 1, false));
                qdq_inputs[1] = post_scale_input;
            }

            if (old_qdq_zp_input != post_zp_input && post_zp_input && old_qdq_zp_input) {
                old_qdq_zp_input->RemoveConsumer(SpineNodeArg(qdq_node, 2, false));
                post_zp_input->AddConsumer(SpineNodeArg(qdq_node, 2, false));
                qdq_inputs[2] = post_zp_input;
            }
        };

        if (pre_q_nodes.size() == pre_dq_nodes.size()) {
            for (auto * pre_dq_node : pre_dq_nodes) {
                update_qdq_node_input(pre_dq_node);
            }

            for (auto * pre_q_node : pre_q_nodes) {
                update_qdq_node_input(pre_q_node);
            }

            update_qdq_node_input(post_dq_node);
        }
#endif
    }
}

}  // namespace spacemit::optimizer
