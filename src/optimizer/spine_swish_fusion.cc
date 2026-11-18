// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "optimizer/spine_graph_transformer.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineTensor;

void SpineGraphTransformer::SwishFusion(  //
    SpineGraph & subgraph) {
    auto find_sigmoid_side_producer = [&](SpineTensor & tensor, SpineNode * sigmoid_node,
                                          std::vector<size_t> & qdq_indices) -> SpineNode * {
        auto * producer_node = tensor.GetProducer().GetNode();
        while (producer_node != nullptr &&
               (producer_node->OpType() == "QuantizeLinear" || producer_node->OpType() == "DequantizeLinear")) {
            if (!CheckQDQPost(producer_node)) {
                return nullptr;
            }
            qdq_indices.push_back(producer_node->Index());
            producer_node = producer_node->Input(0).GetProducer().GetNode();
        }

        if (producer_node != sigmoid_node) {
            return nullptr;
        }

        return producer_node;
    };

    size_t max_index = subgraph.GetMaxNodeIndex();
    for (size_t index = 0; index < max_index; index++) {
        std::vector<size_t> swish_indices;
        auto                node = subgraph.GetSpineNode(index);

        if (node == nullptr) {
            continue;
        }

        if (node->OpType() != "Sigmoid" && node->OpType() != "HardSigmoid") {
            continue;
        }

        auto & sigmoid_output = node->Output(0);
        if (sigmoid_output.IsGraphOutput() || sigmoid_output.GetConsumers().size() != 1) {
            continue;
        }

        auto & swish_node_input = node->Input(0);
        auto & consumers        = swish_node_input.GetConsumers();
        if (consumers.size() < 2) {
            continue;
        }

        int64_t     mul_input_idx = -1;
        SpineNode * mul_node      = nullptr;
        for (auto & consumer : consumers) {
            auto * consumer_node = consumer.GetNode();
            if (consumer_node == node) {
                continue;
            }

            if (consumer_node->OpType() != "Mul") {
                continue;
            }

            mul_input_idx = consumer.GetIndex();
            mul_node      = consumer_node;
            break;
        }

        if (mul_input_idx != 0 && mul_input_idx != 1) {
            continue;
        }

        swish_indices.push_back(index);

        std::vector<size_t> qdq_indices;
        auto *              sigmoid_side_producer =
            find_sigmoid_side_producer(mul_node->Input(1 - mul_input_idx), node, qdq_indices);
        if (sigmoid_side_producer == nullptr) {
            continue;
        }

        swish_indices.insert(swish_indices.end(), qdq_indices.begin(), qdq_indices.end());
        swish_indices.push_back(mul_node->Index());

        auto   new_node           = std::make_unique<SpineNode>();
        auto * fused_sigmoid_node = subgraph.GetSpineNode(swish_indices[0]);
        auto * fused_mul_node     = mul_node;

        for (auto & attr : fused_sigmoid_node->Attributes()) {
            new_node->Attributes()[attr.first] = attr.second;
        }

        new_node->Name()   = fused_sigmoid_node->Name() + "_FuseWithMul";
        new_node->OpType() = fused_sigmoid_node->OpType() == "Sigmoid" ? "Swish" : "HardSwish";
        new_node->Inputs().push_back(fused_sigmoid_node->Inputs()[0]);
        new_node->Outputs().push_back(fused_mul_node->Outputs()[0]);

        ResolveFusion(subgraph, swish_indices, std::move(new_node));
    }
}

}  // namespace spacemit::optimizer
