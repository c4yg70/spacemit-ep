// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "optimizer/spine_graph_transformer.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::framework::SpineTensor;

void SpineGraphTransformer::CSELeaglization(  //
    SpineGraph & subgraph) {
    constexpr size_t kMaxCSELoop = 10;
    for (size_t loop = 0; loop < kMaxCSELoop; loop++) {
        std::unordered_map<size_t, size_t> remove_nodes;
        size_t                             max_index = subgraph.GetMaxNodeIndex();
        for (size_t index = 0; index < max_index; index++) {
            if (remove_nodes.find(index) != remove_nodes.end()) {
                continue;
            }

            auto node = subgraph.GetSpineNode(index);

            if (node == nullptr) {
                continue;
            }

            if (node->InputCount() < 1) {
                continue;
            }

            for (size_t i = 0; i < node->InputCount(); i++) {
                auto & tensor_desc = node->Input(i);

                auto & consumers = tensor_desc.GetConsumers();
                if (consumers.size() == 1) {
                    continue;
                }

                for (auto & consumer : consumers) {
                    auto consumer_node = consumer.GetNode();
                    if (node == consumer_node) {
                        continue;
                    }

                    auto node_equal = CheckNodeEqual(node, consumer_node);

                    // Optional outputs the model omits are stored as null pointers, so the
                    // dereference has to be guarded.
                    auto without_graph_output = std::all_of(
                        consumer_node->Outputs().begin(), consumer_node->Outputs().end(),
                        [&](SpineTensor * o_tensor) { return o_tensor == nullptr || !o_tensor->IsGraphOutput(); });

                    if (node_equal && without_graph_output) {
                        remove_nodes.insert(std::pair<size_t, size_t>(consumer_node->Index(), index));
                    }
                }
            }
        }

        auto remove_circle_nodes = [](std::unordered_map<size_t, size_t> & input_remove_nodes) {
            std::unordered_map<size_t, size_t> output_remove_nodes;
            for (auto & remove_node : input_remove_nodes) {
                if (input_remove_nodes.find(remove_node.second) != input_remove_nodes.end()) {
                    auto consumer_index_1 = remove_node.first;
                    auto consumer_index_0 = remove_node.second;
                    auto fused_index      = input_remove_nodes.find(remove_node.second)->second;
                    output_remove_nodes.insert(std::pair<size_t, size_t>(consumer_index_0, fused_index));
                    output_remove_nodes.insert(std::pair<size_t, size_t>(consumer_index_1, fused_index));
                } else {
                    output_remove_nodes.insert(remove_node);
                }
            }
            return output_remove_nodes;
        };

        auto new_remove_nodes = remove_circle_nodes(remove_nodes);

        for (auto & remove_node : new_remove_nodes) {
            auto rm_node    = subgraph.GetSpineNode(remove_node.first);
            auto fused_node = subgraph.GetSpineNode(remove_node.second);

            std::unordered_set<std::string> rm_tensor_names;
            for (size_t i = 0; i < rm_node->OutputCount(); i++) {
                // Both nodes may have omitted this optional output; nothing to rewire then.
                if (rm_node->Outputs()[i] == nullptr || fused_node->Outputs()[i] == nullptr) {
                    continue;
                }
                auto & rm_tensor_desc    = rm_node->Output(i);
                auto & fused_tensor_desc = fused_node->Output(i);
                auto & consumers         = rm_tensor_desc.GetConsumers();

                for (auto & consumer : consumers) {
                    auto consumer_node                           = consumer.GetNode();
                    consumer_node->Inputs()[consumer.GetIndex()] = &fused_tensor_desc;
                    rm_tensor_desc.RemoveConsumer(SpineNodeArg(consumer_node, consumer.GetIndex(), false));
                    fused_tensor_desc.AddConsumer(SpineNodeArg(consumer_node, consumer.GetIndex(), false));
                }

                rm_tensor_names.insert(rm_tensor_desc.Name());
            }

            for (size_t i = 0; i < rm_node->InputCount(); i++) {
                // Absent optional inputs sit in the array as null pointers.
                if (rm_node->Inputs()[i] == nullptr) {
                    continue;
                }
                auto & tensor_desc = rm_node->Input(i);
                tensor_desc.RemoveConsumer(SpineNodeArg(rm_node, i, false));
            }

            rm_node->Inputs().clear();
            rm_node->Outputs().clear();

            for (auto & rm_tensor_name : rm_tensor_names) {
                subgraph.RemoveTensor(rm_tensor_name);
            }
            subgraph.RemoveNode(remove_node.first);
        }

        if (remove_nodes.size() == 0) {
            break;
        }
    }
}

}  // namespace spacemit::optimizer
