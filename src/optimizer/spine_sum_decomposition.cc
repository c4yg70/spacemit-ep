// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "optimizer/spine_graph_transformer.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::framework::SpineTensor;

void SpineGraphTransformer::DecomposeSum(SpineGraph & subgraph) {
    size_t              max_index = subgraph.GetMaxNodeIndex();
    std::vector<size_t> remove_nodes;
    for (size_t index = 0; index < max_index; ++index) {
        auto node = subgraph.GetSpineNode(index);
        if (node == nullptr || node->OpType() != "Sum") {
            continue;
        }

        if (node->InputCount() < 2 || node->OutputCount() != 1) {
            continue;
        }

        auto *                     final_output = &node->Output(0);
        std::vector<SpineTensor *> inputs;
        inputs.reserve(node->InputCount());
        for (size_t i = 0; i < node->InputCount(); ++i) {
            auto & input = node->Input(i);
            if (!input.Exists()) {
                inputs.clear();
                break;
            }
            inputs.push_back(&input);
        }
        if (inputs.size() < 2) {
            continue;
        }

        auto *        left            = inputs[0];
        auto *        right           = inputs[1];
        SpineTensor * previous_output = nullptr;

        for (size_t i = 0; i < inputs.size() - 1; ++i) {
            auto add_node      = std::make_unique<SpineNode>();
            add_node->Name()   = node->Name() + "_add_" + std::to_string(i);
            add_node->OpType() = "Add";

            SpineTensor * lhs = nullptr;
            if (i == 0) {
                lhs = left;
                left->RemoveConsumer(SpineNodeArg(node, 0, false));
                right->RemoveConsumer(SpineNodeArg(node, 1, false));
            } else {
                lhs = previous_output;
                lhs->RemoveConsumer(SpineNodeArg(node, 0, false));
            }

            auto * rhs = inputs[i + 1];
            rhs->RemoveConsumer(SpineNodeArg(node, i + 1, false));

            add_node->Inputs().push_back(lhs);
            add_node->Inputs().push_back(rhs);
            lhs->AddConsumer(SpineNodeArg(add_node.get(), 0, false));
            rhs->AddConsumer(SpineNodeArg(add_node.get(), 1, false));

            SpineTensor *                out_tensor = final_output;
            std::unique_ptr<SpineTensor> owned_tensor;
            if (i + 1 != inputs.size() - 1) {
                owned_tensor = std::make_unique<SpineTensor>(node->Name() + "_add_mid_" + std::to_string(i));
                out_tensor   = owned_tensor.get();
            }

            add_node->Outputs().push_back(out_tensor);
            out_tensor->SetProducer(SpineNodeArg(add_node.get(), 0, true));

            if (owned_tensor) {
                subgraph.AddTensor(std::move(owned_tensor));
            }
            subgraph.AddNode(std::move(add_node));

            previous_output = out_tensor;
        }

        remove_nodes.push_back(index);
    }

    for (auto index : remove_nodes) {
        subgraph.RemoveNode(index);
    }
}

}  // namespace spacemit::optimizer
