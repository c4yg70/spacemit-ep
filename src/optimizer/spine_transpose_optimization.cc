// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "optimizer/spine_graph_transformer.h"
#include "utils/spine_node_attributes.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::utils::SpineNodeAttributes;

// Helper: Check if two perm vectors are inverse
bool ArePermInverse(const std::vector<int64_t> & perm1, const std::vector<int64_t> & perm2) {
    if (perm1.size() != perm2.size()) {
        return false;
    }
    size_t rank = perm1.size();
    for (size_t i = 0; i < rank; ++i) {
        if (perm1[perm2[i]] != static_cast<int64_t>(i)) {
            return false;
        }
    }
    return true;
}

// Helper: Extract 'perm' attribute from Transpose node
bool GetTransposePerm(SpineNode * node, std::vector<int64_t> & perm) {
    if (node->OpType() != "Transpose") {
        return false;
    }

    auto & attrs = node->Attributes();
    auto   it    = attrs.find("perm");
    if (it == attrs.end()) {
        return false;
    }

    const auto & attr_proto = it->second;
    if (attr_proto.ints_size() == 0) {
        return false;
    }

    perm.clear();
    for (int i = 0; i < attr_proto.ints_size(); ++i) {
        perm.push_back(attr_proto.ints(i));
    }
    return true;
}

bool CanEliminateTransposePairAcrossNode(SpineNode * node, const std::vector<int64_t> & pre_perm) {
    if (node->OpType() == "Gelu") {
        return true;
    }

    if (node->OpType() == "LayerNormalization") {
        const auto rank = static_cast<int64_t>(pre_perm.size());
        int64_t    axis = SpineNodeAttributes::GetAttributes(node, "axis", std::optional<int64_t>(-1));
        if (axis < 0) {
            axis += rank;
        }

        // LayerNormalization is only layout-invariant here when the normalized
        // suffix is unchanged by the surrounding transpose pair.
        return axis == rank - 1 && pre_perm.back() == rank - 1;
    }

    return false;
}

void SpineGraphTransformer::TransposeOptimization(SpineGraph & subgraph) {
    auto                                         node_indices     = subgraph.GetSpineNodesInTopologicalOrder();
    static const std::unordered_set<std::string> node_to_be_opted = { "Gelu", "LayerNormalization" };
    std::vector<size_t>                          nodes_to_remove;
    std::vector<std::string>                     tensors_to_remove;
    size_t                                       pre_node_idx  = 0;
    size_t                                       post_node_idx = 0;

    for (size_t idx : node_indices) {
        auto opted_node = subgraph.GetSpineNode(idx);
        if (!opted_node || node_to_be_opted.count(opted_node->OpType()) == 0) {
            continue;
        }

        // opted_node must have exactly one input and one output
        if (opted_node->InputCount() != 1 || opted_node->OutputCount() != 1) {
            continue;
        }

        // // Check: opted_node input must have exactly one producer (a Transpose)
        auto pre_node = opted_node->Input(0).GetProducer().GetNode();

        if (!pre_node || pre_node->OpType() != "Transpose") {
            continue;
        }
        pre_node_idx = pre_node->Index();

        // // Check: opted_node output must have at least one consumer (a Transpose)
        if (opted_node->Output(0).GetConsumers().size() == 0) {
            continue;
        }
        auto post_node = opted_node->Output(0).GetConsumers()[0].GetNode();
        if (!post_node || post_node->OpType() != "Transpose" || opted_node->Output(0).GetConsumers().size() > 1) {
            continue;
        }

        post_node_idx = post_node->Index();

        // Get perm attributes
        std::vector<int64_t> pre_perm, post_perm;
        if (!GetTransposePerm(pre_node, pre_perm) || !GetTransposePerm(post_node, post_perm)) {
            continue;
        }

        // Check if perms are inverse
        if (!ArePermInverse(pre_perm, post_perm)) {
            continue;
        }

        if (!CanEliminateTransposePairAcrossNode(opted_node, pre_perm)) {
            continue;
        }

        // === Perform optimization using SpineTensor's public interfaces ===
        if (pre_node->InputCount() == 0 || pre_node->OutputCount() == 0) {
            continue;
        }
        if (post_node->InputCount() == 0 || post_node->OutputCount() == 0) {
            continue;
        }
        auto & pre_input_tensor         = pre_node->Input(0);
        auto & remove_tensor            = pre_node->Output(0);
        auto & opted_node_output_tensor = opted_node->Output(0);
        auto & post_output_tensor       = post_node->Output(0);
        if (remove_tensor.IsGraphOutput() || opted_node_output_tensor.IsGraphOutput()) {
            continue;
        }
        tensors_to_remove.push_back(remove_tensor.Name());
        tensors_to_remove.push_back(opted_node_output_tensor.Name());

        // Step 1: Update opted_node to consume pre_input_tensor directly
        opted_node->Inputs()[0] = &pre_input_tensor;

        // Step 2: Update pre_input_tensor's consumers
        // (a) Remove pre_node as consumer
        pre_input_tensor.RemoveConsumer(SpineNodeArg(pre_node, 0, false));

        // (b) Add opted_node as consumer
        pre_input_tensor.AddConsumer(SpineNodeArg(opted_node, 0, false));

        // Step 3: Keep post_node's output tensor as the optimized node output
        // so existing graph outputs and downstream consumers stay valid.
        opted_node_output_tensor.ResetProducer();
        opted_node_output_tensor.GetConsumers().clear();
        post_output_tensor.SetProducer(SpineNodeArg(opted_node, 0, true));
        opted_node->Outputs()[0] = &post_output_tensor;

        // Mark nodes for removal
        nodes_to_remove.push_back(post_node_idx);
        nodes_to_remove.push_back(pre_node_idx);
    }

    // Remove nodes in reverse order
    for (size_t node_idx : nodes_to_remove) {
        subgraph.RemoveNode(node_idx);
    }

    // Remove tensors
    for (const std::string & tensor_name : tensors_to_remove) {
        subgraph.RemoveTensor(tensor_name);
    }
}

}  // namespace spacemit::optimizer
