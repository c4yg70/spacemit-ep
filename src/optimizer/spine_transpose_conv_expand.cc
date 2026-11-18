// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "optimizer/spine_graph_transformer.h"
#include "utils/node_helper.h"
#include "utils/spine_node_attributes.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineTensor;
using ::spacemit::utils::SpineNodeAttributes;

using ::spacemit::core::SpineDims;

namespace {
bool IsInputTransposePath(const std::vector<SpineTensor *> & graph_inputs, SpineNode * transpose_node) {
    if (transpose_node == nullptr || transpose_node->InputCount() < 1) {
        return false;
    }

    SpineNode *   current_node   = transpose_node;
    size_t        current_index  = 0;
    SpineTensor * current_tensor = &(transpose_node->Input(0));

    while (current_tensor != nullptr && current_tensor->Exists()) {
        if (!current_tensor->IsConstant() &&
            std::find(graph_inputs.begin(), graph_inputs.end(), current_tensor) != graph_inputs.end()) {
            return true;
        }

        auto & producer_link = current_tensor->GetProducer();
        auto * producer      = producer_link.GetNode();
        if (producer == nullptr) {
            return false;
        }

        if (producer->OpType() != "QuantizeLinear" && producer->OpType() != "DequantizeLinear") {
            return false;
        }

        if (producer->InputCount() < 1 || producer->OutputCount() != 1) {
            return false;
        }

        auto * producer_in  = producer->Inputs()[0];
        auto * producer_out = producer->Outputs()[0];
        if (producer_in == nullptr || producer_out == nullptr || producer_out != current_tensor) {
            return false;
        }

        if (producer_out->IsGraphOutput() || producer_out->GetConsumers().size() != 1) {
            return false;
        }

        auto consumer = producer_out->GetConsumers()[0];
        if (consumer.GetNode() != current_node || consumer.GetIndex() != current_index) {
            return false;
        }

        current_node   = producer;
        current_index  = 0;
        current_tensor = producer_in;
    }

    return false;
}
}  // namespace

void SpineGraphTransformer::TransposeConvExpand(  //
    SpineGraph & subgraph) {
    size_t max_index    = subgraph.GetMaxNodeIndex();
    auto   arch_info    = core_arch_info_;
    auto   graph_inputs = subgraph.GetGraphInputs();
    for (size_t index = 0; index < max_index; index++) {
        std::vector<size_t> fusion_indices;
        auto                node = subgraph.GetSpineNode(index);

        if (node == nullptr) {
            continue;
        }

        if (node->OpType() != "Transpose") {
            continue;
        }

        if (!IsInputTransposePath(graph_inputs, node)) {
            continue;
        }

        auto perm = SpineNodeAttributes::GetAttributes(node, "perm", std::optional<SpineDims>(std::nullopt));

        if (perm.size() != 4) {
            continue;
        }

        if (perm[0] != 0 || perm[1] != 2 || perm[2] != 3 || perm[3] != 1) {
            continue;
        }

        auto & node_output = node->Output(0);

        auto & consumers = node_output.GetConsumers();
        if (consumers.size() != 1) {
            continue;
        }

        if (node_output.IsGraphOutput()) {
            continue;
        }

        auto * post_tensor = &(node_output);
        auto * post_node   = consumers[0].GetNode();
        fusion_indices.push_back(index);
        for (size_t i = 0; i < 2; i++) {
            if (CheckQDQPost(post_node)) {
                fusion_indices.push_back(post_node->Index());
                post_tensor = &(post_node->Output(0));
                post_node   = post_tensor->GetConsumers()[0].GetNode();
            } else {
                break;
            }
        }

        if (fusion_indices.size() != 3) {
            continue;
        }

        if (post_node->OpType() != "Conv") {
            continue;
        }

        auto group = SpineNodeAttributes::GetGroup(post_node);
        if (group != 1) {
            continue;
        }

        auto kernel_shape = SpineNodeAttributes::GetKernelShape(post_node);
        if (kernel_shape.size() != 2) {
            continue;
        }

        auto strides = SpineNodeAttributes::GetStrides(post_node, size_t{ 2 });
        auto pads    = SpineNodeAttributes::GetPads(post_node, size_t{ 2 });
        if (pads.size() > 0) {
            if (!std::all_of(pads.begin() + 1, pads.end(), [&](auto x) { return x == pads[0]; })) {
                continue;
            }
        }
        //todo fix pad unbanlance
        if (strides.size() != 2) {
            continue;
        }
        if (arch_info.fields.core_arch_id == SpineCoreArchID::CoreArchA60 ||
            arch_info.fields.core_arch_id == SpineCoreArchID::CoreArchX60 ||
            arch_info.fields.core_arch_id == SpineCoreArchID::CoreArchX100) {
            bool isK7S2 = kernel_shape[0] == 7 && kernel_shape[1] == 7 && strides[0] == 2 && strides[1] == 2;
            if (!isK7S2) {
                continue;
            }
        } else if (arch_info.fields.core_arch_id == SpineCoreArchID::CoreArchA100) {
            bool isS2       = strides[0] == 2 && strides[1] == 2;
            bool isK7S2     = kernel_shape[0] == 7 && kernel_shape[1] == 7 && isS2;
            bool isK6S2     = kernel_shape[0] == 6 && kernel_shape[1] == 6 && isS2;
            bool isK3S2     = kernel_shape[0] == 3 && kernel_shape[1] == 3 && isS2;
            bool is_support = isK7S2 || isK6S2 || isK3S2;
            if (!is_support) {
                continue;
            }
        }

        node->OpType()      = "TransposeExpand";
        post_node->OpType() = "ConvExpand";

        auto attr = post_node->Attributes().find("pads");
        if (attr != post_node->Attributes().end()) {
            node->Attributes()["pads"] = attr->second;
            post_node->Attributes().erase(attr);
        }

        node->AddAttribute("channel_align", 4);
        post_node->AddAttribute("channel_align", 4);
    }
}
}  // namespace spacemit::optimizer
