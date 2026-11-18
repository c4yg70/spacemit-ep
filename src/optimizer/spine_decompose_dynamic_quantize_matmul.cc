// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "optimizer/spine_graph_transformer.h"
#include "utils/node_helper.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::framework::SpineTensor;

using ::spacemit::core::SpineDType;

void SpineGraphTransformer::DecomposeDynamicQuantizeMatMul(  //
    SpineGraph & subgraph) {
    size_t              max_index = subgraph.GetMaxNodeIndex();
    std::vector<size_t> remove_nodes;
    for (size_t index = 0; index < max_index; index++) {
        auto node = subgraph.GetSpineNode(index);

        if (node == nullptr) {
            continue;
        }

        if (node->OpType() != "DynamicQuantizeMatMul") {
            continue;
        }

        auto & A_input       = node->Input(0);
        auto & B_input       = node->Input(1);
        auto & B_scale_input = node->Input(2);
        auto & B_zp_input    = node->Input(3);
        auto * Bias_input    = node->InputCount() > 4 ? &(node->Input(4)) : nullptr;
        auto & C_output      = node->Output(0);

        auto new_matmul_dequant_b_node      = std::make_unique<SpineNode>();
        new_matmul_dequant_b_node->Name()   = node->Name() + "_dequant_b";
        new_matmul_dequant_b_node->OpType() = "DequantizeLinear";
        new_matmul_dequant_b_node->AddAttribute("axis", 1);

        B_input.RemoveConsumer(SpineNodeArg(node, 1, false));
        new_matmul_dequant_b_node->Inputs().push_back(&B_input);
        B_input.AddConsumer(SpineNodeArg(new_matmul_dequant_b_node.get(), 0, false));

        B_scale_input.RemoveConsumer(SpineNodeArg(node, 2, false));
        new_matmul_dequant_b_node->Inputs().push_back(&B_scale_input);
        B_scale_input.AddConsumer(SpineNodeArg(new_matmul_dequant_b_node.get(), 1, false));

        B_zp_input.RemoveConsumer(SpineNodeArg(node, 3, false));
        new_matmul_dequant_b_node->Inputs().push_back(&B_zp_input);
        B_zp_input.AddConsumer(SpineNodeArg(new_matmul_dequant_b_node.get(), 2, false));

        auto dequant_b_output = std::make_unique<SpineTensor>(new_matmul_dequant_b_node->Name() + "_output");
        dequant_b_output->SetType(SpineDType::kFloat32);
        new_matmul_dequant_b_node->Outputs().push_back(dequant_b_output.get());
        dequant_b_output->SetProducer(SpineNodeArg(new_matmul_dequant_b_node.get(), 0, true));

        auto new_matmul_node      = std::make_unique<SpineNode>();
        new_matmul_node->Name()   = node->Name();
        new_matmul_node->OpType() = "MatMul";

        A_input.RemoveConsumer(SpineNodeArg(node, 0, false));
        new_matmul_node->Inputs().push_back(&A_input);
        A_input.AddConsumer(SpineNodeArg(new_matmul_node.get(), 0, false));
        new_matmul_node->Inputs().push_back(dequant_b_output.get());
        dequant_b_output->AddConsumer(SpineNodeArg(new_matmul_node.get(), 1, false));
        if (Bias_input != nullptr) {
            new_matmul_node->Inputs().push_back(Bias_input);
            Bias_input->RemoveConsumer(SpineNodeArg(node, 4, false));
            Bias_input->AddConsumer(SpineNodeArg(new_matmul_node.get(), 2, false));
        }
        new_matmul_node->Outputs().push_back(&C_output);
        C_output.SetProducer(SpineNodeArg(new_matmul_node.get(), 0, true));

        remove_nodes.push_back(index);
        subgraph.AddTensor(std::move(dequant_b_output));
        subgraph.AddNode(std::move(new_matmul_dequant_b_node));
        subgraph.AddNode(std::move(new_matmul_node));
    }

    for (auto index : remove_nodes) {
        subgraph.RemoveNode(index);
    }
}

}  // namespace spacemit::optimizer
