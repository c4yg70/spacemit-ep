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

void SpineGraphTransformer::MatMulIntegerFusion(  //
    SpineGraph & subgraph) {
    size_t              max_index = subgraph.GetMaxNodeIndex();
    std::vector<size_t> remove_nodes;
    for (size_t index = 0; index < max_index; index++) {
        std::vector<size_t> matmul_integer_indices;
        auto                node = subgraph.GetSpineNode(index);
        if (node == nullptr || node->OpType() != "MatMulInteger") {
            continue;
        }
        matmul_integer_indices.push_back(index);

        auto & consumers_0 = node->Output(0).GetConsumers();
        if (consumers_0.size() != 1) {
            continue;
        }

        auto * post_node = consumers_0[0].GetNode();
        if (post_node == nullptr || post_node->OpType() != "Cast") {
            continue;
        }
        matmul_integer_indices.push_back(post_node->Index());

        auto & consumers_1 = post_node->Output(0).GetConsumers();
        if (consumers_1.size() != 1) {
            continue;
        }
        auto * matmul_output_node = consumers_1[0].GetNode();
        if (matmul_output_node == nullptr || matmul_output_node->OpType() != "Mul") {
            continue;
        }
        matmul_integer_indices.push_back(matmul_output_node->Index());

        auto   pre_mul_index    = 1 - consumers_1[0].GetIndex();
        auto & pre_mul_producer = matmul_output_node->Input(pre_mul_index).GetProducer();
        if (!pre_mul_producer.Exists() || pre_mul_producer.GetNode() == nullptr ||
            pre_mul_producer.GetNode()->OpType() != "Mul") {
            continue;
        }
        auto * matmul_scale_node = pre_mul_producer.GetNode();
        matmul_integer_indices.push_back(matmul_scale_node->Index());

        if (!matmul_scale_node->Input(1).IsConstant()) {
            continue;
        }

        auto & matmul_scale_producer = matmul_scale_node->Input(0).GetProducer();
        if (!matmul_scale_producer.Exists() || matmul_scale_producer.GetNode() == nullptr ||
            matmul_scale_producer.GetNode()->OpType() != "DynamicQuantizeLinear") {
            continue;
        }
        auto & matmul_producer = node->Input(0).GetProducer();
        if (!matmul_producer.Exists() || matmul_producer.GetNode() == nullptr ||
            matmul_producer.GetNode()->OpType() != "DynamicQuantizeLinear") {
            continue;
        }
        if (matmul_scale_producer.GetNode() != matmul_producer.GetNode()) {
            continue;
        }

        auto & A_input       = node->Input(0);
        auto & A_scale_input = matmul_scale_node->Input(0);
        auto & A_zp_input    = node->Input(2);
        auto & B_input       = node->Input(1);
        auto & B_scale_input = matmul_scale_node->Input(1);
        auto & B_zp_input    = node->Input(3);
        auto & C_output      = matmul_output_node->Output(0);

        auto new_matmul_dequant_a_node      = std::make_unique<SpineNode>();
        new_matmul_dequant_a_node->Name()   = node->Name() + "_dequant_a";
        new_matmul_dequant_a_node->OpType() = "DequantizeLinear";
        new_matmul_dequant_a_node->AddAttribute("axis", 0);

        A_input.RemoveConsumer(SpineNodeArg(node, 0, false));
        new_matmul_dequant_a_node->Inputs().push_back(&A_input);
        A_input.AddConsumer(SpineNodeArg(new_matmul_dequant_a_node.get(), 0, false));

        A_scale_input.RemoveConsumer(SpineNodeArg(matmul_scale_node, 0, false));
        new_matmul_dequant_a_node->Inputs().push_back(&A_scale_input);
        A_scale_input.AddConsumer(SpineNodeArg(new_matmul_dequant_a_node.get(), 1, false));

        A_zp_input.RemoveConsumer(SpineNodeArg(node, 2, false));
        new_matmul_dequant_a_node->Inputs().push_back(&A_zp_input);
        A_zp_input.AddConsumer(SpineNodeArg(new_matmul_dequant_a_node.get(), 2, false));

        auto dequant_a_output = std::make_unique<SpineTensor>(new_matmul_dequant_a_node->Name() + "_output");
        dequant_a_output->SetType(SpineDType::kFloat32);
        new_matmul_dequant_a_node->Outputs().push_back(dequant_a_output.get());
        dequant_a_output->SetProducer(SpineNodeArg(new_matmul_dequant_a_node.get(), 0, true));

        auto new_matmul_dequant_b_node      = std::make_unique<SpineNode>();
        new_matmul_dequant_b_node->Name()   = node->Name() + "_dequant_b";
        new_matmul_dequant_b_node->OpType() = "DequantizeLinear";
        new_matmul_dequant_b_node->AddAttribute("axis", 1);

        B_input.RemoveConsumer(SpineNodeArg(node, 1, false));
        new_matmul_dequant_b_node->Inputs().push_back(&B_input);
        B_input.AddConsumer(SpineNodeArg(new_matmul_dequant_b_node.get(), 0, false));

        B_scale_input.RemoveConsumer(SpineNodeArg(matmul_scale_node, 1, false));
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

        new_matmul_node->Inputs().push_back(dequant_a_output.get());
        dequant_a_output->AddConsumer(SpineNodeArg(new_matmul_node.get(), 0, false));
        new_matmul_node->Inputs().push_back(dequant_b_output.get());
        dequant_b_output->AddConsumer(SpineNodeArg(new_matmul_node.get(), 1, false));
        new_matmul_node->Outputs().push_back(&C_output);
        C_output.SetProducer(SpineNodeArg(new_matmul_node.get(), 0, true));

        subgraph.AddTensor(std::move(dequant_a_output));
        subgraph.AddTensor(std::move(dequant_b_output));
        subgraph.AddNode(std::move(new_matmul_dequant_a_node));
        subgraph.AddNode(std::move(new_matmul_dequant_b_node));
        subgraph.AddNode(std::move(new_matmul_node));

        subgraph.RemoveTensor(post_node->Output(0).Name());
        subgraph.RemoveTensor(post_node->Input(0).Name());
        subgraph.RemoveTensor(matmul_scale_node->Output(0).Name());

        for (auto rm_idx : matmul_integer_indices) {
            remove_nodes.push_back(rm_idx);
        }
    }

    for (auto index : remove_nodes) {
        auto node = subgraph.GetSpineNode(index);
        subgraph.RemoveNode(index);
    }
}

}  // namespace spacemit::optimizer
