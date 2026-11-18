// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "optimizer/spine_graph_transformer.h"
#include "optimizer/spine_transpose_common_utils.h"

#include "utils/spine_node_attributes.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::framework::SpineTensor;
using ::spacemit::utils::SpineNodeAttributes;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

namespace {

bool IsMatMulTransposeFusionEnabled(SpineNode * matmul, SpineCoreArchID core_arch_id) {
    if (core_arch_id != SpineCoreArchID::CoreArchA100) {
        return false;
    }

    auto * input_a = matmul->Inputs()[0];
    auto * input_b = matmul->Inputs()[1];
    return input_a && input_b && input_a->Type() == SpineDType::kFloat16 && input_b->Type() == SpineDType::kFloat16;
}

struct PassthroughInput {
    SpineTensor * data_tensor = nullptr;
    size_t        data_index  = 0;
};

bool IsSupportedMatMulTransposeBPerm(SpineNode * transpose) {
    std::vector<int64_t> perm;
    if (!transpose_utils::GetTransposePermAttr(transpose, perm)) {
        return false;
    }

    return perm == std::vector<int64_t>{ 0, 2, 3, 1 } || perm == std::vector<int64_t>{ 0, 2, 1, 3 } ||
           perm == std::vector<int64_t>{ 0, 1, 3, 2 };
}

bool IsSupportedMatMulTransposeACPerm(SpineNode * transpose) {
    std::vector<int64_t> perm;
    if (!transpose_utils::GetTransposePermAttr(transpose, perm)) {
        return false;
    }

    return perm == std::vector<int64_t>{ 0, 2, 1, 3 };
}

bool MatchSingleConsumerTransposeInput(SpineNode *    node,
                                       size_t         input_index,
                                       SpineNode *&   transpose,
                                       SpineTensor *& transpose_input) {
    if (!node || input_index >= node->InputCount()) {
        return false;
    }

    auto * input_tensor = node->Inputs()[input_index];
    if (!input_tensor || !input_tensor->Exists()) {
        return false;
    }

    auto * producer = input_tensor->GetProducer().GetNode();
    if (!producer || producer->OpType() != "Transpose") {
        return false;
    }

    if (input_index == 0 && !IsSupportedMatMulTransposeACPerm(producer)) {
        return false;
    }

    if (input_index == 1 && !IsSupportedMatMulTransposeBPerm(producer)) {
        return false;
    }

    auto * producer_output = producer->Outputs()[0];
    auto * producer_input  = producer->Inputs()[0];
    if (!producer_output || !producer_input || producer_output != input_tensor) {
        return false;
    }

    if (producer_output->IsGraphOutput() || producer_output->GetConsumers().size() != 1) {
        return false;
    }

    transpose       = producer;
    transpose_input = producer_input;
    return true;
}

bool IsScalarTensor(SpineTensor * tensor) {
    if (!tensor || !tensor->Exists()) {
        return false;
    }

    auto dims = tensor->Dim();
    if (dims.empty()) {
        return true;
    }

    return std::all_of(dims.begin(), dims.end(), [](int64_t dim) { return dim == 1; });
}

bool MatchSingleConsumerPassthroughProducer(SpineTensor * current_tensor, SpineNode *& producer_node) {
    if (!current_tensor || !current_tensor->Exists()) {
        return false;
    }

    auto producer = current_tensor->GetProducer();
    producer_node = producer.GetNode();
    if (!producer_node || producer_node->OutputCount() != 1) {
        return false;
    }

    auto * producer_output = producer_node->Outputs()[0];
    if (!producer_output || producer_output != current_tensor || producer_output->IsGraphOutput() ||
        producer_output->GetConsumers().size() != 1) {
        return false;
    }

    return true;
}

bool MatchMulPassthroughInput(SpineNode * producer_node, PassthroughInput & passthrough_input) {
    if (!producer_node || producer_node->InputCount() != 2) {
        return false;
    }

    SpineTensor * data_input   = nullptr;
    SpineTensor * scalar_input = nullptr;
    size_t        data_index   = producer_node->InputCount();
    for (size_t idx = 0; idx < producer_node->InputCount(); ++idx) {
        auto * input = producer_node->Inputs()[idx];
        if (IsScalarTensor(input)) {
            if (scalar_input) {
                return false;
            }
            scalar_input = input;
        } else if (!data_input) {
            data_input = input;
            data_index = idx;
        } else {
            return false;
        }
    }

    if (!data_input || !scalar_input) {
        return false;
    }

    passthrough_input.data_tensor = data_input;
    passthrough_input.data_index  = data_index;
    return true;
}

bool MatchPassthroughInput(SpineNode * producer_node, PassthroughInput & passthrough_input) {
    if (!producer_node) {
        return false;
    }

    if (producer_node->OpType() == "Mul") {
        return MatchMulPassthroughInput(producer_node, passthrough_input);
    }

    return false;
}

bool MatchTransposeThroughPassthroughInput(SpineNode *    node,
                                           size_t         input_index,
                                           SpineNode *&   transpose,
                                           SpineTensor *& fused_input) {
    SpineTensor * direct_transpose_input = nullptr;
    if (MatchSingleConsumerTransposeInput(node, input_index, transpose, direct_transpose_input)) {
        fused_input = direct_transpose_input;
        return true;
    }

    if (!node || input_index >= node->InputCount()) {
        return false;
    }

    auto * final_input_tensor = node->Inputs()[input_index];
    auto * current_tensor     = final_input_tensor;
    while (current_tensor && current_tensor->Exists()) {
        SpineNode * producer_node = nullptr;
        if (!MatchSingleConsumerPassthroughProducer(current_tensor, producer_node)) {
            return false;
        }

        PassthroughInput passthrough_input;
        if (!MatchPassthroughInput(producer_node, passthrough_input)) {
            return false;
        }

        SpineNode *   upstream_transpose       = nullptr;
        SpineTensor * upstream_transpose_input = nullptr;
        bool has_upstream_transpose = MatchSingleConsumerTransposeInput(producer_node, passthrough_input.data_index,
                                                                        upstream_transpose, upstream_transpose_input);

        if (has_upstream_transpose) {
            auto * transpose_output = upstream_transpose->Outputs()[0];
            if (!transpose_output || transpose_output->GetConsumers().size() != 1) {
                return false;
            }

            transpose_output->RemoveConsumer(SpineNodeArg(producer_node, passthrough_input.data_index, false));
            upstream_transpose_input->AddConsumer(SpineNodeArg(producer_node, passthrough_input.data_index, false));
            producer_node->Inputs()[passthrough_input.data_index] = upstream_transpose_input;

            transpose   = upstream_transpose;
            fused_input = final_input_tensor;
            return true;
        }

        current_tensor = passthrough_input.data_tensor;
    }

    return false;
}

bool MatchSingleConsumerTransposeOutput(SpineNode * node, SpineNode *& transpose, SpineTensor *& transpose_output) {
    auto * output_tensor = node->Outputs()[0];
    if (!output_tensor || !output_tensor->Exists()) {
        return false;
    }

    const auto & consumers = output_tensor->GetConsumers();
    if (consumers.size() != 1 || output_tensor->IsGraphOutput()) {
        return false;
    }

    auto   consumer      = consumers[0];
    auto * consumer_node = consumer.GetNode();
    if (!consumer_node || consumer_node->OpType() != "Transpose") {
        return false;
    }

    if (!IsSupportedMatMulTransposeACPerm(consumer_node)) {
        return false;
    }

    auto * consumer_input  = consumer_node->Inputs()[0];
    auto * consumer_output = consumer_node->Outputs()[0];
    if (!consumer_input || !consumer_output || consumer_input != output_tensor) {
        return false;
    }

    transpose        = consumer_node;
    transpose_output = consumer_output;
    return true;
}

}  // namespace

void SpineGraphTransformer::MatMulTransposeFusion(SpineGraph & subgraph) {
    if (IsPassDisabled("MatMulTransposeFusion")) {
        return;
    }

    auto node_indices = subgraph.GetSpineNodesInTopologicalOrder();

    for (size_t idx : node_indices) {
        auto * matmul = subgraph.GetSpineNode(idx);
        if (!matmul || matmul->OpType() != "MatMul" || matmul->InputCount() != 2 || matmul->OutputCount() < 1) {
            continue;
        }

        if (!IsMatMulTransposeFusionEnabled(matmul, GetCoreArchID())) {
            continue;
        }

        SpineNode *   transpose_a     = nullptr;
        SpineNode *   transpose_b     = nullptr;
        SpineNode *   transpose_c     = nullptr;
        SpineTensor * input_a         = matmul->Inputs()[0];
        SpineTensor * input_b         = matmul->Inputs()[1];
        SpineTensor * output_c        = matmul->Outputs()[0];
        bool          has_transpose_a = MatchTransposeThroughPassthroughInput(matmul, 0, transpose_a, input_a);
        bool          has_transpose_b = MatchTransposeThroughPassthroughInput(matmul, 1, transpose_b, input_b);
        bool          has_transpose_c = MatchSingleConsumerTransposeOutput(matmul, transpose_c, output_c);

        if (!has_transpose_a && !has_transpose_b && !has_transpose_c) {
            continue;
        }

        auto new_node      = std::make_unique<SpineNode>();
        new_node->Name()   = matmul->Name() + "_FuseTranspose";
        new_node->OpType() = "MultiHeadMatMul";

        for (auto & attr : matmul->Attributes()) {
            new_node->Attributes()[attr.first] = attr.second;
        }

        if (has_transpose_a) {
            auto perm_a =
                SpineNodeAttributes::GetAttributes(transpose_a, "perm", std::optional<SpineDims>(std::nullopt));
            new_node->AddAttribute("transA", perm_a);
        }
        if (has_transpose_b) {
            auto perm_b =
                SpineNodeAttributes::GetAttributes(transpose_b, "perm", std::optional<SpineDims>(std::nullopt));
            new_node->AddAttribute("transB", perm_b);
        }
        if (has_transpose_c) {
            auto perm_c =
                SpineNodeAttributes::GetAttributes(transpose_c, "perm", std::optional<SpineDims>(std::nullopt));
            new_node->AddAttribute("transC", perm_c);
        }

        new_node->Inputs().push_back(input_a);
        new_node->Inputs().push_back(input_b);
        new_node->Outputs().push_back(output_c);

        std::vector<size_t> old_indices;
        if (has_transpose_a) {
            old_indices.push_back(transpose_a->Index());
        }
        if (has_transpose_b) {
            old_indices.push_back(transpose_b->Index());
        }
        old_indices.push_back(matmul->Index());
        if (has_transpose_c) {
            old_indices.push_back(transpose_c->Index());
        }

        ResolveFusion(subgraph, old_indices, std::move(new_node));
    }

    subgraph.TopoSort();
}

}  // namespace spacemit::optimizer
