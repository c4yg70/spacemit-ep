// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_memory_utils.h"

namespace spacemit::operators {
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineTensor;

bool IsValidOnlineMemory(SpineTensor &                                                    tensor,
                         ::spacemit::utils::spine_hash_map<std::string, OnnxTensorData> & intermediates_) {
    auto & tensor_name   = tensor.Name();
    auto & tensor_memory = intermediates_.at(tensor_name);
    if (tensor_memory.IsDominated() || tensor_memory.IsConstant()) {
        return false;
    }
    return true;
}

OnnxTensorData * FindRootDominator(OnnxTensorData * tensor_memory) {
    auto * root_dominator = tensor_memory->GetDominator();
    if (root_dominator == tensor_memory) {
        return tensor_memory;
    } else {
        return FindRootDominator(root_dominator);
    }
}

void FindPriorDominatorTensors(
    SpineNode *                                                          node,
    std::vector<SpineTensor *> &                                         prior_dominator_tensors,
    ::spacemit::utils::spine_hash_map<std::string, OnnxTensorData> &     intermediates_,
    OnnxTensorData &                                                     null_tensor_dominator_,
    ::spacemit::utils::spine_hash_map<OnnxTensorData *, SpineTensor *> & tensordata_to_spine_tensor_) {
    if (node) {
        auto input_count = node->InputCount();
        for (int64_t i = 0; i < input_count; i++) {
            auto & input_tensor      = node->Input(i);
            auto & input_tensor_name = input_tensor.Name();
            if (intermediates_.count(input_tensor_name) > 0) {
                auto & input_tensordata = intermediates_.at(input_tensor_name);
                auto * input_dominator  = FindRootDominator(&input_tensordata);
                if ((input_dominator != &null_tensor_dominator_) &&
                    (tensordata_to_spine_tensor_.count(input_dominator) > 0)) {
                    auto * input_spine_dominator = tensordata_to_spine_tensor_[input_dominator];
                    prior_dominator_tensors.push_back(input_spine_dominator);
                    auto * producer_node = input_tensor.GetProducer().GetNode();
                    // A graph input can also have an independent forwarded
                    // output allocation. Its name in intermediates_ does not
                    // imply an operation produced the input.
                    if (producer_node && (producer_node->OpType() == "DequantizeLinear" ||
                                          producer_node->OpType() == "QuantizeLinear")) {
                        FindPriorDominatorTensors(producer_node, prior_dominator_tensors, intermediates_,
                                                  null_tensor_dominator_, tensordata_to_spine_tensor_);
                    }
                } else {
                    auto * producer_node = input_tensor.GetProducer().GetNode();
                    FindPriorDominatorTensors(producer_node, prior_dominator_tensors, intermediates_,
                                              null_tensor_dominator_, tensordata_to_spine_tensor_);
                }
            }
        }
    }
}
}  // namespace spacemit::operators
