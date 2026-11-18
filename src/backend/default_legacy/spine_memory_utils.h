// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_operator.h"
#include "backend/default_legacy/spine_tensor.h"
#include "framework/spine_graph.h"
#include "utils/utils.h"

namespace spacemit::operators {
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineTensor;

bool IsValidOnlineMemory(SpineTensor &                                                    tensor,
                         ::spacemit::utils::spine_hash_map<std::string, OnnxTensorData> & intermediates_);

OnnxTensorData * FindRootDominator(OnnxTensorData * tensor_memory);

void FindPriorDominatorTensors(
    SpineNode *                                                          node,
    std::vector<SpineTensor *> &                                         prior_dominator_tensors,
    ::spacemit::utils::spine_hash_map<std::string, OnnxTensorData> &     intermediates_,
    OnnxTensorData &                                                     null_tensor_dominator_,
    ::spacemit::utils::spine_hash_map<OnnxTensorData *, SpineTensor *> & tensordata_to_spine_tensor_);

}  // namespace spacemit::operators
