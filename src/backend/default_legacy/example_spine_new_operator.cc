// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

// This file will not be included in the final build
#include "backend/default_legacy/example_spine_new_operator.h"

#include "backend/default_legacy/spine_compute_dispatch.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;

void SpineExampleOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type = GetNode()->OpType();

    auto & input_desc   = GetNode()->Input(0);
    auto & input_memory = subgraph_executor.GetMemory(input_desc);

    // count_include_pad_ = GetAttributes(GetNode(), "count_include_pad", std::optional<int64_t>(1)) > 0;

    ReCompile(subgraph_executor);
}

void SpineExampleOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    // subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims), nullptr);
}

void SpineExampleOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineComputeDispatch(subgraph_executor);
    SetComputeDispatch(dispatch);
    dispatch->Dispatch(subgraph_executor, this);
}

}  // namespace spacemit::operators
