// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_shape.h"
#include "backend/default_legacy/spine_compute_dispatch.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

void SpineShapeOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type = GetNode()->OpType();

    input_tensors_.resize(2);
    output_tensors_.resize(1);

    auto & input_desc = GetNode()->Input(0);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);

    is_fold_constant_ = true;
    is_static_const_  = false;

    ReCompile(subgraph_executor);
}

void SpineShapeOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto          in_memory   = subgraph_executor.GetMemory(GetNode()->Input(0));
    const int64_t rank        = in_memory->IsScalar() ? 0 : static_cast<int64_t>(in_memory->tensor_info.shape.size());
    auto          output_type = core::dtype::kInt64;

    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, { rank }), nullptr);
    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
}

void SpineShapeOperator::DoFoldConstant(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * output_tensor = GetOutputTensor(0).tensor;
    if (output_tensor->IsDominated()) {
        SPINE_THROW_EX("node {0} must be non-dominated for fold constant", this->GetNode()->Name());
    }
    subgraph_executor.AllocateOnnxTensorData(*output_tensor);
    output_tensor->SetConstant();
    if (input_tensors_[0].tensor->IsScalar()) {
        return;
    }
    const auto & input_dims = input_tensors_[0].tensor->tensor_info.shape;
    auto *       shape_data = output_tensor->GetBuffer<int64_t>();
    for (size_t i = 0; i < input_dims.size(); ++i) {
        shape_data[i] = input_dims[i];
    }
}

void SpineShapeOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineComputeDispatch(subgraph_executor);
    SetComputeDispatch(dispatch);
}

ADD_SPINE_OPERATOR_IMPL(Shape, SpineShapeOperator)
}  // namespace spacemit::operators
