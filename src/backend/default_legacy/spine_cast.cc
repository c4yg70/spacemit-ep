// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_cast.h"

#include "backend/default_legacy/impl/spine_compute_cast_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineTensor;
using ::spacemit::operators::OnnxTensorInfo;

void SpineCastOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type = GetNode()->OpType();

    input_tensors_.resize(1);
    output_tensors_.resize(1);

    auto & input_desc  = GetNode()->Input(0);
    auto & output_desc = GetNode()->Output(0);

    auto dst_type = GetAttributes(GetNode(), "to", std::optional<int64_t>(1));

    dst_type_ = SpineTensor::ConvertToDType(dst_type);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);
    ReCompile(subgraph_executor);
    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);
}

void SpineCastOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto dst_dims     = input_memory->IsScalar() ? SpineDims{} : input_memory->tensor_info.shape;

    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(dst_type_, dst_dims), nullptr);
}

void SpineCastOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineCastImpl(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    } else {
        delete dispatch;
    }
}

ADD_SPINE_OPERATOR_IMPL(Cast, SpineCastOperator)

}  // namespace spacemit::operators
