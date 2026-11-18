// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_unpack.h"

#include "backend/default_legacy/impl/spine_compute_unpack_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

void SpineUnpackOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto unary_op_type = GetNode()->OpType();
    if (unary_op_type != "Unpack") {
        input_tensors_.resize(1);
        output_tensors_.resize(1);

        auto * inplace_op_handle = reinterpret_cast<SpineOperator *>(subgraph_executor.GetOperator(*GetNode()));

        input_tensors_[0].tensor  = inplace_op_handle->GetOutputTensor(0).tensor;
        output_tensors_[0].tensor = inplace_op_handle->GetOutputTensor(0).tensor;
    } else {
        auto & input_desc = GetNode()->Input(0);
        input_tensors_.resize(1);
        output_tensors_.resize(1);
        auto & output_desc = GetNode()->Output(0);

        input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);

        ReCompile(subgraph_executor);

        output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);

        is_static_quantized_ = CheckQDQCommon(subgraph_executor, 1, 1);
    }
}

void SpineUnpackOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto in_memory   = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto output_dims = in_memory->tensor_info.shape;
    auto output_type = in_memory->tensor_info.data_type;
    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims), nullptr);
}

void SpineUnpackOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineUnpackImpl(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    } else {
        delete dispatch;
    }
}

ADD_SPINE_OPERATOR_IMPL(Unpack, SpineUnpackOperator)
}  // namespace spacemit::operators
