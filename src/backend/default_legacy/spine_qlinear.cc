// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_qlinear.h"

#include "backend/default_legacy/impl/spine_compute_qdqlinear_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDType;

void SpineQuantizeLinearOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type = GetNode()->OpType();

    auto & input_desc       = GetNode()->Input(0);
    auto & input_scale_desc = GetNode()->Input(1);

    input_tensors_.resize(1);
    output_tensors_.resize(1);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);
    input_tensors_[0].scale  = subgraph_executor.GetMemory(input_scale_desc);

    auto output_type = ::spacemit::core::SpineDType::kUInt8;
    if (GetNode()->InputCount() == 3) {
        auto & input_zp = GetNode()->Input(2);

        input_tensors_[0].zero_point = subgraph_executor.GetMemory(input_zp);
        output_type                  = input_tensors_[0].zero_point->tensor_info.data_type;
    }

    axis_           = GetAxis(GetNode(), axis_);
    auto scale_size = std::accumulate(input_tensors_[0].scale->tensor_info.shape.begin(),
                                      input_tensors_[0].scale->tensor_info.shape.end(), 1, std::multiplies<int64_t>());

    if (scale_size == 1) {
        axis_ = 0;
    }

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
}

void SpineQuantizeLinearOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineQDQLinearImpl<SpineQDQLinearImplQ>(subgraph_executor);
    dispatch->Dispatch(subgraph_executor, this);
    SetComputeDispatch(dispatch);
}

void SpineQuantizeLinearOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto output_dims = input_tensors_[0].tensor->tensor_info.shape;
    auto output_type = ::spacemit::core::SpineDType::kUInt8;
    if (input_tensors_[0].zero_point) {
        output_type = input_tensors_[0].zero_point->tensor_info.data_type;
    }
    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims), nullptr);
}

ADD_SPINE_OPERATOR_IMPL(QuantizeLinear, SpineQuantizeLinearOperator)

}  // namespace spacemit::operators
