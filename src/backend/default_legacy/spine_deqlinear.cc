// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_deqlinear.h"

#include "backend/default_legacy/impl/spine_compute_qdqlinear_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

void SpineDequantizeLinearOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type = GetNode()->OpType();

    auto & input_desc       = GetNode()->Input(0);
    auto & input_scale_desc = GetNode()->Input(1);

    input_tensors_.resize(1);
    output_tensors_.resize(1);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);
    input_tensors_[0].scale  = subgraph_executor.GetMemory(input_scale_desc);
    auto input_memory        = input_tensors_[0].tensor;
    auto input_scale_memory  = input_tensors_[0].scale;

    is_fold_constant_ =
        GetNode()->IsFoldConstantCandidate() && input_desc.IsConstant() && input_scale_desc.IsConstant();

    auto output_type = input_scale_memory->tensor_info.data_type;
    auto input_type  = input_memory->tensor_info.data_type;

    if (GetNode()->InputCount() == 3) {
        auto & input_zp_desc         = GetNode()->Input(2);
        input_tensors_[0].zero_point = subgraph_executor.GetMemory(input_zp_desc);
        is_fold_constant_            = is_fold_constant_ && input_zp_desc.IsConstant();
    }

    is_static_const_ = is_fold_constant_;

    axis_           = GetAxis(GetNode(), axis_);
    auto scale_size = std::accumulate(input_scale_memory->tensor_info.shape.begin(),
                                      input_scale_memory->tensor_info.shape.end(), 1, std::multiplies<int64_t>());

    if (scale_size == 1) {
        axis_ = 0;
    }

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
}

void SpineDequantizeLinearOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineQDQLinearImpl<SpineQDQLinearImplDQ>(subgraph_executor);
    SetComputeDispatch(dispatch);
    dispatch->Dispatch(subgraph_executor, this);
}

void SpineDequantizeLinearOperator::DoFoldConstant(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * output_tensor = GetOutputTensor(0).tensor;
    if (output_tensor->IsDominated()) {
        SPINE_THROW_EX("node {0} must be non-dominated for fold constant", this->GetNode()->Name());
    }
    subgraph_executor.AllocateOnnxTensorData(*output_tensor);
    output_tensor->SetConstant();
    SpineComputeContext ctx;
    ctx.tid  = 0;
    ctx.tnum = 1;
    Predict(&ctx);
}

void SpineDequantizeLinearOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto output_dims = input_tensors_[0].tensor->tensor_info.shape;
    auto output_type = input_tensors_[0].scale->tensor_info.data_type;
    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims), nullptr);
}

ADD_SPINE_OPERATOR_IMPL(DequantizeLinear, SpineDequantizeLinearOperator)

}  // namespace spacemit::operators
