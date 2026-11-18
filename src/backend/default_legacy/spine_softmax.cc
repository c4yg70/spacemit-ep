// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_softmax.h"

#include "backend/default_legacy/impl/spine_compute_softmax_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

void SpineSoftmaxOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto   node_type  = GetNode()->OpType();
    auto & input_desc = GetNode()->Input(0);
    input_tensors_.resize(1);
    output_tensors_.resize(1);
    auto & output_desc = GetNode()->Output(0);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);

    const bool logarithmic = node_type == "LogSoftmax";
    axis_                  = GetAxis(GetNode(), logarithmic && GetNode()->SinceVersion() < 13 ? 1 : axis_);

    ReCompile(subgraph_executor);
    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);

    // LogSoftmax must keep explicit precision and quantization boundaries:
    // a rounded probability is not an interchangeable log-domain value.
    if (!logarithmic) {
        CheckRoundTripCast(subgraph_executor);
        is_static_quantized_ = CheckQDQCommon(subgraph_executor, 1, 1);
    }
}

void SpineSoftmaxOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto in_memory   = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto output_dims = in_memory->tensor_info.shape;
    auto output_type = in_memory->tensor_info.data_type;
    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims), nullptr);
}

void SpineSoftmaxOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    if (is_static_quantized_) {
        auto * dispatch = new SpineSoftmaxDispatch<true>(subgraph_executor);
        if (dispatch->Support(subgraph_executor, this)) {
            dispatch->Dispatch(subgraph_executor, this);
            SetComputeDispatch(dispatch);
        } else {
            delete dispatch;
        }
    } else {
        auto * dispatch = new SpineSoftmaxDispatch<false>(subgraph_executor);
        if (dispatch->Support(subgraph_executor, this)) {
            dispatch->Dispatch(subgraph_executor, this);
            SetComputeDispatch(dispatch);
        } else {
            delete dispatch;
        }
    }
}

ADD_SPINE_OPERATOR_IMPL(Softmax, SpineSoftmaxOperator)
ADD_SPINE_OPERATOR_IMPL(LogSoftmax, SpineSoftmaxOperator)
}  // namespace spacemit::operators
