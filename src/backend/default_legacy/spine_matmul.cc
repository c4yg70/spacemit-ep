// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_matmul.h"

#include "backend/default_legacy/impl/spine_compute_dense_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;

void SpineMatMulOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type = GetNode()->OpType();

    input_tensors_.resize(GetNode()->InputCount());
    output_tensors_.resize(1);

    auto & input_desc        = GetNode()->Input(0);
    auto & input_weight_desc = GetNode()->Input(1);
    auto & output_desc       = GetNode()->Output(0);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);
    input_tensors_[1].tensor = subgraph_executor.GetMemory(input_weight_desc);

    if (GetNode()->InputCount() >= 3) {
        auto & input_bias_desc   = GetNode()->Input(2);
        input_tensors_[2].tensor = subgraph_executor.GetMemory(input_bias_desc);
    }

    // for conv attrs wrap
    kernel_shape_ = { 1 };
    strides_      = { 1 };
    pads_         = { 0, 0 };
    dilations_    = { 1 };
    group_        = 1;

    trans_a_ = GetAttributes(GetNode(), "transA", std::optional<int64_t>(0));
    trans_b_ = GetAttributes(GetNode(), "transB", std::optional<int64_t>(0));

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);

    CheckQDQDense(subgraph_executor);
}

void SpineMatMulOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type    = GetNode()->OpType();
    auto input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));

    auto output_type = input_memory->tensor_info.data_type;

    auto & input_shape  = input_tensors_[0].tensor->tensor_info.shape;
    auto & weight_shape = input_tensors_[1].tensor->tensor_info.shape;

    size_t rank = std::max(input_shape.size(), weight_shape.size());
    rank        = std::max(rank, (size_t) 2);
    SpineDims padded_input(rank, 1);
    SpineDims padded_weight(rank, 1);

    for (size_t i = 0; i < input_shape.size(); ++i) {
        padded_input[rank - input_shape.size() + i] = input_shape[i];
    }
    for (size_t i = 0; i < weight_shape.size(); ++i) {
        padded_weight[rank - weight_shape.size() + i] = weight_shape[i];
    }

    SpineDims dst_dims(rank);
    for (size_t i = 0; i < rank - 2; ++i) {
        SPINE_EXPECT(padded_input[i] == padded_weight[i] || padded_weight[i] == 1,
                     "MatMul batch dims must be equal or weight batch dim must be 1");
        dst_dims[i] = padded_input[i];
    }

    if (trans_a_ == 0) {
        dst_dims[rank - 2] = input_shape.size() > 1 ? padded_input[rank - 2] : 1;
    } else {
        SPINE_THROW_EX("transA=1 not support");
        dst_dims[rank - 2] = input_shape.size() > 1 ? padded_input[rank - 1] : 1;  // for future
    }

    if (trans_b_ == 0) {
        dst_dims[rank - 1] = weight_shape.size() > 1 ? padded_weight[rank - 1] : 1;
    } else {
        dst_dims[rank - 1] = weight_shape.size() > 1 ? padded_weight[rank - 2] : 1;
    }

    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, dst_dims), nullptr);

    int64_t cur_ic = padded_input[rank - 1];
    int64_t cur_oc = dst_dims[rank - 1];

    ic_ = cur_ic;
    oc_ = cur_oc;
}

void SpineMatMulOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineGemmDispatchMMT4D(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        dispatch->Dispatch(subgraph_executor, this);
        SetComputeDispatch(dispatch);
    } else {
        delete dispatch;
    }
}

ADD_SPINE_OPERATOR_IMPL(MatMul, SpineMatMulOperator)

}  // namespace spacemit::operators
