// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_multi_head_matmul.h"

#include "backend/default_legacy/impl/spine_compute_multi_head_matmul_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;

SpineDims InferTransposeShape(const SpineDims &   shape,
                              const SpineDims &   transpose,
                              const std::string & transpose_name) {
    if (transpose.empty()) {
        return shape;
    }

    SPINE_EXPECT(shape.size() == transpose.size(), "{} size {} mismatch shape rank {}", transpose_name,
                 transpose.size(), shape.size());

    SpineDims transposed_shape(shape.size(), 1);
    for (size_t i = 0; i < transpose.size(); ++i) {
        SPINE_EXPECT(transpose[i] >= 0 && transpose[i] < static_cast<int64_t>(shape.size()),
                     "{}[{}]={} out of range for rank {}", transpose_name, i, transpose[i], shape.size());
        transposed_shape[i] = shape[transpose[i]];
    }

    return transposed_shape;
}

void SpineMultiHeadMatMulOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    input_tensors_.resize(GetNode()->InputCount());
    output_tensors_.resize(1);

    auto & input_desc        = GetNode()->Input(0);
    auto & input_weight_desc = GetNode()->Input(1);
    auto & output_desc       = GetNode()->Output(0);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);
    input_tensors_[1].tensor = subgraph_executor.GetMemory(input_weight_desc);

    kernel_shape_ = { 1 };
    strides_      = { 1 };
    pads_         = { 0, 0 };
    dilations_    = { 1 };
    group_        = 1;

    transpose_a_ = GetAttributes(GetNode(), "transA", SpineDims{});
    transpose_b_ = GetAttributes(GetNode(), "transB", SpineDims{});
    transpose_c_ = GetAttributes(GetNode(), "transC", SpineDims{});

    batch_index_map_ = GetAttributes(GetNode(), "batch_index_map", SpineDims{});

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);

    CheckQDQDense(subgraph_executor);
}

void SpineMultiHeadMatMulOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto output_type  = input_memory->tensor_info.data_type;

    auto input_shape  = InferTransposeShape(input_tensors_[0].tensor->tensor_info.shape, transpose_a_, "transA");
    auto weight_shape = InferTransposeShape(input_tensors_[1].tensor->tensor_info.shape, transpose_b_, "transB");

    size_t rank = std::max(input_shape.size(), weight_shape.size());
    rank        = std::max(rank, static_cast<size_t>(2));

    SpineDims padded_input(rank, 1);
    SpineDims padded_weight(rank, 1);
    for (size_t i = 0; i < input_shape.size(); ++i) {
        padded_input[rank - input_shape.size() + i] = input_shape[i];
    }
    for (size_t i = 0; i < weight_shape.size(); ++i) {
        padded_weight[rank - weight_shape.size() + i] = weight_shape[i];
    }

    SpineDims matmul_output_shape(rank);
    for (size_t i = 0; i < rank - 2; ++i) {
        SPINE_EXPECT(padded_input[i] == padded_weight[i] || padded_weight[i] == 1,
                     "MatMul batch dims must be equal or weight batch dim must be 1");
        matmul_output_shape[i] = padded_input[i];
    }

    matmul_output_shape[rank - 2] = input_shape.size() > 1 ? padded_input[rank - 2] : 1;
    matmul_output_shape[rank - 1] = weight_shape.size() > 1 ? padded_weight[rank - 1] : 1;

    SpineDims dst_dims = matmul_output_shape;
    dst_dims           = InferTransposeShape(dst_dims, transpose_c_, "transC");

    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, dst_dims), nullptr);

    ic_ = padded_input[rank - 1];
    oc_ = matmul_output_shape[rank - 1];
}

void SpineMultiHeadMatMulOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineMultiHeadMatMulImpl(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        dispatch->Dispatch(subgraph_executor, this);
        SetComputeDispatch(dispatch);
    } else {
        delete dispatch;
    }
}

ADD_SPINE_OPERATOR_IMPL(MultiHeadMatMul, SpineMultiHeadMatMulOperator)

}  // namespace spacemit::operators
