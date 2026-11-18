// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_instance_normalization.h"

#include "backend/default_legacy/impl/spine_compute_instance_normalization_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;

void SpineInstanceNormalizationOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type = GetNode()->OpType();

    // InstanceNormalization has 3 inputs: input, scale, B
    input_tensors_.resize(3);
    output_tensors_.resize(1);

    auto & input_desc  = GetNode()->Input(0);
    auto & scale_desc  = GetNode()->Input(1);
    auto & bias_desc   = GetNode()->Input(2);
    auto & output_desc = GetNode()->Output(0);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);
    input_tensors_[1].tensor = subgraph_executor.GetMemory(scale_desc);
    input_tensors_[2].tensor = subgraph_executor.GetMemory(bias_desc);

    // Get epsilon attribute
    epsilon_ = GetAttributes(GetNode(), "epsilon", std::optional<float>(epsilon_));

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);

    // is_static_quantized_ = CheckQDQCommon(subgraph_executor);
}

void SpineInstanceNormalizationOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));

    auto & input_shape = input_tensors_[0].tensor->tensor_info.shape;
    auto & scale_shape = input_tensors_[1].tensor->tensor_info.shape;
    auto & bias_shape  = input_tensors_[2].tensor->tensor_info.shape;

    auto input_rank = input_shape.size();

    // For NHWC layout, channel is the last dimension
    int64_t in_channel = input_shape[input_rank - 1];

    // Validate that scale and bias have the correct shape (should be [C])
    if (!(scale_shape.size() == 1 && scale_shape[0] == in_channel && bias_shape.size() == 1 &&
          bias_shape[0] == in_channel)) {
        SPINE_THROW_EX("The shape of scale and bias must be [C] where C is the number of channels");
    }

    // Output shape is the same as input shape
    SpineDims dst_dims = input_shape;

    auto output_type = input_memory->tensor_info.data_type;
    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, dst_dims), nullptr);
}

void SpineInstanceNormalizationOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineInstanceNormalizationImpl(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    } else {
        delete dispatch;
    }
}

ADD_SPINE_OPERATOR_IMPL(InstanceNormalization, SpineInstanceNormalizationOperator)

}  // namespace spacemit::operators
