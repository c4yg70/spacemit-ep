// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_group_normalization.h"

#include "backend/default_legacy/impl/spine_compute_group_normalization_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;

void SpineGroupNormalizationOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type = GetNode()->OpType();

    // GroupNormalization has 3 inputs: input, scale, bias
    input_tensors_.resize(3);
    output_tensors_.resize(1);

    auto & input_desc  = GetNode()->Input(0);
    auto & scale_desc  = GetNode()->Input(1);
    auto & bias_desc   = GetNode()->Input(2);
    auto & output_desc = GetNode()->Output(0);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);
    input_tensors_[1].tensor = subgraph_executor.GetMemory(scale_desc);
    input_tensors_[2].tensor = subgraph_executor.GetMemory(bias_desc);

    // Get epsilon attribute (default: 1e-5)
    epsilon_ = GetAttributes(GetNode(), "epsilon", std::optional<float>(epsilon_));

    // Get num_groups attribute (required)
    num_groups_ = GetAttributes(GetNode(), "num_groups", std::optional<int64_t>(num_groups_));

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);
}

void SpineGroupNormalizationOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));

    auto & input_shape = input_tensors_[0].tensor->tensor_info.shape;
    auto & scale_shape = input_tensors_[1].tensor->tensor_info.shape;
    auto & bias_shape  = input_tensors_[2].tensor->tensor_info.shape;

    auto input_rank = input_shape.size();

    // For NHWC layout, channel is the last dimension
    int64_t in_channel = input_shape[input_rank - 1];

    // Validate num_groups divides channels
    if (in_channel % num_groups_ != 0) {
        SPINE_THROW_EX("GroupNormalization: num_groups (", num_groups_, ") must divide the number of channels (",
                       in_channel, ")");
    }

    // Validate scale and bias shape:
    // opset 21: scale/bias shape is [C]
    // opset 18: scale/bias shape is [num_groups]
    bool valid_scale = (scale_shape.size() == 1) && (scale_shape[0] == in_channel || scale_shape[0] == num_groups_);
    bool valid_bias  = (bias_shape.size() == 1) && (bias_shape[0] == in_channel || bias_shape[0] == num_groups_);

    if (!valid_scale || !valid_bias) {
        SPINE_THROW_EX(
            "GroupNormalization: scale and bias must have shape [C] or [num_groups]. "
            "Got scale shape [",
            scale_shape[0], "], bias shape [", bias_shape[0], "], C=", in_channel, ", num_groups=", num_groups_);
    }

    // Output shape is the same as input shape
    SpineDims dst_dims = input_shape;

    auto output_type = input_memory->tensor_info.data_type;
    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, dst_dims), nullptr);
}

void SpineGroupNormalizationOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineGroupNormalizationImpl(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    } else {
        delete dispatch;
    }
}

ADD_SPINE_OPERATOR_IMPL(GroupNormalization, SpineGroupNormalizationOperator)

}  // namespace spacemit::operators
