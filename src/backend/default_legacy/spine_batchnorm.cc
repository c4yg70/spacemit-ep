// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_batchnorm.h"

#include "backend/default_legacy/impl/spine_compute_batchnorm_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;

void SpineBatchNormOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type = GetNode()->OpType();

    input_tensors_.resize(GetNode()->InputCount());
    output_tensors_.resize(1);

    auto & input_desc        = GetNode()->Input(0);
    auto & input_weight_desc = GetNode()->Input(1);
    auto & input_bias_desc   = GetNode()->Input(2);
    auto & input_mean_desc   = GetNode()->Input(3);
    auto & input_var_desc    = GetNode()->Input(4);
    auto & output_desc       = GetNode()->Output(0);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);
    input_tensors_[1].tensor = subgraph_executor.GetMemory(input_weight_desc);
    input_tensors_[2].tensor = subgraph_executor.GetMemory(input_bias_desc);
    input_tensors_[3].tensor = subgraph_executor.GetMemory(input_mean_desc);
    input_tensors_[4].tensor = subgraph_executor.GetMemory(input_var_desc);

    epsilon_  = GetAttributes(GetNode(), "epsilon", std::optional<float>(epsilon_));
    momentum_ = GetAttributes(GetNode(), "momentum", std::optional<float>(momentum_));

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);

    is_static_quantized_ = CheckQDQCommon(subgraph_executor);
}

void SpineBatchNormOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));

    auto & input_shape  = input_tensors_[0].tensor->tensor_info.shape;
    auto & weight_shape = input_tensors_[1].tensor->tensor_info.shape;
    auto & bias_shape   = input_tensors_[2].tensor->tensor_info.shape;
    auto & mean_shape   = input_tensors_[3].tensor->tensor_info.shape;
    auto & var_shape    = input_tensors_[4].tensor->tensor_info.shape;

    auto      input_rank = input_shape.size();
    SpineDims dst_dims;
    dst_dims.resize(input_rank);
    int64_t in_channel = input_shape[input_rank - 1];

    if (!(weight_shape[0] == bias_shape[0] && bias_shape[0] == mean_shape[0] && mean_shape[0] == var_shape[0] &&
          var_shape[0] == in_channel)) {
        SPINE_THROW_EX("The dim value of scale, bias, mean and var must be equal to input_channel");
    }

    for (int i = 0; i < input_rank; i++) {
        dst_dims[i] = input_shape[i];
    }

    auto output_type = input_memory->tensor_info.data_type;
    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, dst_dims), nullptr);
}

void SpineBatchNormOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto __kernel_dispatch = [&]() {
        {
            auto * dispatch = new SpineBatchNormImpl(subgraph_executor);
            if (dispatch->Support(subgraph_executor, this)) {
                SetComputeDispatch(dispatch);
                dispatch->Dispatch(subgraph_executor, this);
                return true;
            }

            delete dispatch;
        }
        return false;
    };
    __kernel_dispatch();
}

ADD_SPINE_OPERATOR_IMPL(BatchNormalization, SpineBatchNormOperator)

}  // namespace spacemit::operators
