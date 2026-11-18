// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_gather.h"

#include "backend/default_legacy/impl/spine_compute_gather_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;

void SpineGatherOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    input_tensors_.resize(2);
    output_tensors_.resize(1);

    auto & input_desc  = GetNode()->Input(0);
    auto & output_desc = GetNode()->Output(0);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);
    input_tensors_[1].tensor = subgraph_executor.GetMemory(GetNode()->Input(1));

    axis_ = GetAxis(GetNode(), axis_);

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);

    is_static_quantized_ = CheckQDQCommon(subgraph_executor, 1, 1);
}

void SpineGatherOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * input_memory   = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto * indices_memory = subgraph_executor.GetMemory(GetNode()->Input(1));

    auto         output_type   = input_memory->tensor_info.data_type;
    const auto & input_shape   = input_tensors_[0].tensor->tensor_info.shape;
    const auto & indices_shape = indices_memory->tensor_info.shape;
    SpineDims    dst_dims(input_shape.size() + indices_shape.size() - 1);

    int64_t format_axis       = axis_ < 0 ? axis_ + input_shape.size() : axis_;
    bool    set_output_scalar = false;

    if (indices_memory->IsScalar()) {
        dst_dims.resize(std::max(input_shape.size() - 1, size_t(1)));
        if (input_shape.size() > 1) {
            for (int64_t i = 0; i < format_axis; i++) {
                dst_dims[i] = input_shape[i];
            }
            for (int64_t i = format_axis + 1; i < input_shape.size(); i++) {
                dst_dims[i - 1] = input_shape[i];
            }
        } else {
            dst_dims[0]       = 1;
            set_output_scalar = true;
        }
    } else {
        int64_t i = 0;
        for (; i < format_axis; i++) {
            dst_dims[i] = input_shape[i];
        }
        for (; i < (format_axis + indices_shape.size()); i++) {
            dst_dims[i] = indices_shape[i - format_axis];
        }
        for (; i < dst_dims.size(); i++) {
            dst_dims[i] = input_shape[i - indices_shape.size() + 1];
        }
    }

    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, dst_dims), nullptr);
    if (set_output_scalar) {
        auto output_memory = subgraph_executor.GetMemory(GetNode()->Output(0));
        output_memory->SetScalar(true);
    }
}

void SpineGatherOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineGatherImpl(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    } else {
        delete dispatch;
    }
}

ADD_SPINE_OPERATOR_IMPL(Gather, SpineGatherOperator)

}  // namespace spacemit::operators
