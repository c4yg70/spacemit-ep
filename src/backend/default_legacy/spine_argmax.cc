// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_argmax.h"

#include "backend/default_legacy/impl/spine_compute_argmax_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

void SpineArgMaxMinOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type          = GetNode()->OpType();
    auto input_tensor_size  = GetNode()->InputCount();
    auto output_tensor_size = GetNode()->OutputCount();

    SPINE_EXPECT(node_type == "ArgMax" || node_type == "ArgMin", "Unsupported arg operator type: {}", node_type);
    SPINE_EXPECT(input_tensor_size == 1, "ArgMax/ArgMin expects 1 input tensor");
    SPINE_EXPECT(output_tensor_size == 1, "ArgMax/ArgMin expects 1 output tensor");

    input_tensors_.resize(1);
    output_tensors_.resize(1);

    auto & input_desc  = GetNode()->Input(0);
    auto & output_desc = GetNode()->Output(0);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);

    axis_              = GetAxis(GetNode(), axis_);
    keepdims_          = GetAttributes(GetNode(), "keepdims", std::optional<int64_t>(keepdims_));
    select_last_index_ = GetAttributes(GetNode(), "select_last_index", std::optional<int64_t>(select_last_index_));
    is_argmin_         = node_type == "ArgMin";

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);
}

void SpineArgMaxMinOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto input_shape  = input_memory->tensor_info.shape;

    int64_t rank        = input_memory->IsScalar() ? 0 : static_cast<int64_t>(input_shape.size());
    int64_t format_axis = axis_;

    SPINE_EXPECT(rank > 0, "{} does not support scalar input", GetNode()->OpType());

    if (format_axis < 0) {
        format_axis += rank;
    }
    SPINE_EXPECT(format_axis >= 0 && format_axis < rank, "{} axis out of range", GetNode()->OpType());

    SpineDims output_dims;
    if (keepdims_ != 0) {
        output_dims              = input_shape;
        output_dims[format_axis] = 1;
    } else {
        output_dims.reserve(input_shape.size() - 1);
        for (int64_t i = 0; i < rank; ++i) {
            if (i != format_axis) {
                output_dims.push_back(input_shape[i]);
            }
        }
        if (output_dims.empty()) {
            output_dims.push_back(1);
        }
    }

    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(SpineDType::kInt64, output_dims), nullptr);
    if (keepdims_ == 0 && rank == 1) {
        subgraph_executor.GetMemory(GetNode()->Output(0))->SetScalar(true);
    }
}

void SpineArgMaxMinOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineArgMaxMinImpl(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    } else {
        delete dispatch;
    }
}

ADD_SPINE_OPERATOR_IMPL(ArgMax, SpineArgMaxMinOperator)
ADD_SPINE_OPERATOR_IMPL(ArgMin, SpineArgMaxMinOperator)

}  // namespace spacemit::operators
