// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_split.h"

#include "backend/default_legacy/impl/spine_compute_split_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;

void SpineSplitOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    input_tensors_.resize(1);
    output_tensors_.resize(GetNode()->OutputCount());

    auto & input_desc        = GetNode()->Input(0);
    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);

    axis_ = GetAxis(GetNode(), axis_);

    ReCompile(subgraph_executor);

    for (size_t i = 0; i < output_tensors_.size(); ++i) {
        auto & output_desc        = GetNode()->Output(i);
        output_tensors_[i].tensor = subgraph_executor.GetMemory(output_desc);
    }

    is_static_quantized_ = CheckQDQCommon(subgraph_executor, 1, output_tensors_.size());

    auto *       input_tensor       = input_tensors_[0].tensor;
    const auto & input_tensor_shape = input_tensor->tensor_info.shape;

    // check non inst
    auto format_axis         = axis_ < 0 ? axis_ + input_tensor_shape.size() : axis_;
    bool is_split_first_axis = true;
    for (size_t idx = 0; idx < format_axis; ++idx) {
        if (input_tensor_shape[idx] != 1) {
            is_split_first_axis = false;
        }
    }
    bool is_split_graph_output = false;
    for (size_t i = 0; i < output_tensors_.size(); ++i) {
        auto * spine_tensor = output_tensors_[i].tensor->GetGraphTensor();
        if (spine_tensor == nullptr || spine_tensor->IsGraphOutput()) {
            is_split_graph_output = true;
        }
    }
    if (is_split_first_axis && !is_split_graph_output) {
        set_overlap();
        SPINE_LOG(VERBOSE, "Op {} enable overlap", GetNode()->Name());

        for (size_t i = 0; i < output_tensors_.size(); ++i) {
            output_tensors_[i].tensor->SetDominator(input_tensors_[0].tensor);
        }
    }
}

void SpineSplitOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto & intput_dims = subgraph_executor.GetMemory(GetNode()->Input(0))->tensor_info.shape;

    auto format_axis = axis_ < 0 ? axis_ + intput_dims.size() : axis_;

    auto output_type = subgraph_executor.GetMemory(GetNode()->Input(0))->tensor_info.data_type;

    std::vector<SpineDims> output_dims(output_tensors_.size());
    std::vector<int64_t>   split(output_tensors_.size());
    if (GetNode()->InputCount() == 2) {
        auto * split_tensor = subgraph_executor.GetMemory(GetNode()->Input(1));
        auto * split_ptr    = split_tensor->GetBuffer<int64_t>();
        auto   split_size   = split_tensor->tensor_info.shape[0];
        split.assign(split_ptr, split_ptr + split_size);
    } else if (auto sizes = GetAttributes(GetNode(), "split", SpineDims{}); !sizes.empty()) {
        split = std::move(sizes);
    } else {
        int axis_size = intput_dims[format_axis];
        int quotient  = axis_size / output_tensors_.size();
        int remainder = axis_size % output_tensors_.size();

        for (size_t i = 0; i < output_tensors_.size(); ++i) {
            if (i < remainder) {
                split[i] = quotient + 1;
            } else {
                split[i] = quotient;
            }
        }
    }
    for (size_t i = 0; i < output_tensors_.size(); ++i) {
        output_dims[i]              = intput_dims;
        output_dims[i][format_axis] = split.at(i);
    }

    for (size_t i = 0; i < output_tensors_.size(); ++i) {
        subgraph_executor.SetMemory(GetNode()->Output(i), OnnxTensorInfo(output_type, output_dims[i]), nullptr);
    }
}

void SpineSplitOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    {
        auto * dispatch = new SpineSplitOptImpl(subgraph_executor);
        if (dispatch->Support(subgraph_executor, this)) {
            dispatch->Dispatch(subgraph_executor, this);
            SetComputeDispatch(dispatch);
            return;
        }

        delete dispatch;
    }
    {
        auto * dispatch = new SpineSplitImpl(subgraph_executor);
        if (dispatch->Support(subgraph_executor, this)) {
            dispatch->Dispatch(subgraph_executor, this);
            SetComputeDispatch(dispatch);
            return;
        }

        delete dispatch;
    }
    return;
}

ADD_SPINE_OPERATOR_IMPL(Split, SpineSplitOperator)
}  // namespace spacemit::operators
