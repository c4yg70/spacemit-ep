// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_reduce.h"

#include "backend/default_legacy/impl/spine_compute_reduce_pool_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;

void SpineReduceOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type = GetNode()->OpType();

    auto & input_desc  = GetNode()->Input(0);
    auto & output_desc = GetNode()->Output(0);

    input_tensors_.resize(1);
    output_tensors_.resize(1);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);

    axes_ = GetAxes(GetNode());

    keepdims_ = GetAttributes(GetNode(), "keepdims", std::optional<int64_t>(keepdims_));

    if (axes_.empty() && GetNode()->InputCount() > 1) {
        auto axes_memory = subgraph_executor.GetMemory(GetNode()->Input(1));
        SPINE_EXPECT(axes_memory != nullptr, "axes memory is null");
        auto num_axes = axes_memory->tensor_info.shape[0];
        axes_.resize(num_axes);
        for (size_t i = 0; i < num_axes; ++i) {
            axes_[i] = axes_memory->GetBuffer<int64_t>()[i];
        }
    }

    {
        auto &  input_shape = subgraph_executor.GetMemory(input_desc)->tensor_info.shape;
        int64_t ndim        = static_cast<int64_t>(input_shape.size());
        auto    input_rank  = input_shape.size();
        for (auto & axis : axes_) {
            if (axis < 0) {
                axis += ndim;
            }
            SPINE_EXPECT(axis >= 0 && axis < ndim, "Reduce axis out of range");
        }
        std::sort(axes_.begin(), axes_.end());

        is_reduce_axis_.assign(input_rank, false);
        for (auto axis : axes_) {
            is_reduce_axis_[axis] = true;
        }
    }

    if (axes_.size() > 1) {
        for (int i = 0; i < axes_.size() - 1; ++i) {
            if ((axes_[i] + 1) != axes_[i + 1]) {
                SPINE_THROW_EX("Unsupported Reduce Axes");
            }
        }
    }

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);

    is_static_quantized_ = CheckQDQCommon(subgraph_executor, 1, 1);

    if (node_type == "ReduceMax") {
        pool_algorithm_ = SpinePoolAlgorithm::SpinePoolMaxEnum;
    } else if (node_type == "ReduceMean") {
        pool_algorithm_ = SpinePoolAlgorithm::SpinePoolAvgEnum;
    } else if (node_type == "ReduceSum") {
        pool_algorithm_ = SpinePoolAlgorithm::SpinePoolSumEnum;
    } else {
        SPINE_THROW_EX("Unsupported Reduce Type, got: {}", node_type);
    }
}

void SpineReduceOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto   input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto & input_shape  = input_memory->tensor_info.shape;
    auto   output_type  = input_memory->tensor_info.data_type;
    auto & format_axes  = axes_;

    SpineDims output_dims_expand(input_shape.size());
    SpineDims output_dims;
    output_dims.reserve(input_shape.size());

    for (size_t i = 0; i < input_shape.size(); ++i) {
        output_dims_expand[i] = input_shape[i];
    }

    for (size_t i = 0; i < format_axes.size(); ++i) {
        output_dims_expand[format_axes[i]] = 1;
    }

    fake_input_dims_.resize(3);
    fake_output_dims_.resize(3);

    int64_t input_numel = ::spacemit::core::ShapeSize(input_shape);
    fake_input_dims_[0] = ::spacemit::core::ShapeSize(input_shape.begin(), input_shape.begin() + format_axes[0]);
    fake_input_dims_[2] =
        ::spacemit::core::ShapeSize(input_shape.begin() + format_axes[format_axes.size() - 1] + 1, input_shape.end());
    fake_input_dims_[1] = input_numel / fake_input_dims_[0] / fake_input_dims_[2];

    fake_output_dims_[0] = fake_input_dims_[0];
    fake_output_dims_[1] = 1;
    fake_output_dims_[2] = fake_input_dims_[2];

    if (keepdims_ == 0) {
        for (size_t i = 0; i < output_dims_expand.size(); ++i) {
            if (!is_reduce_axis_[i]) {
                output_dims.push_back(output_dims_expand[i]);
            }
        }

        subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims), nullptr);
    } else {
        subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims_expand), nullptr);
    }

    ic_ = fake_input_dims_[2];
}

void SpineReduceOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    {
        auto * dispatch = new SpineReducePoolDispatch(subgraph_executor);
        if (dispatch->Support(subgraph_executor, this)) {
            dispatch->Dispatch(subgraph_executor, this);
            SetComputeDispatch(dispatch);
        } else {
            delete dispatch;
        }
    }
}

ADD_SPINE_OPERATOR_IMPL(ReduceMean, SpineReduceOperator)
ADD_SPINE_OPERATOR_IMPL(ReduceMax, SpineReduceOperator)
ADD_SPINE_OPERATOR_IMPL(ReduceSum, SpineReduceOperator)

}  // namespace spacemit::operators
