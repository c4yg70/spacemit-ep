// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
// This file will not be included in the final build
#include "backend/default_legacy/spine_where.h"

#include "backend/default_legacy/impl/spine_compute_where_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;

namespace {
SpineDims InferOutputShape(SpineNode *       node,
                           const SpineDims & condition_dims,
                           const SpineDims & x_dims,
                           const SpineDims & y_dims,
                           SpineDims &       condition_expand_dims,
                           SpineDims &       x_expand_dims,
                           SpineDims &       y_expand_dims) {
    size_t condition_rank = condition_dims.size();
    size_t x_rank         = x_dims.size();
    size_t y_rank         = y_dims.size();

    size_t out_rank = std::max({ condition_rank, x_rank, y_rank });

    SpineDims output_dims(out_rank, 0);
    condition_expand_dims.resize(out_rank, 0);
    x_expand_dims.resize(out_rank, 0);
    y_expand_dims.resize(out_rank, 0);

    for (size_t i = 0; i < out_rank; ++i) {
        int64_t condition_dim = (i < condition_rank) ? condition_dims[condition_rank - 1 - i] : 1;
        int64_t x_dim         = (i < x_rank) ? x_dims[x_rank - 1 - i] : 1;
        int64_t y_dim         = (i < y_rank) ? y_dims[y_rank - 1 - i] : 1;
        int64_t max_dim       = std::max({ condition_dim, x_dim, y_dim });

        auto check_broadcast = [&](int64_t dim, const std::string & tensor_name) {
            if (dim != 1 && dim != max_dim) {
                throw std::invalid_argument("where operator " + node->Name() + " " + tensor_name +
                                            " operand cannot broadcast on dim " + std::to_string(i) + " (value=" +
                                            std::to_string(dim) + ", max_dim=" + std::to_string(max_dim) + ")");
            }
        };

        check_broadcast(condition_dim, "condition");
        check_broadcast(x_dim, "x");
        check_broadcast(y_dim, "y");

        const size_t out_pos           = out_rank - 1 - i;
        condition_expand_dims[out_pos] = condition_dim;
        x_expand_dims[out_pos]         = x_dim;
        y_expand_dims[out_pos]         = y_dim;
        output_dims[out_pos]           = max_dim;
    }

    return output_dims;
}

}  // namespace

void SpineWhereOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto where_op_type = GetNode()->OpType();

    input_tensors_.resize(3);
    output_tensors_.resize(1);

    auto & condition_desc = GetNode()->Input(0);
    auto & x_desc         = GetNode()->Input(1);
    auto & y_desc         = GetNode()->Input(2);

    auto condition_memory = subgraph_executor.GetMemory(condition_desc);
    auto x_memory         = subgraph_executor.GetMemory(x_desc);
    auto y_memory         = subgraph_executor.GetMemory(y_desc);

    input_tensors_[0].tensor = condition_memory;
    input_tensors_[1].tensor = x_memory;
    input_tensors_[2].tensor = y_memory;

    ReCompile(subgraph_executor);

    auto & output_desc        = GetNode()->Output(0);
    auto   output_memory      = subgraph_executor.GetMemory(output_desc);
    output_tensors_[0].tensor = output_memory;
}

void SpineWhereOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto x_memory = subgraph_executor.GetMemory(GetNode()->Input(1));

    auto output_type = x_memory->tensor_info.data_type;
    auto output_dims = InferOutputShape(
        GetNode(), input_tensors_[0].tensor->tensor_info.shape, input_tensors_[1].tensor->tensor_info.shape,
        input_tensors_[2].tensor->tensor_info.shape, condition_expand_dims_, x_expand_dims_, y_expand_dims_);

    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims), nullptr);
}

void SpineWhereOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineWhereImpl(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    } else {
        delete dispatch;
    }
}

ADD_SPINE_OPERATOR_IMPL(Where, SpineWhereOperator)
}  // namespace spacemit::operators
