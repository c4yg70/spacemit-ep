// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default_legacy/spine_compare.h"

#include "backend/default_legacy/impl/spine_compute_compare_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;

namespace {

SpineDims InferOutputShape(SpineNode *       node,
                           const SpineDims & x_dims,
                           const SpineDims & y_dims,
                           SpineDims &       x_expand_dims,
                           SpineDims &       y_expand_dims) {
    size_t x_rank   = x_dims.size();
    size_t y_rank   = y_dims.size();
    size_t out_rank = std::max(x_rank, y_rank);

    SpineDims output_dims(out_rank, 0);
    x_expand_dims.resize(out_rank, 0);
    y_expand_dims.resize(out_rank, 0);

    for (size_t i = 0; i < out_rank; ++i) {
        int64_t x_dim   = (i < x_rank) ? x_dims[x_rank - 1 - i] : 1;
        int64_t y_dim   = (i < y_rank) ? y_dims[y_rank - 1 - i] : 1;
        int64_t max_dim = std::max(x_dim, y_dim);

        auto check_broadcast = [&](int64_t dim, const std::string & tensor_name) {
            if (dim != 1 && dim != max_dim) {
                throw std::invalid_argument("compare operator " + node->Name() + " " + tensor_name +
                                            " operand cannot broadcast on dim " + std::to_string(i) + " (value=" +
                                            std::to_string(dim) + ", max_dim=" + std::to_string(max_dim) + ")");
            }
        };

        check_broadcast(x_dim, "x");
        check_broadcast(y_dim, "y");

        const size_t out_pos   = out_rank - 1 - i;
        x_expand_dims[out_pos] = x_dim;
        y_expand_dims[out_pos] = y_dim;
        output_dims[out_pos]   = max_dim;
    }

    return output_dims;
}

}  // namespace

void SpineCompareOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    input_tensors_.resize(2);
    output_tensors_.resize(1);

    auto & x_desc = GetNode()->Input(0);
    auto & y_desc = GetNode()->Input(1);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(x_desc);
    input_tensors_[1].tensor = subgraph_executor.GetMemory(y_desc);

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
}

void SpineCompareOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto x_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto y_memory = subgraph_executor.GetMemory(GetNode()->Input(1));

    if (x_memory->tensor_info.dtype != y_memory->tensor_info.dtype) {
        throw std::invalid_argument("compare operator " + GetNode()->Name() + " x/y dtype mismatch");
    }

    auto output_dims = InferOutputShape(GetNode(), input_tensors_[0].tensor->tensor_info.shape,
                                        input_tensors_[1].tensor->tensor_info.shape, x_expand_dims_, y_expand_dims_);

    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(core::dtype::kUInt8, output_dims), nullptr);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
}

void SpineCompareOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineCompareImpl(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    } else {
        delete dispatch;
    }
}

ADD_SPINE_OPERATOR_IMPL(Equal, SpineCompareOperator)
ADD_SPINE_OPERATOR_IMPL(Greater, SpineCompareOperator)
ADD_SPINE_OPERATOR_IMPL(GreaterOrEqual, SpineCompareOperator)
ADD_SPINE_OPERATOR_IMPL(Less, SpineCompareOperator)
ADD_SPINE_OPERATOR_IMPL(LessOrEqual, SpineCompareOperator)

}  // namespace spacemit::operators
