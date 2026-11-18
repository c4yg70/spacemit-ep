// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_binary.h"

#include "backend/default_legacy/impl/spine_compute_binary_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;

namespace {
SpineDims InferOutputShape(SpineNode *       node,
                           const SpineDims & lhs_dims,
                           const SpineDims & rhs_dims,
                           SpineDims &       lhs_expand_dims,
                           SpineDims &       rhs_expand_dims) {
    auto lhs_rank = lhs_dims.size();
    auto rhs_rank = rhs_dims.size();
    auto out_rank = std::max(lhs_rank, rhs_rank);

    SpineDims output_dims(out_rank, 0);
    lhs_expand_dims.resize(out_rank, 0);
    rhs_expand_dims.resize(out_rank, 0);

    for (size_t i = 0; i < out_rank; ++i) {
        int64_t lhs_dim = 1;
        if (i < lhs_rank) {
            lhs_dim = lhs_dims[lhs_rank - 1 - i];
        }
        int64_t rhs_dim = 1;
        if (i < rhs_rank) {
            rhs_dim = rhs_dims[rhs_rank - 1 - i];
        }
        int64_t max     = std::max(lhs_dim, rhs_dim);
        int64_t min     = std::min(lhs_dim, rhs_dim);
        int64_t out_dim = (min == 0 ? min : max);

        if (lhs_dim != out_dim && lhs_dim != 1) {
            throw std::invalid_argument("left operand cannot broadcast on dim " + std::to_string(i) + " " +
                                        std::to_string(lhs_dim) + " .vs " + std::to_string(rhs_dim));
        }
        if (rhs_dim != out_dim && rhs_dim != 1) {
            throw std::invalid_argument("right operand cannot broadcast on dim " + std::to_string(i) + " " +
                                        std::to_string(lhs_dim) + " .vs " + std::to_string(rhs_dim));
        }

        lhs_expand_dims[out_rank - 1 - i] = lhs_dim;
        rhs_expand_dims[out_rank - 1 - i] = rhs_dim;
        output_dims[out_rank - 1 - i]     = out_dim;
    }

    return output_dims;
}

}  // namespace

void SpineBinaryOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto binary_op_type = GetNode()->OpType();

    input_tensors_.resize(2);
    output_tensors_.resize(1);

    auto & lhs_desc          = GetNode()->Input(0);
    auto & rhs_desc          = GetNode()->Input(1);
    auto & output_desc       = GetNode()->Output(0);
    input_tensors_[0].tensor = subgraph_executor.GetMemory(lhs_desc);
    input_tensors_[1].tensor = subgraph_executor.GetMemory(rhs_desc);

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);

    if (binary_op_type == "Add" || binary_op_type == "Mul" || binary_op_type == "PRelu") {
        is_static_quantized_ = CheckQDQCommon(subgraph_executor);
    }
}

void SpineBinaryOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto lhs_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto rhs_memory = subgraph_executor.GetMemory(GetNode()->Input(1));

    auto output_type = lhs_memory->tensor_info.data_type;
    auto output_dims = InferOutputShape(GetNode(), lhs_memory->tensor_info.shape, rhs_memory->tensor_info.shape,
                                        lhs_expand_dims_, rhs_expand_dims_);
    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims), nullptr);
}

void SpineBinaryOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    if (is_static_quantized_) {
        auto * dispatch = new SpineBinaryImpl<true>(subgraph_executor);
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    } else {
        auto * dispatch = new SpineBinaryImpl<false>(subgraph_executor);
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    }
}

ADD_SPINE_OPERATOR_IMPL(Add, SpineBinaryOperator)
ADD_SPINE_OPERATOR_IMPL(Sub, SpineBinaryOperator)
ADD_SPINE_OPERATOR_IMPL(Mul, SpineBinaryOperator)
ADD_SPINE_OPERATOR_IMPL(Div, SpineBinaryOperator)
ADD_SPINE_OPERATOR_IMPL(Pow, SpineBinaryOperator)
ADD_SPINE_OPERATOR_IMPL(PRelu, SpineBinaryOperator)
}  // namespace spacemit::operators
