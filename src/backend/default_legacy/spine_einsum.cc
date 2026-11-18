// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_einsum.h"
#include "backend/default_legacy/spine_default_legacy_capability.h"

#include "backend/default_legacy/impl/spine_compute_einsum_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

using namespace detail;

namespace {

int64_t RequireVectorLength(const SpineDims & shape, const std::string & node_name, const char * which) {
    int64_t len     = 1;
    int64_t non_one = 0;
    for (auto d : shape) {
        SPINE_EXPECT(d >= 0, "Einsum {} {} dim must be non-negative", node_name, which);
        if (d != 1) {
            ++non_one;
            len = d;
        }
    }
    if (shape.empty()) {
        return 1;
    }
    SPINE_EXPECT(non_one <= 1, "Einsum {} {} must be a vector, got rank {}", node_name, which, shape.size());
    return shape.size() == 1 ? shape[0] : len;
}

}  // namespace

void SpineEinsumOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    SPINE_EXPECT(GetNode()->InputCount() == 2, "Einsum expects 2 inputs");
    SPINE_EXPECT(GetNode()->OutputCount() == 1, "Einsum expects 1 output");

    equation_ = GetAttributes(GetNode(), "equation", std::optional<std::string>());
    SPINE_EXPECT(IsEinsumOuterProductEquation(equation_), "Einsum {} only supports 1-D outer product, got '{}'",
                 GetNode()->Name(), equation_);

    input_tensors_.resize(2);
    output_tensors_.resize(1);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Input(0));
    input_tensors_[1].tensor = subgraph_executor.GetMemory(GetNode()->Input(1));

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
}

void SpineEinsumOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * lhs = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto * rhs = subgraph_executor.GetMemory(GetNode()->Input(1));
    SPINE_EXPECT(lhs != nullptr && rhs != nullptr, "Einsum {} inputs are null", GetNode()->Name());
    SPINE_EXPECT(lhs->tensor_info.data_type == rhs->tensor_info.data_type,
                 "Einsum {} input dtypes must match, got {} vs {}", GetNode()->Name(),
                 ::spacemit::core::SpineDTypeToString(lhs->tensor_info.data_type),
                 ::spacemit::core::SpineDTypeToString(rhs->tensor_info.data_type));

    const auto lhs_len = RequireVectorLength(lhs->tensor_info.shape, GetNode()->Name(), "lhs");
    const auto rhs_len = RequireVectorLength(rhs->tensor_info.shape, GetNode()->Name(), "rhs");
    subgraph_executor.SetMemory(GetNode()->Output(0),
                                OnnxTensorInfo(lhs->tensor_info.data_type, SpineDims{ lhs_len, rhs_len }), nullptr);
}

void SpineEinsumOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineEinsumImpl(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    } else {
        delete dispatch;
    }
}

ADD_SPINE_OPERATOR_IMPL(Einsum, SpineEinsumOperator)
}  // namespace spacemit::operators
