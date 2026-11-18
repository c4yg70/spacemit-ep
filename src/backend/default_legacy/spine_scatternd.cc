// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_scatternd.h"

#include "backend/default_legacy/impl/spine_compute_scatternd_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

void SpineScatterNDOperator::ValidateShapes(const SpineDims & data_shape,
                                            const SpineDims & indices_shape,
                                            const SpineDims & updates_shape) const {
    SPINE_EXPECT(!indices_shape.empty(), "ScatterND {} indices shape must not be empty", this->GetNode()->Name());

    const auto k = static_cast<size_t>(indices_shape.back());
    SPINE_EXPECT(k <= data_shape.size(), "ScatterND {} indices last dimension {} must be <= data rank {}",
                 this->GetNode()->Name(), k, data_shape.size());
    SPINE_EXPECT(k >= 0, "ScatterND {} indices last dimension must be non-negative, got {}", this->GetNode()->Name(),
                 k);

    const size_t expected_updates_rank = indices_shape.size() - 1 + data_shape.size() - k;
    SPINE_EXPECT(updates_shape.size() == expected_updates_rank,
                 "ScatterND {} updates rank mismatch: got {}, expected {}", this->GetNode()->Name(),
                 updates_shape.size(), expected_updates_rank);

    size_t out_axis = 0;
    for (size_t i = 0; i + 1 < indices_shape.size(); ++i, ++out_axis) {
        SPINE_EXPECT(updates_shape[out_axis] == indices_shape[i],
                     "ScatterND {} updates shape mismatch at prefix axis {}: got {}, expected {}",
                     this->GetNode()->Name(), out_axis, updates_shape[out_axis], indices_shape[i]);
    }

    for (size_t i = k; i < data_shape.size(); ++i, ++out_axis) {
        SPINE_EXPECT(updates_shape[out_axis] == data_shape[i],
                     "ScatterND {} updates shape mismatch at suffix axis {}: got {}, expected {}",
                     this->GetNode()->Name(), out_axis, updates_shape[out_axis], data_shape[i]);
    }
}

void SpineScatterNDOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    SPINE_EXPECT(GetNode()->InputCount() == 3, "ScatterND {} expects 3 inputs, got {}", this->GetNode()->Name(),
                 GetNode()->InputCount());
    SPINE_EXPECT(GetNode()->OutputCount() == 1, "ScatterND {} expects 1 output, got {}", this->GetNode()->Name(),
                 GetNode()->OutputCount());

    input_tensors_.resize(3);
    output_tensors_.resize(1);

    for (size_t i = 0; i < input_tensors_.size(); ++i) {
        input_tensors_[i].tensor = subgraph_executor.GetMemory(GetNode()->Input(static_cast<int>(i)));
        SPINE_EXPECT(input_tensors_[i].tensor != nullptr, "ScatterND {} input {} memory is null",
                     this->GetNode()->Name(), i);
    }

    reduction_ = GetAttributes(GetNode(), "reduction", std::optional<std::string>(reduction_));
    SPINE_EXPECT(reduction_ == "none", "ScatterND {} reduction '{}' is not supported yet; only 'none' is supported",
                 this->GetNode()->Name(), reduction_);

    const auto data_type    = input_tensors_[0].tensor->tensor_info.data_type;
    const auto indices_type = input_tensors_[1].tensor->tensor_info.data_type;
    const auto updates_type = input_tensors_[2].tensor->tensor_info.data_type;

    SPINE_EXPECT(indices_type == SpineDType::kInt64, "ScatterND {} requires indices dtype be s64",
                 this->GetNode()->Name());
    SPINE_EXPECT(data_type == updates_type, "ScatterND {} requires data and updates dtype be same",
                 this->GetNode()->Name());

    const auto & data_shape    = input_tensors_[0].tensor->tensor_info.shape;
    const auto & indices_shape = input_tensors_[1].tensor->tensor_info.shape;
    const auto & updates_shape = input_tensors_[2].tensor->tensor_info.shape;

    data_rank_        = data_shape.size();
    indices_rank_     = indices_shape.size();
    indices_last_dim_ = indices_rank_ == 0 ? 0 : indices_shape.back();
    ValidateShapes(data_shape, indices_shape, updates_shape);

    ReCompile(subgraph_executor);
    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
}

void SpineScatterNDOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * data_memory    = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto * indices_memory = subgraph_executor.GetMemory(GetNode()->Input(1));
    auto * updates_memory = subgraph_executor.GetMemory(GetNode()->Input(2));

    const auto & data_shape    = data_memory->tensor_info.shape;
    const auto & indices_shape = indices_memory->tensor_info.shape;
    const auto & updates_shape = updates_memory->tensor_info.shape;

    SPINE_EXPECT(data_shape.size() == data_rank_, "ScatterND {} data rank changed from {} to {} during ReCompile",
                 this->GetNode()->Name(), data_rank_, data_shape.size());
    SPINE_EXPECT(indices_shape.size() == indices_rank_,
                 "ScatterND {} indices rank changed from {} to {} during ReCompile", this->GetNode()->Name(),
                 indices_rank_, indices_shape.size());
    SPINE_EXPECT(indices_shape.back() == indices_last_dim_,
                 "ScatterND {} indices last dimension changed from {} to {} during ReCompile", this->GetNode()->Name(),
                 indices_last_dim_, indices_shape.back());

    ValidateShapes(data_shape, indices_shape, updates_shape);

    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(data_memory->tensor_info.data_type, data_shape),
                                nullptr);
}

void SpineScatterNDOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineScatterNDImpl(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    } else {
        delete dispatch;
    }
}

ADD_SPINE_OPERATOR_IMPL(ScatterND, SpineScatterNDOperator)
}  // namespace spacemit::operators
