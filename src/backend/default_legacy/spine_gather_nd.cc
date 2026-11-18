// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_gather_nd.h"

#include "backend/default_legacy/impl/spine_compute_gather_nd_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

void SpineGatherNDOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    SPINE_EXPECT(GetNode()->InputCount() == 2, "GatherND {} expects 2 inputs, got {}", this->GetNode()->Name(),
                 GetNode()->InputCount());
    SPINE_EXPECT(GetNode()->OutputCount() == 1, "GatherND {} expects 1 output, got {}", this->GetNode()->Name(),
                 GetNode()->OutputCount());

    input_tensors_.resize(2);
    output_tensors_.resize(1);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Input(0));
    input_tensors_[1].tensor = subgraph_executor.GetMemory(GetNode()->Input(1));

    auto * data_memory    = input_tensors_[0].tensor;
    auto * indices_memory = input_tensors_[1].tensor;
    SPINE_EXPECT(data_memory != nullptr, "GatherND {} data tensor is null", this->GetNode()->Name());
    SPINE_EXPECT(indices_memory != nullptr, "GatherND {} indices tensor is null", this->GetNode()->Name());

    const auto indices_type = indices_memory->tensor_info.data_type;
    SPINE_EXPECT(indices_type == SpineDType::kInt64, "GatherND {} requires indices dtype be int64",
                 this->GetNode()->Name());

    auto & data_shape    = data_memory->tensor_info.shape;
    auto & indices_shape = indices_memory->tensor_info.shape;
    auto   data_rank     = data_shape.size();
    auto   indices_rank  = indices_shape.size();

    SPINE_EXPECT(indices_rank >= 1, "GatherND {} indices rank must be at least 1", this->GetNode()->Name());

    batch_dims_ = GetAttributes(GetNode(), "batch_dims", std::optional<int64_t>(0));
    SPINE_EXPECT(batch_dims_ >= 0, "GatherND {} batch_dims must be non-negative", this->GetNode()->Name());
    SPINE_EXPECT(batch_dims_ <= data_rank, "GatherND {} batch_dims {} exceeds data rank {}", this->GetNode()->Name(),
                 batch_dims_, data_rank);
    SPINE_EXPECT(batch_dims_ <= indices_rank - 1, "GatherND {} batch_dims {} exceeds indices rank - 1 {}",
                 this->GetNode()->Name(), batch_dims_, indices_rank - 1);

    indices_last_dim_ = indices_shape.back();
    SPINE_EXPECT(indices_last_dim_ >= 0, "GatherND {} indices last dimension must be non-negative",
                 this->GetNode()->Name());
    SPINE_EXPECT(indices_last_dim_ <= data_rank - batch_dims_,
                 "GatherND {} indices last dimension {} exceeds data rank {} minus batch_dims {}",
                 this->GetNode()->Name(), indices_last_dim_, data_rank, batch_dims_);

    for (int64_t i = 0; i < batch_dims_; ++i) {
        SPINE_EXPECT(data_shape[i] == indices_shape[i],
                     "GatherND {} batch dimension mismatch at axis {}: data={}, indices={}", this->GetNode()->Name(), i,
                     data_shape[i], indices_shape[i]);
    }

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
}

void SpineGatherNDOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * data_memory    = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto * indices_memory = subgraph_executor.GetMemory(GetNode()->Input(1));

    auto & data_shape    = data_memory->tensor_info.shape;
    auto & indices_shape = indices_memory->tensor_info.shape;
    auto   data_rank     = data_shape.size();
    auto   indices_rank  = indices_shape.size();

    SPINE_EXPECT(indices_shape.back() == indices_last_dim_,
                 "GatherND {} indices last dimension cannot change across ReCompile, {} vs {}", this->GetNode()->Name(),
                 indices_shape.back(), indices_last_dim_);

    for (int64_t i = 0; i < batch_dims_; ++i) {
        SPINE_EXPECT(data_shape[i] == indices_shape[i],
                     "GatherND {} batch dimension mismatch at axis {} during ReCompile: data={}, indices={}",
                     this->GetNode()->Name(), i, data_shape[i], indices_shape[i]);
    }

    const int64_t output_rank =
        batch_dims_ + (indices_rank - batch_dims_ - 1) + (data_rank - batch_dims_ - indices_last_dim_);
    SpineDims output_dims(output_rank, 0);

    int64_t out_axis = 0;

    for (int64_t i = 0; i < batch_dims_; ++i, ++out_axis) {
        output_dims[out_axis] = data_shape[i];
    }
    for (int64_t i = batch_dims_; i < indices_rank - 1; ++i, ++out_axis) {
        output_dims[out_axis] = indices_shape[i];
    }
    for (int64_t i = batch_dims_ + indices_last_dim_; i < data_rank; ++i, ++out_axis) {
        output_dims[out_axis] = data_shape[i];
    }

    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(data_memory->tensor_info.data_type, output_dims),
                                nullptr);
    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
}

void SpineGatherNDOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineGatherNDImpl(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    } else {
        delete dispatch;
    }
}

ADD_SPINE_OPERATOR_IMPL(GatherND, SpineGatherNDOperator)

}  // namespace spacemit::operators
