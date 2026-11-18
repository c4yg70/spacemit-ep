// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_tile.h"

#include "backend/default_legacy/impl/spine_compute_tile_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;

namespace {

void ComputeExpandRepeats(const SpineDims & input_shape,
                          const SpineDims & target_shape,
                          SpineDims &       repeats,
                          SpineDims &       output_dims) {
    SPINE_EXPECT(target_shape.size() >= input_shape.size(), "Expand target rank {} must be >= input rank {}",
                 target_shape.size(), input_shape.size());

    const auto out_rank = target_shape.size();
    const auto pad      = out_rank - input_shape.size();
    repeats.resize(out_rank);
    output_dims.resize(out_rank);
    for (size_t i = 0; i < out_rank; ++i) {
        const int64_t in_dim  = i < pad ? int64_t{ 1 } : input_shape[i - pad];
        int64_t       out_dim = target_shape[i];
        if (out_dim == -1) {
            out_dim = in_dim;
        }
        SPINE_EXPECT(out_dim >= 0, "Expand target dim {} must be non-negative, got {}", i, out_dim);
        SPINE_EXPECT(in_dim == out_dim || in_dim == 1, "Expand cannot broadcast dim {} from {} to {}", i, in_dim,
                     out_dim);
        output_dims[i] = out_dim;
        repeats[i]     = (in_dim == 0) ? 0 : (out_dim / in_dim);
    }
}

}  // namespace

void SpineTileOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    const auto & node_type = GetNode()->OpType();
    SPINE_EXPECT(GetNode()->InputCount() == 2, "{} expects 2 inputs", node_type);
    SPINE_EXPECT(GetNode()->OutputCount() == 1, "{} expects 1 output", node_type);

    input_tensors_.resize(2);
    output_tensors_.resize(1);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Input(0));
    input_tensors_[1].tensor = subgraph_executor.GetMemory(GetNode()->Input(1));

    auto * shape_or_repeats = input_tensors_[1].tensor;
    SPINE_EXPECT(shape_or_repeats != nullptr, "{} shape/repeats tensor is null", node_type);
    SPINE_EXPECT(shape_or_repeats->IsConstant(), "{} requires the second input to be constant", node_type);
    SPINE_EXPECT(shape_or_repeats->tensor_info.shape.size() == 1, "{} second input must be a 1-D tensor", node_type);

    auto * data = shape_or_repeats->GetBuffer<int64_t>();
    SPINE_EXPECT(data != nullptr, "{} second input data is null", node_type);
    const auto len = shape_or_repeats->tensor_info.shape[0];

    if (node_type == "Expand") {
        target_shape_.assign(data, data + len);
    } else {
        auto & input_shape = input_tensors_[0].tensor->tensor_info.shape;
        SPINE_EXPECT(static_cast<size_t>(len) == input_shape.size(), "Tile repeats length {} must equal input rank {}",
                     len, input_shape.size());
        repeats_.assign(data, data + len);
        for (int64_t i = 0; i < len; ++i) {
            SPINE_EXPECT(repeats_[i] >= 0, "Tile repeats values must be non-negative");
        }
    }

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
}

void SpineTileOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto & input_shape  = input_memory->tensor_info.shape;
    auto   out_type     = input_memory->tensor_info.data_type;

    SpineDims output_dims;
    if (GetNode()->OpType() == "Expand") {
        ComputeExpandRepeats(input_shape, target_shape_, repeats_, output_dims);
    } else {
        output_dims.resize(input_shape.size());
        for (size_t i = 0; i < input_shape.size(); ++i) {
            output_dims[i] = input_shape[i] * repeats_[i];
        }
    }
    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(out_type, output_dims), nullptr);
}

void SpineTileOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineTileImpl(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    } else {
        delete dispatch;
    }
}

ADD_SPINE_OPERATOR_IMPL(Tile, SpineTileOperator)
ADD_SPINE_OPERATOR_IMPL(Expand, SpineTileOperator)
}  // namespace spacemit::operators
