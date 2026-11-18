// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_grid_sample.h"

#include "backend/default_legacy/impl/spine_compute_grid_sample_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

namespace {

GridSampleMode ParseGridSampleMode(const std::string & mode) {
    SPINE_EXPECT(mode == "linear" || mode == "bilinear" || mode == "nearest",
                 "GridSample only supports mode=linear/nearest");
    return mode == "nearest" ? GridSampleMode::Nearest : GridSampleMode::Bilinear;
}

GridSamplePaddingMode ParseGridSamplePaddingMode(const std::string & padding_mode) {
    SPINE_EXPECT(padding_mode == "zeros", "GridSample only supports padding_mode=zeros");
    return GridSamplePaddingMode::Zeros;
}

void ValidateGridSampleInputShape(const SpineDims & input_shape, const SpineDims & grid_shape) {
    SPINE_EXPECT(input_shape.size() == 4, "GridSample only supports 4D input tensor");
    SPINE_EXPECT(grid_shape.size() == 4, "GridSample only supports 4D grid tensor");
    SPINE_EXPECT(input_shape[0] == grid_shape[0], "GridSample requires input/grid batch to be identical");
    SPINE_EXPECT(grid_shape[3] == 2, "GridSample requires grid last dim to be 2");
}

}  // namespace

void SpineGridSampleOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    SPINE_EXPECT(GetNode()->InputCount() == 2, "GridSample expects 2 inputs");
    SPINE_EXPECT(GetNode()->OutputCount() == 1, "GridSample expects 1 output");

    input_tensors_.resize(2);
    output_tensors_.resize(1);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Input(0));
    input_tensors_[1].tensor = subgraph_executor.GetMemory(GetNode()->Input(1));

    auto * input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto * grid_memory  = subgraph_executor.GetMemory(GetNode()->Input(1));

    SPINE_EXPECT(input_memory != nullptr, "GridSample input memory is null");
    SPINE_EXPECT(grid_memory != nullptr, "GridSample grid memory is null");
    SPINE_EXPECT(grid_memory->tensor_info.data_type == SpineDType::kFloat32 ||
                     grid_memory->tensor_info.data_type == SpineDType::kFloat16,
                 "GridSample only supports float32/float16 grid");

    auto mode_name         = GetAttributes(GetNode(), "mode", std::optional<std::string>("bilinear"));
    auto padding_mode_name = GetAttributes(GetNode(), "padding_mode", std::optional<std::string>("zeros"));
    auto align_corners     = GetAttributes(GetNode(), "align_corners", std::optional<int64_t>(0));

    mode_          = ParseGridSampleMode(mode_name);
    padding_mode_  = ParseGridSamplePaddingMode(padding_mode_name);
    align_corners_ = align_corners != 0;

    ReCompile(subgraph_executor);
    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
}

void SpineGridSampleOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto * grid_memory  = subgraph_executor.GetMemory(GetNode()->Input(1));

    const auto & input_shape = input_memory->tensor_info.shape;
    const auto & grid_shape  = grid_memory->tensor_info.shape;
    ValidateGridSampleInputShape(input_shape, grid_shape);

    SpineDims output_shape{ input_shape[0], grid_shape[1], grid_shape[2], input_shape[3] };
    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(input_memory->tensor_info.data_type, output_shape),
                                nullptr);
    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
}

void SpineGridSampleOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineGridSampleImpl(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    } else {
        delete dispatch;
    }
}

ADD_SPINE_OPERATOR_IMPL(GridSample, SpineGridSampleOperator)

}  // namespace spacemit::operators
