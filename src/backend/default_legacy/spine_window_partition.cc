// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default_legacy/spine_window_partition.h"

#include "backend/default_legacy/impl/spine_compute_window_partition_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_window_shape_utils.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

SpineDims SpineWindowPartitionOperator::ReadShapeTensor(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                        size_t                            input_index) const {
    auto * tensor = subgraph_executor.GetMemory(GetNode()->Input(input_index));
    return ReadInt64ShapeTensor(tensor, fmt::format("WindowPartition shape input[{}]", input_index));
}

void SpineWindowPartitionOperator::InitAndValidateInputOutput(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    SPINE_EXPECT(GetNode()->InputCount() == 3, "WindowPartition expects 3 inputs");
    SPINE_EXPECT(GetNode()->OutputCount() == 1, "WindowPartition expects 1 output");
    SPINE_EXPECT(window_size_ > 0, "WindowPartition requires positive window_size");

    auto * input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    SPINE_EXPECT(input_memory != nullptr, "WindowPartition input memory is null");
    SPINE_EXPECT(input_memory->tensor_info.data_type == SpineDType::kFloat16 ||
                     input_memory->tensor_info.data_type == SpineDType::kFloat32,
                 "WindowPartition only supports f16/f32 currently");

    shape_before_transpose_ = ReadShapeTensor(subgraph_executor, 1);
    shape_after_transpose_  = ReadShapeTensor(subgraph_executor, 2);

    const auto & input_shape = input_memory->tensor_info.shape;
    SPINE_EXPECT(input_shape.size() == 4, "WindowPartition expects input rank 4 NHWC");
    SPINE_EXPECT(shape_before_transpose_.size() == 6, "WindowPartition shape_before_transpose must be rank 6");
    SPINE_EXPECT(shape_after_transpose_.size() == 2, "WindowPartition shape_after_transpose must be rank 2");
    SPINE_EXPECT(input_shape[1] % window_size_ == 0 && input_shape[2] % window_size_ == 0,
                 "WindowPartition requires height/width divisible by window_size");

    const auto materialized_before = MaterializeWindowShape(input_shape, shape_before_transpose_);
    SPINE_EXPECT(materialized_before[0] == input_shape[0], "WindowPartition reshape batch mismatch");
    SPINE_EXPECT(materialized_before[1] > 0 && materialized_before[3] > 0,
                 "WindowPartition shape_before_transpose contains non-positive tile dims");
    SPINE_EXPECT(materialized_before[2] == window_size_ && materialized_before[4] == window_size_,
                 "WindowPartition reshape window_size mismatch");
    SPINE_EXPECT(materialized_before[5] == input_shape[3], "WindowPartition reshape channel mismatch");
    SPINE_EXPECT(materialized_before[1] * materialized_before[2] == input_shape[1],
                 "WindowPartition shape_before_transpose does not reconstruct input height");
    SPINE_EXPECT(materialized_before[3] * materialized_before[4] == input_shape[2],
                 "WindowPartition shape_before_transpose does not reconstruct input width");

    const SpineDims transposed_shape   = ComputeWindowTransposedShape(materialized_before, "WindowPartition");
    const auto      materialized_after = MaterializeWindowShape(transposed_shape, shape_after_transpose_);
    SPINE_EXPECT(materialized_after.size() == 2, "WindowPartition output rank mismatch");
    const int64_t expected_rows = materialized_before[0] * materialized_before[1] * materialized_before[2] *
                                  materialized_before[3] * materialized_before[4];
    SPINE_EXPECT(materialized_after[0] == expected_rows, "WindowPartition output row count mismatch");
    SPINE_EXPECT(materialized_after[1] == materialized_before[5], "WindowPartition output channel count mismatch");
}

void SpineWindowPartitionOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    const auto input_count  = GetNode()->InputCount();
    const auto output_count = GetNode()->OutputCount();
    input_tensors_.resize(input_count);
    output_tensors_.resize(output_count);

    for (size_t i = 0; i < input_count; ++i) {
        input_tensors_[i].tensor = subgraph_executor.GetMemory(GetNode()->Input(i));
    }

    SPINE_EXPECT(GetNode()->OpDomain() == "spacemit_functions", "WindowPartition expects spacemit_functions domain");
    SPINE_EXPECT(GetNode()->OpType() == "WindowPartition", "Unsupported op_type {} for WindowPartition operator",
                 GetNode()->OpType());

    window_size_ = GetAttributes(GetNode(), "window_size", std::optional<int64_t>(0));
    SPINE_EXPECT(window_size_ > 0,
                 "WindowPartition requires positive window_size, got {}. "
                 "Please ensure 'window_size' attribute is present and > 0.",
                 window_size_);

    InitAndValidateInputOutput(subgraph_executor);
    ReCompile(subgraph_executor);
    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
}

void SpineWindowPartitionOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    SPINE_EXPECT(input_memory != nullptr, "WindowPartition input memory is null in ReCompile");
    const auto output_type         = input_memory->tensor_info.data_type;
    const auto materialized_before = MaterializeWindowShape(input_memory->tensor_info.shape, shape_before_transpose_);
    const auto transposed_shape    = ComputeWindowTransposedShape(materialized_before, "WindowPartition");
    SpineDims  output_shape        = MaterializeWindowShape(transposed_shape, shape_after_transpose_);
    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_shape), nullptr);
}

void SpineWindowPartitionOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch        = new SpineWindowPartitionImpl(subgraph_executor);
    dispatch->window_size_ = window_size_;
    if (dispatch->Support(subgraph_executor, this)) {
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
        return;
    }
    delete dispatch;
}

SPINE_OPERATOR_CLS_CONSTRUCTOR void RegisterSpineOperatorForWindowPartitionFunction() {
    SpineOperatorManager::RegisterOperator(
        "spacemit_functions.WindowPartition",
        [](SpineDefaultLegacyGraphExecutor & ex, SpineNode & node) -> std::unique_ptr<SpineOperator> {
            return std::make_unique<SpineWindowPartitionOperator>(ex, node);
        });
}

}  // namespace spacemit::operators
