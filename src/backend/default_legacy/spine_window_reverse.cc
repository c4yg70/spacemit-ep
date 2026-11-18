// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default_legacy/spine_window_reverse.h"

#include "backend/default_legacy/impl/spine_compute_window_reverse_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_window_shape_utils.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

SpineDims SpineWindowReverseOperator::ReadShapeTensor(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                      size_t                            input_index) const {
    auto * tensor = subgraph_executor.GetMemory(GetNode()->Input(input_index));
    return ReadInt64ShapeTensor(tensor, fmt::format("WindowReverse shape input[{}]", input_index));
}

void SpineWindowReverseOperator::InitAndValidateInputOutput(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    SPINE_EXPECT(GetNode()->InputCount() == 3, "WindowReverse expects 3 inputs");
    SPINE_EXPECT(GetNode()->OutputCount() == 1, "WindowReverse expects 1 output");
    SPINE_EXPECT(window_size_ > 0, "WindowReverse requires positive window_size");

    auto * input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    SPINE_EXPECT(input_memory != nullptr, "WindowReverse input memory is null");
    SPINE_EXPECT(input_memory->tensor_info.data_type == SpineDType::kFloat16 ||
                     input_memory->tensor_info.data_type == SpineDType::kFloat32,
                 "WindowReverse only supports f16/f32 currently");

    shape_before_transpose_ = ReadShapeTensor(subgraph_executor, 1);
    shape_after_transpose_  = ReadShapeTensor(subgraph_executor, 2);

    const auto & input_shape = input_memory->tensor_info.shape;
    SPINE_EXPECT(input_shape.size() == 2, "WindowReverse expects input rank 2");
    SPINE_EXPECT(shape_before_transpose_.size() == 6, "WindowReverse shape_before_transpose must be rank 6");
    SPINE_EXPECT(shape_after_transpose_.size() == 3, "WindowReverse shape_after_transpose must be rank 3");

    const auto materialized_before = MaterializeWindowShape(input_shape, shape_before_transpose_);
    SPINE_EXPECT(materialized_before[0] > 0 && materialized_before[1] > 0 && materialized_before[2] > 0 &&
                     materialized_before[5] > 0,
                 "WindowReverse shape_before_transpose contains non-positive critical dims");
    SPINE_EXPECT(materialized_before[3] == window_size_ && materialized_before[4] == window_size_,
                 "WindowReverse shape_before_transpose window dims must equal window_size {}", window_size_);

    const int64_t inferred_batch    = materialized_before[0];
    const int64_t inferred_height   = materialized_before[1] * window_size_;
    const int64_t inferred_width    = materialized_before[2] * window_size_;
    const int64_t inferred_channels = materialized_before[5];

    const SpineDims expected_before = {
        inferred_batch,   inferred_height / window_size_, inferred_width / window_size_, window_size_, window_size_,
        inferred_channels
    };
    ValidateRequestedWindowShapeCompatible(materialized_before, expected_before,
                                           "WindowReverse shape_before_transpose");

    const SpineDims transposed_shape   = ComputeWindowTransposedShape(materialized_before, "WindowReverse");
    const auto      materialized_after = MaterializeWindowShape(transposed_shape, shape_after_transpose_);
    const SpineDims expected_after     = { inferred_batch, inferred_height * inferred_width, inferred_channels };
    ValidateRequestedWindowShapeCompatible(materialized_after, expected_after, "WindowReverse shape_after_transpose");
}

void SpineWindowReverseOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    const auto input_count  = GetNode()->InputCount();
    const auto output_count = GetNode()->OutputCount();
    input_tensors_.resize(input_count);
    output_tensors_.resize(output_count);

    for (size_t i = 0; i < input_count; ++i) {
        input_tensors_[i].tensor = subgraph_executor.GetMemory(GetNode()->Input(i));
    }

    SPINE_EXPECT(GetNode()->OpDomain() == "spacemit_functions", "WindowReverse expects spacemit_functions domain");
    SPINE_EXPECT(GetNode()->OpType() == "WindowReverse", "Unsupported op_type {} for WindowReverse operator",
                 GetNode()->OpType());

    window_size_ = GetAttributes(GetNode(), "window_size", std::optional<int64_t>(0));
    SPINE_EXPECT(window_size_ > 0,
                 "WindowReverse requires positive window_size, got {}. "
                 "Please ensure 'window_size' attribute is present and > 0.",
                 window_size_);

    InitAndValidateInputOutput(subgraph_executor);
    ReCompile(subgraph_executor);
    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
}

void SpineWindowReverseOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    SPINE_EXPECT(input_memory != nullptr, "WindowReverse input memory is null in ReCompile");
    const auto output_type         = input_memory->tensor_info.data_type;
    const auto materialized_before = MaterializeWindowShape(input_memory->tensor_info.shape, shape_before_transpose_);
    const auto transposed_shape    = ComputeWindowTransposedShape(materialized_before, "WindowReverse");
    SpineDims  output_shape        = MaterializeWindowShape(transposed_shape, shape_after_transpose_);
    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_shape), nullptr);
}

void SpineWindowReverseOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch        = new SpineWindowReverseImpl(subgraph_executor);
    dispatch->window_size_ = window_size_;
    if (dispatch->Support(subgraph_executor, this)) {
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
        return;
    }
    delete dispatch;
}

SPINE_OPERATOR_CLS_CONSTRUCTOR void RegisterSpineOperatorForWindowReverseFunction() {
    SpineOperatorManager::RegisterOperator(
        "spacemit_functions.WindowReverse",
        [](SpineDefaultLegacyGraphExecutor & ex, SpineNode & node) -> std::unique_ptr<SpineOperator> {
            return std::make_unique<SpineWindowReverseOperator>(ex, node);
        });
}

}  // namespace spacemit::operators
