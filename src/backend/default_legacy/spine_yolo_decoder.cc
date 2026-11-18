// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_yolo_decoder.h"

#include "backend/default_legacy/impl/spine_compute_yolo_decoder_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "utils/utils.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDType;

void SpineYoloDecoderOperator::ValidateInputOutput(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    SPINE_EXPECT(GetNode()->InputCount() == 5, "YoloDecoder expects 5 inputs");
    SPINE_EXPECT(GetNode()->OutputCount() == 1, "YoloDecoder expects 1 output");

    auto * class_bbox_raw      = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto * dfl_decode_weight   = subgraph_executor.GetMemory(GetNode()->Input(1));
    auto * left_top_offset     = subgraph_executor.GetMemory(GetNode()->Input(2));
    auto * right_bottom_offset = subgraph_executor.GetMemory(GetNode()->Input(3));
    auto * grid_restore_scale  = subgraph_executor.GetMemory(GetNode()->Input(4));

    SPINE_EXPECT(class_bbox_raw != nullptr, "YoloDecoder input[0] class_bbox_raw memory is null");
    SPINE_EXPECT(dfl_decode_weight != nullptr, "YoloDecoder input[1] dfl_decode_weight memory is null");
    SPINE_EXPECT(left_top_offset != nullptr, "YoloDecoder input[2] left_top_offset memory is null");
    SPINE_EXPECT(right_bottom_offset != nullptr, "YoloDecoder input[3] right_bottom_offset memory is null");
    SPINE_EXPECT(grid_restore_scale != nullptr, "YoloDecoder input[4] grid_restore_scale memory is null");

    const auto & class_bbox_raw_shape      = class_bbox_raw->tensor_info.shape;
    const auto & dfl_decode_weight_shape   = dfl_decode_weight->tensor_info.shape;
    const auto & left_top_offset_shape     = left_top_offset->tensor_info.shape;
    const auto & right_bottom_offset_shape = right_bottom_offset->tensor_info.shape;
    const auto & grid_restore_scale_shape  = grid_restore_scale->tensor_info.shape;

    SPINE_EXPECT(class_bbox_raw_shape.size() == 3, "YoloDecoder requires input[0] class_bbox_raw to be Tensor3d");
    SPINE_EXPECT(dfl_decode_weight_shape.size() == 1, "YoloDecoder requires input[1] dfl_decode_weight to be Tensor1d");
    SPINE_EXPECT(left_top_offset_shape.size() == 3, "YoloDecoder requires input[2] left_top_offset to be Tensor3d");
    SPINE_EXPECT(right_bottom_offset_shape.size() == 3,
                 "YoloDecoder requires input[3] right_bottom_offset to be Tensor3d");
    SPINE_EXPECT(grid_restore_scale_shape.size() == 2,
                 "YoloDecoder requires input[4] grid_restore_scale to be Tensor2d");

    SPINE_EXPECT(class_bbox_raw_shape[1] == num_class_ + 4 * reg_max_,
                 "YoloDecoder requires input[0] class_bbox_raw.shape[1] == num_class + 4 * reg_max");
    SPINE_EXPECT(dfl_decode_weight_shape[0] == reg_max_,
                 "YoloDecoder requires input[1] dfl_decode_weight.shape[0] == reg_max");

    const auto class_bbox_raw_last_dim = class_bbox_raw_shape.back();
    SPINE_EXPECT(left_top_offset_shape.back() == class_bbox_raw_last_dim,
                 "YoloDecoder requires all input shapes to have the same last dimension");
    SPINE_EXPECT(right_bottom_offset_shape.back() == class_bbox_raw_last_dim,
                 "YoloDecoder requires all input shapes to have the same last dimension");
    SPINE_EXPECT(grid_restore_scale_shape.back() == class_bbox_raw_last_dim,
                 "YoloDecoder requires all input shapes to have the same last dimension");

    SPINE_EXPECT(class_bbox_raw->tensor_info.data_type == SpineDType::kFloat32 ||
                     class_bbox_raw->tensor_info.data_type == SpineDType::kFloat16,
                 "YoloDecoder requires input[0] class_bbox_raw dtype to be f32 or f16");
    SPINE_EXPECT(dfl_decode_weight->tensor_info.data_type == SpineDType::kFloat32 ||
                     dfl_decode_weight->tensor_info.data_type == SpineDType::kFloat16,
                 "YoloDecoder requires input[1] dfl_decode_weight dtype to be f32 or f16");
    SPINE_EXPECT(left_top_offset->tensor_info.data_type == SpineDType::kFloat32 ||
                     left_top_offset->tensor_info.data_type == SpineDType::kFloat16,
                 "YoloDecoder requires input[2] left_top_offset dtype to be f32 or f16");
    SPINE_EXPECT(right_bottom_offset->tensor_info.data_type == SpineDType::kFloat32 ||
                     right_bottom_offset->tensor_info.data_type == SpineDType::kFloat16,
                 "YoloDecoder requires input[3] right_bottom_offset dtype to be f32 or f16");
    SPINE_EXPECT(grid_restore_scale->tensor_info.data_type == SpineDType::kFloat32 ||
                     grid_restore_scale->tensor_info.data_type == SpineDType::kFloat16,
                 "YoloDecoder requires input[4] grid_restore_scale dtype to be f32 or f16");
    SPINE_EXPECT(dfl_decode_weight->tensor_info.data_type == class_bbox_raw->tensor_info.data_type &&
                     left_top_offset->tensor_info.data_type == class_bbox_raw->tensor_info.data_type &&
                     right_bottom_offset->tensor_info.data_type == class_bbox_raw->tensor_info.data_type &&
                     grid_restore_scale->tensor_info.data_type == class_bbox_raw->tensor_info.data_type,
                 "YoloDecoder requires all input dtypes to be the same");

    SPINE_EXPECT(num_class_ >= 0, "YoloDecoder requires num_class >= 0");
    SPINE_EXPECT(reg_max_ >= 0, "YoloDecoder requires reg_max >= 0");
}

void SpineYoloDecoderOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    const auto input_count  = GetNode()->InputCount();
    const auto output_count = GetNode()->OutputCount();
    input_tensors_.resize(input_count);
    output_tensors_.resize(output_count);

    for (size_t i = 0; i < input_count; ++i) {
        input_tensors_[i].tensor = subgraph_executor.GetMemory(GetNode()->Input(i));
    }

    num_class_ = GetAttributes(GetNode(), "num_class", std::optional<int64_t>(num_class_));
    reg_max_   = GetAttributes(GetNode(), "reg_max", std::optional<int64_t>(reg_max_));

    ValidateInputOutput(subgraph_executor);
    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
}

void SpineYoloDecoderOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    constexpr int64_t bbox_dim     = 4;
    auto *            input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto              output_type  = input_memory->tensor_info.data_type;
    auto              output_shape = input_memory->tensor_info.shape;

    output_shape[1] = num_class_ + bbox_dim;
    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_shape), nullptr);
}

void SpineYoloDecoderOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineYoloDecoderImpl(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        dispatch->Dispatch(subgraph_executor, this);
        SetComputeDispatch(dispatch);
        return;
    }

    delete dispatch;
}

ADD_SPINE_OPERATOR_IMPL(YoloDecode, SpineYoloDecoderOperator)

}  // namespace spacemit::operators
