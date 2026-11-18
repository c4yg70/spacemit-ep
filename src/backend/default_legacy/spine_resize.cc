// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_resize.h"

#include "backend/default_legacy/impl/spine_compute_resize_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "utils/utils.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;

namespace {
ResizeCoordinateTransformationMode StringToCoordinateTransformationMode(
    const std::string & coordinate_transform_mode_name) {
    if (coordinate_transform_mode_name == "asymmetric") {
        return ASYMMETRIC;
    }
    if (coordinate_transform_mode_name == "pytorch_half_pixel") {
        return PYTORCH_HALF_PIXEL;
    }
    if (coordinate_transform_mode_name == "tf_half_pixel_for_nn") {
        return TF_HALF_PIXEL_FOR_NN;
    }
    if (coordinate_transform_mode_name == "align_corners") {
        return ALIGN_CORNERS;
    }
    if (coordinate_transform_mode_name == "tf_crop_and_resize") {
        return TF_CROP_AND_RESIZE;
    }
    if (coordinate_transform_mode_name == "half_pixel") {
        return HALF_PIXEL;
    }
    if (coordinate_transform_mode_name == "half_pixel_symmetric") {
        return HALF_PIXEL_SYMMETRIC;
    }
    SPINE_THROW_EX("coordinate_transform_mode:[{0}] is not supported!", coordinate_transform_mode_name);
}

ResizeNearestMode StringToNearestMode(const std::string & nearest_mode_name) {
    if (nearest_mode_name == "round_prefer_floor") {
        return ROUND_PREFER_FLOOR;
    } else if (nearest_mode_name == "round_prefer_ceil") {
        return ROUND_PREFER_CEIL;
    } else if (nearest_mode_name == "floor") {
        return FLOOR;
    } else if (nearest_mode_name == "ceil") {
        return CEIL;
    } else if (nearest_mode_name == "") {
        return SIMPLE;
    }
    SPINE_THROW_EX("nearest_mode:[{0}] is not supported!", nearest_mode_name);
}

ResizeMode StringToResizeMode(const std::string & mode) {
    if (mode == "nearest") {
        return ResizeMode::NN;
    } else if (mode == "linear") {
        return ResizeMode::LINEAR;
    } else if (mode == "cubic") {
        return ResizeMode::CUBIC;
    }
    SPINE_THROW_EX("mode attribute is {0}. It can only be nearest(default) or linear or cubic.", mode);
}

SpineDims InferOutputShape(const SpineDims &                  input_shape,  //
                           const std::vector<float> &         scales,       //
                           ResizeCoordinateTransformationMode coordinate_transform_mode) {
    auto      dims = input_shape.size();
    SpineDims output_shape(dims, 0);

    for (size_t i = 0; i < dims; ++i) {
        output_shape[i] = static_cast<int64_t>(std::round(input_shape[i] * scales[i]));
    }

    return output_shape;
}

}  // namespace

void SpineResizeOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto   node_type  = GetNode()->OpType();
    auto & input_desc = GetNode()->Input(0);

    input_tensors_.resize(1);
    output_tensors_.resize(1);
    auto & output_desc = GetNode()->Output(0);

    cubic_coeff_a_ = GetAttributes(GetNode(), "cubic_coeff_a", std::optional<float>(cubic_coeff_a_));

    auto mode_name = GetAttributes(GetNode(), "mode", "nearest");
    mode_          = StringToResizeMode(mode_name);

    auto nearest_mode_name = GetAttributes(GetNode(), "nearest_mode", "round_prefer_floor");
    nearest_mode_          = StringToNearestMode(nearest_mode_name);

    auto coordinate_transform_mode_name = GetAttributes(GetNode(), "coordinate_transformation_mode", "half_pixel");
    coordinate_transform_mode_          = StringToCoordinateTransformationMode(coordinate_transform_mode_name);

    if (coordinate_transform_mode_ != ResizeCoordinateTransformationMode::ASYMMETRIC &&
        coordinate_transform_mode_ != ResizeCoordinateTransformationMode::HALF_PIXEL) {
        SPINE_THROW_EX("coordinate_transform_mode must be asymmetric or half_pixel");
    }

    if (mode_ != ResizeMode::NN && mode_ != ResizeMode::LINEAR) {
        SPINE_THROW_EX("mode must be nearest or linear");
    }

    if (nearest_mode_ != ResizeNearestMode::FLOOR && nearest_mode_ != ResizeNearestMode::ROUND_PREFER_FLOOR) {
        SPINE_THROW_EX("nearest_mode must be floor or round_prefer_floor");
    }

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);
    ReCompile(subgraph_executor);
    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);

    is_static_quantized_ = CheckQDQCommon(subgraph_executor, 1, 1);
}

void SpineResizeOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto & roi_desc   = GetNode()->Input(1);
    auto & scale_desc = GetNode()->Input(2);

    auto in_memory    = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto scale_memory = subgraph_executor.GetMemory(scale_desc);
    auto input_dims   = in_memory->tensor_info.shape;
    auto output_type  = in_memory->tensor_info.data_type;

    size_t rank = in_memory->tensor_info.shape.size();

    if (scale_memory && scale_memory->GetBuffer<float>() != nullptr) {
        auto *             scale_data = scale_memory->GetBuffer<float>();
        std::vector<float> scales(rank, 0);
        for (size_t i = 0; i < rank; ++i) {
            scales[i] = scale_data[i];
        }
        auto output_dims = InferOutputShape(input_dims, scales, coordinate_transform_mode_);

        subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims), nullptr);
    } else if (GetNode()->InputCount() >= 4) {
        auto   size_memory = subgraph_executor.GetMemory(GetNode()->Input(3));
        auto   output_dims = SpineDims(rank, 0);
        auto * size_data   = size_memory->GetBuffer<int64_t>();
        for (size_t i = 0; i < rank; ++i) {
            output_dims[i] = size_data[i];
        }

        subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims), nullptr);
    } else {
        SPINE_THROW_EX("scale or sizes must be provided.");
    }

    auto & output_shape = subgraph_executor.GetMemory(GetNode()->Output(0))->tensor_info.shape;

    for (size_t i = 0; i < rank; ++i) {
        auto scale_factor               = (float) output_shape[i] / (float) input_dims[i];
        auto is_resize_support_intenger = (scale_factor - (int) scale_factor == 0) && (scale_factor <= 32.0f);
        auto is_resize_support_float    = ::spacemit::utils::FloatEqual(scale_factor, 0.5f);
        auto is_resize_support          = is_resize_support_intenger || is_resize_support_float;
        if (!is_resize_support) {
            SPINE_THROW_EX("scale_factor must be 0.5 or integer between 1 and 32.");
        }
    }
}

void SpineResizeOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    {
        auto * dispatch = new SpineResizeImpl(subgraph_executor);
        if (dispatch->Support(subgraph_executor, this)) {
            SetComputeDispatch(dispatch);
            dispatch->Dispatch(subgraph_executor, this);
        } else {
            delete dispatch;
        }
    }
}

ADD_SPINE_OPERATOR_IMPL(Resize, SpineResizeOperator)
}  // namespace spacemit::operators
