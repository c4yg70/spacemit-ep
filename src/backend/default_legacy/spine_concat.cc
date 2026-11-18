// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_concat.h"

#include "backend/default_legacy/impl/spine_compute_concat_impl.h"
#include "backend/default_legacy/impl/spine_compute_concat_opt_impl.h"
#include "backend/default_legacy/impl/spine_compute_concat_tcm_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_deqlinear.h"
#include "backend/default_legacy/spine_qlinear.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;

void SpineConcatOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto input_count = GetNode()->InputCount();
    input_tensors_.resize(input_count);
    output_tensors_.resize(1);

    for (size_t i = 0; i < input_count; ++i) {
        auto & input_desc        = GetNode()->Input(i);
        input_tensors_[i].tensor = subgraph_executor.GetMemory(input_desc);
    }

    // 拿到axis
    axis_ = GetAxis(GetNode(), axis_);

    // recompile更新输入的shape
    ReCompile(subgraph_executor);

    // 准备输出tensor内存
    auto & output_desc        = GetNode()->Output(0);
    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);

    auto quant_mode      = CheckQuantModeCommon(subgraph_executor, -1, -1, true);
    quant_mode_          = ReCheckQDQRequant(subgraph_executor, quant_mode);
    is_static_quantized_ = quant_mode_ == QuantMode::QDQRequant;

    // check is overlap
    bool       can_overlap_without_quantize = quant_mode_ == QuantMode::Normal;
    auto &     output_shape                 = output_tensors_[0].tensor->tensor_info.shape;
    auto       format_axis                  = axis_ < 0 ? axis_ + output_shape.size() : axis_;
    // Overlap aliases each input as a contiguous prefix of the output buffer.
    // That is only valid when concatenating axis 0. "All dims before axis are 1"
    // is not equivalent: N=1 concat on C (NCHW axis=1) would skip the copy.
    const bool is_concat_first_axis         = (format_axis == 0);

    bool is_input_graph_tensor_valid = true;
    for (size_t i = 0; i < input_count; ++i) {
        auto * input_graph_tensor = input_tensors_[i].tensor->GetGraphTensor();
        if (input_graph_tensor == nullptr || !input_graph_tensor->GetProducer().Exists() ||
            input_graph_tensor->IsGraphOutput() || input_tensors_[i].tensor->IsDominated()) {
            is_input_graph_tensor_valid = false;
            break;
        }
    }

    if (can_overlap_without_quantize && is_concat_first_axis && is_input_graph_tensor_valid) {
        set_overlap();
        SPINE_LOG(VERBOSE, "Op {} enable overlap", GetNode()->Name());
    }
}

void SpineConcatOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto                   input_count = GetNode()->InputCount();
    std::vector<SpineDims> input_dims(input_count);
    for (size_t i = 0; i < input_count; ++i) {
        input_dims[i] = subgraph_executor.GetMemory(GetNode()->Input(i))->tensor_info.shape;
    }

    // 校验dims和axis是否合法
    auto rank        = input_dims[0].size();
    auto format_axis = axis_ < 0 ? axis_ + rank : axis_;
    for (const auto & dims : input_dims) {
        SPINE_EXPECT(dims.size() == rank, "all shapes must have the same number of dimensions");
    }
    for (size_t i = 0; i < rank; ++i) {
        if (i == format_axis) {
            continue;
        }
        int64_t current_dim = input_dims[0][i];
        for (const auto & shape : input_dims) {
            SPINE_EXPECT(shape[i] == current_dim, "dimension mismatch at axis {0}, [{1}] .vs [{2}]", i,
                         fmt::join(input_dims[0], ","), fmt::join(shape, ","));
        }
    }

    // 推测输出shape
    auto      output_type = subgraph_executor.GetMemory(GetNode()->Input(0))->tensor_info.data_type;
    SpineDims output_dims(rank);
    for (size_t i = 0; i < rank; ++i) {
        output_dims[i] = input_dims[0][i];
    }

    output_dims[format_axis] = 0;
    for (const auto & input_shape : input_dims) {
        output_dims[format_axis] += input_shape[format_axis];
    }

    // 设置输出tensor的内存地址
    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims), nullptr);
}

void SpineConcatOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    if (quant_mode_ == QuantMode::QDQRequant) {
        {
            auto * dispatch = new SpineConcatOptImpl<QuantMode::QDQRequant>(subgraph_executor);
            if (dispatch->Support(subgraph_executor, this)) {
                dispatch->Dispatch(subgraph_executor, this);
                SetComputeDispatch(dispatch);
                return;
            }

            delete dispatch;
        }
        {
            auto * dispatch = new SpineConcatTCMImpl<QuantMode::QDQRequant>(subgraph_executor);
            if (dispatch->Support(subgraph_executor, this)) {
                dispatch->Dispatch(subgraph_executor, this);
                SetComputeDispatch(dispatch);
                return;
            }

            delete dispatch;
        }
        {
            auto * dispatch = new SpineConcatImpl<QuantMode::QDQRequant>(subgraph_executor);
            if (dispatch->Support(subgraph_executor, this)) {
                dispatch->Dispatch(subgraph_executor, this);
                SetComputeDispatch(dispatch);
                return;
            }

            delete dispatch;
        }
        return;
    }

    if (quant_mode_ == QuantMode::DQOnly) {
        {
            auto * dispatch = new SpineConcatImpl<QuantMode::DQOnly>(subgraph_executor);
            if (dispatch->Support(subgraph_executor, this)) {
                dispatch->Dispatch(subgraph_executor, this);
                SetComputeDispatch(dispatch);
                return;
            }

            delete dispatch;
        }
        return;
    }

    {
        auto * dispatch = new SpineConcatTCMImpl<QuantMode::Normal>(subgraph_executor);
        if (dispatch->Support(subgraph_executor, this)) {
            dispatch->Dispatch(subgraph_executor, this);
            SetComputeDispatch(dispatch);
            return;
        }

        delete dispatch;
    }
    {
        auto * dispatch = new SpineConcatImpl<QuantMode::Normal>(subgraph_executor);
        if (dispatch->Support(subgraph_executor, this)) {
            dispatch->Dispatch(subgraph_executor, this);
            SetComputeDispatch(dispatch);
            return;
        }

        delete dispatch;
    }
}

QuantMode SpineConcatOperator::ReCheckQDQRequant(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                 QuantMode                         quant_mode) {
    if (quant_mode != QuantMode::QDQRequant) {
        return quant_mode;
    }

    bool check_same_qparams = true;
    for (size_t i = 0; i < input_tensors_.size(); ++i) {
        auto & tensor_desc   = GetNode()->Input(i);
        auto & producer      = tensor_desc.GetProducer();
        auto * producer_node = producer.GetNode();
        input_tensors_[i].GetScaleAndZeroPoint(subgraph_executor, producer_node);
    }

    for (size_t i = 0; i < input_tensors_.size(); ++i) {
        check_same_qparams = check_same_qparams && (input_tensors_[i].scale_value == input_tensors_[0].scale_value) &&
                             (input_tensors_[i].zero_point_value == input_tensors_[0].zero_point_value);
    }

    return check_same_qparams ? QuantMode::Normal : QuantMode::QDQRequant;
}

ADD_SPINE_OPERATOR_IMPL(Concat, SpineConcatOperator)
}  // namespace spacemit::operators
