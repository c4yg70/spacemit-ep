// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_conv.h"
#include "utils/node_helper.h"

#include "backend/default_legacy/impl/spine_compute_conv_2d_impl.h"
#include "backend/default_legacy/impl/spine_compute_conv_nd_dw_direct_impl.h"
#include "backend/default_legacy/impl/spine_compute_conv_nd_dw_impl.h"
#include "backend/default_legacy/impl/spine_compute_conv_nd_dw_opt_impl.h"
#include "backend/default_legacy/impl/spine_compute_conv_nd_expand_impl.h"
#include "backend/default_legacy/impl/spine_compute_conv_nd_impl.h"
#include "backend/default_legacy/impl/spine_compute_conv_nd_reduce_opt_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;

namespace {
SpineDims InferOutputShape(SpineNode *       node,
                           const SpineDims & src_dims,
                           const SpineDims & weight_dims,
                           const SpineDims & kernel_shape,
                           const SpineDims & strides,
                           const SpineDims & dilations,
                           const SpineDims & pads) {
    auto      pad_type = SpineOperator::GetAutoPad(node);
    auto      shape    = static_cast<ConvPoolShape>(kernel_shape.size());
    SpineDims output_dims;
    output_dims.reserve(src_dims.size());
    output_dims.push_back(src_dims[0]);
    for (size_t dim = 0; dim < shape; ++dim) {
        int64_t out_dim  = 0;
        int64_t pad_head = pads.size() == 0 ? 0 : pads[dim + 0];
        int64_t pad_tail = pads.size() == 0 ? 0 : pads[dim + shape];
        if (pad_type == ::spacemit::utils::AutoPadType::NOTSET) {
            out_dim = ::spacemit::utils::ComputeOutputShape(src_dims[dim + 1], strides[dim], kernel_shape[dim],
                                                            dilations[dim], pad_head, pad_tail);
        } else {
            ::spacemit::utils::ComputePadAndOutputShape(src_dims[dim + 1], strides[dim], kernel_shape[dim],
                                                        dilations[dim], pad_type, pad_head, pad_tail, out_dim);
        }
        output_dims.push_back(out_dim);
    }
    output_dims.push_back(weight_dims[0]);
    return output_dims;
}

}  // namespace

void SpineConvOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type = GetNode()->OpType();

    input_tensors_.resize(GetNode()->InputCount());
    output_tensors_.resize(1);

    auto & input_desc        = GetNode()->Input(0);
    auto & input_weight_desc = GetNode()->Input(1);
    auto & output_desc       = GetNode()->Output(0);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);
    input_tensors_[1].tensor = subgraph_executor.GetMemory(input_weight_desc);

    if (GetNode()->InputCount() >= 3) {
        auto & input_bias_desc   = GetNode()->Input(2);
        input_tensors_[2].tensor = subgraph_executor.GetMemory(input_bias_desc);
    }

    kernel_shape_            = GetKernelShape(GetNode());
    ConvPoolShape conv_shape = static_cast<ConvPoolShape>(kernel_shape_.size());
    strides_                 = GetStrides(GetNode(), conv_shape);
    pads_                    = GetPads(GetNode(), conv_shape);
    dilations_               = GetDilations(GetNode(), conv_shape);
    group_                   = GetGroup(GetNode());

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);

    CheckQDQDense(subgraph_executor);
}

void SpineConvOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto          node_type    = GetNode()->OpType();
    auto          input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    ConvPoolShape conv_shape   = static_cast<ConvPoolShape>(kernel_shape_.size());

    auto   input_shape  = input_tensors_[0].tensor->tensor_info.shape;
    auto & weight_shape = input_tensors_[1].tensor->tensor_info.shape;

    auto output_dims =
        InferOutputShape(GetNode(), input_shape, weight_shape, kernel_shape_, strides_, dilations_, pads_);
    auto output_type = input_memory->tensor_info.data_type;
    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims), nullptr);

    int64_t cur_ic = input_shape[input_shape.size() - 1];
    int64_t cur_oc = output_dims[output_dims.size() - 1];

    if (ic_ != 0 && oc_ != 0) {
        if (ic_ != cur_ic || oc_ != cur_oc) {
            SPINE_THROW_EX(
                "input channel or output channel is changed, {0}X{1} .vs "
                "{2}X{3}",
                ic_, oc_, cur_ic, cur_oc);
        }
    }

    ic_ = cur_ic;
    oc_ = cur_oc;
}

void SpineConvOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto __kernel_dispatch = [&]() {
        auto node_type = GetNode()->OpType();

        if (node_type == "ConvExpand") {
            auto * dispatch = new SpineConvNDExpandDispatchMMT4D(subgraph_executor);
            if (dispatch->Support(subgraph_executor, this)) {
                dispatch->Dispatch(subgraph_executor, this);
                SetComputeDispatch(dispatch);
                return true;
            }

            delete dispatch;
            return false;
        }

        if (node_type == "ConvExpand") {
            return false;
        }

        {
            auto * dispatch = new SpineConvNDReduceOptDispatch(subgraph_executor);
            if (dispatch->Support(subgraph_executor, this)) {
                dispatch->Dispatch(subgraph_executor, this);
                SetComputeDispatch(dispatch);
                return true;
            }

            delete dispatch;
        }

        {
            auto * dispatch = new SpineConvNDDispatchDWOptConv(subgraph_executor);
            if (dispatch->Support(subgraph_executor, this)) {
                dispatch->Dispatch(subgraph_executor, this);
                SetComputeDispatch(dispatch);
                return true;
            }

            delete dispatch;
        }

        {
            auto * dispatch = new SpineConvNDDispatchDWDirectS8F32(subgraph_executor);
            if (dispatch->Support(subgraph_executor, this)) {
                dispatch->Dispatch(subgraph_executor, this);
                SetComputeDispatch(dispatch);
                return true;
            }

            delete dispatch;
        }

        {
            auto * dispatch = new SpineConvNDDispatchDWConv(subgraph_executor);
            if (dispatch->Support(subgraph_executor, this)) {
                dispatch->Dispatch(subgraph_executor, this);
                SetComputeDispatch(dispatch);
                return true;
            }

            delete dispatch;
        }

        {
            auto * dispatch = new SpineConv2DDispatchDirectConv(subgraph_executor);
            if (dispatch->Support(subgraph_executor, this)) {
                dispatch->Dispatch(subgraph_executor, this);
                SetComputeDispatch(dispatch);
                return true;
            }

            delete dispatch;
        }

        {
            auto * dispatch = new SpineConvNDDispatchMMT4D(subgraph_executor);
            if (dispatch->Support(subgraph_executor, this)) {
                dispatch->Dispatch(subgraph_executor, this);
                SetComputeDispatch(dispatch);
                return true;
            }

            delete dispatch;
        }

        {
            // TODO Ref dispatch
        }
        return false;
    };

    __kernel_dispatch();
}

ADD_SPINE_OPERATOR_IMPL(Conv, SpineConvOperator)
ADD_SPINE_OPERATOR_IMPL(ConvWithBinary, SpineConvOperator)
ADD_SPINE_OPERATOR_IMPL(ConvExpand, SpineConvOperator)

}  // namespace spacemit::operators
