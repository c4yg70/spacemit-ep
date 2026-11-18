// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License

#include "backend/default_legacy/spine_conv_transpose.h"
#include "utils/node_helper.h"

#include "backend/default_legacy/impl/spine_compute_convtranspose_direct_dw_impl.h"
#include "backend/default_legacy/impl/spine_compute_convtranspose_impl.h"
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
                           const SpineDims & pads,
                           const SpineDims & output_pads,
                           int64_t           group) {
    auto      pad_type = SpineOperator::GetAutoPad(node);
    auto      shape    = static_cast<ConvPoolShape>(kernel_shape.size());
    SpineDims output_dims;
    output_dims.reserve(src_dims.size());
    output_dims.push_back(src_dims[0]);
    for (size_t dim = 0; dim < shape; ++dim) {
        int64_t out_dim  = 0;
        int64_t pad_head = pads.size() == 0 ? 0 : pads[dim + 0];
        int64_t pad_tail = pads.size() == 0 ? 0 : pads[dim + shape];
        int64_t adj      = output_pads.size() == 0 ? 0 : output_pads[dim];
        if (pad_type == ::spacemit::utils::AutoPadType::SAME_UPPER ||
            pad_type == ::spacemit::utils::AutoPadType::SAME_LOWER) {
            auto total_pad = ::spacemit::utils::ComputeTotalPad(src_dims[dim + 1], strides[dim], adj, kernel_shape[dim],
                                                                dilations[dim], src_dims[dim + 1] * strides[dim]);
            ::spacemit::utils::DistributePadding(pad_type, total_pad, pad_head, pad_tail);
        }

        out_dim = (src_dims[dim + 1] - 1) * strides[dim] + adj + (kernel_shape[dim] - 1) * dilations[dim] + 1 -
                  pad_head - pad_tail;
        output_dims.push_back(out_dim);
    }
    output_dims.push_back(weight_dims[1] * group);
    return output_dims;
}

}  // namespace

void SpineConvTransposeOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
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
    output_padding_.resize(conv_shape, 0);
    output_padding_ = GetAttributes(GetNode(), "output_padding", output_padding_);

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);

    CheckQDQDense(subgraph_executor);
}

void SpineConvTransposeOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto          node_type    = GetNode()->OpType();
    auto          input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    ConvPoolShape conv_shape   = static_cast<ConvPoolShape>(kernel_shape_.size());

    auto & input_shape  = input_tensors_[0].tensor->tensor_info.shape;
    auto & weight_shape = input_tensors_[1].tensor->tensor_info.shape;

    auto output_dims = InferOutputShape(GetNode(), input_shape, weight_shape, kernel_shape_, strides_, dilations_,
                                        pads_, output_padding_, group_);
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

void SpineConvTransposeOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    {
        auto * dispatch = new SpineConvTransposeNDDispatchDirectDW(subgraph_executor);
        if (dispatch->Support(subgraph_executor, this)) {
            SetComputeDispatch(dispatch);
            dispatch->Dispatch(subgraph_executor, this);
            return;
        }

        delete dispatch;
    }

    {
        auto * dispatch = new SpineConvTransposeNDDispatchMMT4D(subgraph_executor);
        if (dispatch->Support(subgraph_executor, this)) {
            SetComputeDispatch(dispatch);
            dispatch->Dispatch(subgraph_executor, this);
        } else {
            delete dispatch;
        }
    }
}

ADD_SPINE_OPERATOR_IMPL(ConvTranspose, SpineConvTransposeOperator)

}  // namespace spacemit::operators
