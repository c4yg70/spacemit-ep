// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_pool.h"
#include "utils/node_helper.h"

#include "backend/default_legacy/impl/spine_compute_pool_impl.h"
#include "backend/default_legacy/impl/spine_compute_reduce_pool_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;

namespace {
bool IsGlobalPooling(SpineNode * node) {
    return (node->OpType() == "GlobalAveragePool" || node->OpType() == "GlobalMaxPool" ||
            node->OpType() == "GlobalLpPool");
}

SpineDims InferOutputShape(SpineNode *       node,
                           const SpineDims & src_dims,
                           const SpineDims & kernel_shape,
                           const SpineDims & strides,
                           const SpineDims & dilations,
                           const SpineDims & pads,
                           bool              is_global_pooling) {
    SpineDims output_dims;
    auto      dim_size = src_dims.size();
    auto      shape    = static_cast<ConvPoolShape>(kernel_shape.size());
    output_dims.push_back(src_dims[0]);

    if (is_global_pooling) {
        for (size_t dim = 0; dim < shape; ++dim) {
            output_dims.push_back(1);
        }
    } else {
        auto pad_type = SpineOperator::GetAutoPad(node);
        for (size_t dim = 0; dim < shape; ++dim) {
            int64_t out_dim  = 0;
            int64_t pad_head = pads.size() == 0 ? 0 : pads[dim + 0];
            int64_t pad_tail = pads.size() == 0 ? 0 : pads[dim + shape];

            // TODO remove onnxruntime impl
            if (pad_type == ::spacemit::utils::AutoPadType::NOTSET) {
                out_dim = ::spacemit::utils::ComputeOutputShape(src_dims[dim + 1], strides[dim], kernel_shape[dim],
                                                                dilations[dim], pad_head, pad_tail);
            } else {
                ::spacemit::utils::ComputePadAndOutputShape(src_dims[dim + 1], strides[dim], kernel_shape[dim],
                                                            dilations[dim], pad_type, pad_head, pad_tail, out_dim);
            }
            out_dim = std::max((int64_t) 1, out_dim);
            output_dims.push_back(out_dim);
        }
    }

    output_dims.push_back(src_dims[dim_size - 1]);

    return output_dims;
}
}  // namespace

void SpinePoolOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type     = GetNode()->OpType();
    is_global_pooling_ = IsGlobalPooling(GetNode());

    if (!is_global_pooling_) {
        kernel_shape_            = GetKernelShape(GetNode());
        ConvPoolShape pool_shape = static_cast<ConvPoolShape>(kernel_shape_.size());
        strides_                 = GetStrides(GetNode(), pool_shape);
        pads_                    = GetPads(GetNode(), pool_shape);
        dilations_               = GetDilations(GetNode(), pool_shape);
        count_include_pad_       = GetAttributes(GetNode(), "count_include_pad", std::optional<int64_t>(1)) > 0;
    } else {
        ;
    }

    auto & input_desc  = GetNode()->Input(0);
    auto & output_desc = GetNode()->Output(0);

    input_tensors_.resize(1);
    output_tensors_.resize(1);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);

    is_static_quantized_ = CheckQDQCommon(subgraph_executor, 1, 1);
    if (node_type == "MaxPool" || node_type == "GlobalMaxPool") {
        pool_algorithm_ = SpinePoolAlgorithm::SpinePoolMaxEnum;
    } else if (node_type == "AveragePool" || node_type == "GlobalAveragePool") {
        pool_algorithm_ = SpinePoolAlgorithm::SpinePoolAvgEnum;
    } else {
        SPINE_THROW_EX("Unsupported Pool Type");
    }
}

void SpinePoolOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto   input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto & input_shape  = input_memory->tensor_info.shape;
    auto   output_type  = input_memory->tensor_info.data_type;

    if (!is_global_pooling_) {
        fake_input_dims_.resize(input_shape.size());
        fake_output_dims_.resize(input_shape.size());
        auto output_dims = InferOutputShape(GetNode(), input_shape, kernel_shape_, strides_, dilations_, pads_, false);

        std::copy(input_shape.begin(), input_shape.end(), fake_input_dims_.begin());
        std::copy(output_dims.begin(), output_dims.end(), fake_output_dims_.begin());

        subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims), nullptr);
    } else {
        fake_input_dims_.resize(3);
        fake_output_dims_.resize(3);

        SpineDims kernel_shape_tmp;
        for (size_t i = 1; i < input_shape.size() - 1; ++i) {
            kernel_shape_tmp.push_back(input_shape[i]);
        }

        fake_input_dims_[0] = input_shape[0];
        fake_input_dims_[1] = ::spacemit::core::ShapeSize(kernel_shape_tmp);
        fake_input_dims_[2] = input_shape[input_shape.size() - 1];

        fake_output_dims_[0] = fake_input_dims_[0];
        fake_output_dims_[1] = 1;
        fake_output_dims_[2] = fake_input_dims_[2];

        auto output_dims = InferOutputShape(GetNode(), input_shape, kernel_shape_tmp, {}, {}, {}, true);
        subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims), nullptr);
    }

    if (ic_ != 0 && ic_ != input_shape[input_shape.size() - 1]) {
        SPINE_THROW_EX("input channel is changed, {0} .vs {1}", ic_, input_shape[input_shape.size() - 1]);
    }

    ic_ = input_shape[input_shape.size() - 1];
}

void SpinePoolOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    if (is_global_pooling_) {
        auto * dispatch = new SpineReducePoolDispatch(subgraph_executor);
        if (dispatch->Support(subgraph_executor, this)) {
            dispatch->Dispatch(subgraph_executor, this);
            SetComputeDispatch(dispatch);
        } else {
            delete dispatch;
        }
    } else {
        auto * dispatch = new SpineWindowPoolDispatch(subgraph_executor);
        if (dispatch->Support(subgraph_executor, this)) {
            dispatch->Dispatch(subgraph_executor, this);
            SetComputeDispatch(dispatch);
        } else {
            delete dispatch;
        }
    }
}

ADD_SPINE_OPERATOR_IMPL(MaxPool, SpinePoolOperator)
ADD_SPINE_OPERATOR_IMPL(AveragePool, SpinePoolOperator)
ADD_SPINE_OPERATOR_IMPL(GlobalAveragePool, SpinePoolOperator)

}  // namespace spacemit::operators
