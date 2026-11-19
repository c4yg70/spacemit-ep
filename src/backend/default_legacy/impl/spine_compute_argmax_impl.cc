// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/impl/spine_compute_argmax_impl.h"

#include "backend/default_legacy/spine_argmax.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

void SpineArgMaxMinImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto * argmax_op      = static_cast<SpineArgMaxMinOperator *>(operator_impl);
    auto & in_tensor_pkg  = operator_impl->GetInputTensor(0);
    auto & out_tensor_pkg = operator_impl->GetOutputTensor(0);
    auto   input_type     = in_tensor_pkg.tensor->tensor_info.dtype;
    auto   output_type    = out_tensor_pkg.tensor->tensor_info.dtype;
    auto   reduce_op      = argmax_op->IsArgMin() ? mlir::speir::spekernel::spe_reduce_op::ArgMin :
                                                    mlir::speir::spekernel::spe_reduce_op::ArgMax;
    auto   core_info_u64  = subgraph_executor.GetCoreInfoU64();

    SPINE_EXPECT(output_type == core::dtype::kInt64, "ArgMax/ArgMin output type must be s64");
    SPINE_EXPECT(!argmax_op->SelectLastIndex(),
                 "ArgMax/ArgMin select_last_index is not supported by spine-kernel route");

    input_element_size = ::spacemit::core::DTypeBytes(input_type);

    switch (core::DTypeKey(input_type)) {
        case core::DTypeKey(core::dtype::kFloat32):
            kernel_function = mlir::speir::spekernel::get_spe_reduce_function(core_info_u64, typeid(float),
                                                                              typeid(int64_t), reduce_op);
            break;
        case core::DTypeKey(core::dtype::kFloat16):
            kernel_function = mlir::speir::spekernel::get_spe_reduce_function(core_info_u64, typeid(_spe_fp16_),
                                                                              typeid(int64_t), reduce_op);
            break;
        case core::DTypeKey(core::dtype::kInt8):
            kernel_function = mlir::speir::spekernel::get_spe_reduce_function(core_info_u64, typeid(int8_t),
                                                                              typeid(int64_t), reduce_op);
            break;
        default:
            kernel_function = nullptr;
            break;
    }

    SPINE_EXPECT(kernel_function, "ArgMax/ArgMin failed to resolve implementation for input type: {}",
                 ::spacemit::core::DTypeName(input_type));
}

void SpineArgMaxMinImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                    SpineOperator *                   operator_impl) {
    auto * argmax_op   = static_cast<SpineArgMaxMinOperator *>(operator_impl);
    auto & input_shape = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
    auto   rank        = static_cast<int64_t>(input_shape.size());
    auto   format_axis = argmax_op->Axis();
    format_axis        = format_axis < 0 ? format_axis + rank : format_axis;
    select_last_index  = argmax_op->SelectLastIndex();

    SPINE_EXPECT(format_axis >= 0 && format_axis < rank, "ArgMax/ArgMin axis out of range");

    outer_size = ::spacemit::core::ShapeSize(input_shape.begin(), input_shape.begin() + format_axis);
    axis_size  = input_shape[format_axis];
    inner_size = ::spacemit::core::ShapeSize(input_shape.begin() + format_axis + 1, input_shape.end());

    SPINE_EXPECT(axis_size > 0, "ArgMax/ArgMin axis dimension must be greater than 0");
}

bool SpineArgMaxMinImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto * argmax_op  = static_cast<SpineArgMaxMinOperator *>(operator_impl);
    auto   input_type = operator_impl->GetInputTensor(0).tensor->tensor_info.dtype;
    //TODO
    if (argmax_op->SelectLastIndex()) {
        return false;
    }

    return input_type == core::dtype::kFloat32 || input_type == core::dtype::kFloat16 ||
           input_type == core::dtype::kInt8;
}

void SpineArgMaxMinImpl::operator()(SpineComputeContext *       context,
                                    SpineOperatorPackedTensor * input_tensors,
                                    int64_t                     input_tensor_size,
                                    SpineOperatorPackedTensor * output_tensors,
                                    int64_t                     output_tensor_size,
                                    void *                      prologue_args,
                                    void *                      epilogue_args) {
    const int64_t ith              = context->tid;
    const int64_t nth              = context->tnum;
    const int64_t outer_per_thread = ::spacemit::utils::ceil_divide<int64_t>(outer_size, nth);
    const int64_t outer_begin      = ith * outer_per_thread;
    const int64_t current_outer = std::max<int64_t>(0, std::min<int64_t>(outer_per_thread, outer_size - outer_begin));
    const int64_t input_outer_stride  = axis_size * inner_size;
    const int64_t output_outer_stride = inner_size;

    if (current_outer == 0) {
        return;
    }

    auto * input = static_cast<const uint8_t *>(input_tensors[0].tensor->GetBufferRaw()) +
                   outer_begin * input_outer_stride * input_element_size;
    auto * output = output_tensors[0].tensor->GetBuffer<int64_t>() + outer_begin * output_outer_stride;

    const int64_t input_axis_stride = inner_size * input_element_size;

    for (int64_t outer = 0; outer < current_outer; ++outer) {
        const int64_t input_outer_offset  = outer * axis_size * inner_size;
        const int64_t output_outer_offset = outer * inner_size;
        for (int64_t inner = 0; inner < inner_size; ++inner) {
            kernel_function(const_cast<uint8_t *>(input), (input_outer_offset + inner) * input_element_size,
                            input_axis_stride, output,
                            (output_outer_offset + inner) * static_cast<int64_t>(sizeof(int64_t)), sizeof(int64_t),
                            axis_size);
        }
    }
}

}  // namespace spacemit::operators
