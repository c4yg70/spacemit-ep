// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/impl/spine_compute_gather_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_gather.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

void SpineGatherImpl::operator()(SpineComputeContext *       context,
                                 SpineOperatorPackedTensor * input_tensors,
                                 int64_t                     input_tensor_size,
                                 SpineOperatorPackedTensor * output_tensors,
                                 int64_t                     output_tensor_size,
                                 void *                      prologue_args,
                                 void *                      epilogue_args) {
    auto   ith           = context->tid;
    auto   nth           = context->tnum;
    auto * input_tensor  = input_tensors[0].tensor;
    auto * input_indices = input_tensors[1].tensor;
    auto * output_tensor = output_tensors[0].tensor;

    auto * input_data_raw  = input_tensor->GetBuffer<int8_t>();
    auto * output_data_raw = output_tensor->GetBuffer<int8_t>();
    auto * indices_data    = input_indices->GetBuffer<int64_t>();
    auto   numel           = input_indices->tensor_info.numel;

    auto size_to_axis   = format_input_dims[0];
    auto size_axis      = format_input_dims[1];
    auto size_from_axis = format_input_dims[2];
    auto input_stride0  = format_input_strides[0];
    auto input_stride1  = format_input_strides[1];
    auto input_stride2  = format_input_strides[2];
    auto output_stride0 = format_output_strides[0];
    auto output_stride1 = format_output_strides[1];
    auto output_stride2 = format_output_strides[2];

    std::array<int64_t, 2> parallel_loop_range{ size_to_axis, size_from_axis };
    schedule::ParallelScheduleForRange<2>(
        ith, nth, parallel_loop_range,
        [&](std::array<std::tuple<int64_t, int64_t>, 2> & range_index_cur, void *) {
            const int64_t outer_start = std::get<0>(range_index_cur[0]);
            const int64_t outer_end   = std::get<1>(range_index_cur[0]);
            const int64_t inner_start = std::get<0>(range_index_cur[1]);
            const int64_t inner_end   = std::get<1>(range_index_cur[1]);
            const int64_t inner_size  = inner_end - inner_start;

            if (inner_size <= 0) {
                return;
            }

            const int64_t copy_bytes = inner_size * input_output_byte_size;

            for (int64_t i = outer_start; i < outer_end; ++i) {
                for (int64_t j = 0; j < numel; j++) {
                    int64_t index = indices_data[j];
                    if (index < 0) {
                        index += size_axis;
                    }
                    int64_t src_offset = i * input_stride0 + index * input_stride1 + inner_start * input_stride2;
                    int64_t dst_offset = i * output_stride0 + j * output_stride1 + inner_start * output_stride2;

                    spe_memcpy(output_data_raw + dst_offset, input_data_raw + src_offset, copy_bytes);
                }
            }
        },
        nullptr);
}

void SpineGatherImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto * input_memory    = operator_impl->GetInputTensor(0).tensor;
    auto & input_shape     = input_memory->tensor_info.shape;
    auto   input_type      = input_memory->tensor_info.data_type;
    input_output_byte_size = ::spacemit::core::SpineDTypeToBytes(input_type);

    auto * gather_op = static_cast<SpineGatherOperator *>(operator_impl);
    format_axis      = gather_op->Axis();
    format_axis      = format_axis < 0 ? input_shape.size() + format_axis : format_axis;
}

void SpineGatherImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto & input_shape = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
    auto   numel       = operator_impl->GetInputTensor(1).tensor->tensor_info.numel;

    format_input_dims[0] = ::spacemit::core::ShapeSize(input_shape.begin(), input_shape.begin() + format_axis);
    format_input_dims[1] = input_shape[format_axis];
    format_input_dims[2] = ::spacemit::core::ShapeSize(input_shape.begin() + format_axis + 1, input_shape.end());

    format_input_strides[2] = input_output_byte_size;
    format_input_strides[1] = format_input_dims[2] * format_input_strides[2];
    format_input_strides[0] = format_input_dims[1] * format_input_strides[1];

    format_output_strides[2] = input_output_byte_size;
    format_output_strides[1] = format_input_dims[2] * format_output_strides[2];
    format_output_strides[0] = numel * format_output_strides[1];
}

bool SpineGatherImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    return true;
}

}  // namespace spacemit::operators
