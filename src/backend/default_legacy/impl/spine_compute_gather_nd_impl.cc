// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/impl/spine_compute_gather_nd_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_gather_nd.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

void SpineGatherNDImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto * output          = operator_impl->GetOutputTensor(0).tensor;
    input_output_byte_size = ::spacemit::core::SpineDTypeToBytes(output->tensor_info.data_type);

    auto * gather_nd_op = static_cast<SpineGatherNDOperator *>(operator_impl);
    batch_dims          = gather_nd_op->BatchDims();
    indices_last_dim    = gather_nd_op->IndicesLastDim();

    gather_dims.resize(indices_last_dim, 0);
    gather_elem_strides.resize(indices_last_dim, 0);
}

void SpineGatherNDImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto *       data_tensor    = operator_impl->GetInputTensor(0).tensor;
    auto *       indices_tensor = operator_impl->GetInputTensor(1).tensor;
    const auto & indices_shape  = indices_tensor->tensor_info.shape;

    output_outer_size = ::spacemit::core::ShapeSize(operator_impl->GetOutputTensor(0).tensor->tensor_info.shape);

    data_shape = data_tensor->tensor_info.shape;

    slice_size = 1;
    for (int64_t i = batch_dims + indices_last_dim; i < static_cast<int64_t>(data_shape.size()); ++i) {
        slice_size *= data_shape[i];
    }

    batch_elem_stride = 1;
    for (int64_t i = batch_dims; i < static_cast<int64_t>(data_shape.size()); ++i) {
        batch_elem_stride *= data_shape[i];
    }

    batch_count = 1;
    for (int64_t i = 0; i < batch_dims; ++i) {
        batch_count *= data_shape[i];
    }

    slices_per_batch = 1;
    for (int64_t i = batch_dims; i + 1 < static_cast<int64_t>(indices_shape.size()); ++i) {
        slices_per_batch *= indices_shape[i];
    }

    int64_t running_elem_stride = slice_size;
    for (int64_t axis = indices_last_dim - 1; axis >= 0; --axis) {
        gather_dims[axis]         = data_shape[batch_dims + axis];
        gather_elem_strides[axis] = running_elem_stride;
        running_elem_stride *= data_shape[batch_dims + axis];
    }
}

bool SpineGatherNDImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    return true;
}

void SpineGatherNDImpl::operator()(SpineComputeContext *       context,
                                   SpineOperatorPackedTensor * input_tensors,
                                   int64_t                     input_tensor_size,
                                   SpineOperatorPackedTensor * output_tensors,
                                   int64_t                     output_tensor_size,
                                   void *                      prologue_args,
                                   void *                      epilogue_args) {
    auto ith = context->tid;
    auto nth = context->tnum;

    auto * input_ptr   = input_tensors[0].tensor->GetBuffer<int8_t>();
    auto * indices_ptr = input_tensors[1].tensor->GetBuffer<int64_t>();
    auto * output_ptr  = output_tensors[0].tensor->GetBuffer<int8_t>();

    std::array<int64_t, 2> parallel_loop_range{ batch_count, slices_per_batch };
    schedule::ParallelScheduleForRange<2>(
        ith, nth, parallel_loop_range,
        [&](std::array<std::tuple<int64_t, int64_t>, 2> & range_index_curr, void *) {
            const int64_t batch_start = std::get<0>(range_index_curr[0]);
            const int64_t batch_end   = std::get<1>(range_index_curr[0]);
            const int64_t slice_start = std::get<0>(range_index_curr[1]);
            const int64_t slice_end   = std::get<1>(range_index_curr[1]);

            for (int64_t batch_index = batch_start; batch_index < batch_end; ++batch_index) {
                for (int64_t index_in_batch = slice_start; index_in_batch < slice_end; ++index_in_batch) {
                    const int64_t slice_idx      = batch_index * slices_per_batch + index_in_batch;
                    const int64_t output_offset  = slice_idx * slice_size * input_output_byte_size;
                    const int64_t indices_offset = slice_idx * indices_last_dim;

                    int64_t input_elem_offset = batch_index * batch_elem_stride;
                    for (int64_t axis = 0; axis < indices_last_dim; ++axis) {
                        int64_t index_value = indices_ptr[indices_offset + axis];
                        if (index_value < 0) {
                            index_value += gather_dims[axis];
                        }
                        SPINE_EXPECT(index_value >= 0 && index_value < gather_dims[axis],
                                     "GatherND index {} out of range for axis {} with dim {}", index_value, axis,
                                     gather_dims[axis]);
                        input_elem_offset += index_value * gather_elem_strides[axis];
                    }

                    const int64_t input_offset = input_elem_offset * input_output_byte_size;
                    spe_memcpy(output_ptr + output_offset, input_ptr + input_offset,
                               slice_size * input_output_byte_size);
                }
            }
        },
        nullptr);
}

}  // namespace spacemit::operators
