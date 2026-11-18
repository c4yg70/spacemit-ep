// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/impl/spine_compute_scatternd_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

namespace {
static SpineDims ComputeContiguousStrides(const SpineDims & shape) {
    SpineDims strides(shape.size(), 1);
    int64_t   acc = 1;
    for (int64_t i = static_cast<int64_t>(shape.size()) - 1; i >= 0; --i) {
        strides[i] = acc;
        acc *= shape[i];
    }
    return strides;
}

}  // namespace

void SpineScatterNDImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto * data_tensor = operator_impl->GetInputTensor(0).tensor;
    data_type_size     = ::spacemit::core::SpineDTypeToBytes(data_tensor->tensor_info.data_type);
    // update output type is same as data type.
    // indices type is fixed to int64_t.
}

void SpineScatterNDImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                    SpineOperator *                   operator_impl) {
    (void) subgraph_executor;
    auto * data_tensor    = operator_impl->GetInputTensor(0).tensor;
    auto * indices_tensor = operator_impl->GetInputTensor(1).tensor;
    auto * updates_tensor = operator_impl->GetInputTensor(2).tensor;

    data_shape                 = data_tensor->tensor_info.shape;
    const auto & indices_shape = indices_tensor->tensor_info.shape;
    const auto & updates_shape = updates_tensor->tensor_info.shape;
    data_elem_size             = ::spacemit::core::ShapeSize(data_shape);
    data_strides               = ComputeContiguousStrides(data_shape);

    int64_t data_rank    = static_cast<int64_t>(data_shape.size());
    int64_t indices_rank = static_cast<int64_t>(indices_shape.size());
    int64_t updates_rank = static_cast<int64_t>(updates_shape.size());

    num_updates = ::spacemit::core::ShapeSize(indices_shape.begin(), indices_shape.end() - 1);
    index_depth = static_cast<int64_t>(indices_shape.back());
    slice_size  = 1;
    for (int64_t i = index_depth; i < data_rank; ++i) {
        slice_size *= static_cast<int64_t>(data_shape[i]);
    }
}

bool SpineScatterNDImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    return true;
}

void SpineScatterNDImpl::operator()(SpineComputeContext *       context,
                                    SpineOperatorPackedTensor * input_tensors,
                                    int64_t                     input_tensor_size,
                                    SpineOperatorPackedTensor * output_tensors,
                                    int64_t                     output_tensor_size,
                                    void *                      prologue_args,
                                    void *                      epilogue_args) {
    auto ith = context->tid;
    auto nth = context->tnum;

    auto * data_out   = output_tensors[0].tensor->GetBuffer<int8_t>();
    auto * data_in    = input_tensors[0].tensor->GetBuffer<int8_t>();
    auto * updates_in = input_tensors[2].tensor->GetBuffer<int8_t>();
    auto * indices_in = input_tensors[1].tensor->GetBuffer<int64_t>();

    // Copy input To output
    schedule::ParallelScheduleForRange<1>(
        ith, nth, { data_elem_size },
        [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_cur, void *) {
            const int64_t start = std::get<0>(range_index_cur[0]);
            const int64_t end   = std::get<1>(range_index_cur[0]);
            if (start >= end) {
                return;
            }
            const int64_t offset    = start * data_type_size;
            const int64_t cur_bytes = (end - start) * data_type_size;
            spe_memcpy(data_out + offset, data_in + offset, cur_bytes);
        },
        nullptr);

    context->LocalBarrier();

    // Copy Per Index
    schedule::ParallelScheduleForRange<1>(
        ith, nth, { num_updates },
        [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_cur, void *) {
            const int64_t start = std::get<0>(range_index_cur[0]);
            const int64_t end   = std::get<1>(range_index_cur[0]);

            for (int64_t i = start; i < end; ++i) {
                int64_t data_elem_offset = 0;
                for (int64_t d = 0; d < index_depth; ++d) {
                    int64_t coord = indices_in[i * index_depth + d];
                    if (coord < 0) {
                        coord += static_cast<int64_t>(data_shape[d]);
                    }
                    SPINE_EXPECT(coord >= 0 && coord < static_cast<int64_t>(data_shape[d]),
                                 "ScatterND index {} out of range for axis {} with size {}", coord, d, data_shape[d]);
                    data_elem_offset += coord * static_cast<int64_t>(data_strides[d]);
                }

                const int64_t out_offset = data_elem_offset * data_type_size;
                const int64_t upd_offset = i * slice_size * data_type_size;
                spe_memcpy(data_out + out_offset, updates_in + upd_offset, slice_size * data_type_size);
            }
        },
        nullptr);
}

}  // namespace spacemit::operators
