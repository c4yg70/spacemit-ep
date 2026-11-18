// Copyright (c) 2025 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/impl/spine_compute_split_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_split.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

void SpineSplitImpl::operator()(SpineComputeContext *       context,
                                SpineOperatorPackedTensor * input_tensors,
                                int64_t                     input_tensor_size,
                                SpineOperatorPackedTensor * output_tensors,
                                int64_t                     output_tensor_size,
                                void *                      prologue_args,
                                void *                      epilogue_args) {
    auto ith = context->tid;
    auto nth = context->tnum;

    void * input_ptr   = input_tensors[0].tensor->GetBuffer<int8_t>();
    auto & input_shape = input_tensors[0].tensor->tensor_info.shape;
    auto   output_type = input_tensors[0].tensor->tensor_info.data_type;

    auto size_to_axis   = ::spacemit::core::ShapeSize(input_shape.begin(), input_shape.begin() + axis);
    auto size_axis      = input_shape[axis];
    auto size_from_axis = ::spacemit::core::ShapeSize(input_shape.begin() + axis + 1, input_shape.end());

    auto input_output_stride = input_output_byte_size * size_from_axis;

    std::vector<int8_t *>               output_ptrs(output_tensor_size);
    std::vector<std::array<int64_t, 2>> output_offset_sizes(output_tensor_size);
    int64_t                             i_channel_offset = 0;
    for (int64_t i = 0; i < output_tensor_size; ++i) {
        auto * o_tensor           = output_tensors[i].tensor;
        auto & o_shape            = o_tensor->tensor_info.shape;
        auto   o_channel          = o_shape[axis];
        output_ptrs[i]            = o_tensor->GetBuffer<int8_t>();
        output_offset_sizes[i][0] = i_channel_offset * input_output_stride;
        output_offset_sizes[i][1] = o_channel * input_output_stride;
        i_channel_offset += o_channel;
    }

    schedule::ParallelScheduleForRange<1>(
        ith, nth, { size_to_axis },
        [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_cur, void *) {
            auto b_start = std::get<0>(range_index_cur[0]);
            auto b_end   = std::get<1>(range_index_cur[0]);
            for (int64_t o_idx = 0; o_idx < output_tensor_size; ++o_idx) {
                int64_t src_offset = output_offset_sizes[o_idx][0] + b_start * size_axis * input_output_stride;
                int64_t dst_offset = b_start * output_offset_sizes[o_idx][1];
                memcpy2d_function(input_ptr, src_offset, size_axis * input_output_stride, output_ptrs[o_idx],
                                  dst_offset, output_offset_sizes[o_idx][1], b_end - b_start,
                                  output_offset_sizes[o_idx][1] / input_output_byte_size);
            }
        },
        nullptr);
}

void SpineSplitImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl_raw) {
    auto * operator_impl   = static_cast<SpineSplitOperator *>(operator_impl_raw);
    auto * input_tensor    = operator_impl->GetInputTensor(0).tensor;
    auto   output_type     = input_tensor->tensor_info.data_type;
    input_output_byte_size = ::spacemit::core::SpineDTypeToBytes(output_type);
    axis                   = operator_impl->Axis();
    if (axis < 0) {
        axis += input_tensor->tensor_info.shape.size();
    }

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    split_func_              = mlir::speir::spekernel::get_spe_split_function(core_info_u64, input_output_byte_size);
    switch (input_output_byte_size) {
        case 1:
            memcpy2d_function = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint8_t));
            break;
        case 2:
            memcpy2d_function = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint16_t));
            break;
        case 4:
            memcpy2d_function = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint32_t));
            break;
        case 8:
            memcpy2d_function = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint64_t));
            break;
        default:
            SPINE_THROW_EX("not support dtype for SpineSplitImpl");
    }
}

void SpineSplitImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    if (operator_impl->is_overlap()) {
        int64_t curr_dominator_offset = 0;
        for (size_t idx = 0; idx < operator_impl->OutputTensorCount(); ++idx) {
            auto & output_tensor = operator_impl->GetOutputTensor(idx);

            output_tensor.tensor->SetBufferOffset(curr_dominator_offset);
            const auto data_type   = output_tensor.tensor->tensor_info.data_type;
            size_t     byte_stride = ::spacemit::core::SpineDTypeToBytes(data_type);
            size_t     buffer_size = output_tensor.tensor->tensor_info.numel * byte_stride;
            curr_dominator_offset += buffer_size;
        }
    }
}

void SpineSplitOptImpl::operator()(SpineComputeContext *       context,
                                   SpineOperatorPackedTensor * input_tensors,
                                   int64_t                     input_tensor_size,
                                   SpineOperatorPackedTensor * output_tensors,
                                   int64_t                     output_tensor_size,
                                   void *                      prologue_args,
                                   void *                      epilogue_args) {
    auto ith = context->tid;
    auto nth = context->tnum;

    auto * input_ptr   = input_tensors[0].tensor->GetBuffer<int8_t>();
    auto & input_shape = input_tensors[0].tensor->tensor_info.shape;
    auto   output_type = input_tensors[0].tensor->tensor_info.data_type;

    auto size_to_axis   = ::spacemit::core::ShapeSize(input_shape.begin(), input_shape.begin() + axis);
    auto size_axis      = input_shape[axis];
    auto size_from_axis = ::spacemit::core::ShapeSize(input_shape.begin() + axis + 1, input_shape.end());

    auto cp_count            = size_to_axis * output_tensor_size;
    auto input_output_stride = input_output_byte_size * size_from_axis;

    std::vector<int8_t *> output_ptrs(output_tensor_size);
    for (int64_t i = 0; i < output_tensor_size; ++i) {
        output_ptrs[i] = output_tensors[i].tensor->GetBuffer<int8_t>();
    }

    std::array<int64_t, 2> input_stride;
    input_stride[1] = input_output_stride;
    input_stride[0] = input_stride[1] * size_axis;

    std::array<int64_t, 2> output_stride;
    output_stride[1] = input_output_stride;
    output_stride[0] = output_stride[1] * size_axis / 2;

    schedule::ParallelScheduleForRange<1>(
        ith, nth, { size_to_axis },
        [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_cur, void *) {
            auto                m_start        = std::get<0>(range_index_cur[0]);
            auto                m_end          = std::get<1>(range_index_cur[0]);
            auto *              tile_input_ptr = input_ptr + m_start * input_stride[0];
            std::vector<void *> tile_output_ptrs(output_tensor_size);
            for (int64_t i = 0; i < output_tensor_size; ++i) {
                tile_output_ptrs[i] = output_ptrs[i] + m_start * output_stride[0];
            }
            std::array<int64_t, 2> tile_shape{ m_end - m_start, size_axis };
            SPINE_KERNEL_DEBUG_PROFILE(split_func_(tile_input_ptr, 0, input_stride, tile_output_ptrs.data(),
                                                   output_stride, nullptr, 1, output_tensor_size, tile_shape),
                                       "split_kernel", context, context->tid, { "M", std::to_string(m_end - m_start) },
                                       { "N", std::to_string(size_axis) });
        },
        nullptr);
}

bool SpineSplitOptImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    if (subgraph_executor.GetCoreArchID() != SpineCoreArchID::CoreArchA100) {
        return false;
    }

    auto output_type      = operator_impl->GetOutputTensor(0).tensor->tensor_info.data_type;
    auto output_byte_size = ::spacemit::core::SpineDTypeToBytes(output_type);
    if (output_byte_size != 1) {
        return false;
    }

    auto * split_operator = static_cast<SpineSplitOperator *>(operator_impl);
    auto & input_dims     = split_operator->GetInputTensor(0).tensor->tensor_info.shape;
    auto   axis           = split_operator->Axis();
    auto   format_axis    = axis < 0 ? axis + input_dims.size() : axis;
    bool   is_last_axis   = format_axis + 1 == input_dims.size();
    if (!is_last_axis) {
        return false;
    }
    bool is_dim_good = input_dims[format_axis] == 32 || input_dims[format_axis] == 64;
    if (!is_dim_good) {
        return false;
    }
    // check if split evenly
    for (size_t idx = 0; idx < split_operator->OutputTensorCount(); ++idx) {
        auto & output_dims = split_operator->GetOutputTensor(idx).tensor->tensor_info.shape;
        if (output_dims[format_axis] * 2 != input_dims[format_axis]) {
            return false;
        }
    }
    return true;
}

}  // namespace spacemit::operators
