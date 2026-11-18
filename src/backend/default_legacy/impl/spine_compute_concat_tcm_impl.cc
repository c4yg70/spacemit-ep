// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/impl/spine_compute_concat_tcm_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "core/memory.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

namespace {
template <QuantMode quant_mode_v>
void ConcatLastAxisViaTCM(SpineConcatTCMImpl<quant_mode_v> * dispatch,
                          SpineComputeContext *              context,
                          std::vector<void *> &              inputs,
                          void *                             output,
                          int64_t                            outer_start,
                          int64_t                            outer_end) {
    auto   ith            = context->tid;
    void * tcm_buffer_raw = context->GetTCMBuffer(ith);
    if (tcm_buffer_raw == nullptr) {
        return;
    }

    auto *                              tcm_buffer    = reinterpret_cast<uint8_t *>(tcm_buffer_raw);
    const int64_t                       dst_row_bytes = dispatch->output_strides[0];
    const int64_t                       tcm_capacity  = static_cast<int64_t>(context->GetSharedMemSize());
    const int64_t                       rows_per_tile = std::max<int64_t>(1, tcm_capacity / (2 * dst_row_bytes));
    std::vector<void *>                 staged_input_ptrs(dispatch->input_dims.size(), tcm_buffer);
    std::vector<int64_t>                staged_input_offsets(dispatch->input_dims.size(), 0);
    std::vector<std::array<int64_t, 2>> staged_input_strides(dispatch->input_dims.size());
    std::vector<int64_t>                concat_sizes(dispatch->input_dims.size(), 0);
    std::array<int64_t, 2>              output_stride{ dst_row_bytes, dispatch->output_strides[2] };
    std::array<int64_t, 2>              output_shape{ 0, dispatch->output_dims[1] };

    for (int64_t outer_idx = outer_start; outer_idx < outer_end; outer_idx += rows_per_tile) {
        const int64_t cur_rows         = std::min<int64_t>(rows_per_tile, outer_end - outer_idx);
        const int64_t tile_stage_bytes = cur_rows * dst_row_bytes;
        const int64_t tile_copy_bytes  = cur_rows * dst_row_bytes;
        if (tile_stage_bytes + tile_copy_bytes > tcm_capacity) {
            return;
        }
        int64_t input_stage_offset_bytes = 0;
        output_shape[0]                  = cur_rows;

        // ddr->tcm: each input tile is staged into its own contiguous TCM segment first.
        SPINE_KERNEL_DEBUG_PROFILE(
            for (size_t i = 0; i < dispatch->input_dims.size(); ++i) {
                auto & cur_input_stride = dispatch->input_strides[i];

                const int64_t src_row_bytes      = cur_input_stride[0];
                const int64_t input_stage_bytes  = cur_rows * src_row_bytes;
                const int64_t src_offset         = outer_idx * src_row_bytes;
                const int64_t input_stage_offset = input_stage_offset_bytes;

                staged_input_offsets[i]    = input_stage_offset;
                staged_input_strides[i][0] = src_row_bytes;
                staged_input_strides[i][1] = dispatch->input_strides[i][2];
                concat_sizes[i]            = dispatch->input_dims[i][1];
                if constexpr (quant_mode_v == QuantMode::QDQRequant) {
                    dispatch->memcpy_quantize_kernel_function(
                        inputs[i], src_offset, src_row_bytes, tcm_buffer, input_stage_offset, src_row_bytes,
                        dispatch->input_scales[i], dispatch->input_zero_points[i], dispatch->output_scale,
                        dispatch->output_zero_point, input_stage_bytes);
                } else {
                    spe_memcpy(reinterpret_cast<uint8_t *>(tcm_buffer) + input_stage_offset,
                               reinterpret_cast<uint8_t *>(inputs[i]) + src_offset, input_stage_bytes);
                }

                input_stage_offset_bytes += input_stage_bytes;
            },
            "concat-ddr-tcm", context, context->tid);

        // tcm->tcm: concat/quantize is performed inside TCM only in this section.
        const int64_t concat_output_offset = tile_stage_bytes;
        SPINE_KERNEL_DEBUG_PROFILE(
            dispatch->tcm_concat_function_(staged_input_ptrs.data(), staged_input_offsets.data(),
                                           staged_input_strides.data(), tcm_buffer, concat_output_offset, output_stride,
                                           dispatch->input_dims.size(), concat_sizes.data(), output_shape),
            "concat-tcm-tcm", context, context->tid, { "rows", std::to_string(output_shape[0]) });
        // tcm->ddr
        const int64_t output_offset = outer_idx * dispatch->output_strides[0];
        SPINE_KERNEL_DEBUG_PROFILE(spe_memcpy(reinterpret_cast<uint8_t *>(output) + output_offset,
                                              tcm_buffer + concat_output_offset, tile_copy_bytes),
                                   "concat-tcm-ddr", context, context->tid);
    }
}
}  // namespace

template <QuantMode quant_mode_v>
void SpineConcatTCMImpl<quant_mode_v>::operator()(SpineComputeContext *       context,
                                                  SpineOperatorPackedTensor * input_tensors,
                                                  int64_t                     input_tensor_size,
                                                  SpineOperatorPackedTensor * output_tensors,
                                                  int64_t                     output_tensor_size,
                                                  void *                      prologue_args,
                                                  void *                      epilogue_args) {
    auto                     ith                 = context->tid;
    auto                     nth                 = context->tnum;
    std::array<int64_t, 1>   parallel_loop_range = { this->output_dims[0] };
    std::array<ptrdiff_t, 1> loop_nth            = { nth };
    std::vector<void *>      input_tensor_ptrs(input_tensor_size, nullptr);

    if (context->GetTCMBuffer(ith) == nullptr) {
        return;
    }

    for (int64_t i = 0; i < input_tensor_size; ++i) {
        input_tensor_ptrs[i] = input_tensors[i].tensor->GetBufferRaw();
    }

    schedule::ParallelScheduleForRange<1>(
        ith, loop_nth, parallel_loop_range,
        [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_cur, void *) {
            const auto outer_start = std::get<0>(range_index_cur[0]);
            const auto outer_end   = std::get<1>(range_index_cur[0]);
            if (outer_start >= outer_end) {
                return;
            }

            ConcatLastAxisViaTCM(this, context, input_tensor_ptrs, output_tensors[0].tensor->GetBufferRaw(),
                                 outer_start, outer_end);
        },
        nullptr);
}

template <QuantMode quant_mode_v>
void SpineConcatTCMImpl<quant_mode_v>::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                SpineOperator *                   operator_impl) {
    Base::Dispatch(subgraph_executor, operator_impl);

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    if constexpr (quant_mode_v == QuantMode::QDQRequant) {
        switch (operator_impl->GetOutputTensor(0).tensor->tensor_info.data_type) {
            case SpineDType::kInt8:
                memcpy_quantize_kernel_function =
                    mlir::speir::spekernel::get_spe_memcpy_quantize_function(core_info_u64, typeid(int8_t));
                tcm_concat_function_ =
                    mlir::speir::spekernel::get_spe_concat_function(core_info_u64, this->input_output_byte_size);
                break;
            default:
                SPINE_THROW_EX("not support dtype for SpineConcatTCMImpl");
        }
    } else if constexpr (quant_mode_v == QuantMode::Normal) {
        tcm_concat_function_ =
            mlir::speir::spekernel::get_spe_concat_function(core_info_u64, this->input_output_byte_size);
    }
}

template <QuantMode quant_mode_v>
bool SpineConcatTCMImpl<quant_mode_v>::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                               SpineOperator *                   operator_impl) {
    if constexpr (quant_mode_v == QuantMode::DQOnly) {
        return false;
    }
    if (subgraph_executor.GetCoreArchID() != SpineCoreArchID::CoreArchA100) {
        return false;
    }

    auto *  concat_operator = static_cast<SpineConcatOperator *>(operator_impl);
    auto &  output_shape    = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;
    int64_t axis            = concat_operator->Axis();
    if (axis < 0) {
        axis += output_shape.size();
    }
    if (axis != static_cast<int64_t>(output_shape.size()) - 1) {
        return false;
    }

    const int64_t output_byte_size =
        ::spacemit::core::SpineDTypeToBytes(operator_impl->GetOutputTensor(0).tensor->tensor_info.data_type);
    if (output_byte_size != 1) {
        return false;
    }
    const int64_t     inner_size     = 1;
    const int64_t     axis_size      = output_shape[axis];
    const int64_t     dst_row_bytes  = axis_size * inner_size * output_byte_size;
    const int64_t     tcm_capacity   = static_cast<int64_t>(subgraph_executor.GetSharedMemSize());
    const int64_t     required_bytes = 2 * dst_row_bytes;
    constexpr int64_t small_k_thresh = 256;
    return dst_row_bytes < small_k_thresh && required_bytes > 0 && required_bytes <= tcm_capacity;
}

template struct ::spacemit::operators::SpineConcatTCMImpl<QuantMode::Normal>;
template struct ::spacemit::operators::SpineConcatTCMImpl<QuantMode::QDQRequant>;

}  // namespace spacemit::operators
