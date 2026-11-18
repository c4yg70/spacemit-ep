// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_compute_window_partition_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

void SpineWindowPartitionImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                        SpineOperator *                   operator_impl) {
    auto & input_tensor  = operator_impl->GetInputTensor(0);
    auto & output_tensor = operator_impl->GetOutputTensor(0);

    input_shape_  = input_tensor.tensor->tensor_info.shape;
    output_shape_ = output_tensor.tensor->tensor_info.shape;
    numel_        = output_tensor.tensor->tensor_info.numel;
    element_size_ = ::spacemit::core::SpineDTypeToBytes(input_tensor.tensor->tensor_info.data_type);

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    switch (element_size_) {
        case 1:
            memcpy2d_fn_ = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint8_t));
            break;
        case 2:
            memcpy2d_fn_ = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint16_t));
            break;
        case 4:
            memcpy2d_fn_ = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint32_t));
            break;
        case 8:
            memcpy2d_fn_ = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint64_t));
            break;
        default:
            memcpy2d_fn_ = nullptr;
            break;
    }
    SPINE_EXPECT(memcpy2d_fn_ != nullptr,
                 "WindowPartition requires spe_memcpy2d, but kernel is unavailable for element_size={}", element_size_);
}

void SpineWindowPartitionImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                          SpineOperator *                   operator_impl) {
    UNUSED_PARAMETER(subgraph_executor);
    auto & input_tensor  = operator_impl->GetInputTensor(0);
    auto & output_tensor = operator_impl->GetOutputTensor(0);

    input_shape_  = input_tensor.tensor->tensor_info.shape;
    output_shape_ = output_tensor.tensor->tensor_info.shape;
    numel_        = output_tensor.tensor->tensor_info.numel;
    element_size_ = ::spacemit::core::SpineDTypeToBytes(input_tensor.tensor->tensor_info.data_type);
    SPINE_EXPECT(input_shape_.size() == 4, "WindowPartition expects input rank 4, got {}", input_shape_.size());
}

bool SpineWindowPartitionImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                       SpineOperator *                   operator_impl) {
    UNUSED_PARAMETER(subgraph_executor);
    auto & input_tensor  = operator_impl->GetInputTensor(0);
    auto & output_tensor = operator_impl->GetOutputTensor(0);
    auto   input_type    = input_tensor.tensor->tensor_info.data_type;
    auto   output_type   = output_tensor.tensor->tensor_info.data_type;
    return input_type == output_type && (output_type == SpineDType::kFloat32 || output_type == SpineDType::kFloat16) &&
           input_tensor.tensor->tensor_info.shape.size() == 4 && window_size_ > 0 &&
           input_tensor.tensor->tensor_info.shape[1] % window_size_ == 0 &&
           input_tensor.tensor->tensor_info.shape[2] % window_size_ == 0;
}

void SpineWindowPartitionImpl::operator()(SpineComputeContext *       context,
                                          SpineOperatorPackedTensor * input_tensors,
                                          int64_t                     input_tensor_size,
                                          SpineOperatorPackedTensor * output_tensors,
                                          int64_t                     output_tensor_size,
                                          void *                      prologue_args,
                                          void *                      epilogue_args) {
    UNUSED_PARAMETER(input_tensor_size);
    UNUSED_PARAMETER(output_tensor_size);
    UNUSED_PARAMETER(prologue_args);
    UNUSED_PARAMETER(epilogue_args);

    auto * input  = reinterpret_cast<uint8_t *>(input_tensors[0].tensor->GetBufferRaw());
    auto * output = reinterpret_cast<uint8_t *>(output_tensors[0].tensor->GetBufferRaw());

    if (numel_ == 0) {
        return;
    }

    const auto ith = context->tid;
    const auto nth = context->tnum;

    const int64_t batch             = input_shape_.at(0);
    const int64_t height            = input_shape_.at(1);
    const int64_t width             = input_shape_.at(2);
    const int64_t channels          = input_shape_.at(3);
    const int64_t window            = window_size_;
    const int64_t height_tiles      = height / window;
    const int64_t width_tiles       = width / window;
    const int64_t windows_per_batch = height_tiles * width_tiles;
    const int64_t total_windows     = batch * windows_per_batch;
    const int64_t elems_per_window  = window * window * channels;

    schedule::ParallelScheduleForRange<1>(
        ith, nth, { total_windows },
        [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_cur, void *) {
            const int64_t window_begin = std::get<0>(range_index_cur[0]);
            const int64_t window_end   = std::get<1>(range_index_cur[0]);
            if (window_begin >= window_end) {
                return;
            }
            const int64_t row_width_elems = window * channels;
            SPINE_KERNEL_DEBUG_PROFILE(
                for (int64_t window_index = window_begin; window_index < window_end; ++window_index) {
                    const int64_t batch_index        = window_index / windows_per_batch;
                    const int64_t window_in_batch    = window_index % windows_per_batch;
                    const int64_t tile_h             = window_in_batch / width_tiles;
                    const int64_t tile_w             = window_in_batch % width_tiles;
                    auto *        output_window_base = output + window_index * elems_per_window * element_size_;

                    const int64_t src_h0 = tile_h * window;
                    const int64_t src_w0 = tile_w * window;
                    const int64_t src_offset =
                        ((batch_index * height + src_h0) * width + src_w0) * channels * element_size_;
                    const int64_t src_row_stride = width * channels * element_size_;
                    const int64_t dst_row_stride = window * channels * element_size_;

                    // The shared spe_memcpy2d ABI requires a non-const source pointer; the kernel only reads input.
                    memcpy2d_fn_(input, src_offset, src_row_stride, output_window_base, 0, dst_row_stride, window,
                                 row_width_elems);
                },
                "window_partition_copy", context, context->tid, { "row_width_elems", std::to_string(row_width_elems) });
        },
        nullptr);
}

}  // namespace spacemit::operators
