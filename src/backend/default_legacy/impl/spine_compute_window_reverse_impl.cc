// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_compute_window_reverse_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_window_reverse.h"
#include "backend/default_legacy/spine_window_shape_utils.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

void SpineWindowReverseImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                      SpineOperator *                   operator_impl) {
    auto & input_tensor  = operator_impl->GetInputTensor(0);
    auto & output_tensor = operator_impl->GetOutputTensor(0);

    input_shape_            = input_tensor.tensor->tensor_info.shape;
    output_shape_           = output_tensor.tensor->tensor_info.shape;
    numel_                  = output_tensor.tensor->tensor_info.numel;
    element_size_           = ::spacemit::core::SpineDTypeToBytes(input_tensor.tensor->tensor_info.data_type);
    auto * reverse_op       = static_cast<SpineWindowReverseOperator *>(operator_impl);
    shape_before_transpose_ = MaterializeWindowShape(input_shape_, reverse_op->GetShapeBeforeTranspose());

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
                 "WindowReverse requires spe_memcpy2d, but kernel is unavailable for element_size={}", element_size_);
}

void SpineWindowReverseImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                        SpineOperator *                   operator_impl) {
    UNUSED_PARAMETER(subgraph_executor);
    auto & input_tensor  = operator_impl->GetInputTensor(0);
    auto & output_tensor = operator_impl->GetOutputTensor(0);

    input_shape_            = input_tensor.tensor->tensor_info.shape;
    output_shape_           = output_tensor.tensor->tensor_info.shape;
    numel_                  = output_tensor.tensor->tensor_info.numel;
    element_size_           = ::spacemit::core::SpineDTypeToBytes(input_tensor.tensor->tensor_info.data_type);
    auto * reverse_op       = static_cast<SpineWindowReverseOperator *>(operator_impl);
    shape_before_transpose_ = MaterializeWindowShape(input_shape_, reverse_op->GetShapeBeforeTranspose());
    SPINE_EXPECT(output_shape_.size() == 3, "WindowReverse expects output rank 3, got {}", output_shape_.size());
    SPINE_EXPECT(shape_before_transpose_.size() == 6, "WindowReverse shape_before_transpose must be rank 6");

    const int64_t batch        = output_shape_.at(0);
    const int64_t hw           = output_shape_.at(1);
    const int64_t channels     = output_shape_.at(2);
    const int64_t window       = window_size_;
    const int64_t height_tiles = shape_before_transpose_.at(1);
    const int64_t width_tiles  = shape_before_transpose_.at(2);
    const int64_t height       = height_tiles * window;
    const int64_t width        = width_tiles * window;
    SPINE_EXPECT(hw == height * width, "WindowReverse output hw {} does not match height*width {}", hw, height * width);
    SPINE_EXPECT(shape_before_transpose_.at(0) == batch,
                 "WindowReverse shape_before_transpose batch {} does not match output batch {}",
                 shape_before_transpose_.at(0), batch);
    SPINE_EXPECT(shape_before_transpose_.at(3) == window && shape_before_transpose_.at(4) == window,
                 "WindowReverse shape_before_transpose window dims do not match window_size {}", window);
    SPINE_EXPECT(shape_before_transpose_.at(5) == channels,
                 "WindowReverse shape_before_transpose channels {} do not match output channels {}",
                 shape_before_transpose_.at(5), channels);
}

bool SpineWindowReverseImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                     SpineOperator *                   operator_impl) {
    UNUSED_PARAMETER(subgraph_executor);
    auto input_type  = operator_impl->GetInputTensor(0).tensor->tensor_info.data_type;
    auto output_type = operator_impl->GetOutputTensor(0).tensor->tensor_info.data_type;
    return input_type == output_type && (output_type == SpineDType::kFloat32 || output_type == SpineDType::kFloat16);
}

void SpineWindowReverseImpl::operator()(SpineComputeContext *       context,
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

    const int64_t batch             = output_shape_.at(0);
    const int64_t hw                = output_shape_.at(1);
    const int64_t channels          = output_shape_.at(2);
    const int64_t window            = window_size_;
    const int64_t height_tiles      = shape_before_transpose_.at(1);
    const int64_t width_tiles       = shape_before_transpose_.at(2);
    const int64_t height            = height_tiles * window;
    const int64_t width             = width_tiles * window;
    const int64_t windows_per_batch = height_tiles * width_tiles;
    const int64_t elems_per_window  = window * window * channels;

    schedule::ParallelScheduleForRange<1>(
        ith, nth, { batch },
        [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_cur, void *) {
            const int64_t batch_begin = std::get<0>(range_index_cur[0]);
            const int64_t batch_end   = std::get<1>(range_index_cur[0]);
            if (batch_begin >= batch_end) {
                return;
            }
            const int64_t row_width_elems = window * channels;
            SPINE_KERNEL_DEBUG_PROFILE(
                for (int64_t batch_index = batch_begin; batch_index < batch_end; ++batch_index) {
                    auto * output_batch_base = output + batch_index * hw * channels * element_size_;
                    for (int64_t tile_h = 0; tile_h < height_tiles; ++tile_h) {
                        for (int64_t tile_w = 0; tile_w < width_tiles; ++tile_w) {
                            const int64_t window_in_batch   = tile_h * width_tiles + tile_w;
                            const int64_t window_index      = batch_index * windows_per_batch + window_in_batch;
                            auto *        input_window_base = input + window_index * elems_per_window * element_size_;

                            const int64_t dst_h0         = tile_h * window;
                            const int64_t dst_w0         = tile_w * window;
                            const int64_t dst_offset     = (dst_h0 * width + dst_w0) * channels * element_size_;
                            const int64_t dst_row_stride = width * channels * element_size_;
                            const int64_t src_row_stride = window * channels * element_size_;

                            // The shared spe_memcpy2d ABI requires a non-const source pointer; the kernel only reads input.
                            memcpy2d_fn_(input_window_base, 0, src_row_stride, output_batch_base, dst_offset,
                                         dst_row_stride, window, row_width_elems);
                        }
                    }
                },
                "window_reverse_copy", context, context->tid, { "row_width_elems", std::to_string(row_width_elems) });
        },
        nullptr);
}

}  // namespace spacemit::operators
