// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "utils/utils.h"

namespace spacemit::operators {

struct SpineComputeContext;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

template <typename dispatch_cls, bool with_kernel>
void ComputeWindow1DNWC(SpineComputeContext *       context,
                        SpineComputeDispatch *      dispatch_raw,
                        SpineOperatorPackedTensor * a_tensor_pkg,
                        SpineOperatorPackedTensor * b_tensor_pkg,
                        SpineOperatorPackedTensor * c_tensor_pkg,
                        SpineDims &                 a_shape,
                        SpineDims &                 b_shape,
                        SpineDims &                 c_shape,
                        SpineDims &                 kernel_shape,
                        SpineDims &                 strides,
                        SpineDims &                 pads,
                        SpineDims &                 dilations,
                        int64_t                     groups,
                        void *                      epilogue) {
    auto * dispatch = static_cast<dispatch_cls *>(dispatch_raw);

    void * a_data        = a_tensor_pkg->tensor->GetBufferRaw();
    void * packed_b_data = with_kernel ? b_tensor_pkg->tensor->GetPackedBufferRaw() : nullptr;
    void * c_data        = c_tensor_pkg->tensor->GetBufferRaw();

    auto ith = context->tid;
    auto nth = context->tnum;

#if defined(__riscv)
    void * tcm_buffer = context->GetTCMBuffer(ith);
#else
    void * tcm_buffer = nullptr;
#endif
    int64_t min_tls_size = groups * sizeof(int32_t) * 16;
    ::spacemit::core::SpineThreadedBufAlloc(min_tls_size);

    int8_t * packed_b_buffer = nullptr;
    if constexpr (with_kernel) {
        packed_b_buffer = tcm_buffer && dispatch->packed_b_to_tcm ?
                              reinterpret_cast<int8_t *>(tcm_buffer) + dispatch->packed_b_offset :
                              nullptr;
    }

    auto * input_raw  = reinterpret_cast<int8_t *>(a_data);
    auto * output_raw = reinterpret_cast<int8_t *>(c_data);

    const int64_t channels     = a_shape[2];
    const int64_t input_w      = a_shape[1];
    const int64_t output_w     = c_shape[1];
    const int64_t dkernel_w    = kernel_shape[0];
    const int64_t stride_w     = strides[0];
    const int64_t pad_w_start  = pads[0];
    const int64_t in_w_stride  = dispatch->a_byte_size * channels;
    const int64_t out_w_stride = dispatch->c_byte_size * channels;
    const int64_t in_n_stride  = input_w * in_w_stride;
    const int64_t out_n_stride = output_w * out_w_stride;

    std::array<int64_t, 2>   parallel_loop_range = { c_shape[0], channels };
    std::array<ptrdiff_t, 2> loop_nth            = { 1, nth };
    if (channels < nth) {
        loop_nth = { nth, 1 };
    }

    std::vector<void *>  in_ptr(dispatch->kernel_element_size);
    std::vector<void *>  kernel_ptr(dispatch->kernel_element_size);
    std::vector<int64_t> in_mask(dispatch->kernel_element_size);

    auto * epilogue_args = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    if (epilogue_args) {
        epilogue_args->tls_scratch_buffer      = ::spacemit::core::SpineThreadedBufGet();
        epilogue_args->tls_scratch_buffer_size = min_tls_size;
    }

    if constexpr (with_kernel) {
        if (packed_b_buffer) {
            spe_memcpy(packed_b_buffer, packed_b_data, dispatch->packed_b_buffer_size);
            for (int64_t i = 0; i < dispatch->kernel_element_size; ++i) {
                kernel_ptr[i] = packed_b_buffer + i * dispatch->b_block_ptr.Stride(0);
            }
        } else {
            for (int64_t i = 0; i < dispatch->kernel_element_size; ++i) {
                kernel_ptr[i] = reinterpret_cast<int8_t *>(packed_b_data) + i * dispatch->b_block_ptr.Stride(0);
            }
        }
    }

    schedule::ParallelScheduleForRange<2>(
        ith, loop_nth, parallel_loop_range,
        [&](std::array<std::tuple<int64_t, int64_t>, 2> & range_index_cur, void *) {
            auto out_n_start = std::get<0>(range_index_cur[0]);
            auto out_n_end   = std::get<1>(range_index_cur[0]);
            auto out_c_start = std::get<0>(range_index_cur[1]);
            auto out_c_end   = std::get<1>(range_index_cur[1]);

            for (int64_t n = out_n_start; n < out_n_end; ++n) {
                auto * input_n_raw  = input_raw + n * in_n_stride + out_c_start * dispatch->a_byte_size;
                auto * output_n_raw = output_raw + n * out_n_stride + out_c_start * dispatch->c_byte_size;
                auto * input_w_raw  = input_n_raw + std::max(-pad_w_start, int64_t(0)) * in_w_stride;

                for (int64_t w = 0; w < dkernel_w; ++w) {
                    in_ptr[w]  = input_w_raw + w * in_w_stride;
                    in_mask[w] = w;
                }
                if (input_w + pad_w_start < dkernel_w) {
                    for (int64_t w = input_w + pad_w_start; w < dkernel_w; ++w) {
                        in_mask[w] = -1;
                    }
                }
                for (int64_t w = 0; w < dkernel_w && w < pad_w_start; ++w) {
                    for (int64_t i = 0; i < dispatch->kernel_element_size; ++i) {
                        in_ptr[i] = reinterpret_cast<int8_t *>(in_ptr[i]) - in_w_stride;
                        --in_mask[i];
                    }
                }

                if constexpr (with_kernel) {
                    dispatch->dwconv_kernel_function((const void **) in_ptr.data(), 0, in_w_stride, in_mask.data(),
                                                     input_w, dispatch->pad_buffer, (const void **) kernel_ptr.data(),
                                                     out_c_start * dispatch->b_byte_size,
                                                     dispatch->b_block_ptr.Stride(0), output_n_raw, 0, { out_w_stride },
                                                     output_w, out_c_end - out_c_start, dispatch->kernel_element_size,
                                                     stride_w, 1, out_c_start, epilogue_args);
                } else {
                    dispatch->kernel_function((const void **) in_ptr.data(), 0, in_w_stride, in_mask.data(), input_w,
                                              dispatch->pad_buffer, output_n_raw, 0, { out_w_stride }, output_w,
                                              out_c_end - out_c_start, dispatch->kernel_element_size, stride_w, 1,
                                              out_c_start, epilogue_args);
                }
            }
        },
        nullptr);
}

}  // namespace spacemit::operators
