// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "utils/utils.h"

namespace spacemit::operators {

struct SpineComputeContext;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

template <typename dispath_cls, bool with_kernel>
void ComputeWindow2DNHWC(                      //
    SpineComputeContext *       context,       //
    SpineComputeDispatch *      dispatch_raw,  //
    SpineOperatorPackedTensor * a_tensor_pkg,  //
    SpineOperatorPackedTensor * b_tensor_pkg,  //
    SpineOperatorPackedTensor * c_tensor_pkg,  //
    SpineDims &                 a_shape,
    SpineDims &                 b_shape,
    SpineDims &                 c_shape,  //
    SpineDims &                 kernel_shape,
    SpineDims &                 strides,  //
    SpineDims &                 pads,
    SpineDims &                 dilations,
    int64_t                     groups,
    void *                      epilogue) {
    auto * dispatch = static_cast<dispath_cls *>(dispatch_raw);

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

    const int64_t kernel_rank = kernel_shape.size();
    const int64_t output_rank = c_shape.size();

    const auto compute_a_byte_size = dispatch->a_byte_size;
    const auto compute_c_byte_size = dispatch->c_byte_size;

    int64_t channels = a_shape[output_rank - 1];

    std::array<int64_t, 3>   parallel_loop_range;
    std::array<ptrdiff_t, 3> loop_nth;

    // n
    parallel_loop_range[0] = c_shape[0];
    // h
    parallel_loop_range[1] = c_shape[1];
    // c
    parallel_loop_range[2] = channels;

    if (channels >= 512 && parallel_loop_range[1] > 1) {
        loop_nth[0] = 1;
        if (nth % 2 == 0) {
            loop_nth[1] = 2;
            loop_nth[2] = nth / 2;
        } else {
            loop_nth[1] = 1;
            loop_nth[2] = nth;
        }
    } else if (parallel_loop_range[1] < nth) {
        loop_nth[0] = 1;
        loop_nth[1] = 1;
        loop_nth[2] = nth;
    } else {
        loop_nth[0] = 1;
        loop_nth[1] = nth;
        loop_nth[2] = 1;
    }

    int64_t pad_h_start = pads[0];
    int64_t pad_w_start = pads[1];
    int64_t pad_h_end   = pads[2];
    int64_t pad_w_end   = pads[3];
    int64_t stride_h    = strides[0];
    int64_t stride_w    = strides[1];
    int64_t dkernel_h   = kernel_shape[0];
    int64_t dkernel_w   = kernel_shape[1];
    int64_t input_h     = a_shape[1];
    int64_t input_w     = a_shape[2];
    int64_t output_h    = c_shape[1];
    int64_t output_w    = c_shape[2];

    int64_t in_w_byte_stride  = compute_a_byte_size * channels;
    int64_t out_w_byte_stride = compute_c_byte_size * channels;
    int64_t in_h_byte_stride  = in_w_byte_stride * input_w;
    int64_t out_h_byte_stride = out_w_byte_stride * output_w;

    std::vector<void *>  in_ptr(dispatch->kernel_element_size);
    std::vector<void *>  kernel_ptr(dispatch->kernel_element_size);
    std::vector<int64_t> in_mask(dispatch->kernel_element_size);
    const int64_t        input_w_slide_size = input_w + pad_w_end + pad_w_start;

    auto * epilogue_args = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);

    if (epilogue_args) {
        epilogue_args->tls_scratch_buffer      = ::spacemit::core::SpineThreadedBufGet();
        epilogue_args->tls_scratch_buffer_size = min_tls_size;
    }

    if constexpr (with_kernel) {
        if (packed_b_buffer) {
            spe_memcpy(packed_b_buffer, packed_b_data, dispatch->packed_b_buffer_size);
            for (int64_t i = 0; i < dispatch->kernel_element_size; i++) {
                kernel_ptr[i] = packed_b_buffer + i * dispatch->b_block_ptr.Stride(0);
            }

            int64_t epilogue_buffer_size =
                ::spacemit::utils::ceil_align(dispatch->epilogue_buffer_size, int64_t{ SPINE_CACHE_LINE });
            auto * tls_tcm_buffer =
                reinterpret_cast<int8_t *>(tcm_buffer) + dispatch->extra_tcm_offset + epilogue_buffer_size;
            if (dispatch->extra_tcm_size - epilogue_buffer_size >= min_tls_size) {
                epilogue_args->tls_scratch_buffer      = tls_tcm_buffer;
                epilogue_args->tls_scratch_buffer_size = min_tls_size;
            }
        } else {
            for (int64_t i = 0; i < dispatch->kernel_element_size; i++) {
                kernel_ptr[i] = reinterpret_cast<int8_t *>(packed_b_data) + i * dispatch->b_block_ptr.Stride(0);
            }
        }
    }

    schedule::ParallelScheduleForRange<3>(
        ith, loop_nth, parallel_loop_range,
        [&](std::array<std::tuple<int64_t, int64_t>, 3> & range_index_cur, void *) {
            auto out_n_start = std::get<0>(range_index_cur[0]);
            auto out_n_end   = std::get<1>(range_index_cur[0]);
            auto out_h_start = std::get<0>(range_index_cur[1]);
            auto out_h_end   = std::get<1>(range_index_cur[1]);
            auto out_c_start = std::get<0>(range_index_cur[2]);
            auto out_c_end   = std::get<1>(range_index_cur[2]);

            auto * input_n_raw =
                input_raw + out_n_start * input_h * in_h_byte_stride + out_c_start * compute_a_byte_size;
            auto * output_n_raw =
                output_raw + out_n_start * output_h * out_h_byte_stride + out_c_start * compute_c_byte_size;
            int64_t compute_channels = out_c_end - out_c_start;

            for (int64_t n = out_n_start; n < out_n_end;          //
                 n++, input_n_raw += input_h * in_h_byte_stride,  //
                 output_n_raw += output_h * out_h_byte_stride) {
                // [in_w_start, in_w_end)
                int64_t in_w_start = 0 - pad_w_start;
                int64_t in_w_end   = in_w_start + input_w_slide_size;
                // [in_h_start, in_h_end)
                int64_t in_h_start = out_h_start * stride_h - pad_h_start;
                int64_t in_h_end   = in_h_start + dkernel_h;

                auto * input_hw_raw = input_n_raw + std::max(in_h_start, int64_t(0)) * in_h_byte_stride +
                                      std::max(in_w_start, int64_t(0)) * in_w_byte_stride;
                auto * output_hw_raw = output_n_raw + out_h_start * out_h_byte_stride;

                // init kernel mask and ptr
                for (int64_t i = 0; i < dkernel_h; i++) {
                    for (int64_t j = 0; j < dkernel_w; j++) {
                        in_ptr[i * dkernel_w + j]  = input_hw_raw + j * in_w_byte_stride + i * in_h_byte_stride;
                        in_mask[i * dkernel_w + j] = j;
                    }
                }

                //  kernel w right slide
                if ((input_w + pad_w_start) < dkernel_w) {
                    for (int64_t i = 0; i < dkernel_h; i++) {
                        for (int64_t j = (input_w + pad_w_start); j < dkernel_w; j++) {
                            in_mask[i * dkernel_w + j] = -1;
                        }
                    }
                }

                // kernel w left slide
                for (int64_t i = 0; i < dkernel_w; i++) {
                    if ((in_w_start + i) < 0) {
                        for (int64_t j = 0; j < (dispatch->kernel_element_size); j++) {
                            in_ptr[j] = reinterpret_cast<int8_t *>(in_ptr[j]) - in_w_byte_stride;
                            in_mask[j] -= 1;
                        }
                    } else {
                        break;
                    }
                }

                int64_t negetive_h_count = 0;
                for (int64_t i = 0; i < dkernel_h; i++) {
                    // kernel h top slide
                    if ((in_h_start + i) < 0) {
                        negetive_h_count++;
                        for (int64_t j = 0; j < dkernel_w; j++) {
                            in_mask[i * dkernel_w + j] -= input_w_slide_size;
                        }
                        for (int64_t j = 0; j < (dispatch->kernel_element_size); j++) {
                            in_ptr[j] = reinterpret_cast<int8_t *>(in_ptr[j]) - in_h_byte_stride;
                        }
                    }
                    // kernel h bottom slide
                    if ((in_h_end - i) > input_h) {
                        for (int64_t j = 0; j < dkernel_w; j++) {
                            in_mask[(dkernel_h - i - 1) * dkernel_w + j] -= input_w_slide_size;
                        }
                    }
                }

                int64_t in_offset = 0;
                for (int64_t h = out_h_start; h < out_h_end; h++, output_hw_raw += out_h_byte_stride,  //
                                                             in_offset += stride_h * in_h_byte_stride) {
                    if constexpr (with_kernel) {
                        dispatch->dwconv_kernel_function(
                            (const void **) (in_ptr.data()), in_offset,                           //
                            in_w_byte_stride, in_mask.data(), input_w, dispatch->pad_buffer,      //
                            (const void **) (kernel_ptr.data()), out_c_start * dispatch->b_byte_size,
                            dispatch->b_block_ptr.Stride(0),                                      //
                            output_hw_raw, 0, { out_w_byte_stride }, output_w, compute_channels,  //
                            (dispatch->kernel_element_size), stride_w, 1, out_c_start, epilogue_args);
                    } else {
                        dispatch->kernel_function(
                            (const void **) (in_ptr.data()), in_offset,                           //
                            in_w_byte_stride, in_mask.data(), input_w, dispatch->pad_buffer,      //
                            output_hw_raw, 0, { out_w_byte_stride }, output_w, compute_channels,  //
                            (dispatch->kernel_element_size), stride_w, 1, out_c_start, epilogue_args);
                    }

                    // kernel h bottom slide
                    if (negetive_h_count > 0) {
                        for (int64_t i = 0; i < stride_h && i < negetive_h_count; i++) {
                            for (int64_t j = 0; j < dkernel_w; j++) {
                                in_mask[(negetive_h_count - i - 1) * dkernel_w + j] += input_w_slide_size;
                            }
                        }
                    }

                    negetive_h_count -= stride_h;
                    in_h_start += stride_h;
                    in_h_end += stride_h;

                    if (in_h_end > input_h) {
                        for (int64_t i = 0; i < dkernel_h; i++) {
                            if ((in_h_end - i) > input_h) {
                                for (int64_t j = 0; j < dkernel_w; j++) {
                                    in_mask[(dkernel_h - i - 1) * dkernel_w + j] -= input_w_slide_size;
                                }
                            } else {
                                break;
                            }
                        }
                    }
                }
            }
        },
        nullptr);
}

template <typename dispath_cls, bool with_kernel>
void ComputeReduceNWC(SpineComputeContext *       context,       //
                      SpineComputeDispatch *      dispatch_raw,  //
                      SpineOperatorPackedTensor * a_tensor_pkg,  //
                      SpineOperatorPackedTensor * b_tensor_pkg,  //
                      SpineOperatorPackedTensor * c_tensor_pkg,  //
                      SpineDims &                 a_shape,
                      SpineDims &                 c_shape,       //
                      void *                      epilogue) {
    auto * dispatch   = static_cast<dispath_cls *>(dispatch_raw);
    auto * input_raw  = a_tensor_pkg->tensor->GetBufferRaw();
    auto * output_raw = c_tensor_pkg->tensor->GetBufferRaw();

    auto ith = context->tid;
    auto nth = context->tnum;

    std::array<int64_t, 2>   parallel_loop_range;
    std::array<ptrdiff_t, 2> loop_nth;

    // n
    parallel_loop_range[0] = c_shape.size() == 1 ? 1 : c_shape[0];
    // c
    parallel_loop_range[1] = c_shape[c_shape.size() - 1];

    int64_t channels        = a_shape[a_shape.size() - 1];
    int64_t input_c_stride  = dispatch->a_byte_size;
    int64_t input_n_stride  = input_c_stride;
    int64_t output_c_stride = dispatch->c_byte_size;
    int64_t output_n_stride = output_c_stride * channels;

    int64_t input_w_stride      = input_c_stride * channels;
    int64_t output_w_stride     = dispatch->c_byte_size * channels;
    int64_t kernel_element_size = 1;

    for (int64_t i = 1; i < a_shape.size(); i++) {
        input_n_stride *= a_shape[i];
    }

    for (int64_t i = 1; i < a_shape.size() - 1; i++) {
        kernel_element_size *= a_shape[i];
    }

    schedule::ParallelScheduleForRange<2>(
        ith, nth, parallel_loop_range,
        [&](std::array<std::tuple<int64_t, int64_t>, 2> & range_index_cur, void *) {
            auto n_start = std::get<0>(range_index_cur[0]);
            auto n_end   = std::get<1>(range_index_cur[0]);
            auto c_start = std::get<0>(range_index_cur[1]);
            auto c_end   = std::get<1>(range_index_cur[1]);

            int8_t * input  = reinterpret_cast<int8_t *>(input_raw) + c_start * input_c_stride;
            int8_t * output = reinterpret_cast<int8_t *>(output_raw) + c_start * output_c_stride;

            for (int64_t n = n_start; n < n_end; n++) {
                dispatch->kernel_function(input, n * input_n_stride, { input_w_stride, input_c_stride },      //
                                          output, n * output_n_stride, { output_w_stride, output_c_stride },  //
                                          c_end - c_start, kernel_element_size, c_start, epilogue);
            }
        },
        epilogue);
}

}  // namespace spacemit::operators
