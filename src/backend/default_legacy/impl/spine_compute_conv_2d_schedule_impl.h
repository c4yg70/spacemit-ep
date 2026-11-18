// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "backend/default_legacy/impl/spine_compute_dense_schedule_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "utils/utils.h"

namespace spacemit::operators {

struct SpineComputeContext;

enum class DirectConvScheduleType : int64_t { MN = 0, NM = 1 };

using PackSlideShuffleOutSize = std::array<int64_t, 4>;

// b, h, w, c
// b, h, mc, kc
template <class DispatchCls>
SPINE_FORCE_INLINE void DirectConv2D_CopyPackA(SpineComputeContext *  context,
                                               DispatchCls *          dispatch,
                                               BlockPtr<4> &          a_block_ptr,
                                               BlockPtr<4> &          packed_a_block_ptr,
                                               std::array<int64_t, 3> batch_range,
                                               std::array<int64_t, 3> h_range,
                                               std::array<int64_t, 3> w_range) {
    SPINE_KERNEL_DEBUG_PROFILE(
        auto a_byte_size = dispatch->a_byte_size; const int64_t dilation_w = dispatch->format_dilations[1];
        const bool                                              use_pack_slide_shuffle =
            dispatch->kernel_rank == 1 && dilation_w > 1 && dispatch->pack_slide_shuffle_function;

        int64_t w_start = std::max(w_range[0], int64_t{ 0 });

        int64_t w_in_expand = w_range[2] - w_range[0];

        int64_t w_in = w_range[1] - w_start;

        auto * in = a_block_ptr.GetPtr<int8_t>();

        auto * out = packed_a_block_ptr.GetPtr<int8_t>();

        for (int64_t n = batch_range[0]; n < batch_range[2]; n++) {
            int64_t batch_offset        = n * a_block_ptr.Stride(0);
            int64_t packed_batch_offset = n * packed_a_block_ptr.Stride(0);
            for (int64_t h = h_range[0]; h < h_range[2]; h++) {
                if (h >= 0 && h < h_range[1]) {
                    if (use_pack_slide_shuffle) {
                        mlir::speir::spekernel::MemRef2D outs[5]      = {};
                        PackSlideShuffleOutSize          out_sizes[5] = {};
                        const int64_t                    kernel_w     = dispatch->format_kernel_shape[1];
                        const int64_t                    valid_w      = w_in_expand - (kernel_w - 1) * dilation_w;
                        for (int64_t g = 0; g < dilation_w; ++g) {
                            outs[g].ptr       = out + packed_batch_offset + g * packed_a_block_ptr.Stride(1);
                            outs[g].offset    = 0;
                            outs[g].stride[0] = packed_a_block_ptr.Stride(2);
                            outs[g].stride[1] = packed_a_block_ptr.Stride(3);

                            const int64_t group_m =
                                valid_w > g ? ::spacemit::utils::ceil_divide(valid_w - g, dilation_w) : 0;
                            const int64_t group_w = group_m > 0 ? group_m + kernel_w - 1 : 1;
                            out_sizes[g][0]       = ::spacemit::utils::ceil_divide(group_w, dispatch->mb);
                            out_sizes[g][1]       = packed_a_block_ptr.Dim(3);
                            out_sizes[g][2]       = dispatch->mb;
                            out_sizes[g][3]       = dispatch->kb;
                        }
                        dispatch->pack_slide_shuffle_function(in, batch_offset, { a_block_ptr.Stride(2), a_byte_size },
                                                              outs, { w_in, dispatch->group_in_channels }, out_sizes,
                                                              { std::max(-w_range[0], int64_t{ 0 }), 0 }, dilation_w,
                                                              dispatch->pad_buffer);
                    } else if (w_range[0] >= 0) {
                        dispatch->pack_function(
                            in, batch_offset, { a_block_ptr.Stride(2), a_byte_size }, out, packed_batch_offset,
                            { packed_a_block_ptr.Stride(2), packed_a_block_ptr.Stride(3) },
                            { w_in, dispatch->group_in_channels },
                            { packed_a_block_ptr.Dim(2), packed_a_block_ptr.Dim(3), dispatch->mb, dispatch->kb },
                            dispatch->pad_buffer);
                    } else {
                        dispatch->pack_slide_function(
                            in, batch_offset, { a_block_ptr.Stride(2), a_byte_size }, out, packed_batch_offset,
                            { packed_a_block_ptr.Stride(2), packed_a_block_ptr.Stride(3) },
                            { w_in, dispatch->group_in_channels },
                            { packed_a_block_ptr.Dim(2), packed_a_block_ptr.Dim(3), dispatch->mb, dispatch->kb },
                            { -w_range[0], 0 }, dispatch->pad_buffer);
                    }
                    batch_offset += a_block_ptr.Stride(1);
                } else if (a_byte_size == 1) {
                    spe_fill_n<1>(out + packed_batch_offset, packed_a_block_ptr.Stride(1), dispatch->pad_buffer);
                } else if (a_byte_size == 2) {
                    spe_fill_n<2>(out + packed_batch_offset, packed_a_block_ptr.Stride(1) / a_byte_size,
                                  dispatch->pad_buffer);
                } else if (a_byte_size == 4) {
                    spe_fill_n<4>(out + packed_batch_offset, packed_a_block_ptr.Stride(1) / a_byte_size,
                                  dispatch->pad_buffer);
                }
                packed_batch_offset += packed_a_block_ptr.Stride(1);
            }
        },
        "slide_pack_a", context, context->tid,
        { "packed_a_size", std::to_string(packed_a_block_ptr.Dim(0) * packed_a_block_ptr.Stride(0)) },
        { "packed_a_to_tcm", dispatch->packed_a_to_tcm ? "true" : "false" });
}

// b, h, mc, kc
// nc, kc
// b, h, w, c
template <class DispatchCls>
SPINE_FORCE_INLINE void DirectConv2D_KernelCall(SpineComputeContext * context,
                                                DispatchCls *         dispatch,
                                                BlockPtr<4> &         packed_a_block_ptr,
                                                BlockPtr<2> &         packed_b_block_ptr,
                                                BlockPtr<4> &         c_block_ptr,
                                                int64_t               valid_h,
                                                int64_t               valid_w,
                                                int64_t               valid_n,
                                                int64_t               wi,
                                                int64_t               ni,
                                                int64_t               dkernel_h,
                                                int64_t               dkernel_w,
                                                int64_t               stride_h,
                                                int64_t               stride_w,
                                                int64_t               dilation_h,
                                                int64_t               dilation_w,
                                                void *                epilogue) {
    auto packed_b_block_size = dispatch->kb * dispatch->nb * dispatch->b_byte_size;
    SPINE_KERNEL_DEBUG_PROFILE(
        dispatch->direct_conv2d_kernel_function(
            packed_a_block_ptr.GetRawPtr(), 0,
            { packed_a_block_ptr.Stride(0), packed_a_block_ptr.Stride(1), packed_a_block_ptr.Stride(2),
              packed_a_block_ptr.Stride(3) },
            packed_b_block_ptr.GetRawPtr(), 0,
            { packed_b_block_ptr.Stride(0), packed_b_block_ptr.Stride(1), packed_b_block_size * dkernel_w,
              packed_b_block_size },
            c_block_ptr.GetRawPtr(), 0, { c_block_ptr.Stride(0), c_block_ptr.Stride(1), c_block_ptr.Stride(2) },
            c_block_ptr.Dim(0), valid_h, valid_w, valid_n, dispatch->group_in_channels, wi, ni, epilogue),
        "kernel_function", context, context->tid, { "N", std::to_string(valid_n) }, { "M", std::to_string(valid_w) },
        { "K", std::to_string(dispatch->group_in_channels) }, { "H", std::to_string(valid_h) });
}

// b, mc, kc
// nc, kc
// b, w, c
template <class DispatchCls>
SPINE_FORCE_INLINE void DirectConv1D_KernelCall(SpineComputeContext * context,
                                                DispatchCls *         dispatch,
                                                BlockPtr<4> &         packed_a_block_ptr,
                                                BlockPtr<2> &         packed_b_block_ptr,
                                                BlockPtr<4> &         c_block_ptr,
                                                int64_t               valid_w,
                                                int64_t               valid_n,
                                                int64_t               wi,
                                                int64_t               ni,
                                                void *                epilogue) {
    auto          packed_b_block_size = dispatch->kb * dispatch->nb * dispatch->b_byte_size;
    const int64_t dilation_w          = dispatch->format_dilations[1];
    if (dilation_w > 1) {
        for (int64_t g = 0; g < dilation_w; ++g) {
            const int64_t group_m = valid_w > g ? ::spacemit::utils::ceil_divide(valid_w - g, dilation_w) : 0;
            if (group_m <= 0) {
                continue;
            }

            auto group_a_block_ptr = packed_a_block_ptr;
            group_a_block_ptr.Advance(0, g, 0, 0);

            auto group_c_block_ptr = c_block_ptr;
            group_c_block_ptr.Advance(0, 0, g, 0);
            group_c_block_ptr.SetStride(2, c_block_ptr.Stride(2) * dilation_w);

            SPINE_KERNEL_DEBUG_PROFILE(
                dispatch->direct_conv1d_quantize_channel_function(
                    group_a_block_ptr.GetRawPtr(), 0,
                    { group_a_block_ptr.Stride(0), group_a_block_ptr.Stride(2), group_a_block_ptr.Stride(3) },
                    packed_b_block_ptr.GetRawPtr(), 0, { packed_b_block_ptr.Stride(0), packed_b_block_size },
                    group_c_block_ptr.GetRawPtr(), 0, { group_c_block_ptr.Stride(0), group_c_block_ptr.Stride(2) },
                    group_c_block_ptr.Dim(0), group_m, valid_n, dispatch->group_in_channels, wi + g, ni, epilogue),
                "kernel_function", context, context->tid, { "N", std::to_string(valid_n) },
                { "M", std::to_string(group_m) }, { "K", std::to_string(dispatch->group_in_channels) });
        }
        return;
    }
    SPINE_KERNEL_DEBUG_PROFILE(
        dispatch->direct_conv1d_quantize_channel_function(
            packed_a_block_ptr.GetRawPtr(), 0,
            { packed_a_block_ptr.Stride(0), packed_a_block_ptr.Stride(2), packed_a_block_ptr.Stride(3) },
            packed_b_block_ptr.GetRawPtr(), 0, { packed_b_block_ptr.Stride(0), packed_b_block_size },
            c_block_ptr.GetRawPtr(), 0, { c_block_ptr.Stride(0), c_block_ptr.Stride(2) }, c_block_ptr.Dim(0), valid_w,
            valid_n, dispatch->group_in_channels, wi, ni, epilogue),
        "kernel_function", context, context->tid, { "N", std::to_string(valid_n) }, { "M", std::to_string(valid_w) },
        { "K", std::to_string(dispatch->group_in_channels) });
}

// n, h, w
// nc, kc
// n, h, w
template <class DispatchCls, DirectConvScheduleType schedule_type>
SPINE_FORCE_INLINE void ComputeDirectConv2DBlockThreaded(SpineComputeContext *  context,
                                                         SpineComputeDispatch * dispatch_raw,
                                                         BlockPtr<4> &          a_block_ptr,
                                                         BlockPtr<2> &          packed_b_block_ptr,
                                                         BlockPtr<4> &          c_block_ptr,
                                                         int64_t                batch_start,
                                                         int64_t                batch_end,
                                                         int64_t                h_start,
                                                         int64_t                h_end,
                                                         int64_t                w_start,
                                                         int64_t                w_end,
                                                         int64_t                n_start,
                                                         int64_t                n_end,
                                                         void *                 prologue,
                                                         void *                 epilogue,
                                                         void *                 scratch_buffer) {
    auto ith = context->tid;
    auto nth = context->tnum;

    void * tcm_buffer = context->GetTCMBuffer(ith);

    auto * dispatch = static_cast<DispatchCls *>(dispatch_raw);

    ::spacemit::core::SpineThreadedBufAlloc(dispatch->packed_a_buffer_size + 16 * 1024);

    auto * packed_a_buffer = tcm_buffer && dispatch->packed_a_to_tcm ?
                                 reinterpret_cast<int8_t *>(tcm_buffer) + dispatch->packed_a_offset :
                                 reinterpret_cast<int8_t *>(::spacemit::core::SpineThreadedBufGet());

    auto * packed_b_buffer = tcm_buffer && dispatch->packed_b_to_tcm ?
                                 reinterpret_cast<int8_t *>(tcm_buffer) + dispatch->packed_b_offset :
                                 nullptr;

    const int64_t pad_h      = dispatch->format_pads[0];
    const int64_t pad_w      = dispatch->format_pads[1];
    const int64_t stride_h   = dispatch->format_strides[0];
    const int64_t stride_w   = dispatch->format_strides[1];
    const int64_t dilation_h = dispatch->format_dilations[0];
    const int64_t dilation_w = dispatch->format_dilations[1];
    const int64_t dkernel_h  = dispatch->format_kernel_shape[0];
    const int64_t dkernel_w  = dispatch->format_kernel_shape[1];

    const int64_t batch_size = batch_end - batch_start;

    const int64_t out_h = dispatch->output_image_shape[0];
    const int64_t out_w = dispatch->output_image_shape[1];

    const int64_t in_h = dispatch->input_image_shape[1];
    const int64_t in_w = dispatch->input_image_shape[1];

    auto conv2d_h_tile = dispatch->conv2d_h_tile;
    auto conv2d_w_tile = dispatch->conv2d_w_tile;
    auto gemm_n_tile   = dispatch->gemm_n_tile;
    bool use_direct_conv1d_kernel =
        dispatch->kernel_rank == 1 && static_cast<bool>(dispatch->direct_conv1d_quantize_channel_function);
    const int64_t expanded_kernel_h = (dkernel_h - 1) * dilation_h + 1;
    const int64_t expanded_kernel_w = (dkernel_w - 1) * dilation_w + 1;

    [[maybe_unused]] const int64_t kc = ::spacemit::utils::ceil_divide(dispatch->group_in_channels, dispatch->kb);
    [[maybe_unused]] const int64_t nc_increase         = gemm_n_tile / dispatch->nb;
    [[maybe_unused]] const int64_t packed_a_block_size = dispatch->a_byte_size * dispatch->mb * dispatch->kb;
    [[maybe_unused]] const int64_t packed_b_block_size = dispatch->b_byte_size * dispatch->nb * dispatch->kb;

    auto packed_a_block_ptr =
        makeBlockPtr<4>(a_block_ptr.DataType(), packed_a_buffer, batch_size, conv2d_h_tile,
                        ::spacemit::utils::ceil_divide(conv2d_w_tile, dispatch->mb), kc, kc * packed_a_block_size,
                        kc * packed_a_block_size, kc * packed_a_block_size, packed_a_block_size);

    auto packed_b_block_cache_ptr = packed_b_block_ptr;
    packed_b_block_cache_ptr.SetAddress(packed_b_buffer);

    std::array<int64_t, 3> batch_range = { batch_start, batch_end, batch_size };
    std::array<int64_t, 3> h_range     = { h_start, h_end, h_end };
    std::array<int64_t, 3> w_range     = { w_start, w_end, w_end };
    if constexpr (schedule_type == DirectConvScheduleType::MN) {
        bool    copy_pack_b = true;
        bool    copy_once   = (n_end - n_start) <= gemm_n_tile;
        int64_t in_h_start  = -pad_h + h_start * stride_h;

        if (h_end <= h_start || w_end <= w_start || n_end <= n_start) {
            return;
        }

        for (int64_t hi = h_start; hi < h_end;
             hi += conv2d_h_tile, c_block_ptr.Advance(0, conv2d_h_tile, 0, 0), in_h_start += conv2d_h_tile * stride_h) {
            auto cur_h_tile    = std::min(hi + conv2d_h_tile, h_end) - hi;
            auto c_w_block_ptr = c_block_ptr;

            int64_t in_w_start = -pad_w + w_start * stride_w;
            for (int64_t wi = w_start; wi < w_end; wi += conv2d_w_tile, c_w_block_ptr.Advance(0, 0, conv2d_w_tile, 0),
                         in_w_start += conv2d_w_tile * stride_w) {
                auto cur_w_tile    = std::min(wi + conv2d_w_tile, w_end) - wi;
                auto c_n_block_ptr = c_w_block_ptr;
                packed_b_block_ptr.Reset();

                h_range[0] = in_h_start;
                h_range[2] = in_h_start + (cur_h_tile - 1) * stride_h + expanded_kernel_h;
                h_range[1] = std::min(h_range[2], a_block_ptr.Dim(1));

                w_range[0] = in_w_start;
                w_range[2] = in_w_start + (cur_w_tile - 1) * stride_w + expanded_kernel_w;
                w_range[1] = std::min(w_range[2], a_block_ptr.Dim(2));

                if (use_direct_conv1d_kernel && dilation_w > 1) {
                    const int64_t max_group_w = ::spacemit::utils::ceil_divide(cur_w_tile, dilation_w) + dkernel_w - 1;
                    packed_a_block_ptr.SetDim(1, dilation_w);
                    packed_a_block_ptr.SetDim(2, ::spacemit::utils::ceil_divide(max_group_w, dispatch->mb));
                } else {
                    packed_a_block_ptr.SetDim(1, h_range[2] - h_range[0]);
                    packed_a_block_ptr.SetDim(2,
                                              ::spacemit::utils::ceil_divide((w_range[2] - w_range[0]), dispatch->mb));
                }
                packed_a_block_ptr.SetStride(1, packed_a_block_ptr.Stride(2) * packed_a_block_ptr.Dim(2));
                packed_a_block_ptr.SetStride(0, packed_a_block_ptr.Stride(1) * packed_a_block_ptr.Dim(1));

                a_block_ptr.Reset();
                a_block_ptr.Advance(0, std::max(h_range[0], int64_t{ 0 }), std::max(w_range[0], int64_t{ 0 }), 0);

                DirectConv2D_CopyPackA(context, dispatch, a_block_ptr, packed_a_block_ptr, batch_range, h_range,
                                       w_range);

                for (int64_t ni = n_start; ni < n_end; ni += gemm_n_tile, packed_b_block_ptr.Advance(nc_increase, 0),
                             c_n_block_ptr.Advance(0, 0, 0, gemm_n_tile)) {
                    auto    cur_n_tile = std::min(gemm_n_tile, n_end - ni);
                    int64_t nc         = ::spacemit::utils::ceil_divide(cur_n_tile, dispatch->nb);
                    packed_b_block_cache_ptr.SetDim(0, nc);

                    if (copy_pack_b && packed_b_block_cache_ptr.GetRawPtr()) {
                        MMT4D_CopyPackB(context, dispatch, packed_b_block_ptr, packed_b_block_cache_ptr);
                        if (copy_once) {
                            copy_pack_b = false;
                        }
                    }

                    if (packed_b_block_cache_ptr.GetRawPtr()) {
                        if (use_direct_conv1d_kernel) {
                            DirectConv1D_KernelCall(context, dispatch, packed_a_block_ptr, packed_b_block_cache_ptr,
                                                    c_n_block_ptr, cur_w_tile, cur_n_tile, wi, ni, epilogue);
                        } else {
                            DirectConv2D_KernelCall(context, dispatch, packed_a_block_ptr, packed_b_block_cache_ptr,
                                                    c_n_block_ptr, cur_h_tile, cur_w_tile, cur_n_tile, wi, ni,
                                                    dkernel_h, dkernel_w, stride_h, stride_w, dilation_h, dilation_w,
                                                    epilogue);
                        }
                    } else {
                        if (use_direct_conv1d_kernel) {
                            DirectConv1D_KernelCall(context, dispatch, packed_a_block_ptr, packed_b_block_ptr,
                                                    c_n_block_ptr, cur_w_tile, cur_n_tile, wi, ni, epilogue);
                        } else {
                            DirectConv2D_KernelCall(context, dispatch, packed_a_block_ptr, packed_b_block_ptr,
                                                    c_n_block_ptr, cur_h_tile, cur_w_tile, cur_n_tile, wi, ni,
                                                    dkernel_h, dkernel_w, stride_h, stride_w, dilation_h, dilation_w,
                                                    epilogue);
                        }
                    }
                }
            }
        }
    } else if constexpr (schedule_type == DirectConvScheduleType::NM) {
        bool copy_pack_a = true;
        bool copy_once   = ((h_end - h_start) <= conv2d_h_tile) && ((w_end - w_start) <= conv2d_w_tile);

        if (h_end <= h_start || w_end <= w_start || n_end <= n_start) {
            return;
        }

        for (int64_t ni = n_start; ni < n_end;
             ni += gemm_n_tile, packed_b_block_ptr.Advance(nc_increase, 0), c_block_ptr.Advance(0, 0, 0, gemm_n_tile)) {
            auto    cur_n_tile = std::min(gemm_n_tile, n_end - ni);
            int64_t nc         = ::spacemit::utils::ceil_divide(cur_n_tile, dispatch->nb);
            packed_b_block_cache_ptr.SetDim(0, nc);

            if (packed_b_block_cache_ptr.GetRawPtr()) {
                MMT4D_CopyPackB(context, dispatch, packed_b_block_ptr, packed_b_block_cache_ptr);
            }

            auto    c_h_block_ptr = c_block_ptr;
            int64_t in_h_start    = -pad_h + h_start * stride_h;
            for (int64_t hi = h_start; hi < h_end; hi += conv2d_h_tile, c_h_block_ptr.Advance(0, conv2d_h_tile, 0, 0),
                         in_h_start += conv2d_h_tile * stride_h) {
                auto cur_h_tile    = std::min(hi + conv2d_h_tile, h_end) - hi;
                auto c_w_block_ptr = c_h_block_ptr;

                int64_t in_w_start = -pad_w + w_start * stride_w;
                for (int64_t wi = w_start; wi < w_end; wi += conv2d_w_tile,
                             c_w_block_ptr.Advance(0, 0, conv2d_w_tile, 0), in_w_start += conv2d_w_tile * stride_w) {
                    auto cur_w_tile = std::min(wi + conv2d_w_tile, w_end) - wi;

                    h_range[0] = in_h_start;
                    h_range[2] = in_h_start + (cur_h_tile - 1) * stride_h + expanded_kernel_h;
                    h_range[1] = std::min(h_range[2], a_block_ptr.Dim(1));

                    w_range[0] = in_w_start;
                    w_range[2] = in_w_start + (cur_w_tile - 1) * stride_w + expanded_kernel_w;
                    w_range[1] = std::min(w_range[2], a_block_ptr.Dim(2));

                    if (use_direct_conv1d_kernel && dilation_w > 1) {
                        const int64_t max_group_w =
                            ::spacemit::utils::ceil_divide(cur_w_tile, dilation_w) + dkernel_w - 1;
                        packed_a_block_ptr.SetDim(1, dilation_w);
                        packed_a_block_ptr.SetDim(2, ::spacemit::utils::ceil_divide(max_group_w, dispatch->mb));
                    } else {
                        packed_a_block_ptr.SetDim(1, h_range[2] - h_range[0]);
                        packed_a_block_ptr.SetDim(
                            2, ::spacemit::utils::ceil_divide((w_range[2] - w_range[0]), dispatch->mb));
                    }
                    packed_a_block_ptr.SetStride(1, packed_a_block_ptr.Stride(2) * packed_a_block_ptr.Dim(2));
                    packed_a_block_ptr.SetStride(0, packed_a_block_ptr.Stride(1) * packed_a_block_ptr.Dim(1));

                    a_block_ptr.Reset();
                    a_block_ptr.Advance(0, std::max(h_range[0], int64_t{ 0 }), std::max(w_range[0], int64_t{ 0 }), 0);

                    if (copy_pack_a) {
                        DirectConv2D_CopyPackA(context, dispatch, a_block_ptr, packed_a_block_ptr, batch_range, h_range,
                                               w_range);
                        if (copy_once) {
                            copy_pack_a = false;
                        }
                    }

                    if (packed_b_block_cache_ptr.GetRawPtr()) {
                        if (use_direct_conv1d_kernel) {
                            DirectConv1D_KernelCall(context, dispatch, packed_a_block_ptr, packed_b_block_cache_ptr,
                                                    c_w_block_ptr, cur_w_tile, cur_n_tile, wi, ni, epilogue);
                        } else {
                            DirectConv2D_KernelCall(context, dispatch, packed_a_block_ptr, packed_b_block_cache_ptr,
                                                    c_w_block_ptr, cur_h_tile, cur_w_tile, cur_n_tile, wi, ni,
                                                    dkernel_h, dkernel_w, stride_h, stride_w, dilation_h, dilation_w,
                                                    epilogue);
                        }
                    } else {
                        if (use_direct_conv1d_kernel) {
                            DirectConv1D_KernelCall(context, dispatch, packed_a_block_ptr, packed_b_block_ptr,
                                                    c_w_block_ptr, cur_w_tile, cur_n_tile, wi, ni, epilogue);
                        } else {
                            DirectConv2D_KernelCall(context, dispatch, packed_a_block_ptr, packed_b_block_ptr,
                                                    c_w_block_ptr, cur_h_tile, cur_w_tile, cur_n_tile, wi, ni,
                                                    dkernel_h, dkernel_w, stride_h, stride_w, dilation_h, dilation_w,
                                                    epilogue);
                        }
                    }
                }
            }
        }
    }
}

}  // namespace spacemit::operators
