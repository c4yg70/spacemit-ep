// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/impl/spine_compute_dense_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "utils/utils.h"

namespace spacemit::operators {

struct SpineComputeContext;

enum class MMT4DScheduleType : int64_t { MN = 0, NM = 1 };

template <class DispatchCls>
SPINE_FORCE_INLINE void MMT4D_CopyPackA(SpineComputeContext * context,
                                        DispatchCls *         dispatch,
                                        BlockPtr<2> &         a_block_ptr,
                                        BlockPtr<2> &         packed_a_block_ptr,
                                        void *                copy_pack_a_cache = nullptr,
                                        int64_t               n_index           = 0) {
    SPINE_KERNEL_DEBUG_PROFILE(
        if (n_index == 0 || copy_pack_a_cache == nullptr) {
            if (a_block_ptr.BlockedLayout()) {
                dispatch->repack_function(
                    a_block_ptr.GetRawPtr(), 0, { a_block_ptr.Stride(0), a_block_ptr.Stride(1) },
                    packed_a_block_ptr.GetRawPtr(), 0, { packed_a_block_ptr.Stride(0), packed_a_block_ptr.Stride(1) },
                    { a_block_ptr.Dim(0), a_block_ptr.Dim(1) },
                    { packed_a_block_ptr.Dim(0), packed_a_block_ptr.Dim(1), dispatch->mb, dispatch->kb },
                    dispatch->pad_buffer);
            } else {
                dispatch->pack_function(
                    a_block_ptr.GetRawPtr(), 0, { a_block_ptr.Stride(0), a_block_ptr.Stride(1) },
                    packed_a_block_ptr.GetRawPtr(), 0, { packed_a_block_ptr.Stride(0), packed_a_block_ptr.Stride(1) },
                    { a_block_ptr.Dim(0), a_block_ptr.Dim(1) },
                    { packed_a_block_ptr.Dim(0), packed_a_block_ptr.Dim(1), dispatch->mb, dispatch->kb },
                    dispatch->pad_buffer);
            }

            if (copy_pack_a_cache != nullptr) {
                spe_memcpy(copy_pack_a_cache, packed_a_block_ptr.GetRawPtr(),
                           packed_a_block_ptr.Dim(0) * packed_a_block_ptr.Stride(0));
            }
        } else {
            spe_memcpy(packed_a_block_ptr.GetRawPtr(), copy_pack_a_cache,
                       packed_a_block_ptr.Dim(0) * packed_a_block_ptr.Stride(0));
        },
        a_block_ptr.BlockedLayout() ? "repack_a" : "pack_a", context, context->tid,
        { "packed_a_size", std::to_string(packed_a_block_ptr.Dim(0) * packed_a_block_ptr.Stride(0)) },
        { "packed_a_to_tcm", dispatch->packed_a_to_tcm ? "true" : "false" });
}

template <class DispatchCls>
SPINE_FORCE_INLINE void MMT4D_CopyPackB(SpineComputeContext * context,
                                        DispatchCls *         dispatch,
                                        BlockPtr<2> &         packed_b_block_ptr,
                                        BlockPtr<2> &         packed_b_block_cache_ptr) {
    SPINE_KERNEL_DEBUG_PROFILE(
        spe_memcpy(packed_b_block_cache_ptr.GetRawPtr(), packed_b_block_ptr.GetRawPtr(),
                   packed_b_block_cache_ptr.Dim(0) * packed_b_block_cache_ptr.Stride(0)),
        "cp_b_to_tcm", context, context->tid,
        { "cp_b_to_tcm_size", std::to_string(packed_b_block_cache_ptr.Dim(0) * packed_b_block_cache_ptr.Stride(0)) });
}

template <class DispatchCls>
SPINE_FORCE_INLINE void MMT4D_KernelCall(SpineComputeContext * context,
                                         DispatchCls *         dispatch,
                                         BlockPtr<2> &         packed_a_block_ptr,
                                         BlockPtr<2> &         packed_b_block_ptr,
                                         BlockPtr<2> &         c_block_ptr,
                                         int64_t               valid_m,
                                         int64_t               valid_n,
                                         int64_t               mi,
                                         int64_t               ni,
                                         void *                epilogue) {
    SPINE_KERNEL_DEBUG_PROFILE(
        if (c_block_ptr.BlockedLayout()) {
            dispatch->kernel_repack_function(
                packed_a_block_ptr.GetRawPtr(), 0, { packed_a_block_ptr.Stride(0), packed_a_block_ptr.Stride(1) },
                packed_b_block_ptr.GetRawPtr(), 0, { packed_b_block_ptr.Stride(0), packed_b_block_ptr.Stride(1) },
                c_block_ptr.GetRawPtr(), 0, { c_block_ptr.Stride(0), c_block_ptr.Stride(1) }, valid_m, valid_n,
                packed_a_block_ptr.Dim(1) * dispatch->kb, mi, ni, epilogue);
        } else {
            dispatch->kernel_function(
                packed_a_block_ptr.GetRawPtr(), 0, { packed_a_block_ptr.Stride(0), packed_a_block_ptr.Stride(1) },
                packed_b_block_ptr.GetRawPtr(), 0, { packed_b_block_ptr.Stride(0), packed_b_block_ptr.Stride(1) },
                c_block_ptr.GetRawPtr(), 0, { c_block_ptr.Stride(0) * dispatch->mb, c_block_ptr.Stride(0) }, valid_m,
                valid_n, packed_a_block_ptr.Dim(1) * dispatch->kb, mi, ni, epilogue);
        },
        c_block_ptr.BlockedLayout() ? "kernel_repack_function" : "kernel_function", context, context->tid,
        { "N", std::to_string(valid_n) }, { "M", std::to_string(valid_m) },
        { "K", std::to_string(packed_a_block_ptr.Dim(1) * dispatch->kb) },
        { "block_wise_output", c_block_ptr.BlockedLayout() ? "true" : "false" });
}

template <typename T, typename = void> struct has_im2col : std::false_type {};

template <typename T>
struct has_im2col<T, std::void_t<decltype(std::declval<T>().Im2ColTransform)>> : std::true_type {};

template <typename T, typename = void> struct has_im2col_pack : std::false_type {};

template <typename T>
struct has_im2col_pack<T, std::void_t<decltype(std::declval<T>().Im2ColPackTransform)>> : std::true_type {};

struct MMT4DPrologueBase {};

template <class DispatchCls, class PrologueCls, MMT4DScheduleType schedule_type>
SPINE_FORCE_INLINE void ComputeMMT4DBlockThreaded(SpineComputeContext *  context,
                                                  SpineComputeDispatch * dispatch_raw,
                                                  BlockPtr<2> &          a_block_ptr,
                                                  BlockPtr<2> &          packed_b_block_ptr,
                                                  BlockPtr<2> &          c_block_ptr,
                                                  int64_t                m_start,
                                                  int64_t                m_end,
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

    int64_t gemm_m_tile        = dispatch->gemm_m_tile;
    int64_t gemm_n_tile        = dispatch->gemm_n_tile;
    int64_t output_reduce_size = c_block_ptr.Dim(0);

    [[maybe_unused]] const int64_t kc = ::spacemit::utils::ceil_divide(dispatch->gemm_k, dispatch->kb);

    [[maybe_unused]] const int64_t packed_a_block_size = dispatch->a_byte_size * dispatch->mb * dispatch->kb;
    [[maybe_unused]] const int64_t packed_b_block_size = dispatch->b_byte_size * dispatch->nb * dispatch->kb;

    [[maybe_unused]] auto nc_increase = gemm_n_tile / dispatch->nb;

    auto packed_a_block_ptr = makeBlockPtr<2>(a_block_ptr.DataType(), packed_a_buffer,
                                              ::spacemit::utils::ceil_divide(gemm_m_tile, dispatch->mb), kc,
                                              kc * packed_a_block_size, packed_a_block_size);

    auto packed_b_block_cache_ptr = packed_b_block_ptr;
    packed_b_block_cache_ptr.SetAddress(packed_b_buffer);

    [[maybe_unused]] auto im2col_a_block_ptr =
        makeBlockPtr<2>(a_block_ptr.DataType(), scratch_buffer, gemm_m_tile, dispatch->gemm_k,
                        dispatch->gemm_k * dispatch->a_byte_size, dispatch->a_byte_size);
    if constexpr (has_im2col<PrologueCls>::value) {
        im2col_a_block_ptr.Advance(m_start, 0);
        im2col_a_block_ptr.SetAddress(im2col_a_block_ptr.GetRawPtr());
    }
    if constexpr (schedule_type == MMT4DScheduleType::MN) {
        bool copy_pack_b = true;
        bool copy_once   = (n_end - n_start) <= gemm_n_tile;

        if (m_end <= m_start || n_end <= n_start) {
            return;
        }

        auto * a_ptr = a_block_ptr.GetRawPtr();
        for (int64_t mi = m_start; mi < m_end; mi += gemm_m_tile, c_block_ptr.Advance(gemm_m_tile, 0)) {
            int64_t cur_m_tile = std::min(gemm_m_tile, m_end - mi);
            int64_t mc         = ::spacemit::utils::ceil_divide(cur_m_tile, dispatch->mb);

            // pre load b
            packed_b_block_ptr.Reset();
            int64_t cur_n_tile = std::min(gemm_n_tile, n_end - n_start);
            int64_t nc         = ::spacemit::utils::ceil_divide(cur_n_tile, dispatch->nb);
            packed_b_block_cache_ptr.SetDim(0, nc);
            if (copy_pack_b && packed_b_block_cache_ptr.GetRawPtr()) {
                MMT4D_CopyPackB(context, dispatch, packed_b_block_ptr, packed_b_block_cache_ptr);
                if (copy_once) {
                    copy_pack_b = false;
                }
            }

            packed_a_block_ptr.SetDim(0, mc);

            if constexpr (has_im2col<PrologueCls>::value) {
                auto * im2col_a_block_ptr_tmp = im2col_a_block_ptr.GetRawPtr();

                for (size_t cur_mi = mi; cur_mi < (mi + cur_m_tile);) {
                    int64_t batch_id            = cur_mi / output_reduce_size;
                    int64_t cur_mi_in_batch     = cur_mi % output_reduce_size;
                    int64_t cur_m_tile_in_batch = std::min(cur_m_tile, output_reduce_size - cur_mi_in_batch);

                    auto * a_byte_ptr              = reinterpret_cast<uint8_t *>(a_ptr);
                    auto * im2col_a_block_byte_ptr = reinterpret_cast<uint8_t *>(im2col_a_block_ptr_tmp);
                    a_block_ptr.SetAddress(a_byte_ptr + batch_id * a_block_ptr.Dim(0) * a_block_ptr.Stride(0));
                    im2col_a_block_ptr.SetAddress(im2col_a_block_byte_ptr +
                                                  (cur_mi - mi) * im2col_a_block_ptr.Stride(0));

                    im2col_a_block_ptr.SetDim(0, cur_m_tile_in_batch);
                    SPINE_KERNEL_DEBUG_PROFILE(PrologueCls::Im2ColTransform(context, dispatch, a_block_ptr,
                                                                            im2col_a_block_ptr, cur_mi_in_batch),
                                               "im2col", context, context->tid, { "M", std::to_string(cur_m_tile) });
                    cur_mi += cur_m_tile_in_batch;
                }

                im2col_a_block_ptr.SetAddress(im2col_a_block_ptr_tmp);
                im2col_a_block_ptr.SetDim(0, cur_m_tile);
                MMT4D_CopyPackA(context, dispatch, im2col_a_block_ptr, packed_a_block_ptr);
                im2col_a_block_ptr.Advance(cur_m_tile, 0);

            } else if constexpr (has_im2col_pack<PrologueCls>::value) {
                SPINE_KERNEL_DEBUG_PROFILE(PrologueCls::Im2ColPackTransform(context, dispatch, a_block_ptr,
                                                                            packed_a_block_ptr, mi, cur_m_tile),
                                           "im2col_pack", context, context->tid, { "M", std::to_string(cur_m_tile) });
            } else {
                a_block_ptr.SetDim(0, cur_m_tile);
                MMT4D_CopyPackA(context, dispatch, a_block_ptr, packed_a_block_ptr);
                a_block_ptr.Advance(cur_m_tile, 0);
            }

            auto c_temp_block_ptr = c_block_ptr;
            for (int64_t ni = n_start; ni < n_end; c_temp_block_ptr.Advance(0, gemm_n_tile)) {
                if (packed_b_block_cache_ptr.GetRawPtr()) {
                    MMT4D_KernelCall(context, dispatch, packed_a_block_ptr, packed_b_block_cache_ptr, c_temp_block_ptr,
                                     cur_m_tile, cur_n_tile, mi, ni, epilogue);
                } else {
                    MMT4D_KernelCall(context, dispatch, packed_a_block_ptr, packed_b_block_ptr, c_temp_block_ptr,
                                     cur_m_tile, cur_n_tile, mi, ni, epilogue);
                }

                // next load b
                ni += gemm_n_tile;
                cur_n_tile = std::min(gemm_n_tile, n_end - ni);

                if (cur_n_tile > 0) {
                    nc = ::spacemit::utils::ceil_divide(cur_n_tile, dispatch->nb);
                    packed_b_block_ptr.Advance(nc_increase, 0);
                    packed_b_block_cache_ptr.SetDim(0, nc);
                    if (copy_pack_b && packed_b_block_cache_ptr.GetRawPtr()) {
                        MMT4D_CopyPackB(context, dispatch, packed_b_block_ptr, packed_b_block_cache_ptr);
                    }
                }
            }
        }
    } else if constexpr (schedule_type == MMT4DScheduleType::NM) {
        bool     copy_pack_a               = true;
        bool     copy_once                 = (m_end - m_start) <= gemm_m_tile;
        int64_t  n_loop_count              = ::spacemit::utils::ceil_divide(n_end - n_start, gemm_n_tile);
        int64_t  m_loop_count              = ::spacemit::utils::ceil_divide(m_end - m_start, gemm_m_tile);
        int64_t  n_loop_index              = 0;
        int64_t  packed_a_buffer_size_item = packed_a_block_ptr.Dim(0) * packed_a_block_ptr.Stride(0);
        int8_t * packed_a_buffer_cache     = nullptr;

        // Pack every m tile of A once in the first n step and copy it from this
        // per-thread cache in the later n steps. Enabled only when A is re-read
        // across n, there is more than one m tile (a single tile already stays in
        // packed_a_buffer via copy_once), and all m tiles fit the budget; other
        // shapes, typically very large k, re-pack A per n step as before. The m
        // loop bounds do not depend on n, so slot m_loop_index holds the same m
        // tile in every n step.
        // The budget is a per-thread memory cap, not a tuned threshold. It bounds
        // only the cache, which is placed after the packed A buffer this kernel
        // already allocates (packed_a_buffer_size); the threaded buffer is never
        // shrunk, so each thread keeps that buffer plus up to this much cache
        // resident for the rest of the session. packed_a_buffer_size_item is
        // read before the m loop narrows packed_a_block_ptr, so it is the full
        // m tile size, and every per-tile copy (mc <= full tile) fits its slot.
        const int64_t packed_a_cache_budget = 4 * 1024 * 1024;
        if (n_loop_count > 1 && m_loop_count > 1 && packed_a_buffer_size_item <= packed_a_cache_budget / m_loop_count) {
            const int64_t packed_a_cache_offset =
                ::spacemit::utils::ceil_align(dispatch->packed_a_buffer_size, int64_t{ SPINE_CACHE_LINE });
            int64_t packed_a_buffer_cache_size = m_loop_count * packed_a_buffer_size_item;
            ::spacemit::core::SpineThreadedBufAlloc(packed_a_cache_offset + packed_a_buffer_cache_size);
            packed_a_buffer_cache =
                reinterpret_cast<int8_t *>(::spacemit::core::SpineThreadedBufGet()) + packed_a_cache_offset;
            packed_a_buffer = tcm_buffer && dispatch->packed_a_to_tcm ?
                                  reinterpret_cast<int8_t *>(tcm_buffer) + dispatch->packed_a_offset :
                                  reinterpret_cast<int8_t *>(::spacemit::core::SpineThreadedBufGet());
            packed_a_block_ptr.SetAddress(packed_a_buffer);
        }

        if (m_end <= m_start || n_end <= n_start) {
            return;
        }

        for (int64_t ni = n_start; ni < n_end; ni += gemm_n_tile, packed_b_block_ptr.Advance(nc_increase, 0),
                     c_block_ptr.Advance(0, gemm_n_tile), n_loop_index += 1) {
            auto    cur_n_tile = std::min(gemm_n_tile, n_end - ni);
            int64_t nc         = ::spacemit::utils::ceil_divide(cur_n_tile, dispatch->nb);
            packed_b_block_cache_ptr.SetDim(0, nc);

            if (packed_b_block_cache_ptr.GetRawPtr()) {
                MMT4D_CopyPackB(context, dispatch, packed_b_block_ptr, packed_b_block_cache_ptr);
            }

            if constexpr (has_im2col<PrologueCls>::value) {
                im2col_a_block_ptr.Reset();
            } else {
                a_block_ptr.Reset();
            }

            auto    c_temp_block_ptr = c_block_ptr;
            int64_t m_loop_index     = 0;
            for (int64_t mi = m_start; mi < m_end;
                 mi += gemm_m_tile, c_temp_block_ptr.Advance(gemm_m_tile, 0), m_loop_index += 1) {
                auto    cur_m_tile = std::min(gemm_m_tile, m_end - mi);
                int64_t mc         = ::spacemit::utils::ceil_divide(cur_m_tile, dispatch->mb);

                packed_a_block_ptr.SetDim(0, mc);

                if (copy_pack_a) {
                    if constexpr (has_im2col<PrologueCls>::value) {
                        im2col_a_block_ptr.SetDim(0, cur_m_tile);
                        SPINE_KERNEL_DEBUG_PROFILE(
                            PrologueCls::Im2ColTransform(context, dispatch, a_block_ptr, im2col_a_block_ptr, mi),
                            "im2col", context, context->tid, { "M", std::to_string(cur_m_tile) });
                        MMT4D_CopyPackA(context, dispatch, im2col_a_block_ptr, packed_a_block_ptr);
                        im2col_a_block_ptr.Advance(cur_m_tile, 0);
                    } else if constexpr (has_im2col_pack<PrologueCls>::value) {
                        SPINE_THROW_EX("not implemented for im2col_pack");
                    } else {
                        a_block_ptr.SetDim(0, cur_m_tile);
                        MMT4D_CopyPackA(context, dispatch, a_block_ptr, packed_a_block_ptr,
                                        packed_a_buffer_cache ?
                                            packed_a_buffer_cache + m_loop_index * packed_a_buffer_size_item :
                                            nullptr,
                                        n_loop_index);
                        a_block_ptr.Advance(cur_m_tile, 0);
                    }
                    if (copy_once) {
                        copy_pack_a = false;
                    }
                }

                if (packed_b_block_cache_ptr.GetRawPtr()) {
                    MMT4D_KernelCall(context, dispatch, packed_a_block_ptr, packed_b_block_cache_ptr, c_temp_block_ptr,
                                     cur_m_tile, cur_n_tile, mi, ni, epilogue);
                } else {
                    MMT4D_KernelCall(context, dispatch, packed_a_block_ptr, packed_b_block_ptr, c_temp_block_ptr,
                                     cur_m_tile, cur_n_tile, mi, ni, epilogue);
                }
            }
        }
    }
    // else if constexpr (schedule_type == MMT4DScheduleType::NMShare) {
    //     for (int i = 0; i < nth; i++) {
    //         if (context->GetTCMBuffer(i) == nullptr) {
    //             packed_b_buffer = nullptr;
    //             break;
    //         }
    //     }

    //     bool copy_pack_a = true;
    //     bool copy_once   = (m_end - m_start) <= gemm_m_tile;

    //     const int64_t shared_n_threads   = nth / dispatch->gemm_n_thread;
    //     int64_t       ith_n              = ith % shared_n_threads;
    //     int64_t       shared_gemm_n_tile = gemm_n_tile * shared_n_threads;

    //     int64_t  n_loop_count              = ceil_divide(n_end - n_start, shared_gemm_n_tile);
    //     int64_t  m_loop_count              = ceil_divide(m_end - m_start, gemm_m_tile);
    //     int64_t  n_loop_index              = 0;
    //     int64_t  packed_a_buffer_size_item = packed_a_block_ptr.Dim(0) * packed_a_block_ptr.Stride(0);
    //     int8_t * packed_a_buffer_cache     = nullptr;
    //     if (n_loop_count > 1 && m_loop_count > 1 && packed_a_buffer_size_item >= (32 * 1024)) {
    //         int64_t packed_a_buffer_cache_size = m_loop_count * packed_a_buffer_size_item;
    //         ::spacemit::core::SpineThreadedBufAlloc(dispatch->packed_a_buffer_size + packed_a_buffer_cache_size);
    //         packed_a_buffer_cache =
    //             reinterpret_cast<int8_t *>(::spacemit::core::SpineThreadedBufGet()) + dispatch->packed_a_buffer_size;
    //         packed_a_buffer = tcm_buffer && dispatch->packed_a_to_tcm ?
    //                               reinterpret_cast<int8_t *>(tcm_buffer) + dispatch->packed_a_offset :
    //                               reinterpret_cast<int8_t *>(::spacemit::core::SpineThreadedBufGet());
    //         packed_a_block_ptr.SetAddress(packed_a_buffer);
    //     }

    //     for (int64_t ni = n_start; ni < n_end; ni += shared_gemm_n_tile,
    //                  packed_b_block_ptr.Advance(shared_gemm_n_tile / dispatch->nb, 0),
    //                  c_block_ptr.Advance(0, shared_gemm_n_tile), n_loop_index += 1) {
    //         auto cur_n_tile = std::min(shared_gemm_n_tile, n_end - ni);

    //         if (cur_n_tile < shared_gemm_n_tile) {
    //             gemm_n_tile        = ceil_align(ceil_divide(cur_n_tile, shared_n_threads), dispatch->nb);
    //             shared_gemm_n_tile = gemm_n_tile * shared_n_threads;
    //         }

    //         packed_b_block_cache_ptr.SetDim(0, ceil_divide(gemm_n_tile, dispatch->nb));
    //         packed_b_block_cache_ptr.SetAddress(packed_b_buffer);

    //         auto ith_n_packed_b_block_ptr = packed_b_block_ptr;
    //         auto ith_n_offset             = ith_n * gemm_n_tile;
    //         if (ith_n_offset < cur_n_tile && packed_b_block_cache_ptr.GetRawPtr()) {
    //             ith_n_packed_b_block_ptr.Advance(ith_n * gemm_n_tile / dispatch->nb, 0);
    //             MMT4D_CopyPackB(context, dispatch, ith_n_packed_b_block_ptr, packed_b_block_cache_ptr);
    //         }

    //         if constexpr (has_im2col<PrologueCls>::value) {
    //             im2col_a_block_ptr.Reset();
    //         } else {
    //             a_block_ptr.Reset();
    //         }

    //         auto    c_temp_block_ptr = c_block_ptr;
    //         int64_t m_loop_index     = 0;
    //         for (int64_t mi = m_start; mi < m_end; mi += gemm_m_tile) {
    //             auto    cur_m_tile = std::min(gemm_m_tile, m_end - mi);
    //             int64_t mc         = ceil_divide(cur_m_tile, dispatch->mb);

    //             packed_a_block_ptr.SetDim(0, mc);
    //             if (copy_pack_a) {
    //                 if constexpr (has_im2col<PrologueCls>::value) {
    //                     auto    im2col_a_block_ptr_copy = im2col_a_block_ptr;
    //                     auto    a_block_ptr_copy        = a_block_ptr;
    //                     int64_t batch_id_prev           = mi / output_reduce_size;
    //                     a_block_ptr_copy.Advance(batch_id_prev * a_block_ptr.Dim(0), 0);

    //                     for (int64_t cur_mi = mi; cur_mi < (mi + cur_m_tile);) {
    //                         int64_t batch_id            = cur_mi / output_reduce_size;
    //                         int64_t cur_mi_in_batch     = cur_mi % output_reduce_size;
    //                         int64_t cur_m_tile_in_batch = std::min(cur_m_tile, output_reduce_size - cur_mi_in_batch);
    //                         a_block_ptr_copy.Advance((batch_id - batch_id_prev) * a_block_ptr.Dim(0), 0);
    //                         batch_id_prev = batch_id;

    //                         im2col_a_block_ptr_copy.SetDim(0, cur_m_tile_in_batch);
    //                         SPINE_KERNEL_DEBUG_PROFILE(
    //                             PrologueCls::Im2ColTransform(context, dispatch, a_block_ptr_copy,
    //                                                          im2col_a_block_ptr_copy, cur_mi_in_batch),
    //                             "im2col", context, context->tid, { "M", std::to_string(cur_m_tile_in_batch) });
    //                         cur_mi += cur_m_tile_in_batch;
    //                         im2col_a_block_ptr_copy.Advance(cur_m_tile_in_batch, 0);
    //                     }

    //                     im2col_a_block_ptr.SetDim(0, cur_m_tile);
    //                     MMT4D_CopyPackA(context, dispatch, im2col_a_block_ptr, packed_a_block_ptr);
    //                     im2col_a_block_ptr.Advance(cur_m_tile, 0);
    //                 } else if constexpr (has_im2col_pack<PrologueCls>::value) {
    //                     SPINE_THROW_EX("not implemented for im2col_pack");
    //                 } else {
    //                     a_block_ptr.SetDim(0, cur_m_tile);
    //                     MMT4D_CopyPackA(context, dispatch, a_block_ptr, packed_a_block_ptr,
    //                                     packed_a_buffer_cache ?
    //                                         packed_a_buffer_cache + m_loop_index * packed_a_buffer_size_item :
    //                                         nullptr,
    //                                     n_loop_index);
    //                     a_block_ptr.Advance(cur_m_tile, 0);
    //                 }
    //                 if (copy_once) {
    //                     copy_pack_a = false;
    //                 }
    //             }

    //             if (m_loop_index == 0) {
    //                 context->LocalBarrier();
    //             }
    //             m_loop_index++;

    //             for (int64_t ith_n_inner = ith_n; ith_n_inner < (ith_n + shared_n_threads); ith_n_inner++) {
    //                 int64_t ith_n_inner_valid =
    //                     (ith_n_inner >= shared_n_threads ? ith_n_inner - shared_n_threads : ith_n_inner);
    //                 int64_t ith_n_inner_offset = gemm_n_tile * ith_n_inner_valid;
    //                 int64_t ith_n_tile         = std::min(cur_n_tile - ith_n_inner_offset, gemm_n_tile);

    //                 if (ith_n_tile <= 0) {
    //                     continue;
    //                 }

    //                 c_temp_block_ptr.Reset();
    //                 c_temp_block_ptr.Advance(mi - m_start, ith_n_inner_offset);

    //                 if (packed_b_block_cache_ptr.GetRawPtr()) {
    //                     auto * packed_b_buffer_cur =
    //                         reinterpret_cast<int8_t *>(context->GetTCMBuffer(ith_n_inner_valid)) +
    //                         dispatch->packed_b_offset;
    //                     packed_b_block_cache_ptr.SetAddress(packed_b_buffer_cur);

    //                     MMT4D_KernelCall(context, dispatch, packed_a_block_ptr, packed_b_block_cache_ptr,
    //                                      c_temp_block_ptr, cur_m_tile, ith_n_tile, mi, ni + ith_n_inner_offset,
    //                                      epilogue);
    //                 } else {
    //                     ith_n_packed_b_block_ptr.Reset();
    //                     ith_n_packed_b_block_ptr.Advance(ith_n_inner_offset / dispatch->nb, 0);
    //                     MMT4D_KernelCall(context, dispatch, packed_a_block_ptr, ith_n_packed_b_block_ptr,
    //                                      c_temp_block_ptr, cur_m_tile, ith_n_tile, mi, ni + ith_n_inner_offset,
    //                                      epilogue);
    //                 }
    //             }
    //         }

    //         if (m_start >= m_end) {
    //             context->LocalBarrier();
    //         }

    //         context->LocalBarrier();
    //     }
    // }
}

}  // namespace spacemit::operators
