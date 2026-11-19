// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_attention.h"
#include "backend/default_legacy/spine_compute_dispatch.h"
#include "backend/default_legacy/spine_tensor.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

struct SpineAttentionDispatch : public SpineComputeDispatch {
    bool Support(SpineDefaultLegacyGraphExecutor & ex, SpineOperator * op) override;
    void Dispatch(SpineDefaultLegacyGraphExecutor & ex, SpineOperator * op) override;
    void ReDispatch(SpineDefaultLegacyGraphExecutor & ex, SpineOperator * op) override;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override;

  protected:
    using SpineComputeDispatch::SpineComputeDispatch;

    void SelectMMT4DBlock(SpineDefaultLegacyGraphExecutor & ex);
    void EnsurePadBuffer(SpineDefaultLegacyGraphExecutor & ex);
    void ConfigureHeadParallel(SpineDefaultLegacyGraphExecutor & ex);
    void PlanWorkspaceAndRequest(SpineDefaultLegacyGraphExecutor & ex);

    template <typename T> uint64_t MakePackPadScalarU64() const;

    template <typename T>
    void RunMMT4DWithPackedAAndPrepackedV(const uint8_t *       packedA,
                                          int64_t               M,
                                          int64_t               K,
                                          const uint8_t *       packed_v_full,
                                          int64_t               nc_start_idx,
                                          int64_t               d_size,
                                          T *                   C,
                                          int64_t               C_row_stride_bytes,
                                          uint8_t *             packedB,
                                          SpineComputeContext * context) const;

    template <typename T>
    void PostProcessLogitsTile(T *     logits,
                               int64_t m_size,
                               int64_t n_size,
                               int64_t row_stride,
                               int64_t global_row_offset,
                               int64_t global_col_offset) const;

    void ExecuteStaticQuantized(SpineComputeContext *       context,
                                SpineOperatorPackedTensor & q_pkg,
                                SpineOperatorPackedTensor & k_pkg,
                                SpineOperatorPackedTensor & v_pkg,
                                SpineOperatorPackedTensor & o_pkg) const;

    template <typename T>
    void ExecuteTyped(SpineComputeContext *       context,
                      SpineOperatorPackedTensor & q_pkg,
                      SpineOperatorPackedTensor & k_pkg,
                      SpineOperatorPackedTensor & v_pkg,
                      SpineOperatorPackedTensor & o_pkg,
                      uint8_t *                   tcm_packBV,
                      uint8_t *                   tcm_reuse,
                      uint8_t *                   ws_qk_prob,
                      uint8_t *                   ws_v_transpose,
                      uint8_t *                   ws_packed_v) const;

    void ExecuteHeadParallel(SpineComputeContext *       context,
                             SpineOperatorPackedTensor & q_pkg,
                             SpineOperatorPackedTensor & k_pkg,
                             SpineOperatorPackedTensor & v_pkg,
                             SpineOperatorPackedTensor & o_pkg,
                             uint8_t *                   scratch) const;

  protected:
    int64_t QKHeadBaseOffsetElems(int64_t hid) const;
    int64_t KHeadBaseOffsetElems(int64_t kv_key) const;
    int64_t VHeadBaseOffsetElems(int64_t kv_key) const;
    int64_t OutputHeadBaseOffsetElems(int64_t hid) const;
    int64_t QKRowStrideElems() const;
    int64_t VRowStrideElems() const;
    int64_t VColStrideElems() const;
    int64_t OutputRowStrideElems() const;

  protected:
    // Legacy dispatch aliases. These are always Q-side values; the legacy
    // implementation is gated to equal Q/K/V geometry.
    int64_t          batch_{ 0 }, heads_{ 0 }, seq_{ 0 }, dim_{ 0 };
    int64_t          hidden_size_{ 0 };
    int64_t          kv_batch_{ 0 }, kv_heads_{ 0 }, kv_seq_{ 0 }, value_dim_{ 0 };
    int64_t          k_hidden_size_{ 0 }, v_hidden_size_{ 0 }, output_hidden_size_{ 0 };
    bool             uniform_qkv_geometry_{ true };
    bool             is_causal_{ false };
    bool             packed_qkv_layout_{ false };
    bool             value_transposed_layout_{ true };
    AttentionKVRoute kv_route_{};
    int64_t          qk_matmul_output_mode_{ 0 };
    float            scale_{ 1.0f };
    float            softcap_{ 0.0f };
    DLDataType       dtype_{ core::dtype::kUndefined };
    bool             static_quantized_{ false };
    DLDataType       q_input_dtype_{ core::dtype::kUndefined };
    DLDataType       k_input_dtype_{ core::dtype::kUndefined };
    DLDataType       v_input_dtype_{ core::dtype::kUndefined };
    DLDataType       o_output_dtype_{ core::dtype::kUndefined };

    SpineScalarQuantInfo internal_qk_qinfo_{};
    SpineScalarQuantInfo internal_prob_qinfo_{};

    mlir::speir::spekernel::spe_softmax_function_def                 softmax_kernel_{ nullptr };
    mlir::speir::spekernel::spe_softmax_quantize_single_function_def quantized_softmax_kernel_{ nullptr };
    mlir::speir::spekernel::spe_memcpy2d_function_def                memcpy2d_kernel_{ nullptr };
    int64_t                                                          softmax_cache_size_{ 0 };

    int64_t a_byte_size_{ 0 };
    int64_t b_byte_size_{ 0 };

    mlir::speir::spekernel::spe_pack_function_def  pack_a_function_{ nullptr };
    mlir::speir::spekernel::spe_pack_function_def  pack_b_function_{ nullptr };
    mlir::speir::spekernel::spe_pack_function_def  pack_v_kn_function_{ nullptr };
    mlir::speir::spekernel::spe_mmt4d_function_def kernel_function_{ nullptr };
    mlir::speir::spekernel::spe_mmt4d_function_def qk_kernel_function_{ nullptr };
    int32_t                                        q_input_zero_point_{ 0 };
    float                                          q_input_scale_{ 1.0f };
    float                                          k_input_scale_{ 1.0f };
    float                                          v_input_scale_{ 1.0f };
    float                                          o_output_scale_{ 1.0f };
    int32_t                                        o_output_zero_point_{ 0 };

    void *  pad_buffer_{ nullptr };
    int64_t pad_buffer_size_{ 0 };
    void *  quant_q_pad_buffer_{ nullptr };
    void *  quant_prob_pad_buffer_{ nullptr };
    int64_t quant_pad_buffer_size_{ 0 };
    void *  qk_scale_buffer_{ nullptr };
    void *  pv_scale_buffer_{ nullptr };
    int64_t qk_scale_buffer_size_{ 0 };
    int64_t pv_scale_buffer_size_{ 0 };

    int64_t m_tile_{ 16 };
    int64_t s_tile_per_thread_{ 0 };
    int64_t d_tile_{ 16 };
    int64_t max_rows_per_thread_{ 0 };

    bool      head_parallel_requested_{ false };
    bool      head_parallel_active_{ false };
    int64_t   head_packed_k_off_{ 0 };
    int64_t   head_packed_v_off_{ 0 };
    int64_t   head_score_off_{ 0 };
    int64_t   head_reuse_off_{ 0 };
    int64_t   head_scratch_bytes_{ 0 };
    int64_t   head_parallel_thread_count_{ 0 };
    SpineDims head_parallel_q_task_order_{};

    int64_t tcm_packedB1_off_{ 0 };
    int64_t tcm_reuse_off_{ 0 };
    int64_t tcm_reuse_size_{ 0 };
    int64_t tcm_per_thread_bytes_{ 0 };

    int64_t quant_packed_k_off_{ 0 };
    int64_t quant_packed_v_off_{ 0 };
    int64_t quant_packed_a_off_{ 0 };
    int64_t quant_qk_tile_off_{ 0 };
    int64_t quant_softmax_cache_off_{ 0 };
    int64_t quant_epilogue_off_{ 0 };

    int64_t quant_packed_k_size_{ 0 };
    int64_t quant_packed_v_size_{ 0 };
    int64_t quant_packed_a_size_{ 0 };
    int64_t quant_qk_tile_size_{ 0 };
    int64_t quant_epilogue_size_{ 0 };

    int64_t packedA2_size_{ 0 };

    int64_t packed_v_size_{ 0 };
    int64_t nc_v_full_{ 0 };
    int64_t kc_v_{ 0 };

    int64_t v_k_blocks_per_thread_{ 0 };
    int64_t packed_v_block_size_{ 0 };

    int64_t workspace_qk_off_{ 0 };
    int64_t workspace_v_transpose_off_{ 0 };
    int64_t workspace_v_transpose_size_{ 0 };
    int64_t workspace_packed_v_off_{ 0 };
    int64_t workspace_tcm_fallback_off_{ 0 };
    int64_t workspace_tcm_fallback_stride_{ 0 };
    int64_t workspace_total_bytes_{ 0 };

    mlir::speir::spekernel::spe_epilogue_params_t<float> epilogue_params_;
    void *                                               epilogue_ptr_{ nullptr };
    size_t                                               epilogue_type_{ 0 };
    mlir::speir::spekernel::spe_epilogue_params_t<float> qk_epilogue_params_;
    void *                                               qk_epilogue_ptr_{ nullptr };
    size_t                                               qk_epilogue_type_{ 0 };
    mlir::speir::spekernel::spe_epilogue_params_t<float> qk_quant_epilogue_template_{};
    mlir::speir::spekernel::spe_epilogue_params_t<float> pv_quant_epilogue_template_{};
};

struct SpineAttentionHeadParallelDispatch final : public SpineAttentionDispatch {
    using SpineAttentionDispatch::SpineAttentionDispatch;

    bool Support(SpineDefaultLegacyGraphExecutor & ex, SpineOperator * op) override;
    void Dispatch(SpineDefaultLegacyGraphExecutor & ex, SpineOperator * op) override;
};

struct SpineAttentionQuantizedDispatch final : public SpineAttentionDispatch {
    using SpineAttentionDispatch::SpineAttentionDispatch;

    bool Support(SpineDefaultLegacyGraphExecutor & ex, SpineOperator * op) override;
    void ReDispatch(SpineDefaultLegacyGraphExecutor & ex, SpineOperator * op) override;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override;
};

}  // namespace spacemit::operators
