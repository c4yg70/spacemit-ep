// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/impl/spine_compute_attention_impl.h"
#include "backend/default_legacy/impl/spine_compute_dense_impl.h"

#include "core/memory.h"

#include "backend/default_legacy/spine_attention.h"
#include "backend/default_legacy/spine_attention_head_parallel_schedule.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "utils/utils.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

namespace {

int64_t GetPerThreadTcmCapacityBytes(const SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    const size_t capacity = subgraph_executor.GetSharedMemSize();
    return capacity > static_cast<size_t>(std::numeric_limits<int64_t>::max()) ? std::numeric_limits<int64_t>::max() :
                                                                                 static_cast<int64_t>(capacity);
}

bool TrySelectHeadParallelAttentionPlan(const SpineDefaultLegacyGraphExecutor &   subgraph_executor,
                                        const HeadParallelAttentionProblem &      problem,
                                        const AttentionKVRoute &                  kv_route,
                                        const HeadParallelAttentionKernelConfig & config,
                                        HeadParallelAttentionScratchPlan &        plan) {
    if (!CanUseHeadParallelAttention(problem, kv_route)) {
        return false;
    }

    if (!TrySelectHeadParallelAttentionTilingPlan(config, problem, GetPerThreadTcmCapacityBytes(subgraph_executor),
                                                  plan)) {
        return false;
    }

    int64_t workspace_bytes = 0;
    return TryGetHeadParallelAttentionWorkspaceBytes(plan.scratch_bytes, problem.thread_count, workspace_bytes);
}

template <typename EpilogueScaleType>
static void InitQuantEpilogueNoBiasTemplate(mlir::speir::spekernel::spe_epilogue_params_t<float> & epilogue,
                                            float *                                                scale_buf,
                                            int64_t                                                nb,
                                            int32_t                                                output_zero_point,
                                            const SpineDType                                       out_dtype) {
    const int64_t scale_blk_stride = static_cast<int64_t>(nb * sizeof(EpilogueScaleType));

    epilogue.parameters.MMT4D.cols_sum                   = nullptr;
    epilogue.parameters.MMT4D.cols_sum_stride_0          = 0;
    epilogue.parameters.MMT4D.cols_sum_stride_1          = sizeof(int32_t);
    epilogue.parameters.MMT4D.rows_sum                   = nullptr;
    epilogue.parameters.MMT4D.rows_sum_stride_0          = 0;
    epilogue.parameters.MMT4D.rows_sum_stride_1          = sizeof(int32_t);
    epilogue.parameters.ReQuantAndDeQuant.zero_point     = output_zero_point;
    epilogue.parameters.ReQuantAndDeQuant.scale          = scale_buf;
    epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = scale_blk_stride;
    epilogue.parameters.ReQuantAndDeQuant.scale_stride_1 = sizeof(EpilogueScaleType);
    epilogue.parameters.AddBias.bias                     = nullptr;
    epilogue.parameters.AddBias.bias_stride_0            = 0;
    epilogue.parameters.AddBias.bias_stride_1            = 0;

    if (out_dtype == SpineDType::kInt8) {
        epilogue.parameters.MinMaxClip.min_value = std::numeric_limits<int8_t>::min();
        epilogue.parameters.MinMaxClip.max_value = std::numeric_limits<int8_t>::max();
    } else {
        epilogue.parameters.MinMaxClip.min_value = std::numeric_limits<int32_t>::min();
        epilogue.parameters.MinMaxClip.max_value = std::numeric_limits<int32_t>::max();
    }
    epilogue.parameters.MinMaxClip.f_min_value = -INFINITY;
    epilogue.parameters.MinMaxClip.f_max_value = INFINITY;
}

static uint64_t MakeQuantZeroPointU64(const SpineDType dtype, const int32_t zero_point) {
    uint64_t storage = 0;
    if (dtype == SpineDType::kInt8) {
        *(reinterpret_cast<int8_t *>(&storage)) = static_cast<int8_t>(zero_point);
    }
    return storage;
}

static void FillQuantPadBuffer(uint8_t * buffer, const int64_t size, const SpineDType dtype, const int32_t zero_point) {
    SPINE_EXPECT(dtype == SpineDType::kInt8, "quantized attention only supports s8 pad buffer");
    std::memset(buffer, static_cast<uint8_t>(MakeQuantZeroPointU64(dtype, zero_point) & 0xFF),
                static_cast<size_t>(size));
}

static mlir::speir::spekernel::spe_mmt4d_quantize_function_def GetQuantMMT4DKernel(
    const uint64_t           core_info_u64,
    const SpineDType         lhs_dtype,
    const SpineDType         rhs_dtype,
    const SpineDType         out_dtype,
    const std::array<int, 3> kernel_block,
    const size_t             epilogue_type) {
    const std::type_info * lhs_type = nullptr;
    const std::type_info * rhs_type = nullptr;
    const std::type_info * out_type = nullptr;

    if (lhs_dtype == SpineDType::kInt8) {
        lhs_type = &typeid(int8_t);
    }

    if (rhs_dtype == SpineDType::kInt8) {
        rhs_type = &typeid(int8_t);
    }

    if (out_dtype == SpineDType::kInt8) {
        out_type = &typeid(int8_t);
    }

    if (!lhs_type || !rhs_type || !out_type) {
        return nullptr;
    }

    return mlir::speir::spekernel::get_spe_mmt4d_quantize_function(core_info_u64, *lhs_type, *rhs_type, *out_type,
                                                                   kernel_block, false, epilogue_type);
}

static int64_t GetQuantAttentionEpilogueSize(const int64_t n, const int64_t m, const int64_t nb, const int64_t mb) {
    const int64_t nc = ::spacemit::utils::ceil_divide<int64_t>(n, nb);
    const int64_t mc = ::spacemit::utils::ceil_divide<int64_t>(m, mb);
    return ::spacemit::utils::ceil_align<int64_t>(nc * nb * (int64_t) sizeof(int32_t), SPINE_CACHE_LINE) +
           ::spacemit::utils::ceil_align<int64_t>(mc * mb * (int64_t) sizeof(int32_t), SPINE_CACHE_LINE);
}

}  // namespace

// ------------------- member helpers -------------------

int64_t SpineAttentionDispatch::QKHeadBaseOffsetElems(int64_t hid) const {
    const int64_t qk_head_stride = seq_ * dim_;
    if (!packed_qkv_layout_) {
        return hid * qk_head_stride;
    }

    const int64_t batch_idx = hid / heads_;
    const int64_t head_idx  = hid % heads_;
    return batch_idx * seq_ * hidden_size_ + head_idx * dim_;
}

int64_t SpineAttentionDispatch::KHeadBaseOffsetElems(int64_t kv_key) const {
    const int64_t source_batch = kv_key / kv_heads_;
    const int64_t head_idx     = kv_key % kv_heads_;
    if (!packed_qkv_layout_) {
        return kv_key * kv_seq_ * dim_;
    }
    return source_batch * kv_seq_ * k_hidden_size_ + head_idx * dim_;
}

int64_t SpineAttentionDispatch::VHeadBaseOffsetElems(int64_t kv_key) const {
    const int64_t source_batch = kv_key / kv_heads_;
    const int64_t head_idx     = kv_key % kv_heads_;
    if (!packed_qkv_layout_) {
        if (value_transposed_layout_) {
            return kv_key * value_dim_ * kv_seq_;
        }
        return kv_key * kv_seq_ * value_dim_;
    }

    return source_batch * kv_seq_ * v_hidden_size_ + head_idx * value_dim_;
}

int64_t SpineAttentionDispatch::OutputHeadBaseOffsetElems(int64_t hid) const {
    const int64_t output_head_stride = seq_ * value_dim_;
    if (!packed_qkv_layout_) {
        return hid * output_head_stride;
    }

    const int64_t batch_idx = hid / heads_;
    const int64_t head_idx  = hid % heads_;
    return batch_idx * seq_ * output_hidden_size_ + head_idx * value_dim_;
}

int64_t SpineAttentionDispatch::QKRowStrideElems() const {
    return packed_qkv_layout_ ? hidden_size_ : dim_;
}

int64_t SpineAttentionDispatch::VRowStrideElems() const {
    if (value_transposed_layout_) {
        return kv_seq_;
    }
    return 1;
}

int64_t SpineAttentionDispatch::VColStrideElems() const {
    if (value_transposed_layout_) {
        return 1;
    }
    return packed_qkv_layout_ ? v_hidden_size_ : value_dim_;
}

int64_t SpineAttentionDispatch::OutputRowStrideElems() const {
    return packed_qkv_layout_ ? output_hidden_size_ : value_dim_;
}

void SpineAttentionDispatch::SelectMMT4DBlock(SpineDefaultLegacyGraphExecutor & /*ex*/) {
    mb = nb = kb = 0;

    if (dtype_ == SpineDType::kFloat32) {
        if (vlen == 256) {
            kb = 8;
            mb = 8;
            nb = 16;
        } else if (vlen == 1024) {
            kb = 8;
            mb = 8;
            nb = 32;
        } else {
            kb = 8;
            mb = 8;
            nb = 16;
        }
    } else if (dtype_ == SpineDType::kFloat16) {
        if (vlen == 256) {
            kb = 8;
            mb = 8;
            nb = 16;
        } else if (vlen == 1024) {
            kb = 8;
            mb = 16;
            nb = 32;
        } else {
            kb = 8;
            mb = 8;
            nb = 16;
        }
    } else if (dtype_ == SpineDType::kInt8) {
        if (vlen == 256) {
            kb = 8;
            mb = 8;
            nb = 16;
        } else if (vlen == 1024) {
            kb = 16;
            mb = 16;
            nb = 32;
        } else {
            kb = 8;
            mb = 8;
            nb = 16;
        }
    }

    SPINE_EXPECT(mb > 0 && nb > 0 && kb > 0, "Attention cannot find MMT4D config for vlen {} dtype {}", vlen,
                 ::spacemit::core::SpineDTypeToString(dtype_));
}

void SpineAttentionDispatch::ConfigureHeadParallel(SpineDefaultLegacyGraphExecutor & ex) {
    head_parallel_active_       = false;
    m_tile_                     = 0;
    head_packed_k_off_          = 0;
    head_packed_v_off_          = 0;
    head_score_off_             = 0;
    head_reuse_off_             = 0;
    head_scratch_bytes_         = 0;
    head_parallel_thread_count_ = 0;
    head_parallel_q_task_order_.clear();

    if (!head_parallel_requested_) {
        return;
    }

    const int64_t                      thread_count = GetThreadNum(ex);
    const HeadParallelAttentionProblem problem{
        batch_,       kv_batch_,      heads_,         kv_heads_,           seq_,         kv_seq_,      dim_, value_dim_,
        hidden_size_, k_hidden_size_, v_hidden_size_, output_hidden_size_, thread_count, a_byte_size_,
    };
    const bool supported_operator =
        ex.GetCoreArchID() == SpineCoreArchID::CoreArchA100 && dtype_ == SpineDType::kFloat16 &&
        q_input_dtype_ == SpineDType::kFloat16 && k_input_dtype_ == SpineDType::kFloat16 &&
        v_input_dtype_ == SpineDType::kFloat16 && o_output_dtype_ == SpineDType::kFloat16 && !static_quantized_ &&
        !is_causal_ && softcap_ <= 0.0f && qk_matmul_output_mode_ == 0 && std::isfinite(scale_) && pack_a_function_ &&
        pack_b_function_ && pack_v_kn_function_ && kernel_function_ && qk_kernel_function_ && softmax_kernel_;
    if (!supported_operator) {
        return;
    }

    HeadParallelAttentionKernelConfig kernel_config;
    if (!TryGetHeadParallelAttentionKernelConfig(kv_seq_, kernel_config) || mb != kernel_config.m_block ||
        nb != kernel_config.n_block || kb != kernel_config.k_block ||
        a_byte_size_ != kernel_config.packed_a_element_bytes || b_byte_size_ != kernel_config.packed_b_element_bytes ||
        a_byte_size_ != kernel_config.score_element_bytes) {
        return;
    }

    HeadParallelAttentionScratchPlan scratch_plan;
    if (!TrySelectHeadParallelAttentionPlan(ex, problem, kv_route_, kernel_config, scratch_plan)) {
        return;
    }
    head_parallel_q_task_order_ = BuildHeadParallelKVGroupedQTaskOrder(kv_route_);

    m_tile_                     = scratch_plan.m_tile;
    head_packed_k_off_          = scratch_plan.packed_k_offset;
    head_packed_v_off_          = scratch_plan.packed_v_offset;
    head_score_off_             = scratch_plan.score_offset;
    head_reuse_off_             = scratch_plan.reuse_offset;
    head_scratch_bytes_         = scratch_plan.scratch_bytes;
    softmax_cache_size_         = scratch_plan.softmax_cache_bytes;
    head_parallel_thread_count_ = thread_count;
    head_parallel_active_       = true;
}

void SpineAttentionDispatch::EnsurePadBuffer(SpineDefaultLegacyGraphExecutor & ex) {
    const int64_t pad_elems  = std::max({ seq_, kv_seq_, dim_, value_dim_ });
    const int64_t need_bytes = pad_elems * a_byte_size_;

    if (pad_buffer_ == nullptr || pad_buffer_size_ < need_bytes) {
        if (pad_buffer_ != nullptr) {
            ex.ReleaseData(pad_buffer_);
            pad_buffer_      = nullptr;
            pad_buffer_size_ = 0;
        }
        pad_buffer_      = ex.AllocateData((size_t) need_bytes);
        pad_buffer_size_ = need_bytes;
        std::memset(pad_buffer_, 0, (size_t) pad_buffer_size_);
    }

    if (static_quantized_) {
        if (quant_q_pad_buffer_ == nullptr || quant_pad_buffer_size_ < need_bytes) {
            if (quant_q_pad_buffer_ != nullptr) {
                ex.ReleaseData(quant_q_pad_buffer_);
                quant_q_pad_buffer_ = nullptr;
            }
            if (quant_prob_pad_buffer_ != nullptr) {
                ex.ReleaseData(quant_prob_pad_buffer_);
                quant_prob_pad_buffer_ = nullptr;
            }
            quant_q_pad_buffer_    = ex.AllocateData((size_t) need_bytes);
            quant_prob_pad_buffer_ = ex.AllocateData((size_t) need_bytes);
            quant_pad_buffer_size_ = need_bytes;
        }
        FillQuantPadBuffer(reinterpret_cast<uint8_t *>(quant_q_pad_buffer_), need_bytes, q_input_dtype_,
                           q_input_zero_point_);
        FillQuantPadBuffer(reinterpret_cast<uint8_t *>(quant_prob_pad_buffer_), need_bytes, internal_prob_qinfo_.dtype,
                           internal_prob_qinfo_.zero_point);

        const int64_t qk_nc = ::spacemit::utils::ceil_divide<int64_t>(seq_, nb);
        const int64_t pv_nc = ::spacemit::utils::ceil_divide<int64_t>(dim_, nb);
        const int64_t qk_scale_bytes =
            ::spacemit::utils::ceil_align<int64_t>(qk_nc * nb * (int64_t) sizeof(float), SPINE_CACHE_LINE);
        const int64_t pv_scale_bytes =
            ::spacemit::utils::ceil_align<int64_t>(pv_nc * nb * (int64_t) sizeof(float), SPINE_CACHE_LINE);
        if (qk_scale_buffer_ == nullptr || qk_scale_buffer_size_ < qk_scale_bytes) {
            if (qk_scale_buffer_ != nullptr) {
                ex.ReleaseData(qk_scale_buffer_);
            }
            qk_scale_buffer_      = ex.AllocateData((size_t) qk_scale_bytes);
            qk_scale_buffer_size_ = qk_scale_bytes;
        }
        if (pv_scale_buffer_ == nullptr || pv_scale_buffer_size_ < pv_scale_bytes) {
            if (pv_scale_buffer_ != nullptr) {
                ex.ReleaseData(pv_scale_buffer_);
            }
            pv_scale_buffer_      = ex.AllocateData((size_t) pv_scale_bytes);
            pv_scale_buffer_size_ = pv_scale_bytes;
        }

        std::memset(&qk_quant_epilogue_template_, 0, sizeof(qk_quant_epilogue_template_));
        std::memset(&pv_quant_epilogue_template_, 0, sizeof(pv_quant_epilogue_template_));
        InitQuantEpilogueNoBiasTemplate<float>(qk_quant_epilogue_template_, reinterpret_cast<float *>(qk_scale_buffer_),
                                               nb, internal_qk_qinfo_.zero_point, internal_qk_qinfo_.dtype);
        InitQuantEpilogueNoBiasTemplate<float>(pv_quant_epilogue_template_, reinterpret_cast<float *>(pv_scale_buffer_),
                                               nb, o_output_zero_point_, o_output_dtype_);
    }
}

void SpineAttentionDispatch::PlanWorkspaceAndRequest(SpineDefaultLegacyGraphExecutor & ex) {
    const int64_t tn = GetThreadNum(ex);

    if (static_quantized_) {
        m_tile_ = std::min<int64_t>(256, seq_);
        m_tile_ = ::spacemit::utils::ceil_align<int64_t>(m_tile_, mb);

        const int64_t mc_qk               = ::spacemit::utils::ceil_divide<int64_t>(m_tile_, mb);
        const int64_t kc_qk               = ::spacemit::utils::ceil_divide<int64_t>(dim_, kb);
        const int64_t nc_qk               = ::spacemit::utils::ceil_divide<int64_t>(seq_, nb);
        const int64_t mc_pv               = ::spacemit::utils::ceil_divide<int64_t>(m_tile_, mb);
        const int64_t kc_pv               = ::spacemit::utils::ceil_divide<int64_t>(seq_, kb);
        const int64_t nc_pv               = ::spacemit::utils::ceil_divide<int64_t>(dim_, nb);
        const int64_t qk_tile_stride      = seq_;
        const int64_t out_tile_stride     = dim_;
        const int64_t packed_a_block_size = mb * kb;
        const int64_t packed_b_block_size = nb * kb;

        quant_packed_k_size_ =
            ::spacemit::utils::ceil_align<int64_t>(nc_qk * kc_qk * packed_b_block_size, SPINE_CACHE_LINE);
        quant_packed_v_size_ =
            ::spacemit::utils::ceil_align<int64_t>(nc_pv * kc_pv * packed_b_block_size, SPINE_CACHE_LINE);
        quant_packed_a_size_ = ::spacemit::utils::ceil_align<int64_t>(
            std::max(mc_qk * kc_qk, mc_pv * kc_pv) * packed_a_block_size, SPINE_CACHE_LINE);
        quant_qk_tile_size_ = ::spacemit::utils::ceil_align<int64_t>(
            m_tile_ * std::max(qk_tile_stride, out_tile_stride), SPINE_CACHE_LINE);
        softmax_cache_size_ =
            ::spacemit::utils::ceil_align<int64_t>((seq_ + 1) * (int64_t) sizeof(float), SPINE_CACHE_LINE);
        quant_epilogue_size_ =
            ::spacemit::utils::ceil_align<int64_t>(std::max(GetQuantAttentionEpilogueSize(seq_, m_tile_, nb, mb),
                                                            GetQuantAttentionEpilogueSize(dim_, m_tile_, nb, mb)),
                                                   SPINE_CACHE_LINE);

        int64_t off              = 0;
        quant_packed_k_off_      = off;
        off                      = ::spacemit::utils::ceil_align<int64_t>(off + quant_packed_k_size_, SPINE_CACHE_LINE);
        quant_packed_v_off_      = off;
        off                      = ::spacemit::utils::ceil_align<int64_t>(off + quant_packed_v_size_, SPINE_CACHE_LINE);
        quant_packed_a_off_      = off;
        off                      = ::spacemit::utils::ceil_align<int64_t>(off + quant_packed_a_size_, SPINE_CACHE_LINE);
        quant_qk_tile_off_       = off;
        off                      = ::spacemit::utils::ceil_align<int64_t>(off + quant_qk_tile_size_, SPINE_CACHE_LINE);
        quant_softmax_cache_off_ = off;
        off                      = ::spacemit::utils::ceil_align<int64_t>(off + softmax_cache_size_, SPINE_CACHE_LINE);
        quant_epilogue_off_      = off;
        off                      = ::spacemit::utils::ceil_align<int64_t>(off + quant_epilogue_size_, SPINE_CACHE_LINE);

        tcm_per_thread_bytes_       = off;
        workspace_tcm_fallback_off_ = 0;
        workspace_tcm_fallback_stride_ =
            ::spacemit::utils::ceil_align<int64_t>(tcm_per_thread_bytes_, SPINE_CACHE_LINE);
        workspace_total_bytes_ = workspace_tcm_fallback_stride_ * tn;

        workspace_qk_off_           = 0;
        workspace_v_transpose_off_  = 0;
        workspace_v_transpose_size_ = 0;
        workspace_packed_v_off_     = 0;

        ex.AllocateWorkspaceBuffer((size_t) workspace_total_bytes_);
        return;
    }

    if (head_parallel_active_) {
        SPINE_EXPECT(m_tile_ > 0 && head_scratch_bytes_ > 0, "head-parallel Attention has an invalid scratch plan");
        SPINE_EXPECT(head_scratch_bytes_ <= GetPerThreadTcmCapacityBytes(ex),
                     "head-parallel Attention scratch plan no longer fits per-thread TCM");

        tcm_per_thread_bytes_          = head_scratch_bytes_;
        workspace_tcm_fallback_off_    = 0;
        workspace_tcm_fallback_stride_ = head_scratch_bytes_;
        SPINE_EXPECT(
            TryGetHeadParallelAttentionWorkspaceBytes(workspace_tcm_fallback_stride_, tn, workspace_total_bytes_),
            "head-parallel Attention workspace size overflow");
        workspace_qk_off_           = 0;
        workspace_v_transpose_off_  = 0;
        workspace_v_transpose_size_ = 0;
        workspace_packed_v_off_     = 0;

        ex.AllocateWorkspaceBuffer((size_t) workspace_total_bytes_);
        return;
    }

    const int64_t elem_bytes = a_byte_size_;

    constexpr int64_t M_TILE_MAX = 128;
    constexpr int64_t D_TILE_MAX = 32;

    m_tile_ = std::min(M_TILE_MAX, seq_);
    m_tile_ = ::spacemit::utils::ceil_align<int64_t>(m_tile_, mb);

    s_tile_per_thread_ = ::spacemit::utils::ceil_divide<int64_t>(seq_, tn);

    d_tile_ = std::min(D_TILE_MAX, dim_);

    max_rows_per_thread_ = ::spacemit::utils::ceil_divide<int64_t>(m_tile_, tn);

    const int64_t d_tile_aligned = ::spacemit::utils::ceil_align<int64_t>(d_tile_, nb);
    nc_v_full_                   = ::spacemit::utils::ceil_divide<int64_t>(dim_, nb);
    kc_v_                        = ::spacemit::utils::ceil_divide<int64_t>(seq_, kb);

    const int64_t packed_b_block_size = elem_bytes * nb * kb;
    packed_v_block_size_              = kc_v_ * packed_b_block_size;
    packed_v_size_                    = nc_v_full_ * packed_v_block_size_;

    v_k_blocks_per_thread_ = ::spacemit::utils::ceil_divide<int64_t>(kc_v_, tn);

    const int64_t s_tile_aligned = ::spacemit::utils::ceil_align<int64_t>(s_tile_per_thread_, nb);
    const int64_t m_tile_aligned = ::spacemit::utils::ceil_align<int64_t>(m_tile_, mb);

    const int64_t mc1 = ::spacemit::utils::ceil_divide<int64_t>(m_tile_aligned, mb);
    const int64_t nc1 = ::spacemit::utils::ceil_divide<int64_t>(s_tile_aligned, nb);
    const int64_t kc1 = ::spacemit::utils::ceil_divide<int64_t>(dim_, kb);

    const int64_t max_rows_aligned = ::spacemit::utils::ceil_align<int64_t>(max_rows_per_thread_, mb);
    const int64_t mc2              = ::spacemit::utils::ceil_divide<int64_t>(max_rows_aligned, mb);
    const int64_t nc2              = ::spacemit::utils::ceil_divide<int64_t>(d_tile_aligned, nb);
    const int64_t kc2              = ::spacemit::utils::ceil_divide<int64_t>(seq_, kb);

    const int64_t packed_a_block_size = elem_bytes * mb * kb;

    const int64_t packedA1_bytes = mc1 * kc1 * packed_a_block_size;
    const int64_t packedB1_bytes = nc1 * kc1 * packed_b_block_size;
    const int64_t packedA2_bytes = mc2 * kc2 * packed_a_block_size;
    const int64_t packedB2_bytes = nc2 * kc2 * packed_b_block_size;

    softmax_cache_size_ =
        ::spacemit::utils::ceil_align<int64_t>((seq_ + 1) * (int64_t) sizeof(float), SPINE_CACHE_LINE);

    packedA2_size_ = packedA2_bytes;

    const int64_t reuse_option1 = ::spacemit::utils::ceil_align<int64_t>(packedA1_bytes, SPINE_CACHE_LINE);
    const int64_t reuse_option2 = ::spacemit::utils::ceil_align<int64_t>(softmax_cache_size_, SPINE_CACHE_LINE);
    const int64_t reuse_option3 =
        ::spacemit::utils::ceil_align<int64_t>(packedA2_bytes + packedB2_bytes, SPINE_CACHE_LINE);
    tcm_reuse_size_ = std::max({ reuse_option1, reuse_option2, reuse_option3 });

    int64_t tcm_off = 0;

    tcm_packedB1_off_ = tcm_off;
    tcm_off           = ::spacemit::utils::ceil_align<int64_t>(tcm_off + packedB1_bytes, SPINE_CACHE_LINE);

    tcm_reuse_off_ = tcm_off;
    tcm_off        = ::spacemit::utils::ceil_align<int64_t>(tcm_off + tcm_reuse_size_, SPINE_CACHE_LINE);

    const int64_t packV_slice_bytes = ::spacemit::utils::ceil_align<int64_t>(
        nc_v_full_ * v_k_blocks_per_thread_ * packed_b_block_size, SPINE_CACHE_LINE);

    tcm_per_thread_bytes_          = std::max(tcm_off, packV_slice_bytes);
    workspace_tcm_fallback_stride_ = ::spacemit::utils::ceil_align<int64_t>(tcm_per_thread_bytes_, SPINE_CACHE_LINE);

    const int64_t qk_result_bytes = m_tile_ * seq_ * elem_bytes;
    if (packed_qkv_layout_ && !value_transposed_layout_) {
        const int64_t v_matrix_bytes =
            ::spacemit::utils::ceil_align<int64_t>(dim_ * seq_ * elem_bytes, SPINE_CACHE_LINE);
        workspace_v_transpose_size_ = v_matrix_bytes * 2;
    } else {
        workspace_v_transpose_size_ = 0;
    }

    workspace_qk_off_          = 0;
    workspace_v_transpose_off_ = ::spacemit::utils::ceil_align<int64_t>(qk_result_bytes, SPINE_CACHE_LINE);
    workspace_packed_v_off_    = workspace_v_transpose_off_ + workspace_v_transpose_size_;
    workspace_tcm_fallback_off_ =
        workspace_packed_v_off_ + ::spacemit::utils::ceil_align<int64_t>(packed_v_size_, SPINE_CACHE_LINE);
    workspace_total_bytes_ = workspace_tcm_fallback_off_ + workspace_tcm_fallback_stride_ * tn;

    ex.AllocateWorkspaceBuffer((size_t) workspace_total_bytes_);
}

template <typename T> uint64_t SpineAttentionDispatch::MakePackPadScalarU64() const {
    uint64_t pad = 0;
    if constexpr (std::is_same_v<T, float>) {
        *reinterpret_cast<float *>(&pad) = 0.0f;
    } else if constexpr (std::is_same_v<T, _spe_fp16_>) {
        *reinterpret_cast<_spe_fp16_ *>(&pad) = (_spe_fp16_) 0.0f;
    }
    return pad;
}

template <typename T>
void SpineAttentionDispatch::RunMMT4DWithPackedAAndPrepackedV(const uint8_t *       packedA,
                                                              int64_t               M,
                                                              int64_t               K,
                                                              const uint8_t *       packed_v_full,
                                                              int64_t               nc_start_idx,
                                                              int64_t               d_size,
                                                              T *                   C,
                                                              int64_t               C_row_stride_bytes,
                                                              uint8_t *             packedB,
                                                              SpineComputeContext * context) const {
    if (M <= 0 || d_size <= 0 || K <= 0) {
        return;
    }

    const int64_t elem_bytes = sizeof(T);
    const int64_t mc         = ::spacemit::utils::ceil_divide<int64_t>(M, mb);
    const int64_t nc         = ::spacemit::utils::ceil_divide<int64_t>(d_size, nb);
    const int64_t kc         = ::spacemit::utils::ceil_divide<int64_t>(K, kb);

    const int64_t packed_a_block_size = elem_bytes * mb * kb;
    const int64_t packed_b_block_size = elem_bytes * nb * kb;

    const int64_t packedA_stride0 = kc * packed_a_block_size;
    const int64_t packedA_stride1 = packed_a_block_size;
    const int64_t packedB_stride0 = kc * packed_b_block_size;
    const int64_t packedB_stride1 = packed_b_block_size;

    const int64_t v_slice_offset = nc_start_idx * packed_v_block_size_;
    const int64_t v_slice_size   = nc * kc * packed_b_block_size;

    SPINE_KERNEL_DEBUG_PROFILE(spe_memcpy(packedB, packed_v_full + v_slice_offset, v_slice_size), "memcpy_V", context,
                               context->tid, {});

    SPINE_KERNEL_DEBUG_PROFILE(
        kernel_function_((void *) packedA, 0, std::array<int64_t, 2>{ packedA_stride0, packedA_stride1 },
                         (void *) packedB, 0, std::array<int64_t, 2>{ packedB_stride0, packedB_stride1 }, (void *) C, 0,
                         std::array<int64_t, 2>{ C_row_stride_bytes * mb, C_row_stride_bytes }, M, d_size, kc * kb, 0,
                         0, epilogue_ptr_),
        "Gemm2", context, context->tid, {});
}

template <typename T>
void SpineAttentionDispatch::PostProcessLogitsTile(T *     logits,
                                                   int64_t m_size,
                                                   int64_t n_size,
                                                   int64_t row_stride,
                                                   int64_t global_row_offset,
                                                   int64_t global_col_offset) const {
    const bool need_causal  = is_causal_;
    const bool need_softcap = (softcap_ > 0.0f);

    for (int64_t i = 0; i < m_size; ++i) {
        T *           row      = logits + i * row_stride;
        const int64_t global_i = global_row_offset + i;

        for (int64_t j = 0; j < n_size; ++j) {
            const int64_t global_j = global_col_offset + j;

            if (need_causal && global_j > global_i) {
                row[j] = static_cast<T>(-INFINITY);
            } else {
                float x = static_cast<float>(row[j]) * scale_;
                if (need_softcap) {
                    x = softcap_ * std::tanh(x / softcap_);
                }
                row[j] = static_cast<T>(x);
            }
        }
    }
}

template <typename T>
void SpineAttentionDispatch::ExecuteTyped(SpineComputeContext *       context,
                                          SpineOperatorPackedTensor & q_pkg,
                                          SpineOperatorPackedTensor & k_pkg,
                                          SpineOperatorPackedTensor & v_pkg,
                                          SpineOperatorPackedTensor & o_pkg,
                                          uint8_t *                   tcm_packBV,
                                          uint8_t *                   tcm_reuse,
                                          uint8_t *                   ws_qk_prob,
                                          uint8_t *                   ws_v_transpose,
                                          uint8_t *                   ws_packed_v) const {
    const T * Q = q_pkg.tensor->GetBuffer<T>();
    const T * K = k_pkg.tensor->GetBuffer<T>();
    const T * V = v_pkg.tensor->GetBuffer<T>();
    T *       O = o_pkg.tensor->GetBuffer<T>();

    T * qk_prob_buf = reinterpret_cast<T *>(ws_qk_prob);

    const int64_t total_heads          = batch_ * heads_;
    const int64_t ith                  = context->tid;
    const int64_t nth                  = context->tnum;
    const int64_t elem_bytes           = sizeof(T);
    const int64_t qk_row_stride        = QKRowStrideElems();
    const int64_t v_row_stride         = VRowStrideElems();
    const int64_t v_col_stride         = VColStrideElems();
    const int64_t out_row_stride       = OutputRowStrideElems();
    const bool materialize_v_transpose = packed_qkv_layout_ && !value_transposed_layout_ && ws_v_transpose != nullptr;

    const int64_t k_start = ith * s_tile_per_thread_;
    const int64_t k_end   = std::min(k_start + s_tile_per_thread_, seq_);
    const int64_t k_size  = (k_start < seq_) ? (k_end - k_start) : 0;

    const int64_t num_d_tiles = ::spacemit::utils::ceil_divide<int64_t>(dim_, d_tile_);

    const int64_t s_tile_aligned      = ::spacemit::utils::ceil_align<int64_t>(s_tile_per_thread_, nb);
    const int64_t nc1                 = ::spacemit::utils::ceil_divide<int64_t>(s_tile_aligned, nb);
    const int64_t kc1                 = ::spacemit::utils::ceil_divide<int64_t>(dim_, kb);
    const int64_t packed_b_block_size = elem_bytes * nb * kb;
    const int64_t packedB1_stride0    = kc1 * packed_b_block_size;
    const int64_t packedB1_stride1    = packed_b_block_size;

    const int64_t packedV_stride1 = packed_b_block_size;

    const bool use_fast_path = !is_causal_ && (softcap_ <= 0.0f);
    auto       qk_kernel     = use_fast_path ? qk_kernel_function_ : kernel_function_;
    void *     qk_epilogue   = use_fast_path ? qk_epilogue_ptr_ : epilogue_ptr_;

    const int64_t v_k_block_start = ith * v_k_blocks_per_thread_;
    const int64_t v_k_block_end   = std::min(v_k_block_start + v_k_blocks_per_thread_, kc_v_);
    const int64_t v_k_block_count = (v_k_block_start < kc_v_) ? (v_k_block_end - v_k_block_start) : 0;

    const int64_t v_col_start           = v_k_block_start * kb;
    const int64_t v_col_end             = std::min(v_k_block_end * kb, seq_);
    const int64_t v_col_count           = (v_col_start < seq_) ? (v_col_end - v_col_start) : 0;
    const int64_t v_slice_offset        = v_k_block_start * packed_b_block_size;
    const int64_t v_slice_bytes         = v_k_block_count * packed_b_block_size;
    const int64_t packedV_slice_stride0 = v_k_block_count * packed_b_block_size;

    const int64_t qk_prob_row_stride       = seq_;
    const int64_t qk_prob_row_stride_bytes = qk_prob_row_stride * elem_bytes;
    const int64_t qk_src_row_stride_bytes  = qk_row_stride * elem_bytes;
    const int64_t out_row_stride_bytes     = out_row_stride * elem_bytes;

    const uint64_t pad_u64 = MakePackPadScalarU64<T>();

    for (int64_t hid = 0; hid < total_heads; ++hid) {
        const int64_t kv_key = kv_route_.KVKey(hid);
        const int64_t q_base = QKHeadBaseOffsetElems(hid);
        const int64_t k_base = KHeadBaseOffsetElems(kv_key);
        const int64_t v_base = VHeadBaseOffsetElems(kv_key);
        const int64_t o_base = OutputHeadBaseOffsetElems(hid);

        const T * qh = Q + q_base;
        const T * kh = K + k_base;
        const T * vh = V + v_base;
        T *       oh = O + o_base;

        if (materialize_v_transpose) {
            SPINE_EXPECT(memcpy2d_kernel_ != nullptr, "attention memcpy2d kernel is not initialized");

            const int64_t v_matrix_bytes =
                ::spacemit::utils::ceil_align<int64_t>(dim_ * seq_ * elem_bytes, SPINE_CACHE_LINE);
            T * v_gathered   = reinterpret_cast<T *>(ws_v_transpose);
            T * v_transposed = reinterpret_cast<T *>(ws_v_transpose + v_matrix_bytes);

            const int64_t rows_per_thread = ::spacemit::utils::ceil_divide<int64_t>(seq_, nth);
            const int64_t row_start       = ith * rows_per_thread;
            const int64_t row_end         = std::min(row_start + rows_per_thread, seq_);
            const int64_t row_count       = (row_start < seq_) ? (row_end - row_start) : 0;

            if (row_count > 0) {
                SPINE_KERNEL_DEBUG_PROFILE(
                    memcpy2d_kernel_((void *) vh, row_start * hidden_size_ * elem_bytes, hidden_size_ * elem_bytes,
                                     (void *) v_gathered, row_start * dim_ * elem_bytes, dim_ * elem_bytes, row_count,
                                     dim_),
                    "GatherV_Thread", context, context->tid, {});
            }
            context->LocalBarrier();

            if (ith == 0) {
                SPINE_KERNEL_DEBUG_PROFILE(SpineReorderConvFilter<T>(v_gathered, v_transposed, 1, seq_, dim_),
                                           "TransposeV", context, context->tid, {});
            }
        }
        context->LocalBarrier();

        if (v_k_block_count > 0) {
            const int64_t v_matrix_bytes =
                ::spacemit::utils::ceil_align<int64_t>(dim_ * seq_ * elem_bytes, SPINE_CACHE_LINE);
            const T * v_pack_base =
                materialize_v_transpose ? reinterpret_cast<T *>(ws_v_transpose + v_matrix_bytes) : vh;
            const int64_t v_pack_row_stride = materialize_v_transpose ? seq_ : v_row_stride;
            const int64_t v_pack_col_stride = materialize_v_transpose ? 1 : v_col_stride;
            const T *     v_src             = v_pack_base + v_col_start * v_pack_col_stride;

            SPINE_KERNEL_DEBUG_PROFILE(
                pack_b_function_(
                    (void *) v_src, 0,
                    std::array<int64_t, 2>{ v_pack_row_stride * elem_bytes, v_pack_col_stride * elem_bytes },
                    (void *) tcm_packBV, 0, std::array<int64_t, 2>{ packedV_slice_stride0, packedV_stride1 },
                    std::array<int64_t, 2>{ dim_, v_col_count },
                    std::array<int64_t, 4>{ nc_v_full_, v_k_block_count, nb, kb }, (void *) &pad_u64),
                "PackV_Thread", context, context->tid, {});

            for (int64_t nc_idx = 0; nc_idx < nc_v_full_; ++nc_idx) {
                uint8_t * ws_v_dst  = ws_packed_v + nc_idx * packed_v_block_size_ + v_slice_offset;
                uint8_t * tcm_v_src = tcm_packBV + nc_idx * packedV_slice_stride0;
                SPINE_KERNEL_DEBUG_PROFILE(spe_memcpy(ws_v_dst, tcm_v_src, v_slice_bytes), "CopyV_ToWS", context,
                                           context->tid, {});
            }
        }
        context->LocalBarrier();

        if (k_size > 0) {
            const T * k_src = kh + k_start * qk_row_stride;
            SPINE_KERNEL_DEBUG_PROFILE(
                pack_b_function_((void *) k_src, 0, std::array<int64_t, 2>{ qk_src_row_stride_bytes, elem_bytes },
                                 (void *) tcm_packBV, 0, std::array<int64_t, 2>{ packedB1_stride0, packedB1_stride1 },
                                 std::array<int64_t, 2>{ k_size, dim_ }, std::array<int64_t, 4>{ nc1, kc1, nb, kb },
                                 (void *) &pad_u64),
                "PackK", context, context->tid, {});
        }

        const int64_t num_m_tiles = ::spacemit::utils::ceil_divide<int64_t>(seq_, m_tile_);

        for (int64_t m_idx = 0; m_idx < num_m_tiles; ++m_idx) {
            const int64_t m_start = m_idx * m_tile_;
            const int64_t m_end   = std::min(m_start + m_tile_, seq_);
            const int64_t m_size  = m_end - m_start;

            const T * q_tile = qh + m_start * qk_row_stride;

            if (k_size > 0) {
                uint8_t * tcm_packedA1 = tcm_reuse;
                T *       qk_out       = qk_prob_buf + k_start;

                const int64_t mc1                 = ::spacemit::utils::ceil_divide<int64_t>(m_size, mb);
                const int64_t packed_a_block_size = elem_bytes * mb * kb;
                const int64_t packedA1_stride0    = kc1 * packed_a_block_size;
                const int64_t packedA1_stride1    = packed_a_block_size;

                SPINE_KERNEL_DEBUG_PROFILE(
                    pack_a_function_((void *) q_tile, 0, std::array<int64_t, 2>{ qk_src_row_stride_bytes, elem_bytes },
                                     (void *) tcm_packedA1, 0,
                                     std::array<int64_t, 2>{ packedA1_stride0, packedA1_stride1 },
                                     std::array<int64_t, 2>{ m_size, dim_ }, std::array<int64_t, 4>{ mc1, kc1, mb, kb },
                                     pad_buffer_),
                    "PackA1", context, context->tid, {});

                SPINE_KERNEL_DEBUG_PROFILE(
                    qk_kernel((void *) tcm_packedA1, 0, std::array<int64_t, 2>{ packedA1_stride0, packedA1_stride1 },
                              (void *) tcm_packBV, 0, std::array<int64_t, 2>{ packedB1_stride0, packedB1_stride1 },
                              (void *) qk_out, 0,
                              std::array<int64_t, 2>{ qk_prob_row_stride_bytes * mb, qk_prob_row_stride_bytes }, m_size,
                              k_size, kc1 * kb, 0, 0, qk_epilogue),
                    "Gemm1", context, context->tid, {});

                if (!use_fast_path) {
                    PostProcessLogitsTile<T>(qk_out, m_size, k_size, qk_row_stride, m_start, k_start);
                }
            }

            context->LocalBarrier();

            uint8_t * tcm_softmax_cache = tcm_reuse;

            const int64_t sm_rows_per_thread = ::spacemit::utils::ceil_divide<int64_t>(m_size, nth);
            const int64_t sm_row_start       = ith * sm_rows_per_thread;
            const int64_t sm_row_end         = std::min(sm_row_start + sm_rows_per_thread, m_size);
            const int64_t sm_row_size        = sm_row_end - sm_row_start;
            if (sm_row_size > 0) {
                T * row = qk_prob_buf + sm_row_start * qk_prob_row_stride;
                SPINE_KERNEL_DEBUG_PROFILE(
                    softmax_kernel_(row, 0, qk_prob_row_stride_bytes, row, 0, qk_prob_row_stride_bytes, sm_row_size,
                                    seq_, tcm_softmax_cache),
                    "Softmax", context, context->tid, {});
            }

            if (m_size > 0) {
                uint8_t * tcm_packedA2 = tcm_reuse;
                uint8_t * tcm_packedB2 =
                    tcm_reuse + ::spacemit::utils::ceil_align<int64_t>(packedA2_size_, SPINE_CACHE_LINE);

                const int64_t pv_rows_per_thread = ::spacemit::utils::ceil_divide<int64_t>(m_size, nth);
                const int64_t pv_row_start       = ith * pv_rows_per_thread;
                const int64_t pv_row_end         = std::min(pv_row_start + pv_rows_per_thread, m_size);
                const int64_t pv_row_size        = pv_row_end - pv_row_start;

                if (pv_row_size > 0) {
                    T * prob_block = qk_prob_buf + pv_row_start * qk_prob_row_stride;

                    const int64_t kc2                 = ::spacemit::utils::ceil_divide<int64_t>(seq_, kb);
                    const int64_t packed_a_block_size = elem_bytes * mb * kb;
                    const int64_t packedA2_stride0    = kc2 * packed_a_block_size;
                    const int64_t packedA2_stride1    = packed_a_block_size;

                    SPINE_KERNEL_DEBUG_PROFILE(
                        pack_a_function_(
                            (void *) prob_block, 0, std::array<int64_t, 2>{ qk_prob_row_stride_bytes, elem_bytes },
                            (void *) tcm_packedA2, 0, std::array<int64_t, 2>{ packedA2_stride0, packedA2_stride1 },
                            std::array<int64_t, 2>{ pv_row_size, seq_ },
                            std::array<int64_t, 4>{ ::spacemit::utils::ceil_divide<int64_t>(pv_row_size, mb), kc2, mb,
                                                    kb },
                            pad_buffer_),
                        "packA2", context, context->tid, {});

                    for (int64_t d_idx = 0; d_idx < num_d_tiles; ++d_idx) {
                        const int64_t d_start = d_idx * d_tile_;
                        const int64_t d_end   = std::min(d_start + d_tile_, dim_);
                        const int64_t d_size  = d_end - d_start;
                        T *           o_block = oh + (m_start + pv_row_start) * out_row_stride + d_start;

                        RunMMT4DWithPackedAAndPrepackedV<T>(tcm_packedA2, pv_row_size, seq_, ws_packed_v, d_start / nb,
                                                            d_size, o_block, out_row_stride_bytes, tcm_packedB2,
                                                            context);
                    }
                }
            }

            context->LocalBarrier();
        }
    }
}

void SpineAttentionDispatch::ExecuteHeadParallel(SpineComputeContext *       context,
                                                 SpineOperatorPackedTensor & q_pkg,
                                                 SpineOperatorPackedTensor & k_pkg,
                                                 SpineOperatorPackedTensor & v_pkg,
                                                 SpineOperatorPackedTensor & o_pkg,
                                                 uint8_t *                   scratch) const {
    SPINE_EXPECT(head_parallel_active_, "head-parallel Attention was not configured");
    const HeadParallelAttentionProblem problem{
        batch_,        kv_batch_,    heads_,       kv_heads_,      seq_,           kv_seq_,
        dim_,          value_dim_,   hidden_size_, k_hidden_size_, v_hidden_size_, output_hidden_size_,
        context->tnum, a_byte_size_,
    };
    SPINE_EXPECT(context->tid >= 0 && context->tid < context->tnum,
                 "head-parallel Attention invalid thread id {} for {} threads", context->tid, context->tnum);
    SPINE_EXPECT(context->tnum == head_parallel_thread_count_,
                 "head-parallel Attention runtime thread count {} differs from planned {}", context->tnum,
                 head_parallel_thread_count_);
    SPINE_EXPECT(scratch != nullptr, "head-parallel Attention scratch is null");

    const auto * Q = q_pkg.tensor->GetBuffer<uint8_t>();
    const auto * K = k_pkg.tensor->GetBuffer<uint8_t>();
    const auto * V = v_pkg.tensor->GetBuffer<uint8_t>();
    auto *       O = o_pkg.tensor->GetBuffer<uint8_t>();

    auto * packed_k = scratch + head_packed_k_off_;
    auto * packed_v = scratch + head_packed_v_off_;
    auto * score    = scratch + head_score_off_;
    auto * reuse    = scratch + head_reuse_off_;

    const int64_t elem_bytes = a_byte_size_;

    const int64_t q_row_stride_elems   = packed_qkv_layout_ ? hidden_size_ : dim_;
    const int64_t k_row_stride_elems   = packed_qkv_layout_ ? k_hidden_size_ : dim_;
    const int64_t v_row_stride_elems   = packed_qkv_layout_ ? v_hidden_size_ : value_dim_;
    const int64_t out_row_stride_elems = packed_qkv_layout_ ? output_hidden_size_ : value_dim_;

    const int64_t q_row_stride_bytes     = q_row_stride_elems * elem_bytes;
    const int64_t k_row_stride_bytes     = k_row_stride_elems * elem_bytes;
    const int64_t v_row_stride_bytes     = v_row_stride_elems * elem_bytes;
    const int64_t score_row_stride_bytes = kv_seq_ * elem_bytes;
    const int64_t out_row_stride_bytes   = out_row_stride_elems * elem_bytes;
    const int64_t packed_a_block_size    = elem_bytes * mb * kb;
    const int64_t packed_b_block_size    = elem_bytes * nb * kb;
    const int64_t qk_kc                  = ::spacemit::utils::ceil_divide<int64_t>(dim_, kb);
    const int64_t qk_nc                  = ::spacemit::utils::ceil_divide<int64_t>(kv_seq_, nb);
    const int64_t pv_kc                  = ::spacemit::utils::ceil_divide<int64_t>(kv_seq_, kb);
    const int64_t pv_nc                  = ::spacemit::utils::ceil_divide<int64_t>(value_dim_, nb);
    const int64_t packed_q_stride0       = qk_kc * packed_a_block_size;
    const int64_t packed_p_stride0       = pv_kc * packed_a_block_size;
    const int64_t packed_k_stride0       = qk_kc * packed_b_block_size;
    const int64_t packed_v_stride0       = pv_kc * packed_b_block_size;

    int64_t    cached_kv_key  = -1;
    const auto execute_q_rows = [&](int64_t q_task, int64_t row_begin, int64_t row_end) {
        SPINE_EXPECT(row_begin >= 0 && row_begin < row_end && row_end <= seq_,
                     "head-parallel Attention invalid Q row range [{},{}) for Sq={}", row_begin, row_end, seq_);
        const auto * q_head = Q + QKHeadBaseOffsetElems(q_task) * elem_bytes;
        auto *       o_head = O + OutputHeadBaseOffsetElems(q_task) * elem_bytes;

        const int64_t kv_key = kv_route_.KVKey(q_task);
        if (kv_key != cached_kv_key) {
            const auto * k_head = K + KHeadBaseOffsetElems(kv_key) * elem_bytes;
            const auto * v_head = V + VHeadBaseOffsetElems(kv_key) * elem_bytes;

            SPINE_KERNEL_DEBUG_PROFILE(pack_b_function_((void *) k_head, 0, { k_row_stride_bytes, elem_bytes },
                                                        packed_k, 0, { packed_k_stride0, packed_b_block_size },
                                                        { kv_seq_, dim_ }, { qk_nc, qk_kc, nb, kb }, pad_buffer_),
                                       "HeadParallelPackK", context, context->tid, {});

            if (!packed_qkv_layout_ && value_transposed_layout_) {
                // Physical V is already [Dv,Skv]. Pack it directly as the
                // transposed B matrix [N,K]; the IME2 KN pack is optimized for
                // a contiguous inner Dv dimension and does not implement this
                // doubly-strided gather.
                SPINE_KERNEL_DEBUG_PROFILE(
                    pack_b_function_((void *) v_head, 0, { kv_seq_ * elem_bytes, elem_bytes }, packed_v, 0,
                                     { packed_v_stride0, packed_b_block_size }, { value_dim_, kv_seq_ },
                                     { pv_nc, pv_kc, nb, kb }, pad_buffer_),
                    "HeadParallelPackV", context, context->tid, {});
            } else {
                // Physical V is a logical [Skv,Dv] view. The worker writes its
                // private B pack in TCM, so another Q task or worker may safely
                // pack the same KV key again.
                SPINE_KERNEL_DEBUG_PROFILE(
                    pack_v_kn_function_((void *) v_head, 0, { v_row_stride_bytes, elem_bytes }, packed_v, 0,
                                        { packed_v_stride0, packed_b_block_size }, { kv_seq_, value_dim_ },
                                        { pv_nc, pv_kc, nb, kb }, pad_buffer_),
                    "HeadParallelPackV", context, context->tid, {});
            }
            cached_kv_key = kv_key;
        }

        for (int64_t m_start = row_begin; m_start < row_end; m_start += m_tile_) {
            const int64_t m_size = std::min(m_tile_, row_end - m_start);
            const int64_t mc     = ::spacemit::utils::ceil_divide<int64_t>(m_size, mb);
            const auto *  q_tile = q_head + m_start * q_row_stride_bytes;
            auto *        o_tile = o_head + m_start * out_row_stride_bytes;

            SPINE_KERNEL_DEBUG_PROFILE(pack_a_function_((void *) q_tile, 0, { q_row_stride_bytes, elem_bytes }, reuse,
                                                        0, { packed_q_stride0, packed_a_block_size }, { m_size, dim_ },
                                                        { mc, qk_kc, mb, kb }, pad_buffer_),
                                       "HeadParallelPackQ", context, context->tid, {});

            SPINE_KERNEL_DEBUG_PROFILE(
                qk_kernel_function_(reuse, 0, { packed_q_stride0, packed_a_block_size }, packed_k, 0,
                                    { packed_k_stride0, packed_b_block_size }, score, 0,
                                    { score_row_stride_bytes * mb, score_row_stride_bytes }, m_size, kv_seq_,
                                    qk_kc * kb, 0, 0, qk_epilogue_ptr_),
                "HeadParallelQK", context, context->tid, {});

            SPINE_KERNEL_DEBUG_PROFILE(softmax_kernel_(score, 0, score_row_stride_bytes, score, 0,
                                                       score_row_stride_bytes, m_size, kv_seq_, reuse),
                                       "HeadParallelSoftmax", context, context->tid, {});

            SPINE_KERNEL_DEBUG_PROFILE(pack_a_function_(score, 0, { score_row_stride_bytes, elem_bytes }, reuse, 0,
                                                        { packed_p_stride0, packed_a_block_size }, { m_size, kv_seq_ },
                                                        { mc, pv_kc, mb, kb }, pad_buffer_),
                                       "HeadParallelPackP", context, context->tid, {});

            SPINE_KERNEL_DEBUG_PROFILE(kernel_function_(reuse, 0, { packed_p_stride0, packed_a_block_size }, packed_v,
                                                        0, { packed_v_stride0, packed_b_block_size }, o_tile, 0,
                                                        { out_row_stride_bytes * mb, out_row_stride_bytes }, m_size,
                                                        value_dim_, pv_kc * kb, 0, 0, epilogue_ptr_),
                                       "HeadParallelPV", context, context->tid, {});
        }
    };

    const int64_t q_task_count = GetHeadParallelQTaskCount(problem);
    SPINE_EXPECT(
        head_parallel_q_task_order_.empty() || static_cast<int64_t>(head_parallel_q_task_order_.size()) == q_task_count,
        "head-parallel Attention grouped task order size {} differs from Q task count {}",
        head_parallel_q_task_order_.size(), q_task_count);
    const auto resolve_q_task = [&](int64_t ordered_task) {
        return head_parallel_q_task_order_.empty() ? ordered_task :
                                                     head_parallel_q_task_order_[static_cast<size_t>(ordered_task)];
    };
    if (CanUseHeadParallelQRowSplit(problem, m_tile_)) {
        HeadParallelQRowSplitWork work;
        SPINE_EXPECT(TryResolveHeadParallelQRowSplitWork(problem, m_tile_, context->tid, work),
                     "failed to resolve head-parallel Attention row-split work for thread {}", context->tid);

        // The route-derived order groups equal KV keys without assigning any
        // semantic meaning to the source Attention graph.
        for (int64_t ordered_task = work.whole_q_tasks.begin; ordered_task < work.whole_q_tasks.end; ++ordered_task) {
            execute_q_rows(resolve_q_task(ordered_task), 0, seq_);
        }

        for (int64_t flat_tile = work.remainder_tiles.begin; flat_tile < work.remainder_tiles.end;) {
            const int64_t q_task_offset  = flat_tile / work.tiles_per_q_task;
            const int64_t tile_in_q_task = flat_tile % work.tiles_per_q_task;
            const int64_t tile_count =
                std::min(work.remainder_tiles.end - flat_tile, work.tiles_per_q_task - tile_in_q_task);
            const int64_t tile_end_in_q_task = tile_in_q_task + tile_count;
            const int64_t row_begin          = tile_in_q_task * m_tile_;
            const int64_t row_end = tile_end_in_q_task == work.tiles_per_q_task ? seq_ : tile_end_in_q_task * m_tile_;

            const int64_t ordered_task = work.remainder_q_task_begin + q_task_offset;
            execute_q_rows(resolve_q_task(ordered_task), row_begin, row_end);
            flat_tile += tile_count;
        }
        return;
    }

    if (head_parallel_q_task_order_.empty()) {
        // An injective route has no cross-task KV reuse. Preserve cyclic
        // ownership using only a route property, independent of whether the
        // source graph was self-attention, cross-attention, or another form.
        for (int64_t q_task = context->tid; q_task < q_task_count; q_task += context->tnum) {
            execute_q_rows(q_task, 0, seq_);
        }
        return;
    }

    // Partition the normalized route order evenly. Unique routes are balanced
    // by the route-only branch above; repeated KV keys remain adjacent here
    // and can reuse the worker-local packed K/V.
    const auto task_range = GetHeadParallelQTaskRange(problem, context->tid);
    for (int64_t ordered_task = task_range.begin; ordered_task < task_range.end; ++ordered_task) {
        execute_q_rows(resolve_q_task(ordered_task), 0, seq_);
    }
}

void SpineAttentionDispatch::ExecuteStaticQuantized(SpineComputeContext *       context,
                                                    SpineOperatorPackedTensor & q_pkg,
                                                    SpineOperatorPackedTensor & k_pkg,
                                                    SpineOperatorPackedTensor & v_pkg,
                                                    SpineOperatorPackedTensor & o_pkg) const {
    SPINE_EXPECT(pack_a_function_ != nullptr, "quantized attention pack_a kernel is not initialized");
    SPINE_EXPECT(pack_b_function_ != nullptr, "quantized attention pack_b kernel is not initialized");
    SPINE_EXPECT(quantized_softmax_kernel_ != nullptr, "quantized attention fused softmax kernel is not initialized");
    SPINE_EXPECT(
        qk_kernel_function_ != nullptr,
        "quantized attention qk mmt4d kernel is not initialized, q_dtype={}, k_dtype={}, qk_dtype={}, block=[{},{},{}]",
        ::spacemit::core::SpineDTypeToString(q_input_dtype_), ::spacemit::core::SpineDTypeToString(k_input_dtype_),
        ::spacemit::core::SpineDTypeToString(internal_qk_qinfo_.dtype), mb, nb, kb);
    SPINE_EXPECT(kernel_function_ != nullptr,
                 "quantized attention pv mmt4d kernel is not initialized, prob_dtype={}, v_dtype={}, out_dtype={}, "
                 "block=[{},{},{}]",
                 ::spacemit::core::SpineDTypeToString(internal_prob_qinfo_.dtype),
                 ::spacemit::core::SpineDTypeToString(v_input_dtype_),
                 ::spacemit::core::SpineDTypeToString(o_output_dtype_), mb, nb, kb);
    SPINE_EXPECT(internal_qk_qinfo_.valid && internal_prob_qinfo_.valid,
                 "quantized attention requires internal QDQ metadata");
    SPINE_EXPECT(memcpy2d_kernel_ != nullptr, "quantized attention memcpy2d kernel is not initialized");

    auto * workspace = reinterpret_cast<uint8_t *>(context->GetWorkspaceBuffer());
    SPINE_EXPECT(workspace != nullptr, "Workspace buffer is null");

    const int64_t ith        = context->tid;
    void *        tcm_buffer = context->GetTCMBuffer(ith);
    const int64_t tcm_size   = static_cast<int64_t>(context->GetSharedMemSize());
    uint8_t *     fallback   = workspace + workspace_tcm_fallback_stride_ * ith;
    uint8_t *     scratch    = (tcm_buffer != nullptr && tcm_per_thread_bytes_ <= tcm_size) ?
                                   reinterpret_cast<uint8_t *>(tcm_buffer) :
                                   fallback;

    auto * packed_k      = scratch + quant_packed_k_off_;
    auto * packed_v      = scratch + quant_packed_v_off_;
    auto * packed_a      = scratch + quant_packed_a_off_;
    auto * qk_quant_tile = scratch + quant_qk_tile_off_;
    auto * sm_cache      = scratch + quant_softmax_cache_off_;
    auto * epi_buffer    = scratch + quant_epilogue_off_;

    const int64_t total_heads                = batch_ * heads_;
    const int64_t qk_head_stride             = seq_ * dim_;
    const int64_t v_head_stride              = dim_ * seq_;
    const int64_t out_row_stride             = dim_;
    const int64_t qk_quant_stride            = seq_;
    const int64_t out_quant_stride           = dim_;
    const int64_t qk_quant_elem_bytes        = ::spacemit::core::SpineDTypeToBytes(internal_qk_qinfo_.dtype);
    const int64_t prob_quant_elem_bytes      = ::spacemit::core::SpineDTypeToBytes(internal_prob_qinfo_.dtype);
    const int64_t qk_row_stride_bytes        = qk_quant_stride * qk_quant_elem_bytes;
    const int64_t out_row_stride_bytes       = out_row_stride * ::spacemit::core::SpineDTypeToBytes(o_output_dtype_);
    const int64_t out_quant_row_stride_bytes = out_quant_stride * ::spacemit::core::SpineDTypeToBytes(o_output_dtype_);

    const int64_t nc_qk               = ::spacemit::utils::ceil_divide<int64_t>(seq_, nb);
    const int64_t kc_qk               = ::spacemit::utils::ceil_divide<int64_t>(dim_, kb);
    const int64_t nc_pv               = ::spacemit::utils::ceil_divide<int64_t>(dim_, nb);
    const int64_t kc_pv               = ::spacemit::utils::ceil_divide<int64_t>(seq_, kb);
    const int64_t packed_a_block_size = mb * kb;
    const int64_t packed_b_block_size = nb * kb;
    const int64_t packed_k_stride0    = kc_qk * packed_b_block_size;
    const int64_t packed_v_stride0    = kc_pv * packed_b_block_size;
    const int64_t packed_a_qk_stride0 = kc_qk * packed_a_block_size;
    const int64_t packed_a_pv_stride0 = kc_pv * packed_a_block_size;

    SPINE_EXPECT(qk_quant_elem_bytes == 1 && prob_quant_elem_bytes == 1,
                 "quantized attention only supports byte internal QDQ");

    uint64_t k_pack_zp = MakeQuantZeroPointU64(k_input_dtype_, k_pkg.zero_point_value);
    uint64_t v_pack_zp = MakeQuantZeroPointU64(v_input_dtype_, v_pkg.zero_point_value);

    for (int64_t hid = 0; hid < total_heads; ++hid) {
        const int64_t qk_base = hid * qk_head_stride;
        const int64_t v_base  = hid * v_head_stride;

        auto * qh = reinterpret_cast<uint8_t *>(q_pkg.tensor->GetBufferRaw()) + qk_base * a_byte_size_;
        auto * kh = reinterpret_cast<uint8_t *>(k_pkg.tensor->GetBufferRaw()) + qk_base * b_byte_size_;
        auto * vh = reinterpret_cast<uint8_t *>(v_pkg.tensor->GetBufferRaw()) + v_base * b_byte_size_;
        auto * oh = reinterpret_cast<uint8_t *>(o_pkg.tensor->GetBufferRaw()) +
                    qk_base * ::spacemit::core::SpineDTypeToBytes(o_output_dtype_);

        const int64_t num_m_tiles  = ::spacemit::utils::ceil_divide<int64_t>(seq_, m_tile_);
        const int64_t m_tid_offset = (hid * num_m_tiles) % context->tnum;
        const int64_t m_tid        = (ith + context->tnum - m_tid_offset) % context->tnum;
        if (m_tid >= num_m_tiles) {
            continue;
        }

        SPINE_KERNEL_DEBUG_PROFILE(pack_b_function_(kh, 0, { dim_ * b_byte_size_, b_byte_size_ }, packed_k, 0,
                                                    { packed_k_stride0, packed_b_block_size }, { seq_, dim_ },
                                                    { nc_qk, kc_qk, nb, kb }, &k_pack_zp),
                                   "PackKQ", context, context->tid, {});

        SPINE_KERNEL_DEBUG_PROFILE(pack_b_function_(vh, 0, { seq_ * b_byte_size_, b_byte_size_ }, packed_v, 0,
                                                    { packed_v_stride0, packed_b_block_size }, { dim_, seq_ },
                                                    { nc_pv, kc_pv, nb, kb }, &v_pack_zp),
                                   "PackVQ", context, context->tid, {});

        for (int64_t m_idx = m_tid; m_idx < num_m_tiles; m_idx += context->tnum) {
            const int64_t m_start = m_idx * m_tile_;
            const int64_t m_size  = std::min(m_tile_, seq_ - m_start);
            const int64_t mc_qk   = ::spacemit::utils::ceil_divide<int64_t>(m_size, mb);
            const int64_t mc_pv   = ::spacemit::utils::ceil_divide<int64_t>(m_size, mb);

            auto * q_tile         = qh + m_start * dim_ * a_byte_size_;
            auto * qk_col_sum_buf = reinterpret_cast<int32_t *>(epi_buffer);
            auto * qk_row_sum_buf = reinterpret_cast<int32_t *>(
                reinterpret_cast<uint8_t *>(qk_col_sum_buf) +
                ::spacemit::utils::ceil_align<int64_t>(nc_qk * nb * (int64_t) sizeof(int32_t), SPINE_CACHE_LINE));

            SpineGemmColSumNK<int8_t>(kh, dim_ * b_byte_size_, 1, qk_col_sum_buf, seq_, dim_, nb, kb,
                                      k_pkg.zero_point_value);
            SpineGemmRowSum<int8_t>(q_tile, dim_ * a_byte_size_, 1, qk_row_sum_buf, m_size, dim_, mb, kb,
                                    q_pkg.zero_point_value, k_pkg.zero_point_value);

            auto qk_epilogue_params                               = qk_quant_epilogue_template_;
            qk_epilogue_params.parameters.MMT4D.cols_sum          = qk_col_sum_buf;
            qk_epilogue_params.parameters.MMT4D.cols_sum_stride_0 = nb * sizeof(int32_t);
            qk_epilogue_params.parameters.MMT4D.rows_sum          = qk_row_sum_buf;
            qk_epilogue_params.parameters.MMT4D.rows_sum_stride_0 = mb * sizeof(int32_t);
            float qk_weight_scale                                 = k_input_scale_;
            SpineGemmEpilogue<float>(&qk_epilogue_params, &qk_weight_scale, 1, nullptr, 0, qk_col_sum_buf, 0, seq_, nb,
                                     q_input_scale_ * scale_, q_pkg.zero_point_value, internal_qk_qinfo_.scale,
                                     internal_qk_qinfo_.zero_point);

            SPINE_KERNEL_DEBUG_PROFILE(pack_a_function_(q_tile, 0, { dim_ * a_byte_size_, a_byte_size_ }, packed_a, 0,
                                                        { packed_a_qk_stride0, packed_a_block_size }, { m_size, dim_ },
                                                        { mc_qk, kc_qk, mb, kb }, quant_q_pad_buffer_),
                                       "PackQQ", context, context->tid, {});

            SPINE_KERNEL_DEBUG_PROFILE(
                qk_kernel_function_(packed_a, 0, { packed_a_qk_stride0, packed_a_block_size }, packed_k, 0,
                                    { packed_k_stride0, packed_b_block_size }, qk_quant_tile, 0,
                                    { qk_row_stride_bytes * mb, qk_row_stride_bytes }, m_size, seq_, kc_qk * kb, 0, 0,
                                    &qk_epilogue_params),
                "Gemm1Q", context, context->tid, {});

            SPINE_KERNEL_DEBUG_PROFILE(
                quantized_softmax_kernel_(qk_quant_tile, 0, qk_row_stride_bytes, qk_quant_tile, 0, qk_row_stride_bytes,
                                          m_size, seq_, sm_cache, internal_qk_qinfo_.scale,
                                          internal_qk_qinfo_.zero_point, 1.0f / internal_prob_qinfo_.scale,
                                          internal_prob_qinfo_.zero_point, 1),
                "SoftmaxQ", context, context->tid, {});

            auto * pv_col_sum_buf = reinterpret_cast<int32_t *>(epi_buffer);
            auto * pv_row_sum_buf = reinterpret_cast<int32_t *>(
                reinterpret_cast<uint8_t *>(pv_col_sum_buf) +
                ::spacemit::utils::ceil_align<int64_t>(nc_pv * nb * (int64_t) sizeof(int32_t), SPINE_CACHE_LINE));

            SpineGemmColSumNK<int8_t>(vh, seq_ * b_byte_size_, 1, pv_col_sum_buf, dim_, seq_, nb, kb,
                                      v_pkg.zero_point_value);
            SpineGemmRowSum<int8_t>(qk_quant_tile, qk_row_stride_bytes, 1, pv_row_sum_buf, m_size, seq_, mb, kb,
                                    internal_prob_qinfo_.zero_point, v_pkg.zero_point_value);

            auto pv_epilogue_params                               = pv_quant_epilogue_template_;
            pv_epilogue_params.parameters.MMT4D.cols_sum          = pv_col_sum_buf;
            pv_epilogue_params.parameters.MMT4D.cols_sum_stride_0 = nb * sizeof(int32_t);
            pv_epilogue_params.parameters.MMT4D.rows_sum          = pv_row_sum_buf;
            pv_epilogue_params.parameters.MMT4D.rows_sum_stride_0 = mb * sizeof(int32_t);
            float pv_weight_scale                                 = v_input_scale_;
            SpineGemmEpilogue<float>(&pv_epilogue_params, &pv_weight_scale, 1, nullptr, 0, pv_col_sum_buf, 0, dim_, nb,
                                     internal_prob_qinfo_.scale, internal_prob_qinfo_.zero_point, o_output_scale_,
                                     o_output_zero_point_);

            SPINE_KERNEL_DEBUG_PROFILE(
                pack_a_function_(qk_quant_tile, 0, { qk_row_stride_bytes, prob_quant_elem_bytes }, packed_a, 0,
                                 { packed_a_pv_stride0, packed_a_block_size }, { m_size, seq_ },
                                 { mc_pv, kc_pv, mb, kb }, quant_prob_pad_buffer_),
                "PackProbQ", context, context->tid, {});

            SPINE_KERNEL_DEBUG_PROFILE(
                kernel_function_(packed_a, 0, { packed_a_pv_stride0, packed_a_block_size }, packed_v, 0,
                                 { packed_v_stride0, packed_b_block_size }, oh + m_start * out_row_stride_bytes, 0,
                                 { out_quant_row_stride_bytes * mb, out_quant_row_stride_bytes }, m_size, dim_,
                                 kc_pv * kb, 0, 0, &pv_epilogue_params),
                "Gemm2Q", context, context->tid, {});
        }
    }
}

// ------------------- overrides -------------------

bool SpineAttentionDispatch::Support(SpineDefaultLegacyGraphExecutor & ex, SpineOperator * op_raw) {
    (void) ex;
    auto * op = dynamic_cast<SpineAttentionOperator *>(op_raw);
    if (!op || !op->Geometry().IsUniform()) {
        return false;
    }

    auto & q_pkg = op->GetInputTensor(0);
    auto & k_pkg = op->GetInputTensor(1);
    auto & v_pkg = op->GetInputTensor(2);
    auto * q     = q_pkg.tensor;
    auto * k     = k_pkg.tensor;
    auto * v     = v_pkg.tensor;
    if (!q || !k || !v) {
        return false;
    }

    const auto dt = q->tensor_info.data_type;
    if (op->IsStaticQuantized()) {
        return false;
    }

    if (!(dt == SpineDType::kFloat32 || dt == SpineDType::kFloat16)) {
        return false;
    }
    if (k->tensor_info.data_type != dt || v->tensor_info.data_type != dt) {
        return false;
    }

    // Q, K: [B, H, S, D] or [H, S, D], V: [B, H, D, S] or [H, D, S]
    if (!((q->tensor_info.shape.size() == 4 || q->tensor_info.shape.size() == 3) &&
          q->tensor_info.shape.size() == k->tensor_info.shape.size() &&
          q->tensor_info.shape.size() == v->tensor_info.shape.size())) {
        return false;
    }

    return true;
}

bool SpineAttentionHeadParallelDispatch::Support(SpineDefaultLegacyGraphExecutor & ex, SpineOperator * op_raw) {
    auto * op = dynamic_cast<SpineAttentionOperator *>(op_raw);
    if (!op || op->IsStaticQuantized()) {
        return false;
    }

    auto * q = op->GetInputTensor(0).tensor;
    auto * k = op->GetInputTensor(1).tensor;
    auto * v = op->GetInputTensor(2).tensor;
    auto * o = op->GetOutputTensor(0).tensor;
    if (!q || !k || !v || !o || ex.GetCoreArchID() != SpineCoreArchID::CoreArchA100 ||
        q->tensor_info.data_type != SpineDType::kFloat16 || k->tensor_info.data_type != SpineDType::kFloat16 ||
        v->tensor_info.data_type != SpineDType::kFloat16 || o->tensor_info.data_type != SpineDType::kFloat16 ||
        op->IsCausal() || !(op->Softcap() <= 0.0f) || op->QKMatmulOutputMode() != 0 || !std::isfinite(op->Scale())) {
        return false;
    }

    dtype_       = SpineDType::kFloat16;
    a_byte_size_ = ::spacemit::core::SpineDTypeToBytes(dtype_);
    b_byte_size_ = a_byte_size_;
    SelectMMT4DBlock(ex);

    const auto &                       geometry = op->Geometry();
    const HeadParallelAttentionProblem problem{
        geometry.q_batch,       geometry.kv_batch,      geometry.q_heads,       geometry.kv_heads,
        geometry.q_sequence,    geometry.kv_sequence,   geometry.qk_head_size,  geometry.value_head_size,
        geometry.QHiddenSize(), geometry.KHiddenSize(), geometry.VHiddenSize(), geometry.OutputHiddenSize(),
        GetThreadNum(ex),       a_byte_size_,
    };
    HeadParallelAttentionKernelConfig kernel_config;
    if (!TryGetHeadParallelAttentionKernelConfig(problem.kv_sequence, kernel_config) || mb != kernel_config.m_block ||
        nb != kernel_config.n_block || kb != kernel_config.k_block ||
        a_byte_size_ != kernel_config.packed_a_element_bytes || b_byte_size_ != kernel_config.packed_b_element_bytes ||
        a_byte_size_ != kernel_config.score_element_bytes) {
        return false;
    }

    HeadParallelAttentionScratchPlan plan;
    return TrySelectHeadParallelAttentionPlan(ex, problem, op->KVRoute(), kernel_config, plan);
}

bool SpineAttentionQuantizedDispatch::Support(SpineDefaultLegacyGraphExecutor & ex, SpineOperator * op_raw) {
    (void) ex;
    auto * op = dynamic_cast<SpineAttentionOperator *>(op_raw);
    if (!op || !op->IsStaticQuantized() || !IsIdentityAttentionKVRoute(op->KVRoute()) || !op->Geometry().IsUniform()) {
        return false;
    }

    auto & q_pkg = op->GetInputTensor(0);
    auto & k_pkg = op->GetInputTensor(1);
    auto & v_pkg = op->GetInputTensor(2);
    auto & o_pkg = op->GetOutputTensor(0);

    auto * q = q_pkg.tensor;
    auto * k = k_pkg.tensor;
    auto * v = v_pkg.tensor;
    auto * o = o_pkg.tensor;
    if (!q || !k || !v || !o) {
        return false;
    }

    if (!q_pkg.per_tensor || !k_pkg.per_tensor || !v_pkg.per_tensor || !o_pkg.per_tensor) {
        return false;
    }

    if (!(q->tensor_info.data_type == SpineDType::kInt8 && k->tensor_info.data_type == SpineDType::kInt8 &&
          v->tensor_info.data_type == SpineDType::kInt8 && o->tensor_info.data_type == SpineDType::kInt8)) {
        return false;
    }

    if (!op->InternalQKQuantInfo().valid || !op->InternalProbQuantInfo().valid ||
        op->InternalQKQuantInfo().dtype != SpineDType::kInt8 ||
        op->InternalProbQuantInfo().dtype != SpineDType::kInt8) {
        return false;
    }

    if (!((q->tensor_info.shape.size() == 4 || q->tensor_info.shape.size() == 3) &&
          q->tensor_info.shape.size() == k->tensor_info.shape.size() &&
          q->tensor_info.shape.size() == v->tensor_info.shape.size())) {
        return false;
    }

    if (op->IsPackedQKVLayout() || !op->IsValueTransposedLayout()) {
        return false;
    }

    return true;
}

void SpineAttentionDispatch::Dispatch(SpineDefaultLegacyGraphExecutor & ex, SpineOperator * op_raw) {
    auto * op = static_cast<SpineAttentionOperator *>(op_raw);

    const auto & geometry    = op->Geometry();
    batch_                   = geometry.q_batch;
    heads_                   = geometry.q_heads;
    seq_                     = geometry.q_sequence;
    dim_                     = geometry.qk_head_size;
    hidden_size_             = geometry.QHiddenSize();
    kv_batch_                = geometry.kv_batch;
    kv_heads_                = geometry.kv_heads;
    kv_seq_                  = geometry.kv_sequence;
    value_dim_               = geometry.value_head_size;
    k_hidden_size_           = geometry.KHiddenSize();
    v_hidden_size_           = geometry.VHiddenSize();
    output_hidden_size_      = geometry.OutputHiddenSize();
    uniform_qkv_geometry_    = geometry.IsUniform();
    is_causal_               = op->IsCausal();
    packed_qkv_layout_       = op->IsPackedQKVLayout();
    value_transposed_layout_ = op->IsValueTransposedLayout();
    kv_route_                = op->KVRoute();
    qk_matmul_output_mode_   = op->QKMatmulOutputMode();
    scale_                   = op->Scale();
    softcap_                 = op->Softcap();
    static_quantized_        = op->IsStaticQuantized();
    q_input_dtype_           = op->GetInputTensor(0).tensor->tensor_info.data_type;
    k_input_dtype_           = op->GetInputTensor(1).tensor->tensor_info.data_type;
    v_input_dtype_           = op->GetInputTensor(2).tensor->tensor_info.data_type;
    o_output_dtype_          = op->GetOutputTensor(0).tensor->tensor_info.data_type;
    dtype_                   = q_input_dtype_;
    internal_qk_qinfo_       = op->InternalQKQuantInfo();
    internal_prob_qinfo_     = op->InternalProbQuantInfo();
    q_input_zero_point_      = op->GetInputTensor(0).zero_point_value;
    q_input_scale_           = op->GetInputTensor(0).scale_value;
    k_input_scale_           = op->GetInputTensor(1).scale_value;
    v_input_scale_           = op->GetInputTensor(2).scale_value;
    o_output_scale_          = op->GetOutputTensor(0).scale_value;
    o_output_zero_point_     = op->GetOutputTensor(0).zero_point_value;

    head_parallel_requested_ = false;

    if (static_quantized_) {
        is_causal_ = false;
        softcap_   = 0.0f;
    }

    a_byte_size_ = ::spacemit::core::SpineDTypeToBytes(dtype_);
    b_byte_size_ = a_byte_size_;
}

void SpineAttentionHeadParallelDispatch::Dispatch(SpineDefaultLegacyGraphExecutor & ex, SpineOperator * op_raw) {
    SpineAttentionDispatch::Dispatch(ex, op_raw);
    head_parallel_requested_ = true;
}

void SpineAttentionDispatch::ReDispatch(SpineDefaultLegacyGraphExecutor & ex, SpineOperator * op_raw) {
    (void) op_raw;
    const auto core_info_u64 = ex.GetCoreInfoU64();
    const auto arch          = ex.GetCoreArchID();

    if (static_quantized_) {
        return;
    }

    if (dtype_ == SpineDType::kFloat32) {
        softmax_kernel_ = mlir::speir::spekernel::get_spe_softmax_nc_function(core_info_u64, typeid(float));
    } else if (dtype_ == SpineDType::kFloat16) {
        softmax_kernel_ = mlir::speir::spekernel::get_spe_softmax_nc_function(core_info_u64, typeid(_spe_fp16_));
    } else {
        softmax_kernel_ = nullptr;
    }

    memcpy2d_kernel_ = mlir::speir::spekernel::get_spe_memcpy2d_function(
        core_info_u64, static_cast<size_t>(::spacemit::core::SpineDTypeToBytes(o_output_dtype_)));

    SelectMMT4DBlock(ex);

    pack_a_function_ =
        mlir::speir::spekernel::get_spe_pack_function(core_info_u64, a_byte_size_, a_byte_size_, mb, kb, false, false);
    pack_v_kn_function_ = nullptr;

    if (dtype_ == SpineDType::kFloat16) {
        if (arch == SpineCoreArchID::CoreArchA100) {
            pack_b_function_ = mlir::speir::spekernel::get_spe_pack_function(core_info_u64, b_byte_size_, b_byte_size_,
                                                                             nb, kb, false, false);
            pack_v_kn_function_ = mlir::speir::spekernel::get_spe_pack_function(core_info_u64, b_byte_size_,
                                                                                b_byte_size_, kb, nb, true, true);
        } else {
            pack_b_function_ = mlir::speir::spekernel::get_spe_pack_function(core_info_u64, b_byte_size_, b_byte_size_,
                                                                             nb, kb, true, false);
        }
    } else {
        pack_b_function_ = mlir::speir::spekernel::get_spe_pack_function(core_info_u64, b_byte_size_, b_byte_size_, nb,
                                                                         kb, true, false);
    }
    epilogue_type_ = 0x01 << mlir::speir::spekernel::spe_epilogue_type::EPILOGUE_NONE;
    qk_epilogue_type_ =
        scale_ == 1.0f ? epilogue_type_ : (0x01 << mlir::speir::spekernel::spe_epilogue_type::MulScalar);

    std::memset(&epilogue_params_, 0, sizeof(epilogue_params_));
    std::memset(&qk_epilogue_params_, 0, sizeof(qk_epilogue_params_));
    qk_epilogue_params_.parameters.MulScalar.mul_scalar = scale_;

    epilogue_ptr_    = &epilogue_params_;
    qk_epilogue_ptr_ = scale_ == 1.0f ? epilogue_ptr_ : &qk_epilogue_params_;

    if (dtype_ == SpineDType::kFloat32) {
        kernel_function_ = mlir::speir::spekernel::get_spe_mmt4d_transb_function(
            core_info_u64, typeid(float), typeid(float), typeid(float), { mb, nb, kb }, false, epilogue_type_);
        qk_kernel_function_ = mlir::speir::spekernel::get_spe_mmt4d_transb_function(
            core_info_u64, typeid(float), typeid(float), typeid(float), { mb, nb, kb }, false, qk_epilogue_type_);
    } else if (dtype_ == SpineDType::kFloat16) {
        if (arch == SpineCoreArchID::CoreArchA100) {
            kernel_function_    = mlir::speir::spekernel::get_spe_mmt4d_function(core_info_u64, typeid(_spe_fp16_),
                                                                                 typeid(_spe_fp16_), typeid(_spe_fp16_),
                                                                                 { mb, nb, kb }, false, epilogue_type_);
            qk_kernel_function_ = mlir::speir::spekernel::get_spe_mmt4d_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { mb, nb, kb }, false,
                qk_epilogue_type_);
        } else {
            kernel_function_ = mlir::speir::spekernel::get_spe_mmt4d_transb_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { mb, nb, kb }, false,
                epilogue_type_);
            qk_kernel_function_ = mlir::speir::spekernel::get_spe_mmt4d_transb_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { mb, nb, kb }, false,
                qk_epilogue_type_);
        }
    }

    EnsurePadBuffer(ex);
    ConfigureHeadParallel(ex);
    SPINE_EXPECT(!head_parallel_requested_ || head_parallel_active_,
                 "head-parallel Attention could not configure its kernel/TCM plan; refusing an unsafe legacy fallback");
    PlanWorkspaceAndRequest(ex);
}

void SpineAttentionQuantizedDispatch::ReDispatch(SpineDefaultLegacyGraphExecutor & ex, SpineOperator * op_raw) {
    (void) op_raw;
    if (!static_quantized_) {
        return;
    }

    const auto core_info_u64 = ex.GetCoreInfoU64();

    quantized_softmax_kernel_ =
        mlir::speir::spekernel::get_spe_softmax_nc_quantize_single_function(core_info_u64, typeid(int8_t));
    memcpy2d_kernel_ = mlir::speir::spekernel::get_spe_memcpy2d_function(
        core_info_u64, static_cast<size_t>(::spacemit::core::SpineDTypeToBytes(o_output_dtype_)));

    SelectMMT4DBlock(ex);

    pack_a_function_ =
        mlir::speir::spekernel::get_spe_pack_function(core_info_u64, a_byte_size_, a_byte_size_, mb, kb, false, false);
    pack_b_function_ =
        mlir::speir::spekernel::get_spe_pack_function(core_info_u64, b_byte_size_, b_byte_size_, nb, kb, false, false);

    epilogue_type_    = 0x01 << mlir::speir::spekernel::spe_epilogue_type::EPILOGUE_NONE;
    qk_epilogue_type_ = 0x01 << mlir::speir::spekernel::spe_epilogue_type::MulScalar;

    std::memset(&epilogue_params_, 0, sizeof(epilogue_params_));
    std::memset(&qk_epilogue_params_, 0, sizeof(qk_epilogue_params_));
    qk_epilogue_params_.parameters.MulScalar.mul_scalar = scale_;

    epilogue_ptr_    = &epilogue_params_;
    qk_epilogue_ptr_ = &qk_epilogue_params_;

    const size_t quant_epilogue_type = (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip) |
                                       (0x01 << mlir::speir::spekernel::spe_epilogue_type::REQUANT) |
                                       (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS);
    qk_kernel_function_ =
        GetQuantMMT4DKernel(core_info_u64, q_input_dtype_, k_input_dtype_, internal_qk_qinfo_.dtype,
                            { static_cast<int>(mb), static_cast<int>(nb), static_cast<int>(kb) }, quant_epilogue_type);
    kernel_function_ =
        GetQuantMMT4DKernel(core_info_u64, internal_prob_qinfo_.dtype, v_input_dtype_, o_output_dtype_,
                            { static_cast<int>(mb), static_cast<int>(nb), static_cast<int>(kb) }, quant_epilogue_type);

    EnsurePadBuffer(ex);
    PlanWorkspaceAndRequest(ex);
}

void SpineAttentionDispatch::operator()(SpineComputeContext *       context,
                                        SpineOperatorPackedTensor * input_tensors,
                                        int64_t                     input_tensor_size,
                                        SpineOperatorPackedTensor * output_tensors,
                                        int64_t                     output_tensor_size,
                                        void *,
                                        void *) {
    if (input_tensor_size < 3 || output_tensor_size < 1) {
        return;
    }
    if (seq_ == 0) {
        return;
    }

    auto & q_pkg = input_tensors[0];
    auto & k_pkg = input_tensors[1];
    auto & v_pkg = input_tensors[2];
    auto & o_pkg = output_tensors[0];

    if (!softmax_kernel_ || !pack_a_function_ || !pack_b_function_ || !kernel_function_ || !qk_kernel_function_) {
        return;
    }
    SPINE_EXPECT(!head_parallel_active_ || pack_v_kn_function_ != nullptr,
                 "head-parallel Attention pack_v_kn_function is not initialized");

    const int64_t ith     = context->tid;
    uint8_t *     ws_base = reinterpret_cast<uint8_t *>(context->GetWorkspaceBuffer());
    SPINE_EXPECT(ws_base != nullptr, "Workspace buffer is null");

    if (head_parallel_active_) {
        SPINE_EXPECT(dtype_ == SpineDType::kFloat16, "head-parallel Attention only supports f16");
        uint8_t *     ws_fallback = ws_base + ith * workspace_tcm_fallback_stride_;
        void *        tcm_buffer  = context->GetTCMBuffer(ith);
        const int64_t tcm_size    = static_cast<int64_t>(context->GetSharedMemSize());
        uint8_t *     scratch     = (tcm_buffer != nullptr && head_scratch_bytes_ <= tcm_size) ?
                                        reinterpret_cast<uint8_t *>(tcm_buffer) :
                                        ws_fallback;
        ExecuteHeadParallel(context, q_pkg, k_pkg, v_pkg, o_pkg, scratch);
        return;
    }

    uint8_t * ws_qk_prob      = ws_base + workspace_qk_off_;
    uint8_t * ws_v_transpose  = (workspace_v_transpose_size_ > 0) ? (ws_base + workspace_v_transpose_off_) : nullptr;
    uint8_t * ws_packed_v     = ws_base + workspace_packed_v_off_;
    uint8_t * ws_tcm_fallback = ws_base + workspace_tcm_fallback_off_ + ith * workspace_tcm_fallback_stride_;

    void *        tcm_buffer = context->GetTCMBuffer(ith);
    const int64_t tcm_size   = static_cast<int64_t>(context->GetSharedMemSize());
    uint8_t *     tcm_base   = (tcm_buffer != nullptr && tcm_per_thread_bytes_ <= tcm_size) ?
                                   reinterpret_cast<uint8_t *>(tcm_buffer) :
                                   ws_tcm_fallback;

    uint8_t * tcm_packBV = tcm_base + tcm_packedB1_off_;
    uint8_t * tcm_reuse  = tcm_base + tcm_reuse_off_;

    if (dtype_ == SpineDType::kFloat32) {
        ExecuteTyped<float>(context, q_pkg, k_pkg, v_pkg, o_pkg, tcm_packBV, tcm_reuse, ws_qk_prob, ws_v_transpose,
                            ws_packed_v);
        return;
    }

    if (dtype_ == SpineDType::kFloat16) {
        ExecuteTyped<_spe_fp16_>(context, q_pkg, k_pkg, v_pkg, o_pkg, tcm_packBV, tcm_reuse, ws_qk_prob, ws_v_transpose,
                                 ws_packed_v);
        return;
    }
}

void SpineAttentionQuantizedDispatch::operator()(SpineComputeContext *       context,
                                                 SpineOperatorPackedTensor * input_tensors,
                                                 int64_t                     input_tensor_size,
                                                 SpineOperatorPackedTensor * output_tensors,
                                                 int64_t                     output_tensor_size,
                                                 void *,
                                                 void *) {
    if (input_tensor_size < 3 || output_tensor_size < 1) {
        return;
    }
    if (seq_ == 0 || !static_quantized_) {
        return;
    }

    auto & q_pkg = input_tensors[0];
    auto & k_pkg = input_tensors[1];
    auto & v_pkg = input_tensors[2];
    auto & o_pkg = output_tensors[0];

    ExecuteStaticQuantized(context, q_pkg, k_pkg, v_pkg, o_pkg);
}

}  // namespace spacemit::operators
