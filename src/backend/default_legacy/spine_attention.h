// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_attention_route.h"
#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

struct SpineScalarQuantInfo {
    bool       valid{ false };
    float      scale{ 0.0f };
    int32_t    zero_point{ 0 };
    DLDataType dtype{ core::dtype::kUndefined };
};

struct SpineAttentionGeometry {
    int64_t q_batch{ 0 };
    int64_t kv_batch{ 0 };
    int64_t q_heads{ 0 };
    int64_t kv_heads{ 0 };
    int64_t q_sequence{ 0 };
    int64_t kv_sequence{ 0 };
    int64_t qk_head_size{ 0 };
    int64_t value_head_size{ 0 };

    int64_t QHiddenSize() const { return q_heads * qk_head_size; }

    int64_t KHiddenSize() const { return kv_heads * qk_head_size; }

    int64_t VHiddenSize() const { return kv_heads * value_head_size; }

    int64_t OutputHiddenSize() const { return q_heads * value_head_size; }

    bool IsValid() const {
        return q_batch > 0 && kv_batch > 0 && q_heads > 0 && kv_heads > 0 && q_sequence >= 0 && kv_sequence >= 0 &&
               qk_head_size > 0 && value_head_size > 0;
    }

    bool IsUniform() const {
        return IsValid() && q_batch == kv_batch && q_heads == kv_heads && q_sequence == kv_sequence &&
               qk_head_size == value_head_size;
    }
};

class SpineAttentionOperator final : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineAttentionOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                            SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    ~SpineAttentionOperator() override = default;

    void Compile(SpineDefaultLegacyGraphExecutor & ex) override;
    void ReCompile(SpineDefaultLegacyGraphExecutor & ex) override;
    void KernelDispatch(SpineDefaultLegacyGraphExecutor & ex) override;

    const SpineAttentionGeometry & Geometry() const { return geometry_; }

    bool IsCausal() const { return is_causal_; }

    bool IsPackedQKVLayout() const { return packed_qkv_layout_; }

    bool IsValueTransposedLayout() const { return value_transposed_layout_; }

    const AttentionKVRoute & KVRoute() const { return kv_route_; }

    float Scale() const { return scale_; }

    float Softcap() const { return softcap_; }

    int64_t QKMatmulOutputMode() const { return qk_matmul_output_mode_; }

    const SpineScalarQuantInfo & InternalQKQuantInfo() const { return internal_qk_qinfo_; }

    const SpineScalarQuantInfo & InternalProbQuantInfo() const { return internal_prob_qinfo_; }

  private:
    void ValidateQKVOrThrow(SpineDefaultLegacyGraphExecutor & ex);

  private:
    SpineAttentionGeometry geometry_{};
    SpineDims              output_shape_{};
    AttentionKVRoute       kv_route_{};

    bool    packed_qkv_layout_{ false };
    bool    packed_qkv_layout_attr_{ false };
    bool    value_transposed_layout_{ true };
    int64_t value_transposed_layout_attr_{ -1 };

    // attrs
    bool      is_causal_{ false };
    int64_t   kv_num_heads_{ -1 };
    int64_t   q_num_heads_{ -1 };
    int64_t   qk_matmul_output_mode_{ 0 };
    SpineDims batch_index_map_{};
    float     scale_{ 0.0f };
    float     softcap_{ 0.0f };

    SpineScalarQuantInfo internal_qk_qinfo_{};
    SpineScalarQuantInfo internal_prob_qinfo_{};
};

}  // namespace spacemit::operators
