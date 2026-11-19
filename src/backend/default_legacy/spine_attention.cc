// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_attention.h"

#include "backend/default_legacy/impl/spine_compute_attention_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "utils/utils.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;

namespace {

static DLDataType ConvertOnnxQuantDTypeOrUndef(int64_t onnx_dtype) {
    switch (onnx_dtype) {
        case ONNX_NAMESPACE::TensorProto_DataType_INT8:
            return core::dtype::kInt8;
        case ONNX_NAMESPACE::TensorProto_DataType_UINT8:
            return core::dtype::kUInt8;
        case ONNX_NAMESPACE::TensorProto_DataType_INT32:
            return core::dtype::kInt32;
        default:
            return core::dtype::kUndefined;
    }
}

}  // namespace

void SpineAttentionOperator::ValidateQKVOrThrow(SpineDefaultLegacyGraphExecutor & ex) {
    SPINE_EXPECT(GetNode()->InputCount() == 3, "Attention expects 3 inputs(Q,K,V)");
    SPINE_EXPECT(GetNode()->OutputCount() == 1, "Attention expects 1 output");

    auto * q = ex.GetMemory(GetNode()->Input(0));
    auto * k = ex.GetMemory(GetNode()->Input(1));
    auto * v = ex.GetMemory(GetNode()->Input(2));
    SPINE_EXPECT(q && k && v, "Attention input memory is null");

    const auto dt = q->tensor_info.dtype;
    SPINE_EXPECT((dt == core::dtype::kFloat32 || dt == core::dtype::kFloat16), "Attention only supports f32/f16");
    SPINE_EXPECT(k->tensor_info.dtype == dt && v->tensor_info.dtype == dt, "Attention requires Q/K/V dtype一致");

    const auto & qs = q->tensor_info.shape;
    const auto & ks = k->tensor_info.shape;
    const auto & vs = v->tensor_info.shape;

    // Non-packed: Q/K are [B,H,S,D] (or [H,S,D]), V is [B,H,Dv,Skv] or
    // [B,H,Skv,Dv]. Packed: Q=[Bq,Sq,Hq,D], K=[Bkv,Skv,Hkv,D],
    // V=[Bkv,Skv,Hkv,Dv]. Rank-3 packed tensors flatten their H/D tail.
    SPINE_EXPECT((qs.size() == 4 || qs.size() == 3) && qs.size() == ks.size() && qs.size() == vs.size(),
                 "Attention requires rank=3/4 for Q/K/V and identical ranks");

    auto & geometry = geometry_;

    packed_qkv_layout_       = false;
    value_transposed_layout_ = true;
    geometry                 = {};
    output_shape_.clear();

    if (packed_qkv_layout_attr_) {
        SPINE_EXPECT(qs.size() == 4, "packed rank-4 Attention requires Q/K/V shape [B,S,H,D]");
        SPINE_EXPECT(value_transposed_layout_attr_ <= 0,
                     "packed rank-4 Attention uses BSHD V and cannot set value_transposed_layout=1");

        geometry.q_batch         = qs[0];
        geometry.q_sequence      = qs[1];
        geometry.q_heads         = qs[2];
        geometry.qk_head_size    = qs[3];
        geometry.kv_batch        = ks[0];
        geometry.kv_sequence     = ks[1];
        geometry.kv_heads        = ks[2];
        geometry.value_head_size = vs[3];

        SPINE_EXPECT(ks[3] == geometry.qk_head_size, "K head_size {} must equal Q head_size {}", ks[3],
                     geometry.qk_head_size);
        SPINE_EXPECT(vs[0] == geometry.kv_batch && vs[1] == geometry.kv_sequence && vs[2] == geometry.kv_heads,
                     "packed V must match K [Bkv,Skv,Hkv], got K=[{},{},{}] V=[{},{},{}]", geometry.kv_batch,
                     geometry.kv_sequence, geometry.kv_heads, vs[0], vs[1], vs[2]);

        packed_qkv_layout_       = true;
        value_transposed_layout_ = false;
    } else if (qs.size() == 4) {
        geometry.q_batch      = qs[0];
        geometry.q_heads      = qs[1];
        geometry.q_sequence   = qs[2];
        geometry.qk_head_size = qs[3];
        geometry.kv_batch     = ks[0];
        geometry.kv_heads     = ks[1];
        geometry.kv_sequence  = ks[2];

        SPINE_EXPECT(ks[3] == geometry.qk_head_size, "K head_size {} must equal Q head_size {}", ks[3],
                     geometry.qk_head_size);
        SPINE_EXPECT(vs[0] == geometry.kv_batch, "V batch {} must equal K batch {}", vs[0], geometry.kv_batch);
        SPINE_EXPECT(vs[1] == geometry.kv_heads, "V num_heads {} must equal K num_heads {}", vs[1], geometry.kv_heads);
        const bool can_use_transposed_v    = vs[3] == geometry.kv_sequence;
        const bool can_use_nontransposed_v = vs[2] == geometry.kv_sequence;
        const bool use_explicit_v_layout   = value_transposed_layout_attr_ >= 0;
        value_transposed_layout_ = use_explicit_v_layout ? value_transposed_layout_attr_ != 0 : can_use_transposed_v;
        if (value_transposed_layout_) {
            SPINE_EXPECT(can_use_transposed_v,
                         "value_transposed_layout=1 requires V [Bkv,Hkv,Dv,Skv], got K sequence {} and V [{},{}]",
                         geometry.kv_sequence, vs[2], vs[3]);
            geometry.value_head_size = vs[2];
        } else {
            SPINE_EXPECT(can_use_nontransposed_v,
                         "value_transposed_layout=0 requires V [Bkv,Hkv,Skv,Dv], got K sequence {} and V [{},{}]",
                         geometry.kv_sequence, vs[2], vs[3]);
            geometry.value_head_size = vs[3];
        }
    } else {
        if (q_num_heads_ > 0 || kv_num_heads_ > 0) {
            SPINE_EXPECT(q_num_heads_ > 0 && kv_num_heads_ > 0,
                         "rank-3 packed Attention requires both q_num_heads and kv_num_heads");
            SPINE_EXPECT(value_transposed_layout_attr_ <= 0,
                         "packed rank-3 Attention uses BSH V and cannot set value_transposed_layout=1");

            geometry.q_batch     = qs[0];
            geometry.q_sequence  = qs[1];
            geometry.q_heads     = q_num_heads_;
            geometry.kv_batch    = ks[0];
            geometry.kv_sequence = ks[1];
            geometry.kv_heads    = kv_num_heads_;

            const int64_t q_hidden_size = qs[2];
            const int64_t k_hidden_size = ks[2];
            const int64_t v_hidden_size = vs[2];

            SPINE_EXPECT(vs[0] == geometry.kv_batch && vs[1] == geometry.kv_sequence,
                         "packed rank-3 V must match K [Bkv,Skv], got K=[{},{}] V=[{},{}]", geometry.kv_batch,
                         geometry.kv_sequence, vs[0], vs[1]);
            SPINE_EXPECT(q_hidden_size % geometry.q_heads == 0, "Q hidden size {} is not divisible by q_num_heads {}",
                         q_hidden_size, geometry.q_heads);
            SPINE_EXPECT(k_hidden_size % geometry.kv_heads == 0, "K hidden size {} is not divisible by kv_num_heads {}",
                         k_hidden_size, geometry.kv_heads);
            SPINE_EXPECT(v_hidden_size % geometry.kv_heads == 0, "V hidden size {} is not divisible by kv_num_heads {}",
                         v_hidden_size, geometry.kv_heads);

            geometry.qk_head_size    = q_hidden_size / geometry.q_heads;
            geometry.value_head_size = v_hidden_size / geometry.kv_heads;
            SPINE_EXPECT(k_hidden_size / geometry.kv_heads == geometry.qk_head_size,
                         "K head_size mismatch: expected {}, got hidden={} heads={}", geometry.qk_head_size,
                         k_hidden_size, geometry.kv_heads);

            packed_qkv_layout_       = true;
            value_transposed_layout_ = false;
        } else {
            geometry.q_batch      = 1;
            geometry.q_heads      = qs[0];
            geometry.q_sequence   = qs[1];
            geometry.qk_head_size = qs[2];
            geometry.kv_batch     = 1;
            geometry.kv_heads     = ks[0];
            geometry.kv_sequence  = ks[1];

            SPINE_EXPECT(ks[2] == geometry.qk_head_size, "K head_size {} must equal Q head_size {}", ks[2],
                         geometry.qk_head_size);
            SPINE_EXPECT(vs[0] == geometry.kv_heads, "V num_heads {} must equal K num_heads {}", vs[0],
                         geometry.kv_heads);
            const bool can_use_transposed_v    = vs[2] == geometry.kv_sequence;
            const bool can_use_nontransposed_v = vs[1] == geometry.kv_sequence;
            value_transposed_layout_ =
                value_transposed_layout_attr_ >= 0 ? value_transposed_layout_attr_ != 0 : can_use_transposed_v;
            if (value_transposed_layout_) {
                SPINE_EXPECT(can_use_transposed_v,
                             "value_transposed_layout=1 requires V [Hkv,Dv,Skv], got K sequence {} and V [{},{}]",
                             geometry.kv_sequence, vs[1], vs[2]);
                geometry.value_head_size = vs[1];
            } else {
                SPINE_EXPECT(can_use_nontransposed_v,
                             "value_transposed_layout=0 requires V [Hkv,Skv,Dv], got K sequence {} and V [{},{}]",
                             geometry.kv_sequence, vs[1], vs[2]);
                geometry.value_head_size = vs[2];
            }
        }
    }

    SPINE_EXPECT(geometry.IsValid(), "Attention invalid Q/K/V geometry");
    SPINE_EXPECT(geometry.q_heads >= geometry.kv_heads && geometry.q_heads % geometry.kv_heads == 0,
                 "Attention requires grouped-query head mapping Hq % Hkv == 0, got Hq={} Hkv={}", geometry.q_heads,
                 geometry.kv_heads);

    if (q_num_heads_ > 0) {
        SPINE_EXPECT(q_num_heads_ == geometry.q_heads, "q_num_heads {} != resolved Q heads {}", q_num_heads_,
                     geometry.q_heads);
    }
    if (kv_num_heads_ > 0) {
        SPINE_EXPECT(kv_num_heads_ == geometry.kv_heads, "kv_num_heads {} != resolved KV heads {}", kv_num_heads_,
                     geometry.kv_heads);
    }

    if (batch_index_map_.empty()) {
        SPINE_EXPECT(geometry.q_batch == geometry.kv_batch || geometry.kv_batch == 1,
                     "Attention requires Bq == Bkv or singleton KV broadcast when batch_index_map is empty, got "
                     "Bq={} Bkv={}",
                     geometry.q_batch, geometry.kv_batch);
    } else {
        SPINE_EXPECT(static_cast<int64_t>(batch_index_map_.size()) == geometry.q_batch,
                     "Attention batch_index_map size {} must equal Q batch {}", batch_index_map_.size(),
                     geometry.q_batch);
        for (size_t i = 0; i < batch_index_map_.size(); ++i) {
            SPINE_EXPECT(batch_index_map_[i] >= 0 && batch_index_map_[i] < geometry.kv_batch,
                         "Attention batch_index_map[{}]={} is outside KV batch [0,{})", i, batch_index_map_[i],
                         geometry.kv_batch);
        }
    }

    constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
    SPINE_EXPECT(
        geometry.q_heads <= kMax / geometry.qk_head_size && geometry.kv_heads <= kMax / geometry.qk_head_size &&
            geometry.kv_heads <= kMax / geometry.value_head_size && geometry.q_heads <= kMax / geometry.value_head_size,
        "Attention hidden size overflow");
    SPINE_EXPECT(TryBuildStandardAttentionKVRoute(geometry.q_batch, geometry.kv_batch, geometry.q_heads,
                                                  geometry.kv_heads, batch_index_map_, kv_route_),
                 "Attention failed to normalize its Q-to-KV route");

    if (packed_qkv_layout_) {
        output_shape_ =
            qs.size() == 4 ?
                SpineDims{ geometry.q_batch, geometry.q_sequence, geometry.q_heads, geometry.value_head_size } :
                SpineDims{ geometry.q_batch, geometry.q_sequence, geometry.OutputHiddenSize() };
    } else {
        output_shape_ = qs.size() == 4 ? SpineDims{ geometry.q_batch, geometry.q_heads, geometry.q_sequence,
                                                    geometry.value_head_size } :
                                         SpineDims{ geometry.q_heads, geometry.q_sequence, geometry.value_head_size };
    }

    SPINE_EXPECT(qk_matmul_output_mode_ == 0 || qk_matmul_output_mode_ == 1,
                 "qk_matmul_output_mode only supports 0/1 in this implementation");

    if (scale_ <= 0.0f) {
        scale_ = 1.0f / std::sqrt(static_cast<float>(geometry.qk_head_size));
    }

    if (softcap_ < 0.0f) {
        softcap_ = 0.0f;
    }
}

void SpineAttentionOperator::Compile(SpineDefaultLegacyGraphExecutor & ex) {
    input_tensors_.resize(3);
    output_tensors_.resize(1);

    input_tensors_[0].tensor = ex.GetMemory(GetNode()->Input(0));
    input_tensors_[1].tensor = ex.GetMemory(GetNode()->Input(1));
    input_tensors_[2].tensor = ex.GetMemory(GetNode()->Input(2));

    // attrs
    is_causal_                    = (GetAttributes(GetNode(), "is_causal", std::optional<int64_t>(0)) != 0);
    kv_num_heads_                 = GetAttributes(GetNode(), "kv_num_heads", std::optional<int64_t>(-1));
    q_num_heads_                  = GetAttributes(GetNode(), "q_num_heads", std::optional<int64_t>(-1));
    qk_matmul_output_mode_        = GetAttributes(GetNode(), "qk_matmul_output_mode", std::optional<int64_t>(0));
    packed_qkv_layout_attr_       = (GetAttributes(GetNode(), "packed_qkv_layout", std::optional<int64_t>(0)) != 0);
    value_transposed_layout_attr_ = GetAttributes(GetNode(), "value_transposed_layout", std::optional<int64_t>(-1));
    SPINE_EXPECT(value_transposed_layout_attr_ >= -1 && value_transposed_layout_attr_ <= 1,
                 "value_transposed_layout must be 0 or 1 when specified, got {}", value_transposed_layout_attr_);
    batch_index_map_ = GetAttributes(GetNode(), "batch_index_map", SpineDims{});
    scale_           = GetAttributes(GetNode(), "scale", std::optional<float>(0.0f));
    softcap_         = GetAttributes(GetNode(), "softcap", std::optional<float>(0.0f));

    internal_qk_qinfo_.valid = (GetAttributes(GetNode(), "has_internal_qk_qdq", std::optional<int64_t>(0)) != 0);
    if (internal_qk_qinfo_.valid) {
        internal_qk_qinfo_.scale = GetAttributes(GetNode(), "internal_qk_scale", std::optional<float>(0.0f));
        internal_qk_qinfo_.zero_point =
            static_cast<int32_t>(GetAttributes(GetNode(), "internal_qk_zero_point", std::optional<int64_t>(0)));
        internal_qk_qinfo_.dtype = ConvertOnnxQuantDTypeOrUndef(GetAttributes(
            GetNode(), "internal_qk_dtype", std::optional<int64_t>(ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED)));
    }

    internal_prob_qinfo_.valid = (GetAttributes(GetNode(), "has_internal_prob_qdq", std::optional<int64_t>(0)) != 0);
    if (internal_prob_qinfo_.valid) {
        internal_prob_qinfo_.scale = GetAttributes(GetNode(), "internal_prob_scale", std::optional<float>(0.0f));
        internal_prob_qinfo_.zero_point =
            static_cast<int32_t>(GetAttributes(GetNode(), "internal_prob_zero_point", std::optional<int64_t>(0)));
        internal_prob_qinfo_.dtype = ConvertOnnxQuantDTypeOrUndef(GetAttributes(
            GetNode(), "internal_prob_dtype", std::optional<int64_t>(ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED)));
    }

    ReCompile(ex);
    output_tensors_[0].tensor = ex.GetMemory(GetNode()->Output(0));
    is_static_quantized_      = CheckQDQCommon(ex, 3, 1);
}

void SpineAttentionOperator::ReCompile(SpineDefaultLegacyGraphExecutor & ex) {
    ValidateQKVOrThrow(ex);

    auto * q = ex.GetMemory(GetNode()->Input(0));
    ex.SetMemory(GetNode()->Output(0), OnnxTensorInfo(q->tensor_info.dtype, output_shape_), nullptr);
}

void SpineAttentionOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & ex) {
    const auto & geometry = Geometry();

    auto __kernel_dispatch = [&]() {
        {
            auto dispatch = std::make_unique<SpineAttentionHeadParallelDispatch>(ex);
            if (dispatch->Support(ex, this)) {
                dispatch->Dispatch(ex, this);
                SetComputeDispatch(dispatch.release());
                return true;
            }
        }

        {
            auto dispatch = std::make_unique<SpineAttentionDispatch>(ex);
            if (dispatch->Support(ex, this)) {
                dispatch->Dispatch(ex, this);
                SetComputeDispatch(dispatch.release());
                return true;
            }
        }

        {
            auto dispatch = std::make_unique<SpineAttentionQuantizedDispatch>(ex);
            if (dispatch->Support(ex, this)) {
                dispatch->Dispatch(ex, this);
                SetComputeDispatch(dispatch.release());
                return true;
            }
        }

        return false;
    };

    SPINE_EXPECT(__kernel_dispatch(),
                 "Attention has no supported dispatch for Bq={} Bkv={} Hq={} Hkv={} Sq={} Skv={} D={} Dv={}",
                 geometry.q_batch, geometry.kv_batch, geometry.q_heads, geometry.kv_heads, geometry.q_sequence,
                 geometry.kv_sequence, geometry.qk_head_size, geometry.value_head_size);
}

ADD_SPINE_OPERATOR_IMPL(Attention, SpineAttentionOperator)

}  // namespace spacemit::operators
