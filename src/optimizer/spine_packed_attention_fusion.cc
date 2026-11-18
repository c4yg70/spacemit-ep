// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "optimizer/spine_graph_transformer.h"

#include "backend/default_legacy/spine_attention_head_parallel_schedule.h"
#include "backend/default_legacy/spine_attention_route.h"
#include "core/env.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::framework::SpineTensor;
using ::spacemit::operators::AttentionKVRoute;
using ::spacemit::operators::CanUseHeadParallelAttention;
using ::spacemit::operators::HeadParallelAttentionKernelConfig;
using ::spacemit::operators::HeadParallelAttentionProblem;
using ::spacemit::operators::HeadParallelAttentionScratchPlan;
using ::spacemit::operators::TryBuildStandardAttentionKVRoute;
using ::spacemit::operators::TryGetHeadParallelAttentionKernelConfig;
using ::spacemit::operators::TryPlanHeadParallelAttentionScratch;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

namespace {

struct PackedAttentionMatch {
    SpineNode * q_reshape{};
    SpineNode * k_reshape{};
    SpineNode * v_reshape{};
    SpineNode * q_mul{};
    SpineNode * k_mul{};
    SpineNode * qk_matmul{};
    SpineNode * softmax{};
    SpineNode * pv_matmul{};
    SpineNode * output_reshape{};
    int64_t     q_batch{};
    int64_t     kv_batch{};
    int64_t     q_heads{};
    int64_t     kv_heads{};
    int64_t     q_sequence{};
    int64_t     kv_sequence{};
    int64_t     qk_head_size{};
    int64_t     value_head_size{};
    int64_t     q_hidden_size{};
    int64_t     k_hidden_size{};
    int64_t     v_hidden_size{};
    int64_t     output_hidden_size{};
    float       qk_scale{ 1.0f };
    SpineDims   batch_index_map{};
};

bool SingleConsumerIs(SpineTensor & tensor, SpineNode * node, size_t input_index) {
    auto & consumers = tensor.GetConsumers();
    return consumers.size() == 1 && consumers[0].GetNode() == node && consumers[0].GetIndex() == input_index;
}

bool IsQDQNode(SpineNode * node) {
    return node && (node->OpType() == "QuantizeLinear" || node->OpType() == "DequantizeLinear");
}

bool HasDirectQDQEdge(SpineTensor & tensor) {
    if (IsQDQNode(tensor.GetProducer().GetNode())) {
        return true;
    }
    return std::any_of(tensor.GetConsumers().begin(), tensor.GetConsumers().end(),
                       [](SpineNodeArg & consumer) { return IsQDQNode(consumer.GetNode()); });
}

bool IsStaticTensor(SpineTensor & tensor, size_t rank, SpineDType data_type) {
    if (!tensor.Exists() || tensor.IsDynamic() || tensor.Type() != data_type) {
        return false;
    }
    const auto dims = tensor.Dim();
    return dims.size() == rank && std::all_of(dims.begin(), dims.end(), [](int64_t dim) { return dim > 0; });
}

bool HasExactIntsAttribute(SpineNode * node, const std::string & name, const SpineDims & expected) {
    const auto it = node->Attributes().find(name);
    if (it == node->Attributes().end() || it->second.type() != ONNX_NAMESPACE::AttributeProto_AttributeType_INTS ||
        it->second.ints_size() != static_cast<int>(expected.size())) {
        return false;
    }

    for (size_t i = 0; i < expected.size(); ++i) {
        if (it->second.ints(static_cast<int>(i)) != expected[i]) {
            return false;
        }
    }
    return true;
}

bool MatchQKAttributes(SpineNode * node, bool & has_fused_scale, float & qk_scale) {
    const bool has_batch_index_map = node->Attributes().find("batch_index_map") != node->Attributes().end();
    const auto activation          = node->Attributes().find("activation");
    const auto activation_params   = node->Attributes().find("activation_params");
    const bool has_activation      = activation != node->Attributes().end();
    const bool has_params          = activation_params != node->Attributes().end();

    has_fused_scale                 = false;
    qk_scale                        = 1.0f;
    size_t expected_attribute_count = 2 + static_cast<size_t>(has_batch_index_map);
    if (has_activation || has_params) {
        if (!has_activation || !has_params ||
            activation->second.type() != ONNX_NAMESPACE::AttributeProto_AttributeType_STRING ||
            activation->second.s() != "MulScalar" ||
            activation_params->second.type() != ONNX_NAMESPACE::AttributeProto_AttributeType_FLOATS ||
            activation_params->second.floats_size() != 1 || !std::isfinite(activation_params->second.floats(0)) ||
            activation_params->second.floats(0) <= 0.0f) {
            return false;
        }
        has_fused_scale = true;
        qk_scale        = activation_params->second.floats(0);
        expected_attribute_count += 2;
    }

    return node->Attributes().size() == expected_attribute_count &&
           HasExactIntsAttribute(node, "transA", { 0, 2, 1, 3 }) &&
           HasExactIntsAttribute(node, "transB", { 0, 2, 3, 1 });
}

bool MatchPVAttributes(SpineNode * node) {
    const bool has_batch_index_map = node->Attributes().find("batch_index_map") != node->Attributes().end();
    return node->Attributes().size() == 2 + static_cast<size_t>(has_batch_index_map) &&
           HasExactIntsAttribute(node, "transB", { 0, 2, 1, 3 }) &&
           HasExactIntsAttribute(node, "transC", { 0, 2, 1, 3 });
}

bool MatchSoftmaxAttributes(SpineNode * softmax, size_t rank) {
    if (softmax->Attributes().size() > 1) {
        return false;
    }

    int64_t    axis      = softmax->SinceVersion() >= 13 ? -1 : 1;
    const auto axis_attr = softmax->Attributes().find("axis");
    if (axis_attr != softmax->Attributes().end()) {
        if (axis_attr->second.type() != ONNX_NAMESPACE::AttributeProto_AttributeType_INT) {
            return false;
        }
        axis = axis_attr->second.i();
    }
    if (axis < 0) {
        axis += static_cast<int64_t>(rank);
    }
    return axis == static_cast<int64_t>(rank) - 1;
}

bool MatchReshape(SpineNode * reshape, size_t output_rank) {
    if (!reshape || reshape->OpType() != "Reshape" || reshape->InputCount() != 2 || reshape->OutputCount() != 1 ||
        reshape->Output(0).IsDynamic()) {
        return false;
    }

    for (const auto & [name, attr] : reshape->Attributes()) {
        if (name != "allowzero" || attr.type() != ONNX_NAMESPACE::AttributeProto_AttributeType_INT || attr.i() != 0) {
            return false;
        }
    }

    const auto output_dims = reshape->Output(0).Dim();
    return output_dims.size() == output_rank &&
           std::all_of(output_dims.begin(), output_dims.end(), [](int64_t dim) { return dim > 0; });
}

bool MatchMulWithReshapeInput(SpineNode *  mul,
                              SpineNode *  consumer,
                              size_t       consumer_input_index,
                              SpineNode *& reshape,
                              size_t &     data_input_index) {
    reshape          = nullptr;
    data_input_index = 0;

    if (!mul || mul->OpType() != "Mul" || mul->InputCount() != 2 || mul->OutputCount() != 1 ||
        mul->Output(0).Type() != SpineDType::kFloat16 || mul->Output(0).IsGraphOutput() ||
        !SingleConsumerIs(mul->Output(0), consumer, consumer_input_index)) {
        return false;
    }

    for (size_t i = 0; i < mul->InputCount(); ++i) {
        auto * producer = mul->Input(i).GetProducer().GetNode();
        if (!MatchReshape(producer, 4)) {
            continue;
        }
        if (reshape != nullptr) {
            return false;
        }
        reshape          = producer;
        data_input_index = i;
    }

    return reshape != nullptr && !reshape->Output(0).IsGraphOutput() &&
           SingleConsumerIs(reshape->Output(0), mul, data_input_index);
}

bool MatchBatchIndexMaps(SpineNode * qk_matmul, SpineNode * pv_matmul, SpineDims & batch_index_map) {
    batch_index_map.clear();

    const auto qk_it      = qk_matmul->Attributes().find("batch_index_map");
    const auto pv_it      = pv_matmul->Attributes().find("batch_index_map");
    const bool qk_has_map = qk_it != qk_matmul->Attributes().end();
    const bool pv_has_map = pv_it != pv_matmul->Attributes().end();
    if (qk_has_map != pv_has_map) {
        return false;
    }
    if (!qk_has_map) {
        return true;
    }

    if (qk_it->second.type() != ONNX_NAMESPACE::AttributeProto_AttributeType_INTS ||
        pv_it->second.type() != ONNX_NAMESPACE::AttributeProto_AttributeType_INTS ||
        qk_it->second.ints_size() != pv_it->second.ints_size()) {
        return false;
    }

    SpineDims qk_map;
    SpineDims pv_map;
    qk_map.reserve(static_cast<size_t>(qk_it->second.ints_size()));
    pv_map.reserve(static_cast<size_t>(pv_it->second.ints_size()));
    for (int i = 0; i < qk_it->second.ints_size(); ++i) {
        qk_map.push_back(qk_it->second.ints(i));
        pv_map.push_back(pv_it->second.ints(i));
    }

    if (qk_map != pv_map) {
        return false;
    }

    batch_index_map = std::move(qk_map);
    return true;
}

bool NodesAreDistinct(const PackedAttentionMatch & match) {
    std::vector<size_t> indices{ match.q_reshape->Index(),     match.k_reshape->Index(), match.v_reshape->Index(),
                                 match.qk_matmul->Index(),     match.softmax->Index(),   match.pv_matmul->Index(),
                                 match.output_reshape->Index() };
    if (match.q_mul) {
        indices.push_back(match.q_mul->Index());
    }
    if (match.k_mul) {
        indices.push_back(match.k_mul->Index());
    }
    std::sort(indices.begin(), indices.end());
    return std::adjacent_find(indices.begin(), indices.end()) == indices.end();
}

int64_t GetHeadParallelFusionTcmCapacityBytes(size_t capacity) {
    return capacity > static_cast<size_t>(std::numeric_limits<int64_t>::max()) ? std::numeric_limits<int64_t>::max() :
                                                                                 static_cast<int64_t>(capacity);
}

bool PassesHeadParallelTargetGate(const PackedAttentionMatch & match, int64_t scratch_capacity_bytes) {
    HeadParallelAttentionKernelConfig kernel_config;
    if (!TryGetHeadParallelAttentionKernelConfig(match.kv_sequence, kernel_config)) {
        return false;
    }

    // The optimizer is independent of the executor's thread pool. One logical
    // worker is sufficient for static geometry, route, and overflow checks;
    // runtime Support() repeats them with the actual thread count.
    const HeadParallelAttentionProblem problem{
        match.q_batch,
        match.kv_batch,
        match.q_heads,
        match.kv_heads,
        match.q_sequence,
        match.kv_sequence,
        match.qk_head_size,
        match.value_head_size,
        match.q_hidden_size,
        match.k_hidden_size,
        match.v_hidden_size,
        match.output_hidden_size,
        1,
        std::max({ kernel_config.packed_a_element_bytes, kernel_config.packed_b_element_bytes,
                   kernel_config.score_element_bytes }),
    };
    AttentionKVRoute kv_route;
    if (!TryBuildStandardAttentionKVRoute(match.q_batch, match.kv_batch, match.q_heads, match.kv_heads,
                                          match.batch_index_map, kv_route) ||
        !CanUseHeadParallelAttention(problem, kv_route)) {
        return false;
    }

    // Fusion only proves that the minimum legal tile fits. Runtime Support()
    // selects the actual M tile using the real thread count and the same TCM
    // capacity, so optimizer policy stays independent of executor scheduling.
    HeadParallelAttentionScratchPlan minimum_plan;
    return TryPlanHeadParallelAttentionScratch(kernel_config, match.q_sequence, match.kv_sequence, match.qk_head_size,
                                               match.value_head_size, kernel_config.m_block, minimum_plan) &&
           minimum_plan.scratch_bytes <= scratch_capacity_bytes;
}

bool MatchPackedShapes(PackedAttentionMatch & match) {
    auto & q        = match.q_reshape->Input(0);
    auto & k        = match.k_reshape->Input(0);
    auto & v        = match.v_reshape->Input(0);
    auto & q4       = match.q_reshape->Output(0);
    auto & k4       = match.k_reshape->Output(0);
    auto & v4       = match.v_reshape->Output(0);
    auto & scaled_q = match.qk_matmul->Input(0);
    auto & scaled_k = match.qk_matmul->Input(1);
    auto & logits   = match.qk_matmul->Output(0);
    auto & prob     = match.softmax->Output(0);
    auto & context  = match.pv_matmul->Output(0);
    auto & output   = match.output_reshape->Output(0);

    constexpr auto kDataType = SpineDType::kFloat16;
    if (!IsStaticTensor(q, 3, kDataType) || !IsStaticTensor(k, 3, kDataType) || !IsStaticTensor(v, 3, kDataType) ||
        !IsStaticTensor(q4, 4, kDataType) || !IsStaticTensor(k4, 4, kDataType) || !IsStaticTensor(v4, 4, kDataType) ||
        !IsStaticTensor(scaled_q, 4, kDataType) || !IsStaticTensor(scaled_k, 4, kDataType) ||
        !IsStaticTensor(logits, 4, kDataType) || !IsStaticTensor(prob, 4, kDataType) ||
        !IsStaticTensor(context, 4, kDataType) || !IsStaticTensor(output, 3, kDataType) || HasDirectQDQEdge(q) ||
        HasDirectQDQEdge(k) || HasDirectQDQEdge(v) || HasDirectQDQEdge(output)) {
        return false;
    }

    const auto        q_shape         = q.Dim();
    const auto        k_shape         = k.Dim();
    const auto        v_shape         = v.Dim();
    const auto        q4_shape        = q4.Dim();
    const auto        k4_shape        = k4.Dim();
    const auto        v4_shape        = v4.Dim();
    const auto        q_batch         = q4_shape[0];
    const auto        kv_batch        = k4_shape[0];
    const auto        q_sequence      = q4_shape[1];
    const auto        kv_sequence     = k4_shape[1];
    const auto        q_heads         = q4_shape[2];
    const auto        kv_heads        = k4_shape[2];
    const auto        qk_head_size    = q4_shape[3];
    const auto        value_head_size = v4_shape[3];
    constexpr int64_t kMax            = std::numeric_limits<int64_t>::max();
    // MultiHeadMatMul/ONNX batch broadcasting can prove an equal-head or
    // singleton-KV-head (MQA) mapping. A general Hkv>1 GQA mapping requires an
    // explicit Repeat/Expand match and must not be inferred from shape alone.
    if ((q_heads != kv_heads && kv_heads != 1) || q_heads < kv_heads || q_heads % kv_heads != 0 ||
        qk_head_size > kMax / q_heads || qk_head_size > kMax / kv_heads || value_head_size > kMax / kv_heads ||
        value_head_size > kMax / q_heads || q_heads > static_cast<int64_t>(std::numeric_limits<int>::max()) ||
        kv_heads > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        return false;
    }
    const auto q_hidden      = q_heads * qk_head_size;
    const auto k_hidden      = kv_heads * qk_head_size;
    const auto v_hidden      = kv_heads * value_head_size;
    const auto output_hidden = q_heads * value_head_size;

    const SpineDims q_packed_shape{ q_batch, q_sequence, q_hidden };
    const SpineDims k_packed_shape{ kv_batch, kv_sequence, k_hidden };
    const SpineDims v_packed_shape{ kv_batch, kv_sequence, v_hidden };
    const SpineDims q_unpacked_shape{ q_batch, q_sequence, q_heads, qk_head_size };
    const SpineDims k_unpacked_shape{ kv_batch, kv_sequence, kv_heads, qk_head_size };
    const SpineDims v_unpacked_shape{ kv_batch, kv_sequence, kv_heads, value_head_size };
    const SpineDims qk_logical_q_shape{ q_batch, q_heads, q_sequence, qk_head_size };
    const SpineDims logits_shape{ q_batch, q_heads, q_sequence, kv_sequence };
    const SpineDims context_shape{ q_batch, q_sequence, q_heads, value_head_size };
    const SpineDims output_shape{ q_batch, q_sequence, output_hidden };
    if (q_shape != q_packed_shape || k_shape != k_packed_shape || v_shape != v_packed_shape ||
        q4_shape != q_unpacked_shape || k4_shape != k_unpacked_shape || v4_shape != v_unpacked_shape ||
        (scaled_q.Dim() != q_unpacked_shape && scaled_q.Dim() != qk_logical_q_shape) ||
        scaled_k.Dim() != k_unpacked_shape || logits.Dim() != logits_shape || prob.Dim() != logits_shape ||
        context.Dim() != context_shape || output.Dim() != output_shape) {
        return false;
    }

    match.q_batch            = q_batch;
    match.kv_batch           = kv_batch;
    match.q_heads            = q_heads;
    match.kv_heads           = kv_heads;
    match.q_sequence         = q_sequence;
    match.kv_sequence        = kv_sequence;
    match.qk_head_size       = qk_head_size;
    match.value_head_size    = value_head_size;
    match.q_hidden_size      = q_hidden;
    match.k_hidden_size      = k_hidden;
    match.v_hidden_size      = v_hidden;
    match.output_hidden_size = output_hidden;
    return true;
}

bool MatchPackedAttention(SpineNode * softmax, PackedAttentionMatch & match) {
    if (!softmax || softmax->OpType() != "Softmax" || softmax->InputCount() != 1 || softmax->OutputCount() != 1 ||
        softmax->Input(0).IsGraphOutput() || softmax->Output(0).IsGraphOutput() ||
        !MatchSoftmaxAttributes(softmax, 4)) {
        return false;
    }

    auto * qk_matmul       = softmax->Input(0).GetProducer().GetNode();
    bool   has_fused_scale = false;
    float  qk_scale        = 1.0f;
    if (!qk_matmul || qk_matmul->OpType() != "MultiHeadMatMul" || qk_matmul->InputCount() != 2 ||
        qk_matmul->OutputCount() != 1 || !SingleConsumerIs(qk_matmul->Output(0), softmax, 0) ||
        !MatchQKAttributes(qk_matmul, has_fused_scale, qk_scale)) {
        return false;
    }

    SpineNode * q_reshape = nullptr;
    SpineNode * k_reshape = nullptr;
    SpineNode * q_mul     = nullptr;
    SpineNode * k_mul     = nullptr;
    if (has_fused_scale) {
        q_reshape = qk_matmul->Input(0).GetProducer().GetNode();
        k_reshape = qk_matmul->Input(1).GetProducer().GetNode();
        if (!MatchReshape(q_reshape, 4) || !MatchReshape(k_reshape, 4) || q_reshape == k_reshape ||
            q_reshape->Output(0).IsGraphOutput() || k_reshape->Output(0).IsGraphOutput() ||
            !SingleConsumerIs(q_reshape->Output(0), qk_matmul, 0) ||
            !SingleConsumerIs(k_reshape->Output(0), qk_matmul, 1)) {
            return false;
        }
    } else {
        q_mul = qk_matmul->Input(0).GetProducer().GetNode();
        k_mul = qk_matmul->Input(1).GetProducer().GetNode();
        if (!q_mul || !k_mul || q_mul == k_mul) {
            return false;
        }

        size_t q_mul_data_index = 0;
        size_t k_mul_data_index = 0;
        if (!MatchMulWithReshapeInput(q_mul, qk_matmul, 0, q_reshape, q_mul_data_index) ||
            !MatchMulWithReshapeInput(k_mul, qk_matmul, 1, k_reshape, k_mul_data_index)) {
            return false;
        }
    }

    auto & prob = softmax->Output(0);
    if (prob.GetConsumers().size() != 1) {
        return false;
    }
    auto * pv_matmul = prob.GetConsumers()[0].GetNode();
    if (!pv_matmul || prob.GetConsumers()[0].GetIndex() != 0 || pv_matmul->OpType() != "MultiHeadMatMul" ||
        pv_matmul->InputCount() != 2 || pv_matmul->OutputCount() != 1 || !MatchPVAttributes(pv_matmul)) {
        return false;
    }

    if (!MatchBatchIndexMaps(qk_matmul, pv_matmul, match.batch_index_map)) {
        return false;
    }

    auto * v_reshape = pv_matmul->Input(1).GetProducer().GetNode();
    if (!MatchReshape(v_reshape, 4) || v_reshape->Output(0).IsGraphOutput() ||
        !SingleConsumerIs(v_reshape->Output(0), pv_matmul, 1)) {
        return false;
    }

    auto & context = pv_matmul->Output(0);
    if (context.IsGraphOutput() || context.GetConsumers().size() != 1) {
        return false;
    }
    auto * output_reshape = context.GetConsumers()[0].GetNode();
    if (context.GetConsumers()[0].GetIndex() != 0 || !MatchReshape(output_reshape, 3) ||
        !SingleConsumerIs(context, output_reshape, 0)) {
        return false;
    }

    match.q_reshape      = q_reshape;
    match.k_reshape      = k_reshape;
    match.v_reshape      = v_reshape;
    match.q_mul          = q_mul;
    match.k_mul          = k_mul;
    match.qk_matmul      = qk_matmul;
    match.softmax        = softmax;
    match.pv_matmul      = pv_matmul;
    match.output_reshape = output_reshape;
    match.qk_scale       = qk_scale;
    if (!NodesAreDistinct(match)) {
        return false;
    }
    return MatchPackedShapes(match);
}

}  // namespace

void SpineGraphTransformer::PackedAttentionFusion(SpineGraph & subgraph) {
    if (IsPassDisabled("PackedAttentionFusion") || GetCoreArchID() != SpineCoreArchID::CoreArchA100) {
        return;
    }

    const int64_t scratch_capacity_bytes = GetHeadParallelFusionTcmCapacityBytes(GetSharedMemSize());
    auto          node_indices           = subgraph.GetSpineNodesInTopologicalOrder();
    bool          fused_any              = false;
    for (size_t idx : node_indices) {
        auto * softmax = subgraph.GetSpineNode(idx);

        PackedAttentionMatch match;
        if (!MatchPackedAttention(softmax, match)) {
            continue;
        }

        // Non-uniform Q/KV geometry has no legacy Attention fallback. Only
        // replace the source subgraph after proving that the head-parallel
        // kernel, route, and minimum per-thread TCM plan are all viable.
        if (!PassesHeadParallelTargetGate(match, scratch_capacity_bytes)) {
            continue;
        }

        // MultiHeadMatMul's transA optimization may have changed only Q's
        // logical metadata to BHSD. The physical input remains BSHD, so restore
        // that metadata before replacing its consumer with Attention.
        const SpineDims q_rank4_shape{
            match.q_batch,
            match.q_sequence,
            match.q_heads,
            match.qk_head_size,
        };
        const SpineDims k_rank4_shape{
            match.kv_batch,
            match.kv_sequence,
            match.kv_heads,
            match.qk_head_size,
        };
        match.qk_matmul->Input(0).SetDim(q_rank4_shape);
        match.qk_matmul->Input(1).SetDim(k_rank4_shape);

        auto new_node        = std::make_unique<SpineNode>();
        new_node->Name()     = match.qk_matmul->Name() + "_FusePackedAttention";
        new_node->OpType()   = "Attention";
        new_node->OpDomain() = "";
        new_node->SetSinceVersion(match.softmax->SinceVersion());

        // For an unfused graph, keep the original scalar Mul outputs and their
        // materialized f16 rounding boundary. If MatMulScaleFusion already
        // absorbed those Muls, feed the Reshape outputs and transfer the exact
        // QK epilogue scalar to Attention.scale.
        new_node->Inputs().push_back(match.qk_matmul->Inputs()[0]);
        new_node->Inputs().push_back(match.qk_matmul->Inputs()[1]);
        new_node->Inputs().push_back(match.v_reshape->Outputs()[0]);
        new_node->Outputs().push_back(match.pv_matmul->Outputs()[0]);

        new_node->AddAttribute("is_causal", 0);
        new_node->AddAttribute("kv_num_heads", static_cast<int>(match.kv_heads));
        new_node->AddAttribute("packed_qkv_layout", 1);
        new_node->AddAttribute("q_num_heads", static_cast<int>(match.q_heads));
        new_node->AddAttribute("qk_matmul_output_mode", 0);
        new_node->AddAttribute("softcap", 0.0f);
        new_node->AddAttribute("scale", match.qk_scale);
        if (!match.batch_index_map.empty()) {
            new_node->AddAttribute("batch_index_map", match.batch_index_map);
        }

        ResolveFusion(subgraph, { match.qk_matmul->Index(), match.softmax->Index(), match.pv_matmul->Index() },
                      std::move(new_node));
        fused_any = true;
    }

    if (fused_any) {
        subgraph.TopoSort();
    }
}

}  // namespace spacemit::optimizer
