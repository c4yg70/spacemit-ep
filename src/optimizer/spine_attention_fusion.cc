// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "optimizer/spine_graph_transformer.h"
#include "utils/node_helper.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::framework::SpineTensor;

using ::spacemit::core::SpineDims;

struct ScalarQuantInfo {
    float   scale{ 0.0f };
    int64_t zero_point{ 0 };
    int64_t onnx_dtype{ ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED };
};

static int64_t ToOnnxTensorProtoDataType(DLDataType dt) {
    switch (core::DTypeKey(dt)) {
        case core::DTypeKey(core::dtype::kInt8):
            return ONNX_NAMESPACE::TensorProto_DataType_INT8;
        case core::DTypeKey(core::dtype::kUInt8):
            return ONNX_NAMESPACE::TensorProto_DataType_UINT8;
        case core::DTypeKey(core::dtype::kInt32):
            return ONNX_NAMESPACE::TensorProto_DataType_INT32;
        default:
            return ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED;
    }
}

static bool GetZeroPointValue(const SpineGraph & view, SpineTensor & zp_tensor, int64_t & zero_point) {
    switch (core::DTypeKey(zp_tensor.Type())) {
        case core::DTypeKey(core::dtype::kInt8):
            zero_point = SpineGraphTransformer::GetTensorValue<int8_t>(view, zp_tensor.Name());
            return true;
        case core::DTypeKey(core::dtype::kUInt8):
            zero_point = SpineGraphTransformer::GetTensorValue<uint8_t>(view, zp_tensor.Name());
            return true;
        case core::DTypeKey(core::dtype::kInt32):
            zero_point = SpineGraphTransformer::GetTensorValue<int32_t>(view, zp_tensor.Name());
            return true;
        default:
            return false;
    }
}

static bool ParseQuantizedNodeInfo(SpineNode * node, bool is_q_node, const SpineGraph & view, ScalarQuantInfo & info) {
    if (!node) {
        return false;
    }
    if (is_q_node) {
        if (node->OpType() != "QuantizeLinear") {
            return false;
        }
    } else {
        if (node->OpType() != "DequantizeLinear") {
            return false;
        }
    }
    if (node->InputCount() < 3 || node->OutputCount() != 1) {
        return false;
    }

    auto & scale_tensor = node->Input(1);
    auto & zp_tensor    = node->Input(2);
    if (!scale_tensor.Exists() || !zp_tensor.Exists()) {
        return false;
    }
    if (!view.IsConstantInitializer(scale_tensor.Name()) || !view.IsConstantInitializer(zp_tensor.Name())) {
        return false;
    }

    info.scale = SpineGraphTransformer::GetTensorValue<float>(view, scale_tensor.Name());
    if (!GetZeroPointValue(view, zp_tensor, info.zero_point)) {
        return false;
    }

    info.onnx_dtype = is_q_node ? ToOnnxTensorProtoDataType(node->Output(0).Type()) :
                                  ToOnnxTensorProtoDataType(node->Input(0).Type());
    return info.onnx_dtype != ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED;
}

static bool ParseQDQPairInfo(SpineNode * q_node, SpineNode * dq_node, const SpineGraph & view, ScalarQuantInfo & info) {
    constexpr float kQuantAttrEps = 1e-6f;

    ScalarQuantInfo q_info;
    ScalarQuantInfo dq_info;
    if (!ParseQuantizedNodeInfo(q_node, true, view, q_info)) {
        return false;
    }
    if (!ParseQuantizedNodeInfo(dq_node, false, view, dq_info)) {
        return false;
    }

    if (std::fabs(q_info.scale - dq_info.scale) > kQuantAttrEps) {
        return false;
    }
    if (q_info.zero_point != dq_info.zero_point) {
        return false;
    }
    if (q_info.onnx_dtype != dq_info.onnx_dtype) {
        return false;
    }

    info = q_info;
    return true;
}

static bool SingleConsumerIs(SpineTensor & t, SpineNode * node, size_t input_index) {
    auto & cs = t.GetConsumers();
    if (cs.size() != 1) {
        return false;
    }
    return cs[0].GetNode() == node && cs[0].GetIndex() == input_index;
}

static SpineNode * GetProducerSkippingSingleQDQ(SpineTensor & t,
                                                SpineNode **  q_node  = nullptr,
                                                SpineNode **  dq_node = nullptr) {
    auto * producer = t.GetProducer().GetNode();
    if (!producer || producer->OpType() != "DequantizeLinear" || producer->InputCount() < 1 ||
        producer->OutputCount() != 1) {
        return producer;
    }

    auto * q = producer->Input(0).GetProducer().GetNode();
    if (!q || q->OpType() != "QuantizeLinear" || q->InputCount() < 1 || q->OutputCount() != 1) {
        return producer;
    }

    if (!SingleConsumerIs(q->Output(0), producer, 0)) {
        return producer;
    }

    if (q_node) {
        *q_node = q;
    }
    if (dq_node) {
        *dq_node = producer;
    }

    return q->Input(0).GetProducer().GetNode();
}

static bool ParseMulScale(SpineNode * mul, const SpineGraph & view, SpineTensor *& data_tensor, float & scale_value) {
    if (!mul || mul->OpType() != "Mul") {
        return false;
    }
    if (mul->InputCount() != 2 || mul->OutputCount() != 1) {
        return false;
    }

    auto & in0 = mul->Input(0);
    auto & in1 = mul->Input(1);

    const bool c0 = in0.Exists() && view.IsConstantInitializer(in0.Name());
    const bool c1 = in1.Exists() && view.IsConstantInitializer(in1.Name());
    if (c0 == c1) {
        return false;
    }

    if (c0) {
        data_tensor = &in1;
        scale_value = SpineGraphTransformer::GetTensorValue<float>(view, in0.Name());
    } else {
        data_tensor = &in0;
        scale_value = SpineGraphTransformer::GetTensorValue<float>(view, in1.Name());
    }
    return true;
}

static bool GetTransposePerm(SpineNode * trans, std::vector<int64_t> & perm) {
    if (!trans || trans->OpType() != "Transpose") {
        return false;
    }
    perm.clear();
    auto it = trans->Attributes().find("perm");
    if (it == trans->Attributes().end() || it->second.ints_size() == 0) {
        return false;
    }
    perm.reserve(static_cast<size_t>(it->second.ints_size()));
    for (int i = 0; i < it->second.ints_size(); ++i) {
        perm.push_back(it->second.ints(i));
    }
    return true;
}

static void SetTransposePerm(SpineNode * trans, const std::vector<int64_t> & perm) {
    if (!trans || trans->OpType() != "Transpose") {
        return;
    }
    auto & attrs = trans->Attributes();
    auto   it    = attrs.find("perm");
    if (it != attrs.end()) {
        it->second.clear_ints();
        for (auto v : perm) {
            it->second.add_ints(v);
        }
    } else {
        std::vector<int> perm_i;
        perm_i.reserve(perm.size());
        for (auto v : perm) {
            perm_i.push_back(static_cast<int>(v));
        }
        trans->AddAttribute("perm", perm_i);
    }
}

static bool DimsCompatibleEqual(const SpineDims & a, const SpineDims & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] > 0 && b[i] > 0 && a[i] != b[i]) {
            return false;
        }
    }
    return true;
}

static SpineDims ApplyPerm(const SpineDims & in, const std::vector<int64_t> & perm) {
    SpineDims out;
    out.resize(in.size(), -1);
    for (size_t i = 0; i < perm.size(); ++i) {
        int64_t src = perm[i];
        if (src < 0) {
            src += static_cast<int64_t>(perm.size());
        }
        out[i] = (src >= 0 && static_cast<size_t>(src) < in.size()) ? in[static_cast<size_t>(src)] : -1;
    }
    return out;
}

static bool InferPermToMatchQ(const SpineDims & k_dims, const SpineDims & q_dims, std::vector<int64_t> & perm_out) {
    if (k_dims.size() != 4 || q_dims.size() != 4) {
        return false;
    }

    std::vector<int64_t> tail = { 1, 2, 3 };
    do {
        std::vector<int64_t> perm    = { 0, tail[0], tail[1], tail[2] };
        auto                 k_after = ApplyPerm(k_dims, perm);
        if (DimsCompatibleEqual(k_after, q_dims)) {
            perm_out = perm;
            return true;
        }
    } while (std::next_permutation(tail.begin(), tail.end()));

    return false;
}

static bool EnsureVTransposeForBHDS(SpineNode *       v_transpose,
                                    SpineTensor *     v_transpose_input,
                                    const SpineDims & q_dims) {
    if (!v_transpose || v_transpose->OpType() != "Transpose") {
        return false;
    }
    if (!v_transpose_input || v_transpose_input->IsDynamic()) {
        return false;
    }

    auto v_input_dims = v_transpose_input->Dim();
    if (v_input_dims.size() != 4) {
        return false;
    }

    std::vector<int64_t> current_perm;
    if (!GetTransposePerm(v_transpose, current_perm)) {
        return false;
    }
    if (current_perm.size() != 4) {
        return false;
    }

    auto v_output_dims = ApplyPerm(v_input_dims, current_perm);

    if (q_dims.size() != 4) {
        return false;
    }

    SpineDims expected_v_dims = { q_dims[0], q_dims[1], q_dims[3], q_dims[2] };

    if (DimsCompatibleEqual(v_output_dims, expected_v_dims)) {
        return true;
    }

    if (DimsCompatibleEqual(v_output_dims, q_dims)) {
        std::vector<int64_t> new_perm = current_perm;
        std::swap(new_perm[2], new_perm[3]);

        auto new_v_output_dims = ApplyPerm(v_input_dims, new_perm);
        if (!DimsCompatibleEqual(new_v_output_dims, expected_v_dims)) {
            std::vector<int64_t> tail  = { 1, 2, 3 };
            bool                 found = false;
            do {
                std::vector<int64_t> try_perm = { 0, tail[0], tail[1], tail[2] };
                auto                 try_dims = ApplyPerm(v_input_dims, try_perm);
                if (DimsCompatibleEqual(try_dims, expected_v_dims)) {
                    new_perm = try_perm;
                    found    = true;
                    break;
                }
            } while (std::next_permutation(tail.begin(), tail.end()));

            if (!found) {
                return false;
            }
        }

        SetTransposePerm(v_transpose, new_perm);

        auto & v_output = v_transpose->Output(0);
        if (v_output.Exists()) {
            v_output.SetDim(ApplyPerm(v_input_dims, new_perm));
        }

        return true;
    }

    std::vector<int64_t> tail = { 1, 2, 3 };
    do {
        std::vector<int64_t> try_perm = { 0, tail[0], tail[1], tail[2] };
        auto                 try_dims = ApplyPerm(v_input_dims, try_perm);
        if (DimsCompatibleEqual(try_dims, expected_v_dims)) {
            SetTransposePerm(v_transpose, try_perm);
            auto & v_output = v_transpose->Output(0);
            if (v_output.Exists()) {
                v_output.SetDim(try_dims);
            }
            return true;
        }
    } while (std::next_permutation(tail.begin(), tail.end()));

    return false;
}

static std::string MakeUniqueTensorName(SpineGraph & g, const std::string & base) {
    if (!g.GetSpineTensor(base)) {
        return base;
    }
    for (int i = 0; i < 100000; ++i) {
        std::string n = base + "_" + std::to_string(i);
        if (!g.GetSpineTensor(n)) {
            return n;
        }
    }
    return base + "_uniq";
}

static bool AdjustExistingTransposeForAttention(SpineNode * trans,
                                                SpineNode * q_node  = nullptr,
                                                SpineNode * dq_node = nullptr) {
    if (!trans || trans->OpType() != "Transpose" || trans->InputCount() != 1 || trans->OutputCount() != 1) {
        return false;
    }

    std::vector<int64_t> perm;
    if (!GetTransposePerm(trans, perm) || perm.size() < 2) {
        return false;
    }

    std::swap(perm[perm.size() - 1], perm[perm.size() - 2]);
    SetTransposePerm(trans, perm);

    auto * trans_input = &trans->Input(0);
    if (trans_input && trans_input->Exists() && !trans_input->IsDynamic()) {
        auto new_dims = ApplyPerm(trans_input->Dim(), perm);
        trans->Output(0).SetDim(new_dims);
        if (q_node && q_node->OutputCount() == 1) {
            q_node->Output(0).SetDim(new_dims);
        }
        if (dq_node && dq_node->OutputCount() == 1) {
            dq_node->Output(0).SetDim(new_dims);
        }
    }

    return true;
}

static bool InsertTransposeBeforeQDQForAttention(SpineGraph &      subgraph,
                                                 SpineNode *       q_node,
                                                 SpineNode *       dq_node,
                                                 const SpineDims & q_dims,
                                                 SpineTensor *&    dq_output_for_attn) {
    if (!q_node || !dq_node || q_node->OpType() != "QuantizeLinear" || dq_node->OpType() != "DequantizeLinear") {
        return false;
    }
    if (q_node->InputCount() < 3 || q_node->OutputCount() != 1 || dq_node->InputCount() < 3 ||
        dq_node->OutputCount() != 1) {
        return false;
    }
    if (q_dims.size() != 4) {
        return false;
    }

    auto * src = &q_node->Input(0);
    if (!src || !src->Exists() || src->IsDynamic()) {
        return false;
    }

    auto src_dims = src->Dim();
    if (src_dims.size() != 4) {
        return false;
    }

    SpineDims expected_v_dims = { q_dims[0], q_dims[1], q_dims[3], q_dims[2] };
    if (DimsCompatibleEqual(src_dims, expected_v_dims)) {
        q_node->Output(0).SetDim(expected_v_dims);
        dq_node->Output(0).SetDim(expected_v_dims);
        dq_output_for_attn = &dq_node->Output(0);
        return true;
    }

    std::vector<int64_t> v_perm;
    if (DimsCompatibleEqual(src_dims, q_dims)) {
        v_perm = { 0, 1, 3, 2 };
    } else {
        std::vector<int64_t> tail  = { 1, 2, 3 };
        bool                 found = false;
        do {
            std::vector<int64_t> try_perm = { 0, tail[0], tail[1], tail[2] };
            auto                 try_dims = ApplyPerm(src_dims, try_perm);
            if (DimsCompatibleEqual(try_dims, expected_v_dims)) {
                v_perm = try_perm;
                found  = true;
                break;
            }
        } while (std::next_permutation(tail.begin(), tail.end()));

        if (!found) {
            return false;
        }
    }

    auto transposed_name = MakeUniqueTensorName(subgraph, src->Name() + "_transpose_for_attention_q");
    auto transposed      = std::make_unique<SpineTensor>(transposed_name);
    transposed->SetType(src->Type());
    transposed->SetDim(expected_v_dims);

    auto * transposed_ptr = transposed.get();
    subgraph.AddTensor(std::move(transposed));

    auto trans_new        = std::make_unique<SpineNode>();
    trans_new->Name()     = q_node->Name() + "_pre_transpose_for_attention";
    trans_new->OpType()   = "Transpose";
    trans_new->OpDomain() = "";

    std::vector<int> perm_i;
    perm_i.reserve(v_perm.size());
    for (auto v : v_perm) {
        perm_i.push_back(static_cast<int>(v));
    }
    trans_new->AddAttribute("perm", perm_i);

    trans_new->Inputs().push_back(src);
    trans_new->Outputs().push_back(transposed_ptr);

    src->RemoveConsumer(SpineNodeArg(q_node, 0, false));
    src->AddConsumer(SpineNodeArg(trans_new.get(), 0, false));

    q_node->Inputs()[0] = transposed_ptr;
    transposed_ptr->SetProducer(SpineNodeArg(trans_new.get(), 0, true));
    transposed_ptr->AddConsumer(SpineNodeArg(q_node, 0, false));

    q_node->Output(0).SetDim(expected_v_dims);
    dq_node->Output(0).SetDim(expected_v_dims);
    dq_output_for_attn = &dq_node->Output(0);

    subgraph.AddNode(std::move(trans_new));
    return true;
}

static bool GetHeadsFromDim1(SpineTensor & t, int & heads) {
    if (t.IsDynamic()) {
        return false;
    }
    auto d = t.Dim();
    if (d.size() < 2) {
        return false;
    }
    if (d[1] <= 0) {
        return false;
    }
    heads = static_cast<int>(d[1]);
    return true;
}

static bool HasInternalAttentionQDQAttrs(SpineNode * node) {
    if (!node) {
        return false;
    }
    auto & attrs = node->Attributes();
    auto   it_qk = attrs.find("has_internal_qk_qdq");
    if (it_qk != attrs.end() && it_qk->second.i() != 0) {
        return true;
    }
    auto it_prob = attrs.find("has_internal_prob_qdq");
    return it_prob != attrs.end() && it_prob->second.i() != 0;
}

void SpineGraphTransformer::AttentionFusion(SpineGraph & subgraph) {
    const float kEps         = 1e-6f;
    auto        node_indices = subgraph.GetSpineNodesInTopologicalOrder();

    for (size_t idx : node_indices) {
        auto * mm2 = subgraph.GetSpineNode(idx);
        if (!mm2 || mm2->OpType() != "MatMul") {
            continue;
        }
        if (mm2->InputCount() != 2 || mm2->OutputCount() != 1) {
            continue;
        }

        SpineNode *     softmax           = nullptr;
        SpineNode *     mm1               = nullptr;
        SpineNode *     q1                = nullptr;
        SpineNode *     dq1               = nullptr;
        SpineNode *     q2                = nullptr;
        SpineNode *     dq2               = nullptr;
        bool            quantized_softmax = false;
        ScalarQuantInfo qk_logits_qinfo;
        ScalarQuantInfo prob_qinfo;

        auto * mm2_lhs_producer = mm2->Input(0).GetProducer().GetNode();
        if (mm2_lhs_producer && mm2_lhs_producer->OpType() == "Softmax") {
            softmax = mm2_lhs_producer;
            if (softmax->InputCount() != 1 || softmax->OutputCount() != 1) {
                continue;
            }
            if (!SingleConsumerIs(softmax->Output(0), mm2, 0)) {
                continue;
            }

            mm1 = softmax->Input(0).GetProducer().GetNode();
            if (!mm1 || mm1->OpType() != "MatMul") {
                continue;
            }
            if (mm1->InputCount() != 2 || mm1->OutputCount() != 1) {
                continue;
            }
            if (!SingleConsumerIs(mm1->Output(0), softmax, 0)) {
                continue;
            }
        } else if (mm2_lhs_producer && mm2_lhs_producer->OpType() == "DequantizeLinear") {
            dq2 = mm2_lhs_producer;
            if (dq2->InputCount() < 3 || dq2->OutputCount() != 1) {
                continue;
            }
            if (!SingleConsumerIs(dq2->Output(0), mm2, 0)) {
                continue;
            }

            q2 = dq2->Input(0).GetProducer().GetNode();
            if (!q2 || q2->OpType() != "QuantizeLinear" || q2->InputCount() < 3 || q2->OutputCount() != 1) {
                continue;
            }
            if (!SingleConsumerIs(q2->Output(0), dq2, 0)) {
                continue;
            }

            softmax = q2->Input(0).GetProducer().GetNode();
            if (!softmax || softmax->OpType() != "Softmax" || softmax->InputCount() != 1 ||
                softmax->OutputCount() != 1) {
                continue;
            }
            if (!SingleConsumerIs(softmax->Output(0), q2, 0)) {
                continue;
            }

            dq1 = softmax->Input(0).GetProducer().GetNode();
            if (!dq1 || dq1->OpType() != "DequantizeLinear" || dq1->InputCount() < 3 || dq1->OutputCount() != 1) {
                continue;
            }
            if (!SingleConsumerIs(dq1->Output(0), softmax, 0)) {
                continue;
            }

            q1 = dq1->Input(0).GetProducer().GetNode();
            if (!q1 || q1->OpType() != "QuantizeLinear" || q1->InputCount() < 3 || q1->OutputCount() != 1) {
                continue;
            }
            if (!SingleConsumerIs(q1->Output(0), dq1, 0)) {
                continue;
            }

            mm1 = q1->Input(0).GetProducer().GetNode();
            if (!mm1 || mm1->OpType() != "MatMul" || mm1->InputCount() != 2 || mm1->OutputCount() != 1) {
                continue;
            }
            if (!SingleConsumerIs(mm1->Output(0), q1, 0)) {
                continue;
            }

            if (!ParseQDQPairInfo(q1, dq1, subgraph, qk_logits_qinfo)) {
                continue;
            }
            if (!ParseQDQPairInfo(q2, dq2, subgraph, prob_qinfo)) {
                continue;
            }

            quantized_softmax = true;
        } else {
            continue;
        }

        auto * mulq = mm1->Input(0).GetProducer().GetNode();
        if (!quantized_softmax) {
            if (!mulq || mulq->OpType() != "Mul") {
                continue;
            }
            if (!SingleConsumerIs(mulq->Output(0), mm1, 0)) {
                continue;
            }
        }

        SpineNode * trans_k_qdq_q  = nullptr;
        SpineNode * trans_k_qdq_dq = nullptr;
        auto *      trans_k        = GetProducerSkippingSingleQDQ(mm1->Input(1), &trans_k_qdq_q, &trans_k_qdq_dq);
        if (!trans_k || trans_k->OpType() != "Transpose") {
            continue;
        }
        if (trans_k->InputCount() != 1 || trans_k->OutputCount() != 1) {
            continue;
        }
        if (trans_k_qdq_dq) {
            if (!SingleConsumerIs(trans_k_qdq_dq->Output(0), mm1, 1)) {
                continue;
            }
        } else if (!SingleConsumerIs(trans_k->Output(0), mm1, 1)) {
            continue;
        }

        auto * mulk = trans_k->Input(0).GetProducer().GetNode();
        if (!quantized_softmax) {
            if (!mulk || mulk->OpType() != "Mul") {
                continue;
            }
            if (mulk->OutputCount() != 1) {
                continue;
            }
            if (!SingleConsumerIs(mulk->Output(0), trans_k, 0)) {
                continue;
            }
        }

        SpineTensor * V_for_attn      = nullptr;
        SpineNode *   trans_v         = nullptr;
        SpineTensor * v_trans_input   = nullptr;
        bool          v_has_transpose = false;
        SpineNode *   trans_v_qdq_q   = nullptr;
        SpineNode *   trans_v_qdq_dq  = nullptr;

        auto * mm2_right_producer = GetProducerSkippingSingleQDQ(mm2->Input(1), &trans_v_qdq_q, &trans_v_qdq_dq);
        if (mm2_right_producer && mm2_right_producer->OpType() == "Transpose") {
            trans_v = mm2_right_producer;
            if (trans_v->InputCount() >= 1 && trans_v->OutputCount() == 1) {
                if (trans_v_qdq_dq) {
                    if (SingleConsumerIs(trans_v_qdq_dq->Output(0), mm2, 1)) {
                        v_trans_input   = &trans_v->Input(0);
                        v_has_transpose = true;
                    }
                } else if (SingleConsumerIs(trans_v->Output(0), mm2, 1)) {
                    v_trans_input   = &trans_v->Input(0);
                    v_has_transpose = true;
                }
            }
        }

        SpineTensor * q_data      = nullptr;
        SpineTensor * k_data      = nullptr;
        float         fused_scale = 0.0f;
        if (quantized_softmax) {
            q_data      = &mm1->Input(0);
            k_data      = &trans_k->Input(0);
            fused_scale = 1.0f;
        } else {
            float scale_q = 0.f;
            if (!ParseMulScale(mulq, subgraph, q_data, scale_q)) {
                continue;
            }

            float scale_k = 0.f;
            if (!ParseMulScale(mulk, subgraph, k_data, scale_k)) {
                continue;
            }

            if (std::fabs(scale_q - scale_k) > kEps) {
                continue;
            }
            fused_scale = scale_q * scale_k;
        }

        SpineTensor * K_for_attn = k_data;
        SpineDims     q_dims;
        if (!q_data->IsDynamic()) {
            q_dims = q_data->Dim();
        }
        if (!quantized_softmax) {
            if (q_data->IsDynamic() || k_data->IsDynamic()) {
                continue;
            }
            auto k_dims = k_data->Dim();
            if (q_dims.size() != 4 || k_dims.size() != 4) {
                continue;
            }

            std::vector<int64_t> perm_k;
            bool                 has_perm_k = GetTransposePerm(trans_k, perm_k);
            bool                 perm_k_ok  = false;
            if (has_perm_k && perm_k.size() == 4) {
                auto k_after = ApplyPerm(k_dims, perm_k);
                perm_k_ok    = DimsCompatibleEqual(k_after, q_dims);
            }
            if (!perm_k_ok) {
                if (!InferPermToMatchQ(k_dims, q_dims, perm_k)) {
                    continue;
                }
            }

            const bool perm_k_is_identity = (perm_k == std::vector<int64_t>({ 0, 1, 2, 3 }));

            if (!perm_k_is_identity) {
                auto k_aligned_name = MakeUniqueTensorName(subgraph, k_data->Name() + "_k_aligned");
                auto k_aligned      = std::make_unique<SpineTensor>(k_aligned_name);

                k_aligned->SetType(k_data->Type());
                k_aligned->SetDim(ApplyPerm(k_dims, perm_k));

                auto * k_aligned_ptr = k_aligned.get();
                subgraph.AddTensor(std::move(k_aligned));

                auto trans_new        = std::make_unique<SpineNode>();
                trans_new->Name()     = trans_k->Name() + "_before_attention";
                trans_new->OpType()   = "Transpose";
                trans_new->OpDomain() = "";

                std::vector<int> perm_i;
                perm_i.reserve(perm_k.size());
                for (auto v : perm_k) {
                    perm_i.push_back(static_cast<int>(v));
                }
                trans_new->AddAttribute("perm", perm_i);

                trans_new->Inputs().push_back(k_data);
                trans_new->Outputs().push_back(k_aligned_ptr);

                k_data->AddConsumer(SpineNodeArg(trans_new.get(), 0, false));
                k_aligned_ptr->SetProducer(SpineNodeArg(trans_new.get(), 0, true));

                subgraph.AddNode(std::move(trans_new));

                K_for_attn = k_aligned_ptr;
            }
        } else {
            if (!AdjustExistingTransposeForAttention(trans_k, trans_k_qdq_q, trans_k_qdq_dq)) {
                continue;
            }
            K_for_attn = &mm1->Input(1);
        }

        if (v_has_transpose && trans_v && v_trans_input) {
            if (!quantized_softmax) {
                if (!EnsureVTransposeForBHDS(trans_v, v_trans_input, q_dims)) {
                    continue;
                }
                V_for_attn = &trans_v->Output(0);
            } else {
                if (!AdjustExistingTransposeForAttention(trans_v, trans_v_qdq_q, trans_v_qdq_dq)) {
                    continue;
                }
                V_for_attn = &mm2->Input(1);
            }
        } else {
            SpineTensor * v_raw = &mm2->Input(1);
            if (!v_raw || !v_raw->Exists() || v_raw->IsDynamic()) {
                if (!quantized_softmax) {
                    continue;
                }
            }
            if (quantized_softmax) {
                if (!v_raw || v_raw->IsDynamic()) {
                    continue;
                }

                auto v_dims = v_raw->Dim();
                if (q_dims.size() != 4 || v_dims.size() != 4) {
                    continue;
                }

                SpineDims expected_v_dims = { q_dims[0], q_dims[1], q_dims[3], q_dims[2] };
                if (DimsCompatibleEqual(v_dims, expected_v_dims)) {
                    V_for_attn = v_raw;
                } else {
                    if (!trans_v_qdq_q || !trans_v_qdq_dq || !SingleConsumerIs(trans_v_qdq_dq->Output(0), mm2, 1)) {
                        continue;
                    }
                    if (!InsertTransposeBeforeQDQForAttention(subgraph, trans_v_qdq_q, trans_v_qdq_dq, q_dims,
                                                              V_for_attn)) {
                        continue;
                    }
                }
            } else {
                auto v_dims = v_raw->Dim();
                if (v_dims.size() != 4) {
                    continue;
                }

                SpineDims expected_v_dims = { q_dims[0], q_dims[1], q_dims[3], q_dims[2] };

                if (DimsCompatibleEqual(v_dims, expected_v_dims)) {
                    V_for_attn = v_raw;
                } else if (DimsCompatibleEqual(v_dims, q_dims)) {
                    auto v_aligned_name = MakeUniqueTensorName(subgraph, v_raw->Name() + "_v_transposed");
                    auto v_aligned      = std::make_unique<SpineTensor>(v_aligned_name);

                    v_aligned->SetType(v_raw->Type());
                    v_aligned->SetDim(expected_v_dims);

                    auto * v_aligned_ptr = v_aligned.get();
                    subgraph.AddTensor(std::move(v_aligned));

                    auto trans_v_new        = std::make_unique<SpineNode>();
                    trans_v_new->Name()     = v_raw->Name() + "_transpose_for_attention";
                    trans_v_new->OpType()   = "Transpose";
                    trans_v_new->OpDomain() = "";

                    std::vector<int> perm_v = { 0, 1, 3, 2 };
                    trans_v_new->AddAttribute("perm", perm_v);

                    trans_v_new->Inputs().push_back(v_raw);
                    trans_v_new->Outputs().push_back(v_aligned_ptr);

                    v_raw->AddConsumer(SpineNodeArg(trans_v_new.get(), 0, false));
                    v_aligned_ptr->SetProducer(SpineNodeArg(trans_v_new.get(), 0, true));

                    subgraph.AddNode(std::move(trans_v_new));

                    V_for_attn = v_aligned_ptr;
                } else {
                    std::vector<int64_t> tail  = { 1, 2, 3 };
                    bool                 found = false;
                    std::vector<int64_t> v_perm;
                    do {
                        std::vector<int64_t> try_perm = { 0, tail[0], tail[1], tail[2] };
                        auto                 try_dims = ApplyPerm(v_dims, try_perm);
                        if (DimsCompatibleEqual(try_dims, expected_v_dims)) {
                            v_perm = try_perm;
                            found  = true;
                            break;
                        }
                    } while (std::next_permutation(tail.begin(), tail.end()));

                    if (!found) {
                        continue;
                    }

                    auto v_aligned_name = MakeUniqueTensorName(subgraph, v_raw->Name() + "_v_transposed");
                    auto v_aligned      = std::make_unique<SpineTensor>(v_aligned_name);

                    v_aligned->SetType(v_raw->Type());
                    v_aligned->SetDim(expected_v_dims);

                    auto * v_aligned_ptr = v_aligned.get();
                    subgraph.AddTensor(std::move(v_aligned));

                    auto trans_v_new        = std::make_unique<SpineNode>();
                    trans_v_new->Name()     = v_raw->Name() + "_transpose_for_attention";
                    trans_v_new->OpType()   = "Transpose";
                    trans_v_new->OpDomain() = "";

                    std::vector<int> perm_i;
                    perm_i.reserve(v_perm.size());
                    for (auto v : v_perm) {
                        perm_i.push_back(static_cast<int>(v));
                    }
                    trans_v_new->AddAttribute("perm", perm_i);

                    trans_v_new->Inputs().push_back(v_raw);
                    trans_v_new->Outputs().push_back(v_aligned_ptr);

                    v_raw->AddConsumer(SpineNodeArg(trans_v_new.get(), 0, false));
                    v_aligned_ptr->SetProducer(SpineNodeArg(trans_v_new.get(), 0, true));

                    subgraph.AddNode(std::move(trans_v_new));

                    V_for_attn = v_aligned_ptr;
                }
            }
        }

        if (!V_for_attn) {
            continue;
        }

        int q_heads  = -1;
        int kv_heads = -1;
        if (!quantized_softmax) {
            if (!GetHeadsFromDim1(*q_data, q_heads)) {
                continue;
            }
            if (!GetHeadsFromDim1(*K_for_attn, kv_heads)) {
                continue;
            }
        }

        auto new_node        = std::make_unique<SpineNode>();
        new_node->Name()     = mm2->Name();
        new_node->OpType()   = "Attention";
        new_node->OpDomain() = "";

        new_node->Inputs().push_back(q_data);
        new_node->Inputs().push_back(K_for_attn);
        new_node->Inputs().push_back(V_for_attn);

        new_node->Outputs().push_back(mm2->Outputs()[0]);

        new_node->AddAttribute("is_causal", 0);
        new_node->AddAttribute("kv_num_heads", kv_heads);
        new_node->AddAttribute("q_num_heads", q_heads);
        new_node->AddAttribute("qk_matmul_output_mode", 0);
        new_node->AddAttribute("softcap", 0.0f);
        new_node->AddAttribute("scale", fused_scale);

        std::vector<size_t> old_indices;
        if (quantized_softmax) {
            new_node->AddAttribute("has_internal_qk_qdq", 1);
            new_node->AddAttribute("internal_qk_scale", qk_logits_qinfo.scale);
            new_node->AddAttribute("internal_qk_zero_point", static_cast<int>(qk_logits_qinfo.zero_point));
            new_node->AddAttribute("internal_qk_dtype", static_cast<int>(qk_logits_qinfo.onnx_dtype));
            new_node->AddAttribute("has_internal_prob_qdq", 1);
            new_node->AddAttribute("internal_prob_scale", prob_qinfo.scale);
            new_node->AddAttribute("internal_prob_zero_point", static_cast<int>(prob_qinfo.zero_point));
            new_node->AddAttribute("internal_prob_dtype", static_cast<int>(prob_qinfo.onnx_dtype));

            old_indices = std::vector<size_t>{ mm1->Index(), q1->Index(),  dq1->Index(), softmax->Index(),
                                               q2->Index(),  dq2->Index(), mm2->Index() };
        } else {
            old_indices = std::vector<size_t>{ mulq->Index(), mulk->Index(),    trans_k->Index(),
                                               mm1->Index(),  softmax->Index(), mm2->Index() };
        }

        ResolveFusion(subgraph, old_indices, std::move(new_node));
    }

    switch (accuracy_level_) {
        case 0:
            return;
        default:
            break;
    }

    subgraph.TopoSort();
    size_t max_index = subgraph.GetMaxNodeIndex();

    int64_t add_cast_count = 0;

    auto add_cast_to_f16_before_attention_input = [&](SpineNode * attn, int64_t input_index) {
        if (!attn) {
            return;
        }
        if (HasInternalAttentionQDQAttrs(attn)) {
            return;
        }
        if (attn->InputCount() <= static_cast<size_t>(input_index)) {
            return;
        }

        SpineTensor * src = attn->Inputs()[input_index];
        if (!src || !src->Exists()) {
            return;
        }

        if (src->Type() != core::dtype::kFloat32) {
            return;
        }

        auto cast_node = std::make_unique<SpineNode>();
        cast_node->Name() =
            attn->Name() + "_cast_to_f16_in" + std::to_string(input_index) + "_" + std::to_string(add_cast_count++);
        cast_node->OpType() = "Cast";
        cast_node->Inputs().push_back(src);
        cast_node->AddAttribute("to", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);

        src->AddConsumer(SpineNodeArg(cast_node.get(), 0, false));
        src->RemoveConsumer(SpineNodeArg(attn, input_index, false));

        auto cast_out = std::make_unique<SpineTensor>(cast_node->Name() + "_output");
        cast_out->SetProducer(SpineNodeArg(cast_node.get(), 0, true));
        cast_out->SetType(core::dtype::kFloat16);
        cast_out->SetDim(src->Dim());

        cast_node->Outputs().push_back(cast_out.get());

        attn->Inputs()[input_index] = cast_out.get();
        cast_out->AddConsumer(SpineNodeArg(attn, input_index, false));

        subgraph.AddTensor(std::move(cast_out));
        subgraph.AddNode(std::move(cast_node));
    };

    auto add_cast_to_f32_after_attention_output = [&](SpineNode * attn) {
        if (!attn) {
            return;
        }
        if (HasInternalAttentionQDQAttrs(attn)) {
            return;
        }
        if (attn->OutputCount() < 1) {
            return;
        }
        if (attn->Outputs().empty() || attn->Outputs()[0] == nullptr) {
            return;
        }

        SpineTensor * original_out = attn->Outputs()[0];
        if (!original_out || !original_out->Exists()) {
            return;
        }

        if (original_out->Type() != core::dtype::kFloat32) {
            return;
        }

        auto attn_f16_out = std::make_unique<SpineTensor>(original_out->Name() + "_f16");
        attn_f16_out->SetProducer(SpineNodeArg(attn, 0, true));
        attn_f16_out->SetType(core::dtype::kFloat16);
        attn_f16_out->SetDim(original_out->Dim());

        attn->Outputs()[0] = attn_f16_out.get();

        auto cast_node      = std::make_unique<SpineNode>();
        cast_node->Name()   = attn->Name() + "_cast_to_f32_out_" + std::to_string(add_cast_count++);
        cast_node->OpType() = "Cast";
        cast_node->Inputs().push_back(attn_f16_out.get());
        cast_node->AddAttribute("to", ONNX_NAMESPACE::TensorProto_DataType_FLOAT);

        attn_f16_out->AddConsumer(SpineNodeArg(cast_node.get(), 0, false));
        original_out->SetProducer(SpineNodeArg(cast_node.get(), 0, true));
        cast_node->Outputs().push_back(original_out);

        subgraph.AddTensor(std::move(attn_f16_out));
        subgraph.AddNode(std::move(cast_node));
    };

    for (size_t index = 0; index < max_index; ++index) {
        auto * node = subgraph.GetSpineNode(index);
        if (node == nullptr) {
            continue;
        }
        if (node->OpType() != "Attention") {
            continue;
        }

        if (node->InputCount() < 3 || node->OutputCount() < 1) {
            continue;
        }

        add_cast_to_f16_before_attention_input(node, 0);
        add_cast_to_f16_before_attention_input(node, 1);
        add_cast_to_f16_before_attention_input(node, 2);

        add_cast_to_f32_after_attention_output(node);
    }

    subgraph.TopoSort();
}

}  // namespace spacemit::optimizer
