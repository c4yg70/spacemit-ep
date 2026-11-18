// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "optimizer/spine_graph_transformer.h"
#include "optimizer/spine_transpose_common_utils.h"

namespace spacemit::optimizer {

using ::spacemit::framework::NodeAttributes;
using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineTensor;

// -------- helpers --------

static bool GetBoolIntAttr(const NodeAttributes & attrs, const std::string & key, bool default_v = false) {
    auto it = attrs.find(key);
    if (it == attrs.end()) {
        return default_v;
    }
    const auto & ap = it->second;
    if (ap.has_i()) {
        return ap.i() != 0;
    }
    return default_v;
}

static bool GetMatMulTransB(SpineNode * matmul) {
    if (!matmul) {
        return false;
    }
    if (GetBoolIntAttr(matmul->Attributes(), "transB", false)) {
        return true;
    }
    return false;
}

static void SetIntAttr(NodeAttributes & attrs, const std::string & name, int64_t v) {
    ONNX_NAMESPACE::AttributeProto a;
    a.set_name(name);
    a.set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
    a.set_i(v);
    attrs[name] = a;
}

static void SetMatMulTransB(SpineNode * matmul, bool v) {
    if (!matmul) {
        return;
    }
    const int64_t iv = v ? 1 : 0;

    SetIntAttr(matmul->Attributes(), "transB", iv);
}

static void SetTransposePermAttr(SpineNode * trans, const std::vector<int64_t> & perm) {
    ONNX_NAMESPACE::AttributeProto a;
    a.set_name("perm");
    a.set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INTS);
    for (auto v : perm) {
        a.add_ints(v);
    }
    trans->Attributes()["perm"] = a;
}

static bool IsQDQNode(SpineNode * node) {
    if (!node) {
        return false;
    }

    return node->OpType() == "QuantizeLinear" || node->OpType() == "DequantizeLinear";
}

static bool MatchTransparentSingleOutputNode(SpineNode *    producer,
                                             SpineNode *    current_node,
                                             size_t         current_index,
                                             SpineTensor *  current_tensor,
                                             SpineTensor *& producer_in,
                                             SpineTensor *& producer_out) {
    producer_in  = nullptr;
    producer_out = nullptr;

    if (!producer || !current_tensor || producer->InputCount() < 1 || producer->OutputCount() != 1) {
        return false;
    }

    producer_in  = producer->Inputs()[0];
    producer_out = producer->Outputs()[0];
    if (!producer_in || !producer_out || producer_out != current_tensor) {
        return false;
    }

    if (producer_out->IsGraphOutput() || producer_out->GetConsumers().size() != 1) {
        return false;
    }

    auto consumer = producer_out->GetConsumers()[0];
    if (consumer.GetNode() != current_node || consumer.GetIndex() != current_index) {
        return false;
    }

    return true;
}

static bool MatchTransparentDynamicQLinearNode(SpineNode *    producer,
                                               SpineNode *    current_node,
                                               size_t         current_index,
                                               SpineTensor *  current_tensor,
                                               SpineTensor *& producer_in,
                                               SpineTensor *& producer_out) {
    producer_in  = nullptr;
    producer_out = nullptr;

    if (!producer || producer->OpType() != "DynamicQuantizeLinear" || !current_node ||
        current_node->OpType() != "DequantizeLinear" || !current_tensor) {
        return false;
    }

    if (producer->InputCount() < 1 || producer->OutputCount() != 3) {
        return false;
    }

    if (current_node->InputCount() < 3 || current_node->OutputCount() != 1) {
        return false;
    }

    producer_in               = producer->Inputs()[0];
    producer_out              = producer->Outputs()[0];
    auto * producer_out_scale = producer->Outputs()[1];
    auto * producer_out_zp    = producer->Outputs()[2];
    if (!producer_in || !producer_out || !producer_out_scale || !producer_out_zp || producer_out != current_tensor) {
        return false;
    }

    if (&current_node->Input(0) != producer_out || &current_node->Input(1) != producer_out_scale ||
        &current_node->Input(2) != producer_out_zp) {
        return false;
    }

    if (producer_out->IsGraphOutput() || producer_out->GetConsumers().size() != 1) {
        return false;
    }
    if (producer_out_scale->IsGraphOutput() || producer_out_scale->GetConsumers().size() != 1) {
        return false;
    }
    if (producer_out_zp->IsGraphOutput() || producer_out_zp->GetConsumers().size() != 1) {
        return false;
    }

    auto data_consumer  = producer_out->GetConsumers()[0];
    auto scale_consumer = producer_out_scale->GetConsumers()[0];
    auto zp_consumer    = producer_out_zp->GetConsumers()[0];
    if (data_consumer.GetNode() != current_node || data_consumer.GetIndex() != current_index) {
        return false;
    }
    if (scale_consumer.GetNode() != current_node || scale_consumer.GetIndex() != 1) {
        return false;
    }
    if (zp_consumer.GetNode() != current_node || zp_consumer.GetIndex() != 2) {
        return false;
    }

    return true;
}

static bool MatchMatMulRightInputPath(SpineNode *    matmul,
                                      SpineNode *&   trans,
                                      SpineTensor *& trans_in,
                                      SpineTensor *& trans_out,
                                      SpineNode *&   transpose_direct_consumer,
                                      size_t &       transpose_direct_consumer_input_index) {
    trans                                 = nullptr;
    trans_in                              = nullptr;
    trans_out                             = nullptr;
    transpose_direct_consumer             = nullptr;
    transpose_direct_consumer_input_index = std::numeric_limits<size_t>::max();

    if (!matmul || matmul->OpType() != "MatMul" || matmul->InputCount() < 2) {
        return false;
    }

    SpineNode *   current_node   = matmul;
    size_t        current_index  = 1;
    SpineTensor * current_tensor = matmul->Inputs()[1];
    if (!current_tensor || !current_tensor->Exists()) {
        return false;
    }

    while (current_tensor && current_tensor->Exists()) {
        SpineNode * producer = current_tensor->GetProducer().GetNode();
        if (!producer) {
            return false;
        }

        SpineTensor * producer_in  = nullptr;
        SpineTensor * producer_out = nullptr;

        if (IsQDQNode(producer)) {
            if (!MatchTransparentSingleOutputNode(producer, current_node, current_index, current_tensor, producer_in,
                                                  producer_out)) {
                return false;
            }
        } else if (producer->OpType() == "DynamicQuantizeLinear") {
            if (!MatchTransparentDynamicQLinearNode(producer, current_node, current_index, current_tensor, producer_in,
                                                    producer_out)) {
                return false;
            }
        } else {
            if (!MatchTransparentSingleOutputNode(producer, current_node, current_index, current_tensor, producer_in,
                                                  producer_out)) {
                return false;
            }
            if (producer->OpType() != "Transpose") {
                return false;
            }

            trans                                 = producer;
            trans_in                              = producer_in;
            trans_out                             = producer_out;
            transpose_direct_consumer             = current_node;
            transpose_direct_consumer_input_index = current_index;
            return true;
        }

        current_node   = producer;
        current_index  = 0;
        current_tensor = producer_in;
    }
    return false;
}

void SpineGraphTransformer::TransposeMatMulOptimization(SpineGraph & subgraph) {
    auto node_indices = subgraph.GetSpineNodesInTopologicalOrder();

    for (size_t idx : node_indices) {
        auto * matmul = subgraph.GetSpineNode(idx);
        if (!matmul || matmul->OpType() != "MatMul") {
            continue;
        }
        if (matmul->InputCount() < 2) {
            continue;
        }

        if (GetMatMulTransB(matmul)) {
            continue;
        }

        SpineNode *   trans                                 = nullptr;
        SpineTensor * trans_in                              = nullptr;
        SpineTensor * trans_out                             = nullptr;
        SpineNode *   transpose_direct_consumer             = nullptr;
        size_t        transpose_direct_consumer_input_index = std::numeric_limits<size_t>::max();
        if (!MatchMatMulRightInputPath(matmul, trans, trans_in, trans_out, transpose_direct_consumer,
                                       transpose_direct_consumer_input_index)) {
            continue;
        }

        std::vector<int64_t> perm_old;
        if (!transpose_utils::GetTransposePermAttr(trans, perm_old)) {
            continue;
        }

        size_t rank = perm_old.size();
        if (rank == 0) {
            if (!transpose_utils::TryGetRankFromOnnx(subgraph, trans_in->Name(), rank)) {
                continue;
            }
            perm_old.resize(rank);
            for (size_t i = 0; i < rank; ++i) {
                perm_old[i] = static_cast<int64_t>(rank - 1 - i);
            }
        }

        if (rank < 2) {
            continue;
        }
        if (perm_old.size() != rank) {
            continue;
        }
        if (!transpose_utils::IsValidPerm(perm_old)) {
            continue;
        }

        std::vector<int64_t> perm_new = perm_old;
        std::swap(perm_new[rank - 2], perm_new[rank - 1]);

        SetMatMulTransB(matmul, true);

        SetTransposePermAttr(trans, perm_new);
    }
    subgraph.TopoSort();
}

}  // namespace spacemit::optimizer
