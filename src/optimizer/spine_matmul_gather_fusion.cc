// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "optimizer/spine_graph_transformer.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::framework::SpineTensor;

namespace {

bool SingleConsumerIs(SpineTensor & tensor, SpineNode * node, size_t input_index) {
    auto & consumers = tensor.GetConsumers();
    return consumers.size() == 1 && consumers[0].GetNode() == node && consumers[0].GetIndex() == input_index;
}

// Match a scalar Mul (one input is a numel==1 constant initializer). On success
// `data_input` points to the non-scalar data input tensor.
bool ParseScalarMulInput(SpineNode * mul, const SpineGraph & view, SpineTensor *& data_input) {
    data_input = nullptr;
    if (!mul || mul->OpType() != "Mul" || mul->InputCount() != 2 || mul->OutputCount() != 1) {
        return false;
    }

    auto & in0 = mul->Input(0);
    auto & in1 = mul->Input(1);

    const bool c0 = in0.Exists() && view.IsConstantInitializer(in0.Name());
    const bool c1 = in1.Exists() && view.IsConstantInitializer(in1.Name());
    if (c0 == c1) {
        return false;
    }

    auto & scalar_tensor = c0 ? in0 : in1;
    data_input           = c0 ? &in1 : &in0;
    if (!data_input || !data_input->Exists()) {
        return false;
    }

    const auto * initializer = view.GetConstantInitializer(scalar_tensor.Name());
    if (initializer == nullptr) {
        return false;
    }

    int64_t scalar_numel = 1;
    for (int i = 0; i < initializer->dims_size(); ++i) {
        scalar_numel *= initializer->dims(i);
    }

    return scalar_numel == 1;
}

// Parse a Gather with axis==0 whose indices is a constant integer initializer.
// On success `indices` holds the (int64) index values.
bool ParseGatherAxis0Indices(const SpineGraph & view, SpineNode * gather, std::vector<int64_t> & indices) {
    indices.clear();
    if (!gather || gather->OpType() != "Gather" || gather->InputCount() != 2 || gather->OutputCount() != 1) {
        return false;
    }

    int64_t axis = 0;
    auto    it   = gather->Attributes().find("axis");
    if (it != gather->Attributes().end() && it->second.has_i()) {
        axis = it->second.i();
    }
    if (axis != 0) {
        return false;
    }

    auto & indices_tensor = gather->Input(1);
    if (!indices_tensor.Exists() || !view.IsConstantInitializer(indices_tensor.Name())) {
        return false;
    }

    if (!SpineGraphTransformer::GetIntInitializerData(view, indices_tensor.Name(), indices)) {
        return false;
    }

    return !indices.empty();
}

// `indices` must be a full permutation of [0, batch): correct length, in-range,
// and all distinct. This guarantees the Gather output shape == input shape, so
// folding it away leaves the downstream Reshape/shape inference unchanged.
bool IsFullBatchPermutation(const std::vector<int64_t> & indices, int64_t batch) {
    if (batch <= 0 || static_cast<int64_t>(indices.size()) != batch) {
        return false;
    }
    std::unordered_set<int64_t> seen;
    seen.reserve(indices.size());
    for (auto v : indices) {
        if (v < 0 || v >= batch || !seen.insert(v).second) {
            return false;
        }
    }
    return true;
}

// Walk upstream from MultiHeadMatMul->Input(1): [Mul(scalar)] -> Reshape -> Gather(axis=0).
bool MatchWeightGatherChain(SpineNode *            matmul,
                            const SpineGraph &     view,
                            SpineNode *&           gather,
                            SpineNode *&           reshape,
                            SpineNode *&           optional_mul,
                            std::vector<int64_t> & batch_map) {
    gather       = nullptr;
    reshape      = nullptr;
    optional_mul = nullptr;
    batch_map.clear();

    if (!matmul || matmul->OpType() != "MultiHeadMatMul" || matmul->InputCount() < 2) {
        return false;
    }

    SpineNode * cur = matmul->Input(1).GetProducer().GetNode();
    if (!cur) {
        return false;
    }

    if (cur->OpType() == "Mul") {
        optional_mul                 = cur;
        SpineTensor * mul_data_input = nullptr;
        if (!ParseScalarMulInput(optional_mul, view, mul_data_input)) {
            return false;
        }
        if (!SingleConsumerIs(optional_mul->Output(0), matmul, 1)) {
            return false;
        }
        cur = mul_data_input->GetProducer().GetNode();
        if (!cur) {
            return false;
        }
    }

    if (cur->OpType() != "Reshape" || cur->InputCount() < 1 || cur->OutputCount() != 1) {
        return false;
    }
    reshape = cur;

    if (optional_mul) {
        // 校验 reshape 的输出只被该 Mul 消费, 否则融合会吞掉被旁路引用的中间张量
        auto & reshape_out = reshape->Output(0);
        if (reshape_out.GetConsumers().size() != 1 || reshape_out.GetConsumers()[0].GetNode() != optional_mul) {
            return false;
        }
    } else if (!SingleConsumerIs(reshape->Output(0), matmul, 1)) {
        return false;
    }

    cur = reshape->Input(0).GetProducer().GetNode();
    if (!cur) {
        return false;
    }
    gather = cur;

    if (!ParseGatherAxis0Indices(view, gather, batch_map)) {
        return false;
    }
    if (!SingleConsumerIs(gather->Output(0), reshape, 0)) {
        return false;
    }

    // Gather data input batch dim (axis 0) must match the permutation length.
    auto gather_in_dims = gather->Input(0).Dim();
    if (gather_in_dims.empty() || !IsFullBatchPermutation(batch_map, gather_in_dims[0])) {
        return false;
    }

    return true;
}

}  // namespace

void SpineGraphTransformer::GatherMatMulOptimization(SpineGraph & subgraph) {
    auto node_indices = subgraph.GetSpineNodesInTopologicalOrder();

    for (auto idx : node_indices) {
        auto * matmul = subgraph.GetSpineNode(idx);
        if (!matmul || matmul->OpType() != "MultiHeadMatMul") {
            continue;
        }

        SpineNode *          gather  = nullptr;
        SpineNode *          reshape = nullptr;
        SpineNode *          mul     = nullptr;
        std::vector<int64_t> batch_map;
        if (!MatchWeightGatherChain(matmul, subgraph, gather, reshape, mul, batch_map)) {
            continue;
        }

        // `mul` is matched only as a pattern guard: Gather is folded into PackB,
        // while the scalar Mul (if present) remains in the graph unchanged.

        std::vector<int> batch_map_int;
        batch_map_int.reserve(batch_map.size());
        for (auto v : batch_map) {
            batch_map_int.push_back(static_cast<int>(v));
        }
        matmul->AddAttribute("batch_index_map", batch_map_int);

        // Rewire Reshape's data input from the Gather output to the Gather data input,
        // then drop the now-orphaned Gather node.
        auto & gather_data_tensor = gather->Input(0);
        auto & gather_out_tensor  = gather->Output(0);

        gather_data_tensor.AddConsumer(SpineNodeArg(reshape, 0, false));
        reshape->Inputs()[0] = &gather_data_tensor;

        gather_out_tensor.RemoveConsumer(SpineNodeArg(reshape, 0, false));
        gather_out_tensor.ResetProducer();

        gather->Input(0).RemoveConsumer(SpineNodeArg(gather, 0, false));
        gather->Input(1).RemoveConsumer(SpineNodeArg(gather, 1, false));

        subgraph.RemoveNode(gather->Index());

        if (gather_out_tensor.GetConsumers().empty() && !gather_out_tensor.IsGraphOutput()) {
            subgraph.RemoveTensor(gather_out_tensor.Name());
        }
    }

    subgraph.TopoSort();
}

}  // namespace spacemit::optimizer
