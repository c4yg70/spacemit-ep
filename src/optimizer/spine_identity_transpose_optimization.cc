// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "optimizer/spine_graph_transformer.h"
#include "optimizer/spine_transpose_common_utils.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::framework::SpineTensor;

namespace {

static bool IsIdentityPerm(const std::vector<int64_t> & perm) {
    for (size_t i = 0; i < perm.size(); ++i) {
        if (perm[i] != static_cast<int64_t>(i)) {
            return false;
        }
    }
    return true;
}

}  // namespace

void SpineGraphTransformer::IdentityTransposeOptimization(SpineGraph & subgraph) {
    auto node_indices = subgraph.GetSpineNodesInTopologicalOrder();

    for (size_t idx : node_indices) {
        auto * trans = subgraph.GetSpineNode(idx);
        if (!trans || trans->OpType() != "Transpose") {
            continue;
        }

        if (trans->InputCount() < 1 || trans->OutputCount() < 1) {
            continue;
        }

        SpineTensor * trans_in  = trans->Inputs()[0];
        SpineTensor * trans_out = trans->Outputs()[0];
        if (!trans_in || !trans_out || !trans_in->Exists() || !trans_out->Exists()) {
            continue;
        }

        std::vector<int64_t> perm;
        if (!transpose_utils::GetTransposePermAttr(trans, perm)) {
            continue;
        }

        size_t rank = perm.size();
        if (rank == 0) {
            if (!transpose_utils::TryGetRankFromOnnx(subgraph, trans_in->Name(), rank)) {
                continue;
            }
            perm.resize(rank);
            for (size_t i = 0; i < rank; ++i) {
                perm[i] = static_cast<int64_t>(rank - 1 - i);
            }
        }

        if (perm.size() != rank || !transpose_utils::IsValidPerm(perm) || !IsIdentityPerm(perm)) {
            continue;
        }

        if (trans_out->IsGraphOutput()) {
            continue;
        }

        auto consumers = trans_out->GetConsumers();
        for (auto & consumer : consumers) {
            auto * node      = consumer.GetNode();
            size_t input_idx = consumer.GetIndex();
            if (!node || input_idx >= node->InputCount()) {
                continue;
            }

            node->Inputs()[input_idx] = trans_in;
            trans_in->AddConsumer(SpineNodeArg(node, input_idx, false));
            trans_out->RemoveConsumer(SpineNodeArg(node, input_idx, false));
        }

        trans_in->RemoveConsumer(SpineNodeArg(trans, 0, false));
        trans_out->ResetProducer();

        subgraph.RemoveNode(trans->Index());

        if (!trans_out->GetProducer().Exists() && trans_out->GetConsumers().empty()) {
            subgraph.RemoveTensor(trans_out->Name());
        }
    }

    subgraph.TopoSort();
}

}  // namespace spacemit::optimizer
