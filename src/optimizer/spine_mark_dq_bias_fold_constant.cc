// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "optimizer/spine_graph_transformer.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;

namespace {

bool IsDenseLikeOp(const std::string & op_type) {
    return op_type == "MatMul" || op_type == "Gemm" || op_type == "BatchGemm" || op_type == "Conv" ||
           op_type == "ConvWithBinary" || op_type == "ConvExpand" || op_type == "ConvTranspose" ||
           op_type == "MultiHeadMatMul";
}

}  // namespace

void SpineGraphTransformer::MarkDQBiasFoldConstant(SpineGraph & subgraph) {
    (void) subgraph;
    if (IsPassDisabled("MarkDQBiasFoldConstant")) {
        return;
    }

    for (auto * node : subgraph.GetSpineNodes()) {
        if (node == nullptr || !IsDenseLikeOp(node->OpType())) {
            continue;
        }

        // Weight-only quantized Conv/MatMul/Gemm: activation is float, weight
        // comes from DequantizeLinear. Float kernels require a constant float
        // weight, so fold that DQ at compile time. Skip when activation is
        // already DQ (static QDQ / dynq legalization owns that path).
        if (node->InputCount() >= 2) {
            auto &     act          = node->Input(0);
            auto *     act_producer = act.Exists() ? act.GetProducer().GetNode() : nullptr;
            const bool act_is_dq    = act_producer != nullptr && act_producer->OpType() == "DequantizeLinear";
            if (!act_is_dq) {
                auto & weight     = node->Input(1);
                auto * w_producer = weight.Exists() ? weight.GetProducer().GetNode() : nullptr;
                if (w_producer != nullptr && w_producer->OpType() == "DequantizeLinear") {
                    w_producer->SetFoldConstantCandidate(true);
                }
            }
        }

        if (node->InputCount() < 3) {
            continue;
        }

        auto & bias = node->Input(2);
        if (!bias.Exists()) {
            continue;
        }

        auto & bias_producer = bias.GetProducer();
        if (!bias_producer.Exists()) {
            continue;
        }

        auto * dq_node = bias_producer.GetNode();
        if (dq_node != nullptr && dq_node->OpType() == "DequantizeLinear") {
            dq_node->SetFoldConstantCandidate(true);
        }
    }
}

}  // namespace spacemit::optimizer
