// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "optimizer/spine_graph_transformer.h"

#include "utils/spine_node_attributes.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::utils::SpineNodeAttributes;

namespace {

bool IsReversibleBatchGemmReshape(SpineNode & pre, SpineNode & gemm, SpineNode & post) {
    const auto input_shape     = pre.Input(0).Dim();
    const auto flattened_shape = pre.Output(0).Dim();
    const auto gemm_shape      = gemm.Output(0).Dim();
    const auto output_shape    = post.Output(0).Dim();

    // Only remove reshapes that fold all leading dimensions into Gemm M and restore them afterwards.
    if (input_shape.size() < 3 || flattened_shape.size() != 2 || gemm_shape.size() != 2 ||
        output_shape.size() != input_shape.size()) {
        return false;
    }

    const int64_t m = ::spacemit::core::ShapeSize(input_shape.begin(), input_shape.end() - 1);
    if (flattened_shape[0] != m || flattened_shape[1] != input_shape.back() || gemm_shape[0] != m) {
        return false;
    }
    if (output_shape.back() != gemm_shape.back()) {
        return false;
    }

    return std::equal(input_shape.begin(), input_shape.end() - 1, output_shape.begin());
}

}  // namespace

void SpineGraphTransformer::BatchGemmFusion(SpineGraph & graph) {
    if (IsPassDisabled("BatchGemmFusion")) {
        return;
    }

    auto node_indices = graph.GetSpineNodesInTopologicalOrder();
    for (auto idx : node_indices) {
        auto * gemm = graph.GetSpineNode(idx);
        if (!gemm || gemm->OpType() != "Gemm" || gemm->OutputCount() != 1 || gemm->InputCount() < 2 ||
            SpineNodeAttributes::GetAttributes(gemm, "transA", std::optional<int64_t>(0)) != 0) {
            continue;
        }

        auto * pre = gemm->Input(0).GetProducer().GetNode();
        if (!pre || pre->OpType() != "Reshape" || pre->OutputCount() != 1 || pre->InputCount() < 1) {
            continue;
        }
        auto & reshaped = pre->Output(0);
        if (reshaped.GetConsumers().size() != 1) {
            continue;
        }

        auto & gemm_out = gemm->Output(0);
        if (gemm_out.GetConsumers().size() != 1 || gemm_out.IsGraphOutput()) {
            continue;
        }
        auto * post = gemm_out.GetConsumers()[0].GetNode();
        if (!post || post->OpType() != "Reshape" || post->InputCount() < 1 || post->OutputCount() != 1) {
            continue;
        }
        if (!IsReversibleBatchGemmReshape(*pre, *gemm, *post)) {
            continue;
        }
        auto fused      = std::make_unique<SpineNode>();
        fused->Name()   = gemm->Name() + "_batch";
        fused->OpType() = "BatchGemm";
        fused->SetSinceVersion(gemm->SinceVersion());
        fused->Attributes() = gemm->Attributes();
        auto * input        = &pre->Input(0);
        auto * weight       = &gemm->Input(1);
        auto * output       = &post->Output(0);
        fused->Inputs().push_back(input);
        fused->Inputs().push_back(weight);
        if (gemm->InputCount() > 2 && gemm->Input(2).Exists()) {
            fused->Inputs().push_back(&gemm->Input(2));
        }
        fused->Outputs().push_back(output);
        ResolveFusion(graph, { pre->Index(), gemm->Index(), post->Index() }, std::move(fused));
    }
    graph.TopoSort();
}

}  // namespace spacemit::optimizer
