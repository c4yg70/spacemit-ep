// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "optimizer/spine_graph_transformer.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::framework::SpineTensor;

using ::spacemit::core::SpineDType;

namespace {

bool IsZeroInitializer(const SpineGraph & subgraph, SpineTensor & tensor) {
    if (!tensor.Exists() || !subgraph.IsConstantInitializer(tensor.Name())) {
        return false;
    }

    if (tensor.Type() == SpineDType::kFloat32) {
        return std::fabs(SpineGraphTransformer::GetTensorValue<float>(subgraph, tensor.Name())) == 0.0f;
    }
    if (tensor.Type() == SpineDType::kFloat16) {
        return static_cast<float>(SpineGraphTransformer::GetTensorValue<_spe_fp16_>(subgraph, tensor.Name())) == 0.0f;
    }
    return false;
}

}  // namespace

void SpineGraphTransformer::NanGuardElimination(SpineGraph & subgraph) {
    size_t max_index = subgraph.GetMaxNodeIndex();
    for (size_t index = 0; index < max_index; index++) {
        auto * where = subgraph.GetSpineNode(index);
        if (where == nullptr || where->OpType() != "Where" || where->InputCount() != 3 || where->OutputCount() != 1) {
            continue;
        }
        if (where->Output(0).IsGraphOutput()) {
            continue;
        }

        auto * isnan = where->Input(0).GetProducer().GetNode();
        if (isnan == nullptr || isnan->OpType() != "IsNaN" || isnan->InputCount() != 1 || isnan->OutputCount() != 1) {
            continue;
        }
        if (isnan->Output(0).GetConsumers().size() != 1) {
            continue;
        }

        auto * source = &isnan->Input(0);
        auto * zero   = &where->Input(1);
        auto * pass   = &where->Input(2);
        if (source->Name() != pass->Name() || !IsZeroInitializer(subgraph, *zero)) {
            continue;
        }

        auto * where_out = &where->Output(0);
        auto   consumers = where_out->GetConsumers();
        for (auto & consumer : consumers) {
            auto * node      = consumer.GetNode();
            auto   input_idx = consumer.GetIndex();
            if (!node || input_idx >= node->InputCount()) {
                continue;
            }

            node->Inputs()[input_idx] = source;
            source->AddConsumer(SpineNodeArg(node, input_idx, false));
            where_out->RemoveConsumer(SpineNodeArg(node, input_idx, false));
        }

        where->Input(0).RemoveConsumer(SpineNodeArg(where, 0, false));
        where->Input(1).RemoveConsumer(SpineNodeArg(where, 1, false));
        where->Input(2).RemoveConsumer(SpineNodeArg(where, 2, false));
        source->RemoveConsumer(SpineNodeArg(isnan, 0, false));
        isnan->Output(0).ResetProducer();
        where_out->ResetProducer();

        const auto isnan_out_name = isnan->Output(0).Name();
        const auto where_out_name = where_out->Name();

        subgraph.RemoveNode(where->Index());
        subgraph.RemoveNode(isnan->Index());

        if (auto * tensor = subgraph.GetSpineTensor(isnan_out_name);
            tensor && !tensor->GetProducer().Exists() && tensor->GetConsumers().empty()) {
            subgraph.RemoveTensor(isnan_out_name);
        }
        if (auto * tensor = subgraph.GetSpineTensor(where_out_name);
            tensor && !tensor->GetProducer().Exists() && tensor->GetConsumers().empty()) {
            subgraph.RemoveTensor(where_out_name);
        }
    }

    subgraph.TopoSort();
}

}  // namespace spacemit::optimizer
