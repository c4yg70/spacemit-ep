// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "optimizer/spine_graph_transformer.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::framework::SpineTensor;

namespace {
bool IsStandardUnary(SpineNode & node, const char * type) {
    return node.OpType() == type && (node.OpDomain().empty() || node.OpDomain() == "ai.onnx") &&
           node.Attributes().empty() && node.InputCount() == 1 && node.OutputCount() == 1 && node.Input(0).Exists() &&
           node.Output(0).Exists();
}
}  // namespace

void SpineGraphTransformer::NormalizeLogSigmoid(SpineGraph & subgraph) {
    const auto count = subgraph.GetMaxNodeIndex();
    for (size_t index = 0; index < count; ++index) {
        auto * sigmoid = subgraph.GetSpineNode(index);
        if (!sigmoid || !IsStandardUnary(*sigmoid, "Sigmoid")) {
            continue;
        }
        auto & middle = sigmoid->Output(0);
        if (middle.IsGraphOutput() || middle.GetConsumers().size() != 1) {
            continue;
        }
        auto * log = middle.GetConsumers().front().GetNode();
        if (!log || !IsStandardUnary(*log, "Log") || log->InputPtr(0) != &middle) {
            continue;
        }
        const auto & input = sigmoid->Input(0);
        const auto   dims  = input.Dim();
        const auto   dtype = input.Type();
        if ((dtype != ::spacemit::core::SpineDType::kFloat32 && dtype != ::spacemit::core::SpineDType::kFloat16) ||
            middle.Type() != dtype || log->Output(0).Type() != dtype || dims != middle.Dim() ||
            dims != log->Output(0).Dim() || dims.empty() ||
            std::any_of(dims.begin(), dims.end(), [](int64_t d) { return d <= 0; })) {
            continue;
        }

        // Only this unobservable intermediate changes meaning. The final Log
        // output keeps its original identity and every graph-output/consumer edge.
        std::string name = middle.Name() + "_logsigmoid_softplus";
        while (subgraph.GetSpineTensor(name)) {
            name += "_";
        }
        auto tensor = std::make_unique<SpineTensor>(name);
        tensor->CopyDeclaredTypeFrom(middle);
        tensor->SetDim(dims);
        tensor->SetType(dtype);
        auto softplus        = std::make_unique<SpineNode>();
        softplus->Name()     = name;
        softplus->OpType()   = "Softplus";
        softplus->OpDomain() = "";
        softplus->SetSinceVersion(1);
        softplus->Inputs().push_back(&middle);
        softplus->Outputs().push_back(tensor.get());
        middle.RemoveConsumer(SpineNodeArg(log, 0, false));
        middle.AddConsumer(SpineNodeArg(softplus.get(), 0, false));
        tensor->SetProducer(SpineNodeArg(softplus.get(), 0, true));
        tensor->AddConsumer(SpineNodeArg(log, 0, false));
        log->Inputs()[0]  = tensor.get();
        sigmoid->OpType() = "Neg";
        sigmoid->SetSinceVersion(13);
        log->OpType() = "Neg";
        log->SetSinceVersion(13);
        subgraph.AddTensor(std::move(tensor));
        subgraph.AddNode(std::move(softplus));
    }
}
}  // namespace spacemit::optimizer
