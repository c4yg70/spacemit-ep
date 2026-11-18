// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "framework/spine_graph.h"

namespace spacemit::backend::detail {
// Adapt a metadata-only node view to the layout used by execution predicates.
template <typename Predicate>
bool IsNodeSupportedInChannelLast(const framework::SpineNode & node, const Predicate & supports) {
    // Backend execution predicates describe channel-last tensors. Converted ORT
    // nodes are checked directly; source-layout nodes use a local metadata view
    // for their channel-last import. Never mutate the source graph
    // or infer layout from dimension sizes. Weights and parameter ports retain
    // their original identities and initializer/producer relationships.
    static const std::unordered_set<std::string> spatial_ops{ "Conv",        "ConvTranspose",     "MaxPool",
                                                              "AveragePool", "GlobalAveragePool", "GlobalMaxPool",
                                                              "Resize" };
    if (!spatial_ops.count(node.OpType()) ||
        (!node.OpDomain().empty() && node.OpDomain() != framework::kOnnxDomainAlias) || node.InputCount() == 0 ||
        !node.InputPtr(0)) {
        return supports(node);
    }
    const auto rank = node.Input(0).Dim().size();
    if (rank < 3 || rank > 5) {
        return false;
    }
    const auto format = node.Attributes().find("data_format");
    if (format != node.Attributes().end() && format->second.s() != "NCW" && format->second.s() != "NCHW" &&
        format->second.s() != "NCDHW") {
        return supports(node);
    }
    framework::SpineNode view;
    view.Name()     = node.Name();
    view.Index()    = node.Index();
    view.OpType()   = node.OpType();
    view.OpDomain() = framework::kMSInternalNHWCDomain;
    view.SetSinceVersion(node.SinceVersion());
    view.Attributes() = node.Attributes();
    if (format != node.Attributes().end()) {
        view.Attributes().erase("data_format");
        view.AddAttribute("data_format", rank == 3 ? std::string("NWC") :
                                         rank == 4 ? std::string("NHWC") :
                                                     std::string("NDHWC"));
    }
    view.Inputs()  = node.Inputs();
    view.Outputs() = node.Outputs();
    std::vector<std::unique_ptr<framework::SpineTensor>> tensors;
    const auto convert = [&](framework::SpineTensor * tensor) -> framework::SpineTensor * {
        if (!tensor || tensor->Dim().size() != rank) {
            return tensor;
        }
        auto copy = std::make_unique<framework::SpineTensor>(tensor->Name());
        auto dims = tensor->Dim();
        std::rotate(dims.begin() + 1, dims.begin() + 2, dims.end());
        copy->SetType(tensor->Type());
        copy->SetDim(dims);
        copy->SetConstant(tensor->IsConstant());
        if (const auto * declared = tensor->GetDeclaredType()) {
            auto   type  = *declared;
            auto * shape = type.mutable_tensor_type()->mutable_shape();
            if (static_cast<size_t>(shape->dim_size()) == rank) {
                const auto channel = shape->dim(1);
                for (size_t i = 1; i + 1 < rank; ++i) {
                    *shape->mutable_dim(i) = shape->dim(i + 1);
                }
                *shape->mutable_dim(rank - 1) = channel;
            }
            copy->SetDeclaredType(std::move(type));
        }
        auto * result = copy.get();
        tensors.push_back(std::move(copy));
        return result;
    };
    view.Inputs()[0] = convert(view.Inputs()[0]);
    for (auto *& tensor : view.Outputs()) {
        tensor = convert(tensor);
    }
    return supports(view);
}

template <typename Predicate>
void CheckGraphNodes(const framework::SpineGraph & graph, const char * backend_name, const Predicate & supports) {
    for (const auto * node : graph.GetSpineNodes()) {
        SPINE_EXPECT(supports(*node), "SpacemiT-EP backend '{}' does not support node '{}' ({}::{}) in graph '{}'",
                     backend_name, node->Name(), node->OpDomain(), node->OpType(), graph.Name());
    }
}
}  // namespace spacemit::backend::detail
