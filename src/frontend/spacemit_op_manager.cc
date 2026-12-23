// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default/spine_default_capability.h"
#include "backend/spine_graph_validation.h"
#include "frontend/spacemit_op_manager.h"

namespace onnxruntime {
namespace spacemit {

namespace {
std::string GetNodeType(const ::spacemit::framework::SpineNode * node) {
    const auto & node_domain = node->OpDomain();
    const auto & node_type   = node->OpType();
    if (node_domain != ::spacemit::framework::kOnnxDomain && node_domain != ::spacemit::framework::kOnnxDomainAlias &&
        node_domain != ::spacemit::framework::kMSInternalNHWCDomain &&
        node_domain != ::spacemit::framework::kMSDomain) {
        return node_domain + "." + node_type;
    }
    return node_type;
}
}  // namespace

SpineOpManager::SpineOpManager(const std::vector<std::string> disable_op_types,
                               const std::vector<std::string> disable_op_names) {
    for (const auto & op_name : disable_op_names) {
        disable_op_names_.insert(op_name);
    }
    for (const auto & disable_op : disable_op_types) {
        disable_op_types_.insert(disable_op);
    }
}

bool SpineOpManager::IsNodeDisabled(const ::spacemit::framework::SpineNode * node) const {
    if (disable_op_names_.count(node->Name())) {
        return true;
    }
    if (disable_op_types_.count(node->OpType())) {
        return true;
    }
    return disable_op_types_.count(GetNodeType(node)) > 0;
}

int64_t SpineOpManager::GetNodeScore(const ::spacemit::framework::SpineNode * node) const {
    static const std::unordered_map<std::string_view, int64_t> node_score_map = {
        { "Conv",                  10 },
        { "DeformConv",            10 },
        { "ConvTranspose",         10 },
        { "Gemm",                  10 },
        { "MatMul",                10 },
        { "Einsum",                10 },
        { "DynamicQuantizeMatMul", 10 },
        { "DynamicQuantizeLSTM",   10 },
        { "LSTM",                  10 },
        { "MatMulInteger",         10 },
        { "Equal",                 10 },
        { "Attention",             10 },
        { "YoloDecode",            10 },
        { "MaxPool",               5  },
        { "GlobalMaxPool",         5  },
        { "AveragePool",           5  },
        { "GlobalAveragePool",     5  },
    };
    const auto it = node_score_map.find(node->OpType());
    return it != node_score_map.end() ? it->second : int64_t{ 1 };
}

std::pair<bool, int64_t> SpineOpManager::IsNodeSupported(const ::spacemit::framework::SpineNode *  node,
                                                         const ::spacemit::framework::SpineGraph & graph) const {
    if (IsNodeDisabled(node)) {
        return std::make_pair(false, int64_t{ 0 });
    }

    // Frontend ORT subgraph admission uses Default backend capability as the single source of truth,
    // independent of the selected execution backend.
    bool supported = false;
    try {
        supported = ::spacemit::backend::detail::IsNodeSupportedInChannelLast(
            *node, [&](const ::spacemit::framework::SpineNode & view) {
                return ::spacemit::operator_impl::IsDefaultNodeSupported(view, graph);
            });
    } catch (const std::runtime_error &) {
        // Unsupported ONNX tensor element types (e.g., BFLOAT16, STRING) are reported as
        // unsupported nodes so they fall back to ORT CPU EP cleanly.
        supported = false;
    }
    if (!supported) {
        return std::make_pair(false, int64_t{ 0 });
    }
    return std::make_pair(true, GetNodeScore(node));
}

}  // namespace spacemit
}  // namespace onnxruntime
