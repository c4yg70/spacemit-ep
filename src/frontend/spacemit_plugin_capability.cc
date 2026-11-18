// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "frontend/spacemit_plugin_capability.h"

namespace spacemit::plugin {
PluginCapabilityBridge::PluginCapabilityBridge(CapabilityChecker checker) : checker_(std::move(checker)) {}

std::pair<bool, int64_t> PluginCapabilityBridge::Supported(const ::spacemit::framework::SpineNode *  node,
                                                           const ::spacemit::framework::SpineGraph & graph) const {
    SpinePluginNode plugin_node;
    plugin_node.internal_ptr_ = const_cast<::spacemit::framework::SpineNode *>(node);

    SpinePluginGraphViewer plugin_viewer;
    plugin_viewer.internal_ptr_ = const_cast<::spacemit::framework::SpineGraph *>(&graph);

    return checker_(plugin_node, plugin_viewer);
}

}  // namespace spacemit::plugin
