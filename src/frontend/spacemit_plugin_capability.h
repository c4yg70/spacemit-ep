// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "frontend/spacemit_node_capability.h"
#include "spacemit_ep_plugin.h"

namespace spacemit::plugin {
class PluginCapabilityBridge : public ::onnxruntime::spacemit::SpineNodeCapability {
  public:
    using CapabilityChecker =
        std::function<std::pair<bool, int64_t>(const SpinePluginNode &, const SpinePluginGraphViewer &)>;
    explicit PluginCapabilityBridge(CapabilityChecker);
    std::pair<bool, int64_t> Supported(const framework::SpineNode *, const framework::SpineGraph &) const override;

  private:
    CapabilityChecker checker_;
};
}  // namespace spacemit::plugin
