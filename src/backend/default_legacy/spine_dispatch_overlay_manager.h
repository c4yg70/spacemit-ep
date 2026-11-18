// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include "backend/default_legacy/spine_compute_dispatch.h"

namespace spacemit::operators {
class SpineDefaultLegacyGraphExecutor;
}  // namespace spacemit::operators

namespace spacemit::framework {
class SpineNode;
}  // namespace spacemit::framework

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

// Forward declarations
class SpineOperator;
class SpineComputeDispatch;

// ============================================================================
// SpineDispatchOverlayManager
//
// Stores plugin operator factories keyed by op_type (for AddDispatch / Track 2).
// After a built-in operator is created, the executor consults this manager.
// If a match is found, CreateOperator produces a DispatchOnly PluginOperatorBridge
// whose KernelDispatch installs the plugin's compute dispatch.
//
// The native operator stays in place — only its compute dispatch is replaced
// (with native fallback). No shape inference is done by the plugin bridge.
// ============================================================================

struct OverlayEntry {
    std::string                                                                                   op_type;
    std::string                                                                                   domain;
    std::string                                                                                   plugin_name;
    /// Creates a DispatchOnly PluginOperatorBridge with Compile + KernelDispatch.
    std::function<std::unique_ptr<SpineOperator>(SpineDefaultLegacyGraphExecutor &, SpineNode &)> op_creator;
};

class SpineDispatchOverlayManager {
  public:
    static SpineDispatchOverlayManager & Instance();

    /// Register a plugin operator factory for an op_type.
    void RegisterOverlay(
        const std::string &                                                                           op_type,
        const std::string &                                                                           domain,
        const std::string &                                                                           plugin_name,
        std::function<std::unique_ptr<SpineOperator>(SpineDefaultLegacyGraphExecutor &, SpineNode &)> op_creator);

    /// Create a DispatchOnly plugin operator for the given op_type.
    /// The returned operator has Compile + KernelDispatch completed.
    /// No shape inference / ReCompile / SetOutputTensorInfo — that's the native operator's job.
    /// Returns nullptr if no overlay is registered.
    std::unique_ptr<SpineOperator> CreateOperator(SpineDefaultLegacyGraphExecutor & ex, SpineNode & node);

    /// Check if any overlay is registered for op_type.
    bool HasOverlay(const std::string & op_type) const;

    /// Remove all overlays registered by a plugin before unloading it.
    void UnregisterPlugin(const std::string & plugin_name);

  private:
    SpineDispatchOverlayManager() = default;
    std::vector<OverlayEntry> overlays_;
    mutable std::mutex        mutex_;
};

}  // namespace spacemit::operators
