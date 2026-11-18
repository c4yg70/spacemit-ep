// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_dispatch_overlay_manager.h"
#include "backend/default_legacy/spine_operator.h"
#include "backend/default_legacy/spine_tensor.h"
#include "framework/spine_graph.h"
#include "utils/utils.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

// ============================================================================
// SpineDispatchOverlayManager
// ============================================================================

SpineDispatchOverlayManager & SpineDispatchOverlayManager::Instance() {
    static SpineDispatchOverlayManager instance;
    return instance;
}

void SpineDispatchOverlayManager::RegisterOverlay(
    const std::string &                                                                           op_type,
    const std::string &                                                                           domain,
    const std::string &                                                                           plugin_name,
    std::function<std::unique_ptr<SpineOperator>(SpineDefaultLegacyGraphExecutor &, SpineNode &)> op_creator) {
    std::lock_guard<std::mutex> lock(mutex_);
    overlays_.push_back({ op_type, domain, plugin_name, std::move(op_creator) });
}

bool SpineDispatchOverlayManager::HasOverlay(const std::string & op_type) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto & entry : overlays_) {
        if (entry.op_type == op_type) {
            return true;
        }
    }
    return false;
}

void SpineDispatchOverlayManager::UnregisterPlugin(const std::string & plugin_name) {
    std::lock_guard<std::mutex> lock(mutex_);
    overlays_.erase(
        std::remove_if(overlays_.begin(), overlays_.end(),
                       [&plugin_name](const OverlayEntry & entry) { return entry.plugin_name == plugin_name; }),
        overlays_.end());
}

std::unique_ptr<SpineOperator> SpineDispatchOverlayManager::CreateOperator(SpineDefaultLegacyGraphExecutor & ex,
                                                                           SpineNode &                       node) {
    // Find the factory (copy out of the lock, execute outside).
    std::function<std::unique_ptr<SpineOperator>(SpineDefaultLegacyGraphExecutor &, SpineNode &)> factory;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto & entry : overlays_) {
            if (entry.op_type == node.OpType() && entry.op_creator) {
                factory = entry.op_creator;
                break;
            }
        }
    }

    if (!factory) {
        return nullptr;
    }

    // Create the DispatchOnly plugin operator.
    // The bridge constructor runs Compile (reads node attributes) and binds existing tensors.
    // No ReCompile / shape inference / SetOutputTensorInfo — that's the EP native operator's job.
    auto plugin_op = factory(ex, node);

    // Run KernelDispatch — plugin sets up its compute dispatch.
    plugin_op->KernelDispatch(ex);

    return plugin_op;
}

}  // namespace spacemit::operators
