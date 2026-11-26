// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include "frontend/spacemit_node_capability.h"

#include <cstdint>
#include <optional>

namespace spacemit::backend {
enum class SpineImplBackendKind : uint8_t;
}

namespace onnxruntime {

namespace spacemit {

class SpineOpManager {
  public:
    SpineOpManager(const std::vector<std::string> disable_op_types, const std::vector<std::string> disable_op_names);

    std::pair<bool, int64_t> IsNodeSupported(
        const ::spacemit::framework::SpineNode *                 node,
        const ::spacemit::framework::SpineGraph &                graph,
        std::optional<::spacemit::backend::SpineImplBackendKind> backend = std::nullopt) const;
    bool IsOpTypeAvalible(const ::spacemit::framework::SpineNode * node) const;

    /// Register a plugin capability dynamically (used by PluginRegistry).
    /// Only FullOperator (AddOperator/Add) registrations are tracked here.
    bool RegisterPluginCapability(const std::string & op_type, std::unique_ptr<SpineNodeCapability> capability);

    /// Remove a plugin capability before unloading its plugin library.
    void UnregisterPluginCapability(const std::string & op_type);

  private:
    std::map<std::string, std::unique_ptr<SpineNodeCapability>> ops_map_;
    /// Plugin operator capabilities (only FullOperator from AddOperator/Add).
    std::map<std::string, std::unique_ptr<SpineNodeCapability>> plugin_ops_map_;
    std::unordered_map<std::string, size_t>                     disable_op_names_;
};
}  // namespace spacemit
}  // namespace onnxruntime
