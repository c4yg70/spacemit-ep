// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include "framework/spine_graph.h"

namespace onnxruntime {

namespace spacemit {

class SpineOpManager {
  public:
    SpineOpManager(const std::vector<std::string> disable_op_types, const std::vector<std::string> disable_op_names);

    std::pair<bool, int64_t> IsNodeSupported(const ::spacemit::framework::SpineNode *  node,
                                             const ::spacemit::framework::SpineGraph & graph) const;
    bool                     IsNodeDisabled(const ::spacemit::framework::SpineNode * node) const;
    int64_t                  GetNodeScore(const ::spacemit::framework::SpineNode * node) const;

  private:
    std::unordered_set<std::string> disable_op_names_;
    std::unordered_set<std::string> disable_op_types_;
};
}  // namespace spacemit
}  // namespace onnxruntime
