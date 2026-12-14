// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "framework/spine_graph.h"

namespace spacemit::backend {
class SpineTileCompilerCapability {
  public:
    static void                                    CheckAndLegalizeGraph(framework::SpineGraph & graph);
    static bool                                    Support(const framework::SpineNode &);
    static bool                                    Support(const framework::SpineNode &, const framework::SpineGraph *);
    static const std::unordered_set<std::string> & SupportedOpTypes();
};
}  // namespace spacemit::backend
