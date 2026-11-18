// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "framework/spine_graph.h"

namespace spacemit::backend {
void CheckAndLegalizeMlirGraph(framework::SpineGraph & graph);
bool IsMlirNodeSupported(const framework::SpineNode &, const framework::SpineGraph &);
}  // namespace spacemit::backend
