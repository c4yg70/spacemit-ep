// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "framework/spine_graph.h"

namespace spacemit::backend {
bool ReadMlirScalarInitializer(const framework::SpineGraph &, const framework::SpineTensor *, int64_t &);
void CheckAndLegalizeMlirGraph(framework::SpineGraph & graph);
bool IsMlirNodeSupported(const framework::SpineNode &, const framework::SpineGraph &);
}  // namespace spacemit::backend
