// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "framework/spine_graph.h"

namespace spacemit::operator_impl {
void CheckAndLegalizeDefaultGraph(framework::SpineGraph & graph);
bool IsDefaultNodeSupported(const framework::SpineNode & node, const framework::SpineGraph & graph);
}  // namespace spacemit::operator_impl
