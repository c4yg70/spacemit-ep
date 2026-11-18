// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include "framework/spine_graph.h"

namespace spacemit::framework {

std::vector<std::vector<size_t>> GraphPartitioning(
    const SpineGraph &                                                                      graph,
    const std::function<std::pair<bool, int64_t>(const SpineNode *, const SpineGraph &)> && IsNodeSupported,
    bool                                                                                    prefer_whole_graph = false);

}  // namespace spacemit::framework
