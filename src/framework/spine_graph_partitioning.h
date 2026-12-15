// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include "framework/spine_graph.h"

namespace spacemit::framework {

// Partition `graph` into acyclic supported subgraphs. When partitioning splits
// the graph into multiple subgraphs, each split partition is re-verified on its
// induced subgraph via `IsNodeSupported` so nodes whose neighbor dependencies
// are severed by partition boundaries are excluded and re-partitioned cleanly.
std::vector<std::vector<size_t>> GraphPartitioning(
    const SpineGraph &                                                                      graph,
    const std::function<std::pair<bool, int64_t>(const SpineNode *, const SpineGraph &)> && IsNodeSupported,
    bool                                                                                    prefer_whole_graph = false);

}  // namespace spacemit::framework
