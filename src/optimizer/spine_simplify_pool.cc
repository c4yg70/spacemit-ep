// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "optimizer/spine_graph_transformer.h"
#include "utils/node_helper.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;

void SpineGraphTransformer::SimplifyPool(  //
    SpineGraph & subgraph) {
    size_t max_index = subgraph.GetMaxNodeIndex();
    for (size_t index = 0; index < max_index; index++) {
    }
}
}  // namespace spacemit::optimizer
