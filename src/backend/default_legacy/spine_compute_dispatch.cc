// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_compute_dispatch.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;

SpineComputeDispatch::SpineComputeDispatch(SpineDefaultLegacyGraphExecutor & executor) {
    vlen = static_cast<int64_t>(spert::backend_info(executor.GetBackendHandle()).vlen * 8);
}

int64_t SpineComputeDispatch::GetThreadNum(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    return subgraph_executor.GetThreadNum();
}

}  // namespace spacemit::operators
