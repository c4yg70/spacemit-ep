// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

class SpineGatherNDOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineGatherNDOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                           SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    int64_t BatchDims() const { return batch_dims_; }

    int64_t IndicesLastDim() const { return indices_last_dim_; }

  private:
    int64_t batch_dims_{ 0 };
    int64_t indices_last_dim_{ 0 };
};

}  // namespace spacemit::operators
