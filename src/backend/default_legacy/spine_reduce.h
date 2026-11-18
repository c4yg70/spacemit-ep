// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"
#include "backend/default_legacy/spine_pool.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

class SpineReduceOperator : public SpinePoolOperatorBase {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineReduceOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                         SpineNode &                       node) :
        SpinePoolOperatorBase(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

  private:
    SpineDims         axes_;
    int64_t           keepdims_{ true };
    std::vector<bool> is_reduce_axis_;
};

}  // namespace spacemit::operators
