// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

// True iff equation is a 1-D outer product ("i,j->ij" / "m,d->md").
bool IsEinsumOuterProductEquation(const std::string & equation);

class SpineEinsumOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineEinsumOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                         SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    const std::string & Equation() const { return equation_; }

  private:
    std::string equation_{};
};

}  // namespace spacemit::operators
