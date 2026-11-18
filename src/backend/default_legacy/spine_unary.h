// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

class SpineUnaryOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineUnaryOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                        SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    float Alpha() const { return alpha_; }

    float Beta() const { return beta_; }

    float Max() const { return max_; }

    float Min() const { return min_; }

    std::string Approximate() const { return approximate_; }

  private:
    float       beta_{ 1.0 };
    float       alpha_{ 1.0 };
    float       max_{ INFINITY };
    float       min_{ -INFINITY };
    std::string approximate_{ "none" };
};

}  // namespace spacemit::operators
