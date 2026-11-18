// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

class SpineSplitOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineSplitOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                        SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    const int64_t Axis() { return axis_; }

  private:
    int64_t axis_{ -1 };
};

}  // namespace spacemit::operators
