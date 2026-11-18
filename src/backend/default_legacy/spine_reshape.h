// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

class SpineReshapeOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineReshapeOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                          SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

  private:
    bool allowzero_{ false };

    int64_t axis_{ 1 };

    SpineDims axes_;

    SpineDims shape_;
};

}  // namespace spacemit::operators
