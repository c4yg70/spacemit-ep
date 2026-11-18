// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

class SpineTileOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineTileOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                       SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    const SpineDims & Repeats() const { return this->repeats_; }

  private:
    SpineDims repeats_{};
    SpineDims target_shape_{};
};

}  // namespace spacemit::operators
