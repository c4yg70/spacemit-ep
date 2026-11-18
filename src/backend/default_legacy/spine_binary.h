// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

class SpineBinaryOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineBinaryOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                         SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    const SpineDims & LhsExpandDims() const { return lhs_expand_dims_; }

    const SpineDims & RhsExpandDims() const { return rhs_expand_dims_; }

  private:
    SpineDims lhs_expand_dims_;
    SpineDims rhs_expand_dims_;
};

}  // namespace spacemit::operators
