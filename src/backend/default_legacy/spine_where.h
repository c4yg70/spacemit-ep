// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License

#pragma once

#include "utils/utils.h"

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

class SpineWhereOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineWhereOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                        SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    const SpineDims & ConditionExpandDims() { return condition_expand_dims_; }

    const SpineDims & XExpandDims() { return x_expand_dims_; }

    const SpineDims & YExpandDims() { return y_expand_dims_; }

  private:
    SpineDims condition_expand_dims_;
    SpineDims x_expand_dims_;
    SpineDims y_expand_dims_;
};

}  // namespace spacemit::operators
