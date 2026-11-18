// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

class SpineQuantizeLinearOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineQuantizeLinearOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                                 SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    int64_t Axis() const { return axis_; }

  private:
    int64_t axis_{ 0 };
};

}  // namespace spacemit::operators
