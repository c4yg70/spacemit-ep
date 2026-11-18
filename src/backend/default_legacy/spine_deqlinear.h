// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::framework {}  // namespace spacemit::framework

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;
using ::spacemit::operators::OnnxTensorData;

class SpineDequantizeLinearOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineDequantizeLinearOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                                   SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void DoFoldConstant(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    int64_t Axis() const { return axis_; }

  private:
    int64_t axis_{ 0 };
};

}  // namespace spacemit::operators
