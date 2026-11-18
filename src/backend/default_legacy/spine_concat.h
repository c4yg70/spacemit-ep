// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

class SpineConcatOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineConcatOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                         SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    int64_t Axis() const { return axis_; }

  private:
    QuantMode ReCheckQDQRequant(SpineDefaultLegacyGraphExecutor & subgraph_executor, QuantMode quant_mode);

  private:
    int64_t axis_{ -1 };
};

}  // namespace spacemit::operators
