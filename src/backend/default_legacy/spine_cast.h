// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDType;

class SpineCastOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineCastOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                       SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

  private:
    SpineDType dst_type_ = SpineDType::kUndefined;
};

}  // namespace spacemit::operators
