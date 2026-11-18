// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

class SpineArgMaxMinOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineArgMaxMinOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                            SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    int64_t Axis() const { return axis_; }

    bool KeepDims() const { return keepdims_ != 0; }

    bool SelectLastIndex() const { return select_last_index_ != 0; }

    bool IsArgMin() const { return is_argmin_; }

  private:
    int64_t axis_{ 0 };
    int64_t keepdims_{ 1 };
    int64_t select_last_index_{ 0 };
    bool    is_argmin_{ false };
};

}  // namespace spacemit::operators
