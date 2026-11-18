// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

template <bool with_skip> class SpineLayerNormOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineLayerNormOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                            SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    const int64_t Axis() const { return axis_; }

    const bool Simlified() const { return simplified_; }

    const float Epsilon() const { return epsilon_; }

  private:
    bool simplified_{ false };

    int64_t axis_{ -1 };

    float epsilon_{ 1e-5 };
};

template class SpineLayerNormOperator<true>;
template class SpineLayerNormOperator<false>;

}  // namespace spacemit::operators
