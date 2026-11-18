// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

class SpineScatterNDOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineScatterNDOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                            SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    int64_t IndicesLastDim() const { return indices_last_dim_; }

    const std::string & Reduction() const { return reduction_; }

  private:
    void ValidateShapes(const SpineDims & data_shape,
                        const SpineDims & indices_shape,
                        const SpineDims & updates_shape) const;

    std::string reduction_{ "none" };
    size_t      data_rank_{ 0 };
    size_t      indices_rank_{ 0 };
    int64_t     indices_last_dim_{ 0 };
};

}  // namespace spacemit::operators
