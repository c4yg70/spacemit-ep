// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

class SpineWindowReverseOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineWindowReverseOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                                SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    const SpineDims & GetShapeBeforeTranspose() const { return shape_before_transpose_; }

  private:
    void      InitAndValidateInputOutput(SpineDefaultLegacyGraphExecutor & subgraph_executor);
    SpineDims ReadShapeTensor(SpineDefaultLegacyGraphExecutor & subgraph_executor, size_t input_index) const;

  private:
    int64_t   window_size_{ 0 };
    SpineDims shape_before_transpose_;
    SpineDims shape_after_transpose_;
};

}  // namespace spacemit::operators
