// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_dense_operator.h"
#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

class SpineConvTransposeOperator : public SpineDenseOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineConvTransposeOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                                SpineNode &                       node) :
        SpineDenseOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    SpineDims & GetOutputPadding() { return output_padding_; }

  protected:
    SpineDims output_padding_;
};

}  // namespace spacemit::operators
