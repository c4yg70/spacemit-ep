// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

class SpineYoloDecoderOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineYoloDecoderOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                              SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    int64_t NumClass() const { return num_class_; }

    int64_t RegMax() const { return reg_max_; }

  private:
    void ValidateInputOutput(SpineDefaultLegacyGraphExecutor & subgraph_executor);

  private:
    int64_t num_class_{ 80 };
    int64_t reg_max_{ 16 };
};

}  // namespace spacemit::operators
