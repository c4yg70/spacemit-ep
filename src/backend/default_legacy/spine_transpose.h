// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

bool IsTransposeMovingSingleAxis(const std::vector<int64_t> & permutations, int64_t & from, int64_t & to);

class SpineTransposeOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineTransposeOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                            SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void DoFoldConstant(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    std::vector<int64_t> & Perm() { return perm_; }

    std::vector<int64_t> & Pads() { return pads_; }

  private:
    SpineDims            pads_;
    int64_t              channel_align_{ 4 };
    std::vector<int64_t> perm_;
};

}  // namespace spacemit::operators
