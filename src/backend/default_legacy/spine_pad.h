// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

enum class SpinePadMode {
    Constant,
    Reflect,
    Edge,
};

SpineDims InferPadOutputShape(const SpineDims &            input_shape,
                              const std::vector<int64_t> & pads,
                              const std::string &          node_name);

class SpinePadOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpinePadOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                      SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;
    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;
    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    const std::vector<int64_t> & Pads() const { return pads_; }

    float Value() const { return value_; }

    SpinePadMode Mode() const { return mode_; }

  private:
    std::vector<int64_t> pads_;
    float                value_ = 0.0f;
    SpinePadMode         mode_  = SpinePadMode::Constant;
};

}  // namespace spacemit::operators
