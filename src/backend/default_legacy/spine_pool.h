// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

class SpinePoolOperatorBase : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpinePoolOperatorBase(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                           SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {}

    SpinePoolAlgorithm PoolAlgorithm() { return pool_algorithm_; }

    int64_t Group() { return ic_; }

    SpineDims & GetFakeInputShape() { return fake_input_dims_; }

    SpineDims & GetFakeOutputShape() { return fake_output_dims_; }

  protected:
    int64_t ic_{ 0 };

    SpineDims fake_input_dims_;
    SpineDims fake_output_dims_;

    SpinePoolAlgorithm pool_algorithm_{ SpinePoolAlgorithm::SpinePoolNoneEnum };
};

class SpinePoolOperator : public SpinePoolOperatorBase {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpinePoolOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                       SpineNode &                       node) :
        SpinePoolOperatorBase(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    SpineDims & KernelShape() { return kernel_shape_; }

    SpineDims & Dilations() { return dilations_; }

    SpineDims & Strides() { return strides_; }

    SpineDims & Pads() { return pads_; }

    bool CountIncludePad() { return count_include_pad_; }

  private:
    SpineDims kernel_shape_;
    SpineDims strides_;
    SpineDims dilations_;
    SpineDims pads_;

    bool count_include_pad_{ false };
    bool is_global_pooling_{ false };
};

}  // namespace spacemit::operators
