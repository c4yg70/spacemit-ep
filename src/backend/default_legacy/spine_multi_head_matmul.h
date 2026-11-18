// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_dense_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

SpineDims InferTransposeShape(const SpineDims & shape, const SpineDims & transpose, const std::string & transpose_name);

class SpineMultiHeadMatMulOperator : public SpineDenseOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineMultiHeadMatMulOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                                  SpineNode &                       node) :
        SpineDenseOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    const SpineDims & TransposeA() const { return transpose_a_; }

    const SpineDims & TransposeB() const { return transpose_b_; }

    const SpineDims & TransposeC() const { return transpose_c_; }

    const SpineDims & BatchIndexMap() const { return batch_index_map_; }

  private:
    SpineDims transpose_a_{};
    SpineDims transpose_b_{};
    SpineDims transpose_c_{};
    SpineDims batch_index_map_{};
};

}  // namespace spacemit::operators
