// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License

#pragma once

#include "utils/utils.h"

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

class SpineSliceOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineSliceOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                        SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    const std::vector<int64_t> & StartsFull() const { return starts_full_; }

    const std::vector<int64_t> & StepsFull() const { return steps_full_; }

    const SpineDims & OutputDims() const { return output_dims_; }

  private:
    std::vector<int64_t> starts_full_;
    std::vector<int64_t> steps_full_;
    SpineDims            output_dims_;
    bool                 slice_params_cached_{ false };
    std::vector<int64_t> cached_starts_;
    std::vector<int64_t> cached_ends_;
    std::vector<int64_t> cached_axes_;
    std::vector<int64_t> cached_steps_;
};

}  // namespace spacemit::operators
