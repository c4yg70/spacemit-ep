// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License

#pragma once

#include "utils/utils.h"

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

class SpineDenseOperator : public SpineOperator {
  public:
    explicit SpineDenseOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineNode & node) :
        SpineOperator(subgraph_executor, node) {
        GetClipMinMax(GetNode(), clip_min_max_);
        GetLeakyReluAlpha(GetNode(), leakyrelu_alpha_);
        GetPreMinMax(GetNode(), pre_min_max_);
        GetFusionMode(GetNode());
    }

    SpineDims & KernelShape() { return kernel_shape_; }

    SpineDims & Dilations() { return dilations_; }

    SpineDims & Strides() { return strides_; }

    SpineDims & Pads() { return pads_; }

    int64_t Group() { return group_; }

    std::optional<std::pair<float, float>> & ClipMinMax() { return clip_min_max_; }

    std::optional<std::pair<float, float>> & PreMinMax() { return pre_min_max_; }

    int64_t FusedWithBinary() { return fused_with_binary_; }

    const std::string & ActivationType() { return activation_type_; }

    std::optional<float> & LeakyReluAlpha() { return leakyrelu_alpha_; }

    void GetFusionMode(SpineNode * node);

    bool TransA() const { return trans_a_ != 0; }

    bool TransB() const { return trans_b_ != 0; }

    void CheckQDQDense(SpineDefaultLegacyGraphExecutor & subgraph_executor);

  protected:
    SpineDims kernel_shape_;
    SpineDims strides_;
    SpineDims dilations_;
    SpineDims pads_;

    int64_t group_{ 1 };
    int64_t ic_{ 0 };
    int64_t oc_{ 0 };

    int64_t     fused_with_binary_{ 0 };
    std::string activation_type_{ "" };

    std::optional<std::pair<float, float>> pre_min_max_;
    std::optional<std::pair<float, float>> clip_min_max_;
    std::optional<float>                   leakyrelu_alpha_;

    int64_t trans_a_{ 0 };
    int64_t trans_b_{ 0 };
};

}  // namespace spacemit::operators
