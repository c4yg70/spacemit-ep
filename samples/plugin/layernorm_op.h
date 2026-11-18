// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spacemit_ep_plugin.h"

namespace demo_plugin {

/// LayerNorm operator: y = (x - mean) / sqrt(var + eps) * gamma + beta.
/// Normalizes along the last axis with RVV vectorized reduction and OpenMP parallelism.
/// Registered via AddDispatch (dispatch overlay, op type matches EP built-in).
class LayerNormOp : public ::spacemit::plugin::SpineCustomOperator {
  public:
    void Compile(::spacemit::plugin::SpinePluginContext & ctx) override;
    void KernelDispatch(::spacemit::plugin::SpinePluginContext & ctx) override;

    float epsilon() const noexcept { return epsilon_; }

    int64_t axis() const noexcept { return axis_; }

  private:
    float   epsilon_ = 1e-5f;
    int64_t axis_   = -1;
};

}  // namespace demo_plugin
