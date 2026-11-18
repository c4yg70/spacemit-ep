// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spacemit_ep_plugin.h"

#include <vector>

namespace demo_plugin {

/// QuantizedGELU — INT8 in/out GELU activation with quantization.
///
/// Input: INT8 tensor with scale + zero_point attributes.
/// Compute: Dequant → GELU (RVV accelerated) → Quant → INT8 output.
/// Uses RVV intrinsics for dequant/quant conversion.
/// EP tid/tnum slicing for multi-threading.
/// Registered via AddOperator (full custom operator, custom domain).
class QuantizedGELUOp : public ::spacemit::plugin::SpineCustomOperator {
  public:
    void Compile(::spacemit::plugin::SpinePluginContext & ctx) override;
    void ReCompile(::spacemit::plugin::SpinePluginContext & ctx) override;
    void KernelDispatch(::spacemit::plugin::SpinePluginContext & ctx) override;

    std::pair<bool, int64_t> CheckCapability(
        const ::spacemit::plugin::SpinePluginNode &        node,
        const ::spacemit::plugin::SpinePluginGraphViewer & graph_viewer) const override;

    float input_scale()      const noexcept { return input_scale_; }
    int   input_zero_point() const noexcept { return input_zero_point_; }
    float output_scale()     const noexcept { return output_scale_; }
    int   output_zero_point() const noexcept { return output_zero_point_; }

  private:
    float input_scale_       = 1.0f;
    int   input_zero_point_  = 0;
    float output_scale_      = 1.0f;
    int   output_zero_point_ = 0;
};

}  // namespace demo_plugin
