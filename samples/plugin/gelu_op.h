// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spacemit_ep_plugin.h"

namespace demo_plugin {

/// GELU activation operator with RVV vectorization and multi-threading.
/// Computation is provided by a SpineCustomDispatch installed in KernelDispatch.
/// Registered via AddDispatch (dispatch overlay, op type matches EP built-in).
class GeluOp : public ::spacemit::plugin::SpineCustomOperator {
  public:
    void Compile(::spacemit::plugin::SpinePluginContext & ctx) override {
        (void) ctx;
    };

    void KernelDispatch(::spacemit::plugin::SpinePluginContext & ctx) override;
};

}  // namespace demo_plugin
