// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "paddle/pir/include/pass/pass.h"
namespace pir {
class AttentionFusionPass : public ::pir::Pass {
  public:
    AttentionFusionPass();
    void Run(::pir::Operation * op) override;
};
std::unique_ptr<::pir::Pass> CreateAttentionFusionPass();
}  // namespace pir
