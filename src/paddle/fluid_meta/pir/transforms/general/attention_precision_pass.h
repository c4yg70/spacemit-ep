// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/pir/include/pass/pass.h"

namespace pir {
// Lower precision only inside a closed, quantized Attention boundary.
class AttentionPrecisionPass : public ::pir::Pass {
 public:
    AttentionPrecisionPass();
    void Run(::pir::Operation * op) override;
};
std::unique_ptr<::pir::Pass> CreateAttentionPrecisionPass();
}  // namespace pir
