// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "paddle/cinn/common/target.h"
#include "paddle/pir/include/pass/pass.h"

namespace cinn::dialect::ir {
std::unique_ptr<::pir::Pass> CreateConvAddFusionPass(const common::Target & target,
                                                     bool                   disable_float16_epilogue = false);
}  // namespace cinn::dialect::ir
