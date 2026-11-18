// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/cinn/common/target.h"
#include "paddle/pir/include/pass/pass.h"

namespace cinn::dialect::ir {

// Join independent activation rows sharing a constant matrix only when the
// selected target microblock geometry proves a reduction in padded M blocks.
std::unique_ptr<::pir::Pass> CreateMatmulRowsPass(const common::Target & target);

}  // namespace cinn::dialect::ir
