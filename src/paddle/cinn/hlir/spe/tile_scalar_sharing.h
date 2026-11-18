// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "paddle/cinn/common/target.h"
#include "paddle/cinn/ir/lowered_func.h"

namespace cinn::hlir::spe {

// Materialize repeated, necessarily evaluated scalar expressions immediately
// before their forward kernel call. The caller owns the composed function.
// Initialization has a narrower downstream grammar and must not call this pass.
void ShareTileScalars(ir::LoweredFunc function, const common::Target & target);

}  // namespace cinn::hlir::spe
