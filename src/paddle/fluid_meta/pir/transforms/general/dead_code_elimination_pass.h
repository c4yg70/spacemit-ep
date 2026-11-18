// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Reduced from upstream .../transforms/general/dead_code_elimination_pass.h.

#pragma once

#include "paddle/pir/include/core/dll_decl.h"
#include <memory>

namespace pir {

class Pass;

IR_API std::unique_ptr<Pass> CreateDeadCodeEliminationPass();

}  // namespace pir
