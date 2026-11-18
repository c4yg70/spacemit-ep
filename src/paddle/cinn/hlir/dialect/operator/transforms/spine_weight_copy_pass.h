// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Stage-5 pass 3/4: insert an explicit pd_op.copy between each external
// initializer (a block argument with no defining op) and its non-prepack
// consumers. Ops that already materialize their own constant at init time (the
// weight packs and the fp16-bias cast) are skipped, so the copy only covers
// constants read directly by compute ops (e.g. a f32 conv bias or SE-module
// weights). The copy is constant-fed, so the following PrepackHoist folds it
// into pd_op.module_init and LowerInit emits spe_memcpy — decoupling constant
// handling from emitC. When kGraphOutputsAttr is provided, initializer values
// referenced directly by graph outputs receive the same owned preparation.

#pragma once

#include <memory>
#include <vector>

#include "paddle/pir/include/core/value.h"
#include "paddle/pir/include/pass/pass.h"

namespace cinn::dialect::ir {

std::unique_ptr<::pir::Pass> CreateWeightCopyPass(std::vector<::pir::Value> initializers);

}  // namespace cinn::dialect::ir
