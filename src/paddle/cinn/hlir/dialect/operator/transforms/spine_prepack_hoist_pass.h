// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Stage-5: hoist the pure constant preparation DAG into pd_op.module_init.
// Internal dependencies stay inside the region; only externally live results
// are yielded, so the main execution flow consumes prepared buffers. Existing
// preparation is merged into the same region. Prepared graph outputs receive
// explicit runtime copies into each invocation's caller-owned buffers.

#pragma once

#include <memory>
#include <vector>

#include "paddle/pir/include/core/value.h"
#include "paddle/pir/include/pass/pass.h"

namespace cinn::dialect::ir {

void FoldAssignValueViewParameters(::pir::Block & block, const std::vector<::pir::Value> * graph_outputs);

std::unique_ptr<::pir::Pass> CreatePrepackHoistPass(std::vector<::pir::Value> initializers);

}  // namespace cinn::dialect::ir
