// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include "paddle/pir/include/pass/pass.h"

namespace pir {

// Fold a group of unit-stride single-axis pd_op.slice operations on the same
// source tensor into a single pd_op.split whenever their normalized intervals
// form an exact, non-overlapping partition of the statically known axis extent.
std::unique_ptr<Pass> CreateSliceToSplitPass();

}  // namespace pir
