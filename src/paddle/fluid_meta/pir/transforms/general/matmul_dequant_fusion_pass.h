// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/pir/include/pass/pass.h"

namespace pir {
// Direct real-output epilogues deliberately remove private INT8 rounding and
// saturation between a constant-weight MatMul and its terminal DQ observers.
std::unique_ptr<Pass> CreateMatmulDequantFusionPass();
}  // namespace pir
