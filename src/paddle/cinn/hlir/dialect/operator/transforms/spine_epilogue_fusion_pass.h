// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// After specialization, fold direct float activations and matching-encoding
// i8 Conv -> encoded Clip (or DQ -> Clip -> Q) into existing min/max slots.
// Quantized bounds require QuantizationContext, remain integer codes stored
// as f32, and compose in execution order with any earlier clamp. Conv+Add
// has a distinct pre-Add clip domain and is excluded from this pass.

#pragma once

#include <memory>

#include "paddle/pir/include/pass/pass.h"

namespace cinn::dialect::ir {

std::unique_ptr<::pir::Pass> CreateEpilogueFusionPass();

}  // namespace cinn::dialect::ir
