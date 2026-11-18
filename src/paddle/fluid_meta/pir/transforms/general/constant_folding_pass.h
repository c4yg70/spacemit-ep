// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {

/// Folds redundant / no-op operations. SpineGraph carries shape and dtype but
/// no tensor data, so this is the data-free subset of upstream
/// constant_folding_pass: back-to-back QuantizeLinear+DequantizeLinear and
/// no-op reshape. (Identity transpose lives in remove_redundant_transpose_pass,
/// useless cast in identity_op_clean_pass.)
class ConstantFoldingPass : public ::pir::Pass {
  public:
    ConstantFoldingPass();

  protected:
    void Run(::pir::Operation * op) override;
};

std::unique_ptr<::pir::Pass> CreateConstantFoldingPass();

}  // namespace pir
