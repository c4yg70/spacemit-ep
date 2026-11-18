// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Stage-5 pass 1/3: specialize generic pd_op.conv2d / pd_op.matmul into the
// mmt4d algorithm-family ops (conv2d_im2col_mmt4d / matmul_mmt4d_constant)
// plus their weight-pack producers. Matrix blocking comes from
// TargetCapabilities; an explicit Default consumer option also admits FP32
// single-output pointwise reduction and native ND ConvTranspose workspace.
// TileCompiler retains its 2D transpose schedule and TCM admission. Materialized attributes remain the single
// source of truth for each consumer's selected blocking contract.

#pragma once

#include <memory>

#include "paddle/cinn/common/target.h"
#include "paddle/pir/include/pass/pass.h"

namespace cinn::dialect::ir {

std::unique_ptr<::pir::Pass> CreateOpSpecializationPass(const common::Target & target,
                                                        bool                   disable_float16_epilogue      = false,
                                                        bool                   default_consumer = false);

}  // namespace cinn::dialect::ir
