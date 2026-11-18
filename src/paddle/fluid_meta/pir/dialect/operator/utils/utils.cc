// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Reduced from upstream paddle/fluid/pir/dialect/operator/utils/utils.cc.

#include "paddle/fluid_meta/pir/dialect/operator/utils/utils.h"

namespace paddle {
namespace dialect {

// The upstream heuristic inspected AllocatedDenseTensorType::place() and
// unknown-dim/size thresholds to decide whether a group should lower to the
// x86 CPU kernel path. This migration is CPU-only and lowers through the
// EmitC path, so any dense group can run; keep the API and return true.
bool CanGroupOpRunCpuKernel(const std::vector<pir::Value> & vec_inputs, const std::vector<pir::Value> & vec_output) {
    return true;
}

}  // namespace dialect
}  // namespace paddle
