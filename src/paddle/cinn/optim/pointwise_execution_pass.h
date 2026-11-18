// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "paddle/cinn/hlir/framework/spine_bufferization.h"
#include "paddle/cinn/hlir/framework/spmd_scratch_layout.h"
#include "paddle/cinn/hlir/framework/target_capabilities.h"
#include "paddle/cinn/pass/pass.h"
#include <memory>
#include <optional>

namespace cinn::optim {
// Run after ordinary lowering/Optimize and before scratch allocation in the
// same FuncPassManager. References are group-local and live through Run.
std::unique_ptr<FuncPass> CreatePointwiseExecutionPass(
    const hlir::framework::TargetCapabilities &          capabilities,
    const hlir::framework::SpineBufferizationResult &    buffers,
    std::optional<hlir::framework::SpmdAllocationPlan> * approved_layout);
}  // namespace cinn::optim
