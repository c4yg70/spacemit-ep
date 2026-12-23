// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/frontend/frontend_optimize.h"

#include "paddle/frontend/passes_frontend_common.h"
#include "paddle/frontend/passes_target_specialization.h"

namespace cinn::tile_compiler {

void FrontendOptimizer::Optimize(SpineGraphImportResult & imported, const common::Target & target,
                                 bool disable_float16_epilogue, int64_t dense_accuracy_level) {
    RunPassesFrontendCommon(imported, DefaultFrontendOptions(dense_accuracy_level));
    auto options = hlir::framework::DefaultSpecializationOptions(disable_float16_epilogue);
    if (dense_accuracy_level == 0) {
        options.algorithms.deform_conv2d = dialect::ir::OpSpecializationPolicy::DeformConvPlan::kFloat32;
    }
    hlir::framework::RunPassesTargetSpecialization(imported, target, options);
}

}  // namespace cinn::tile_compiler
