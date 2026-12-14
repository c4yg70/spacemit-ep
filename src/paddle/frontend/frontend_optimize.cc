// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/frontend/frontend_optimize.h"

#include "paddle/frontend/passes_frontend_common.h"
#include "paddle/frontend/passes_target_specialization.h"

namespace cinn::tile_compiler {

void FrontendOptimizer::Optimize(SpineGraphImportResult & imported, const common::Target & target,
                                 bool disable_float16_epilogue, int64_t dense_accuracy_level) {
    RunPassesFrontendCommon(imported, DefaultFrontendOptions(dense_accuracy_level));
    hlir::framework::RunPassesTargetSpecialization(
        imported, target, hlir::framework::DefaultSpecializationOptions(disable_float16_epilogue));
}

}  // namespace cinn::tile_compiler
