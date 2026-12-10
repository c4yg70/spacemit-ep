// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/cinn/common/target.h"
#include "paddle/frontend/spine_graph_importer.h"

namespace cinn::tile_compiler {

// Shared semantic and algorithm preparation pipeline. Both static and symbolic
// programs are accepted; each execution consumer validates its own capabilities.
class FrontendOptimizer {
  public:
    // Updates types and concrete padding only; keeps operation/value identity.
    static void InferShape(::pir::Program * program);
    // Run once before retaining operation handles. Includes module_init hoisting.
    static void Optimize(SpineGraphImportResult & imported,
                         const common::Target & target = common::MakeSpacemiTTarget(),
                         bool disable_float16_epilogue = false,
                         int64_t dense_accuracy_level = 0);
};

}  // namespace cinn::tile_compiler
