// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/frontend/spine_graph_importer.h"

namespace cinn::tile_compiler {

// Structural passes only, for callers that infer shapes in a separate compile phase.
void RunPassesFrontendStructure(::pir::Program * program,
                                const std::vector<::pir::Value> & graph_outputs,
                                ::pir::QuantizationContext * constants = nullptr,
                                std::vector<::pir::Value> * initializers = nullptr,
                                const std::vector<::pir::Value> * graph_inputs = nullptr);

// Shared semantic pipeline: shape inference, structural optimization, shape inference.
// Graph ports and initializer handles are updated when passes replace their SSA values.
void RunPassesFrontendCommon(::pir::Program * program,
                             const std::vector<::pir::Value> & graph_outputs,
                             ::pir::QuantizationContext * constants = nullptr,
                             std::vector<::pir::Value> * initializers = nullptr,
                             const std::vector<::pir::Value> * graph_inputs = nullptr);
void RunPassesFrontendCommon(SpineGraphImportResult & imported);

}  // namespace cinn::tile_compiler
