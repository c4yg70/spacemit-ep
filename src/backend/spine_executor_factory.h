// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/spine_default_executor_options.h"
#include "backend/mlir/spine_mlir_executor_options.h"
#include "backend/tile_compiler/spine_tile_compiler_executor_options.h"
#include "framework/spine_graph_executor.h"

namespace spacemit::backend {
// Fixed implementation choice for an EP instance; never attached to graph nodes.

enum class SpineImplBackendKind : uint8_t {
    kDefaultImpl       = 0,
    kTileCompiler      = 1,
    kSpineMLIRCompiler = 2,
};

const char *         SpineBackendName(SpineImplBackendKind kind);
SpineImplBackendKind ParseSpineBackend(const std::string & value);
bool                 IsSpineBackendBuilt(SpineImplBackendKind kind);

struct SpineExecutorConfiguration {
    SpineImplBackendKind                       kind{ SpineImplBackendKind::kDefaultImpl };
    framework::SpineExecutorOptions            runtime;
    operator_impl::SpineDefaultExecutorOptions default_impl;
    SpineTileCompilerExecutorOptions           tile_compiler;
    SpineMlirExecutorOptions                   mlir;
};

// Legalize and validate the complete graph for the selected backend. Throws on
// rejection before executor creation; never falls back to another backend.
void CheckAndLegalizeGraph(SpineImplBackendKind kind, framework::SpineGraph & graph);

std::unique_ptr<framework::SpineGraphExecutor> CreateSpineGraphExecutor(std::unique_ptr<framework::SpineGraph>,
                                                                        const SpineExecutorConfiguration &);

std::vector<std::unique_ptr<framework::SpineGraphExecutor>> CompilePartition(
    std::unique_ptr<framework::SpineGraph> graph,
    const SpineExecutorConfiguration &     configuration,
    const std::vector<std::string> &       inputs,
    const std::vector<std::string> &       outputs,
    size_t                                 replicas);
}  // namespace spacemit::backend
