// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/spine_executor_factory.h"
#include "backend/default/spine_default_capability.h"
#include "backend/default/spine_default_graph_executor.h"
#include "backend/mlir/spine_mlir_capability.h"
#include "backend/tile_compiler/spine_tile_compiler_capability.h"
#include "backend/tile_compiler/spine_tile_compiler_graph_executor.h"
#ifdef SPACEMIT_EP_BUILD_WITH_SPINE_MLIR
#include "backend/mlir/spine_mlir_graph_executor.h"
#endif
namespace spacemit::backend {
const char * SpineBackendName(SpineImplBackendKind kind) {
    switch (kind) {
        case SpineImplBackendKind::kDefaultImpl:
            return "default";
        case SpineImplBackendKind::kTileCompiler:
            return "tile_compiler";
        case SpineImplBackendKind::kSpineMLIRCompiler:
            return "mlir";
    }
    SPINE_THROW_EX("invalid implementation backend");
}

SpineImplBackendKind ParseSpineBackend(const std::string & name) {
    for (auto kind : { SpineImplBackendKind::kDefaultImpl, SpineImplBackendKind::kTileCompiler,
                       SpineImplBackendKind::kSpineMLIRCompiler }) {
        if (name == SpineBackendName(kind)) {
            return kind;
        }
    }
    SPINE_THROW_EX("invalid SPACEMIT_EP_IMPL_BACKEND '{}': expected default, tile_compiler or mlir", name);
}

bool IsSpineBackendBuilt(SpineImplBackendKind kind) {
    if (kind == SpineImplBackendKind::kDefaultImpl || kind == SpineImplBackendKind::kTileCompiler) {
        return true;
    }
#ifdef SPACEMIT_EP_BUILD_WITH_SPINE_MLIR
    return kind == SpineImplBackendKind::kSpineMLIRCompiler;
#else
    return false;
#endif
}

void CheckAndLegalizeGraph(SpineImplBackendKind kind, framework::SpineGraph & graph) {
    switch (kind) {
        case SpineImplBackendKind::kDefaultImpl:
            return operator_impl::CheckAndLegalizeDefaultGraph(graph);
        case SpineImplBackendKind::kTileCompiler:
            return SpineTileCompilerCapability::CheckAndLegalizeGraph(graph);
        case SpineImplBackendKind::kSpineMLIRCompiler:
            SPINE_EXPECT(IsSpineBackendBuilt(kind), "MLIR implementation backend is not built");
            return CheckAndLegalizeMlirGraph(graph);
    }
    SPINE_THROW_EX("invalid implementation backend");
}

std::unique_ptr<framework::SpineGraphExecutor> CreateSpineGraphExecutor(
    std::unique_ptr<framework::SpineGraph> graph,
    const SpineExecutorConfiguration &     configuration) {
    switch (configuration.kind) {
        case SpineImplBackendKind::kDefaultImpl:
            return std::make_unique<operator_impl::SpineDefaultGraphExecutor>(std::move(graph), configuration.runtime,
                                                                              configuration.default_impl);
        case SpineImplBackendKind::kTileCompiler:
            return std::make_unique<SpineTileCompilerGraphExecutor>(std::move(graph), configuration.runtime,
                                                                    configuration.tile_compiler);
        case SpineImplBackendKind::kSpineMLIRCompiler:
#ifdef SPACEMIT_EP_BUILD_WITH_SPINE_MLIR
            return std::make_unique<SpineMlirGraphExecutor>(std::move(graph), configuration.runtime,
                                                            configuration.mlir);
#else
            SPINE_THROW_EX("MLIR implementation backend is not built");
#endif
    }
    SPINE_THROW_EX("invalid implementation backend");
}
}  // namespace spacemit::backend
