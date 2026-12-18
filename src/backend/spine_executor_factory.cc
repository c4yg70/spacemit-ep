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

std::vector<std::unique_ptr<framework::SpineGraphExecutor>> CompilePartition(
    std::unique_ptr<framework::SpineGraph> graph,
    const SpineExecutorConfiguration &     configuration,
    const std::vector<std::string> &       inputs,
    const std::vector<std::string> &       outputs,
    size_t                                 replicas) {
    SPINE_EXPECT(graph && replicas, "A partition needs a graph and at least one instance");
    std::vector<std::unique_ptr<framework::SpineGraphExecutor>> executors;
    // Export is synchronous. Do not retain a compiled module, its graph or
    // the host constant arena after the writer has consumed the artifacts.
    if (configuration.tile_compiler.epc_sink || configuration.mlir.epc_sink) {
        SPINE_EXPECT(replicas == 1 && configuration.kind != SpineImplBackendKind::kDefaultImpl,
                     "EPC export requires a single compiler instance");
        std::vector<framework::SpineTensorInfo> expected;
        for (const auto & name : outputs) {
            const auto * port = graph->GetSpineTensor(name);
            SPINE_EXPECT(port, "Missing EPC output {}", name);
            expected.emplace_back(port->Type(), port->Dim());
        }
        auto compiler = CreateSpineGraphExecutor(std::move(graph), configuration);
        compiler->SetOrderedInputs(inputs);
        compiler->SetOrderedOutputs(outputs);
        compiler->Compile();
        for (size_t i = 0; i < outputs.size(); ++i) {
            const auto & actual = compiler->GetOutputInfo(outputs[i]);
            SPINE_EXPECT(actual.dtype == expected[i].dtype && actual.shape == expected[i].shape,
                         "EPC inferred output differs from the declaration for {}", outputs[i]);
        }
        return {};
    }
    const auto                                 name     = graph->Name();
    operator_impl::SpineDefaultGraphExecutor * compiled = nullptr;
    for (size_t i = 0; i < replicas; ++i) {
        const auto suffix  = replicas > 1 ? "_executor_" + std::to_string(i) : std::string{};
        auto       options = configuration;
        if (!options.runtime.dump_tensors_prefix.empty()) {
            options.runtime.dump_tensors_prefix += suffix;
        }
        if (compiled) {
            executors.push_back(compiled->CreateReplica(name + suffix, options.runtime));
            continue;
        }
        const bool is_default = options.kind == SpineImplBackendKind::kDefaultImpl;
        auto       copy =
            is_default || i + 1 == replicas ? std::move(graph) : std::make_unique<framework::SpineGraph>(*graph);
        copy->SetName(name + suffix);
        auto executor = CreateSpineGraphExecutor(std::move(copy), options);
        executor->SetOrderedInputs(inputs);
        executor->SetOrderedOutputs(outputs);
        if (is_default) {
            executor->Compile();
            compiled = static_cast<operator_impl::SpineDefaultGraphExecutor *>(executor.get());
        }
        executors.push_back(std::move(executor));
    }
    return executors;
}

}  // namespace spacemit::backend
