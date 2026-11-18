// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "utils/utils.h"

#include "backend/tile_compiler/spine_tile_compiler_emitc_compiler.h"
#include "backend/tile_compiler/spine_tile_compiler_session.h"
#include "epc_cli/spine_epc_sink.h"
#include "paddle/cinn/backends/codegen_c_spine_ir.h"
#include "spert.hpp"
#include "spine_compiler_runtime_context.h"

namespace spacemit::backend {

class SpineTileCompilerGraphExecutor;

class SpineTileCompilerRuntime final {
  public:
    SpineTileCompilerRuntime(SpineTileCompilerGraphExecutor &, SpineTileCompilerSession &);
    ~SpineTileCompilerRuntime();
    void          Initialize();
    void          Prepare();
    spert::Future Launch(spert::Stream *, uint32_t);

    // The Forward unit: the one that runs on the device. The Init unit is a
    // separate file of the same generated translation unit (see SpineEmitCUnit).
    const std::string & GetGeneratedSource() const { return artifact_.Unit().forward_source; }

    const std::filesystem::path & GetSharedObject() const { return artifact_.SharedObject(); }

    size_t GetCompilationCount() const { return compilation_count_; }

    // Every reverse callback resolves this instance through its opaque handle.
    SpineTileCompilerGraphExecutor & Executor() const { return *executor_; }

    bool EpcMode() const { return epc_mode_; }

    void SetEpcConstantArena(void * arena) { epc_constant_arena_ = arena; }

  private:
    void                                     BuildAndCompile();
    // Hands the region's artifacts to the EPC sink. Called only after a
    // successful Init, because that is what fills the constant arena.
    void                                     ExportToSink();
    SpineTileCompilerSession *               session_;
    SpineTileCompilerGraphExecutor *         executor_{ nullptr };
    std::vector<const void *>                initializer_ptrs_;
    std::vector<const void *>                input_ptrs_;
    std::vector<void *>                      output_ptrs_;
    mlir::speir::SpineCompilerRuntimeContext runtime_{};
    SpineTileCompilerEmitCArtifact           artifact_;
    SpineEmitCCompileOptions                 compile_options_;
    spert::Future                            launch_future_;
    size_t                                   compilation_count_{ 0 };
    bool                                     initialized_{ false };
    bool                                     prepared_{ false };

    // The request is a member, not a local, because the EPC export reads the
    // table layout out of the SAME request that generated the unit. Re-deriving
    // it from the graph would create a second source of truth for that layout.
    cinn::backends::SpineEmitCRequest request_;
    // The constant arena Init packed into, captured by the allocation hook when
    // the request was in EPC mode. Borrowed: it dies with the region executor.
    void *                            epc_constant_arena_{ nullptr };
    bool                              epc_mode_{ false };
};
}  // namespace spacemit::backend
