// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

namespace spacemit::backend {

// MLIR JIT compilation env vars (used by spine_mlir.cc / spine_mlir_builder.cc).
// The single on/off switch for the MLIR backend is the compile-time flag
// SPACEMIT_EP_BUILD_WITH_MLIR; when that is ON, SpineMlirBackend is enabled
// unconditionally and Support() limits routing to ops with registered
// lowerings.
constexpr const char * SPACEMIT_EP_MLIR_CACHE_DIR = "SPACEMIT_EP_MLIR_CACHE_DIR";
constexpr const char * SPACEMIT_EP_MLIR_GRAPH_OPT = "SPACEMIT_EP_MLIR_GRAPH_OPT";
constexpr const char * SPACEMIT_EP_MLIR_TRANSLATE = "SPACEMIT_EP_MLIR_TRANSLATE";
constexpr const char * SPACEMIT_EP_MLIR_LLC       = "SPACEMIT_EP_MLIR_LLC";
constexpr const char * SPACEMIT_EP_MLIR_RISCV_CXX = "SPACEMIT_EP_MLIR_RISCV_CXX";

// spine-graph-opt e2e pipeline selection. Values: "base" (default,
// --spine-graph-e2e-pipeline, full optimization) or "ref" (simplified
// --spine-graph-e2e-ref-pipeline, skips deep tile / pack / spestruct).
constexpr const char * SPACEMIT_EP_MLIR_PIPELINE = "SPACEMIT_EP_MLIR_PIPELINE";

// Debug/diagnostic env vars (boolean: set to any value to enable).
constexpr const char * SPACEMIT_EP_MLIR_DUMP_PREVERIFY = "SPACEMIT_EP_MLIR_DUMP_PREVERIFY";
constexpr const char * SPACEMIT_EP_MLIR_SKIP_VERIFY    = "SPACEMIT_EP_MLIR_SKIP_VERIFY";

}  // namespace spacemit::backend
