// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdlib>
#include <filesystem>
#include <string>

#include <dlfcn.h>

namespace spacemit::backend {

// MLIR JIT compilation env vars (used by spine_mlir.cc / spine_mlir_builder.cc).
// The single on/off switch for the MLIR backend is the compile-time flag
// SPACEMIT_EP_BUILD_WITH_SPINE_MLIR; when that is ON, SpineMlirBackend is enabled
// unconditionally and Support() limits routing to ops with registered
// lowerings.
constexpr const char * SPACEMIT_EP_MLIR_CACHE_DIR = "SPACEMIT_EP_MLIR_CACHE_DIR";
constexpr const char * SPACEMIT_EP_MLIR_GRAPH_OPT = "SPACEMIT_EP_MLIR_GRAPH_OPT";
constexpr const char * SPACEMIT_EP_MLIR_TRANSLATE = "SPACEMIT_EP_MLIR_TRANSLATE";
constexpr const char * SPACEMIT_EP_MLIR_LLC       = "SPACEMIT_EP_MLIR_LLC";

// spine-graph-opt e2e pipeline selection. The pinned compiler supports "ref"
// (default, --spine-graph-e2e-ref-pipeline). "base" selects the full optimization
// pipeline and requires a compiler providing --spine-graph-e2e-pipeline.
constexpr const char * SPACEMIT_EP_MLIR_PIPELINE = "SPACEMIT_EP_MLIR_PIPELINE";

// Debug/diagnostic env vars (boolean: set to any value to enable).
constexpr const char * SPACEMIT_EP_MLIR_DUMP_PREVERIFY = "SPACEMIT_EP_MLIR_DUMP_PREVERIFY";
constexpr const char * SPACEMIT_EP_MLIR_SKIP_VERIFY    = "SPACEMIT_EP_MLIR_SKIP_VERIFY";

// Locates an MLIR text tool (spine-graph-opt / mlir-translate / llc) for
// subprocess invocation. Resolution order: an explicitly set `env_name`
// environment variable, then the installed kit layout
// <install-root>/tools/spine_mlir/bin/<tool_name> found relative to this
// library's own location (mirrors FindInstalledRiscvKit in spine_mlir_aot.cc),
// then the bare `tool_name` (PATH lookup) so source-tree and custom
// environments keep working.
inline std::string ResolveMlirTool(const char * env_name, const char * tool_name) {
    if (const char * override_value = std::getenv(env_name)) {
        return override_value;
    }
    Dl_info location{};
    if (::dladdr(reinterpret_cast<void *>(&ResolveMlirTool), &location) && location.dli_fname) {
        auto dir = std::filesystem::absolute(location.dli_fname).parent_path();
        for (int level = 0; level < 3 && !dir.empty(); ++level, dir = dir.parent_path()) {
            const auto tool = dir / "tools" / "spine_mlir" / "bin" / tool_name;
            if (std::filesystem::is_regular_file(tool)) {
                return tool.string();
            }
        }
    }
    return tool_name;
}

}  // namespace spacemit::backend
