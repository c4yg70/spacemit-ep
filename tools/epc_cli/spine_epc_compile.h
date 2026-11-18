// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// The CLI's private compile interface: turn a static ONNX model into a bundle a
// process without onnxruntime can load and run.
//
// This header deliberately does NOT include spacemit_epc_runtime.h. It needs no
// runtime type -- the bundle's layout is described by the format, not by the
// loader's classes -- and keeping the two apart is what lets the runtime header
// stay free of onnxruntime in the other direction.

#include <cstdint>
#include <string>
#include <vector>

struct OrtApi;  // forward declaration: the caller supplies OrtGetApiBase()->GetApi(ORT_API_VERSION)

namespace spacemit::epc {

struct SpineEpcCompileRequest {
    std::string model_path;  // a fully static .onnx
    std::string output_dir;  // the bundle directory; created if absent
    // The SPMD grid burned into the model. Deployment must use the same value:
    // it is a compile-time constant of the generated unit, not a run-time knob.
    int32_t     num_threads{ 1 };
    // Empty selects the process default backend; otherwise a spert backend name
    // such as "spacemit-k3".
    std::string prefer_core_arch;
    // Device Forward compiler/ISA overrides. Empty defers to the matching
    // SPACEMIT_EP_TILE_COMPILER_DEVICE_* environment setting, then the backend
    // default. On rv64, Init uses the resolved device compiler too; on x86,
    // Init uses the automatically selected native host compiler.
    // x86 EPC can produce a riscv64 bundle without loading its Forward DSO.
    std::string device_cxx;
    std::string device_march;
    // Compatibility aliases. A different non-empty canonical value is an error.
    std::string cxx;
    std::string march;
    std::string ccpkg_dir;
    // Keep model.so.cc (Forward), model.init.cc and their generated shared header in the bundle.
    bool        keep_generated_source{ false };
    // The deployment machine is expected to resolve libspacemit_core.so by
    // SONAME; this only exists as an escape hatch for a bundle that must be
    // self-contained.
    bool        bundle_core_lib{ false };
    // Independently compile group dump/profile hooks into the bundle. False
    // preserves the corresponding SPACEMIT_EP_* environment setting. Explicit
    // enablement uses output_dir + ".dump" / ".profile" as compilation-session
    // diagnostic prefixes; deployment recording is configured by the runtime.
    bool        enable_dump{ false };
    bool        enable_profiling{ false };
};

struct SpineEpcCompileResult {
    std::string              bundle_dir;
    std::string              shared_object;  // absolute path of the region DSO
    std::string              weights_file;   // empty when the model has no constants
    std::string              manifest_file;
    std::vector<std::string> warnings;
};

// Compiles `request` into a bundle directory. Every failure throws
// std::runtime_error with a specific reason, and no partially published bundle
// is left behind: the output is staged and swapped in only after the whole model
// has been admitted and exported. A native riscv64 compilation also requires its
// warm-up run to succeed; x86 EPC never executes the device Forward unit.
//
// `ort_api` is the caller's OrtApi (OrtGetApiBase()->GetApi(ORT_API_VERSION)) and
// must come from the same libonnxruntime this process has loaded.
SpineEpcCompileResult CompileSpineModel(const SpineEpcCompileRequest & request, const OrtApi * ort_api);

}  // namespace spacemit::epc
