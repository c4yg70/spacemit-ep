// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// The CLI's private compile interface: turn a static ONNX model into a bundle a
// process without onnxruntime can load and run.
//
// This header deliberately does NOT include spacemit_epc.h. It needs no
// runtime type -- the bundle's layout is described by the format, not by the
// loader's classes -- and keeping the two apart is what lets the runtime header
// stay free of onnxruntime in the other direction.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct OrtApi;  // forward declaration: the caller supplies OrtGetApiBase()->GetApi(ORT_API_VERSION)

namespace spacemit::epc {

struct SpineEpcCompileRequest {
    std::string model_path;  // a fully static .onnx
    std::string output_dir;  // the bundle directory; created if absent
    // The SPMD grid burned into the model. Deployment must use the same value:
    // it is a compile-time constant of the generated unit, not a run-time knob.
    int32_t     num_threads{ 1 };
    // Empty selects the process default target; otherwise one of the spert
    // target names "spacemit-k1", "spacemit-k3" or "spacemit-k3-x100".
    std::string target;
    // "tile_compiler" uses TileCompiler; "spine_mlir" uses the spine-mlir
    // lowering and requires a build with SPACEMIT_EP_BUILD_WITH_SPINE_MLIR.
    std::string backend{ "tile_compiler" };
    // The deployment machine is expected to resolve libspacemit_core.so by
    // SONAME; this only exists as an escape hatch for a bundle that must be
    // self-contained.
    bool        bundle_core_lib{ false };

    // Toolchain overrides, dump/profile prefixes and every other provider
    // option travel here. TileCompiler keys: SPACEMIT_EP_TILE_COMPILER_DEVICE_CXX /
    // _MARCH / _CCPKG_DIR; diagnostic keys: SPACEMIT_EP_DUMP_TENSORS /
    // SPACEMIT_EP_DEBUG_PROFILE. Values set here override the matching CLI
    // flag and environment defaults.
    std::unordered_map<std::string, std::string> provider_options;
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
