// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// model.json, parsed and validated. This header describes the parsed bundle as
// data; the rules that decide whether a bundle is acceptable live in the .cc, so
// that a caller cannot accidentally consume a half-validated one.

#include <cstdint>
#include <string>
#include <vector>

#include "spacemit_epc_runtime.h"

namespace spacemit::epc {

struct SpineEpcManifest {
    int32_t     format_version{ 0 };
    uint32_t    runtime_abi{ 0 };
    std::string ep_version;
    uint64_t    region_id{ 0 };
    std::string symbol_hex;
    std::string target_core_arch;
    uint64_t    target_arch_info{ 0 };
    uint32_t    grid_size{ 0 };
    uint64_t    scratch_bytes{ 0 };
    std::string kernel_caps;
    std::string march;
    bool        instrumentation_profiling{ false };
    bool        instrumentation_dump{ false };

    std::vector<SpineTensorDesc>      inputs;
    std::vector<SpineTensorDesc>      outputs;
    std::vector<SpineEpcConstantView> constants;
    uint64_t                          constant_arena_bytes{ 0 };
    // Empty when the bundle has no constants at all: a zero-constant model has
    // no weights file, and "no file" is not the same as "a file of length zero".
    std::string                       weights_file;
    std::string                       weights_sha256;
    uint64_t                          weights_bytes{ 0 };

    int64_t  site_count{ 0 };
    uint64_t forward_arena_bytes{ 0 };

    std::string dso_file;
    std::string dso_sha256;

    // The exported symbol names, derived from symbol_hex. Kept here so that the
    // loader and the error messages agree on the spelling.
    std::string AbiVersionSymbol() const;
    std::string ForwardPrepareSymbol() const;
    std::string ForwardSymbol() const;
};

// Parses and fully validates `text`. On failure the thrown std::runtime_error
// names the record and the field, so a malformed bundle can be fixed without
// re-deriving the schema.
SpineEpcManifest ParseSpineEpcManifest(const std::string & text);

}  // namespace spacemit::epc
