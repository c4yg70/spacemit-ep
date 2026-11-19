// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// The compile side's export seam. The tile-compiler dispatch already performs
// lowering, codegen, JIT and Init; this is the explicit point after a successful
// Init where the freshly packed constant arena and the metadata that produced it
// leave the compiler. Nothing here writes files: a sink stages or records, and
// the module that knows whether the whole model succeeded decides what becomes a
// published bundle.

#include <cstdint>
#include <string>
#include <vector>

#include "epc_runtime/spine_epc_format.h"

namespace spacemit::epc {

// Everything the bundle writer needs, taken from the SAME SpineEmitCRequest that
// generated the unit. Re-deriving the constant table from the graph instead
// would create a second source of truth for the table layout, which is exactly
// the divergence this handoff exists to prevent.
struct SpineEpcArtifacts {
    uint64_t                          region_id{ 0 };
    std::string                       symbol_hex;
    std::string                       shared_object;  // path of the JIT product
    // The generated Forward and Init sources and their shared header. These
    // are copied from the in-memory artifact so the writer preserves exactly
    // what was compiled, including the header name used by both sources.
    std::string                       generated_source_text;
    std::string                       generated_init_source_text;
    std::string                       generated_header_name;
    std::string                       generated_header_text;
    uint32_t                          grid_size{ 0 };
    // SpineArchInfoDef.value: the whole bundle's kernel-selection fact.
    uint64_t                          arch{ 0 };
    uint64_t                          core_arch_id{ 0 };
    // The spert backend name the model was built for. Informational at load time
    // (the loader compares the integer), but a manifest without it is not
    // human-checkable, which is half the reason the format is text.
    std::string                       target_core_arch;
    // What the shipped kernel library can do, and the -march the JIT compiled
    // with. Both are informational in the manifest (design U3): recording them
    // is what lets a deployment compare, not what makes it refuse.
    std::string                       kernel_caps;
    std::string                       march;
    uint64_t                          scratch_bytes{ 0 };
    bool                              instrumentation_profiling{ false };
    bool                              instrumentation_dump{ false };
    // Borrowed ONLY for the duration of the synchronous Export call. The arena
    // belongs to the region executor and dies with the session.
    const void *                      constant_arena{ nullptr };
    uint64_t                          constant_arena_bytes{ 0 };
    uint64_t                          forward_arena_bytes{ 0 };
    int64_t                           site_count{ 0 };
    // Sorted by slot index: entry i is constant pointer-table slot i.
    std::vector<SpineEpcConstantView> constants;
    // In Forward inputs[] / outputs[] order. The descriptor metadata is
    // borrowed from the session for the synchronous Export call.
    std::vector<SpineTensorDesc>      inputs;
    std::vector<SpineTensorDesc>      outputs;
};

class SpineEpcSink {
  public:
    virtual ~SpineEpcSink() = default;

    // Called after a successful Init and before anything is launched on the
    // device. Throwing fails the whole compilation; the caller is responsible
    // for leaving no published artifact behind.
    virtual void Export(const SpineEpcArtifacts & artifacts) = 0;
};

// The sink the EP hands to a compiling executor. It is a process-global rather
// than a provider option because a sink is a pointer and provider options are
// strings -- and because the design serializes EPC compilations anyway (the
// request's toolchain overrides are process-global environment variables).
// Registering it is scoped: the compiler sets it for the duration of one call.
class SpineEpcSinkScope {
  public:
    explicit SpineEpcSinkScope(SpineEpcSink * sink);
    ~SpineEpcSinkScope();

    SpineEpcSinkScope(const SpineEpcSinkScope &)             = delete;
    SpineEpcSinkScope & operator=(const SpineEpcSinkScope &) = delete;

  private:
    SpineEpcSink * previous_{ nullptr };
};

// Null unless an EPC compilation is in progress.
SpineEpcSink * ActiveSpineEpcSink();

}  // namespace spacemit::epc
