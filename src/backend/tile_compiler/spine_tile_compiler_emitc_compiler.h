// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "utils/utils.h"

#include "backend/tile_compiler/spine_tile_compiler_toolchain.h"

#include "paddle/cinn/backends/codegen_c_spine_ir.h"

namespace spacemit::backend {

struct SpineEmitCCompileOptions;

class SpineTileCompilerEmitCArtifact {
  public:
    using Initialize = int (*)(void *, const void * const *, int64_t);
    using Prepare    = int (*)(void *);
    using Forward    = int (*)(void *, const void * const *, int64_t, void * const *, int64_t);

    SpineTileCompilerEmitCArtifact()                                                   = default;
    SpineTileCompilerEmitCArtifact(const SpineTileCompilerEmitCArtifact &)             = delete;
    SpineTileCompilerEmitCArtifact & operator=(const SpineTileCompilerEmitCArtifact &) = delete;
    SpineTileCompilerEmitCArtifact(SpineTileCompilerEmitCArtifact &&) noexcept;
    SpineTileCompilerEmitCArtifact & operator=(SpineTileCompilerEmitCArtifact &&) noexcept;
    ~SpineTileCompilerEmitCArtifact();

    // The generated translation unit this artifact was built from.
    const cinn::backends::SpineEmitCUnit & Unit() const { return unit_; }

    // The DSO the loader has to open: the one carrying ForwardPrepare/Forward.
    // In the split (EPC) layout the Init unit is a second, separate DSO.
    const std::filesystem::path & SharedObject() const { return shared_object_; }

    // Empty unless the two units were linked into separate DSOs.
    const std::filesystem::path & InitSharedObject() const { return init_shared_object_; }

    // The -march the Forward sources were compiled with, after the overrides
    // were resolved. It is what the EPC manifest records: the shipped DSO is the
    // Forward one, so that is the fact a deployment can compare.
    const std::string & ForwardMarch() const { return forward_march_; }

    Initialize GetInitialize() const { return initialize_; }

    Prepare GetPrepare() const { return prepare_; }

    Forward GetForward() const { return forward_; }

  private:
    friend SpineTileCompilerEmitCArtifact CompileSpineTileCompilerEmitC(cinn::backends::SpineEmitCUnit,
                                                                        std::string,
                                                                        uint64_t,
                                                                        const SpineEmitCCompileOptions &);
    void                                  Reset() noexcept;
    std::filesystem::path                 shared_object_;
    std::filesystem::path                 init_shared_object_;
    std::string                           forward_march_;
    cinn::backends::SpineEmitCUnit        unit_;
    // Native JIT has one handle, native EPC has two, and cross EPC loads Init
    // only. A handle is dlclose'd exactly once.
    void *                                handle_{ nullptr };
    void *                                init_handle_{ nullptr };
    Initialize                            initialize_{ nullptr };
    Prepare                               prepare_{ nullptr };
    Forward                               forward_{ nullptr };
};

/// How the two generated sources are turned into DSOs, and with what.
struct SpineEmitCCompileOptions {
    // Device overrides; host compiler and ISA are discovered from this process.
    std::string                         cxx_override;
    std::string                         march_override;
    // Multiarch ccpkg root, containing shared headers and per-machine core libraries.
    std::string                         ccpkg_dir;
    // Where the sources and DSOs are written. Empty puts them in the system
    // temporary directory (honouring TMPDIR), which is where a JIT's products
    // belong; the test harness passes its own stem to keep them together.
    std::string                         dump_stem;
    std::optional<SpineEmitCToolchains> resolved;
    // Link the two units into one DSO, the way an in-process run needs them, or
    // leave them separate so that a bundle can ship only the Forward unit.
    bool                                split_units{ false };
};

// Write `unit`'s three files, compile each source under its own toolchain, and
// link them into one DSO (or two, see `split_units`). The returned artifact
// resolves native entry points; cross EPC resolves only the host Init entry.
//
// Dispatch supplies the same resolved toolchains used before lowering; direct
// callers may omit them to resolve their options here.
SpineTileCompilerEmitCArtifact CompileSpineTileCompilerEmitC(cinn::backends::SpineEmitCUnit   unit,
                                                             std::string                      provenance,
                                                             uint64_t                         region_id,
                                                             const SpineEmitCCompileOptions & options);

}  // namespace spacemit::backend
