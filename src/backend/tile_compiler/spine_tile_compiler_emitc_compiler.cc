// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "utils/utils.h"

#include "backend/tile_compiler/spine_tile_compiler_emitc_compiler.h"

#include <dlfcn.h>
#include <unistd.h>

#include "paddle/cinn/backends/codegen_c_spine_ir.h"

namespace spacemit::backend {
namespace {
template <typename T> T Load(void * handle, const std::string & name) {
    void * symbol = ::dlsym(handle, name.c_str());
    if (!symbol) {
        SPINE_THROW_EX("missing generated symbol {}", name);
    }
    T result{};
    static_assert(sizeof(T) == sizeof(symbol));
    std::memcpy(&result, &symbol, sizeof(symbol));
    return result;
}

std::string Hex(uint64_t id) {
    return cinn::backends::SpineEmitCHexId(id);
}

}  // namespace

SpineTileCompilerEmitCArtifact::SpineTileCompilerEmitCArtifact(SpineTileCompilerEmitCArtifact && other) noexcept :
    shared_object_(std::move(other.shared_object_)),
    init_shared_object_(std::move(other.init_shared_object_)),
    forward_march_(std::move(other.forward_march_)),
    unit_(std::move(other.unit_)),
    handle_(std::exchange(other.handle_, nullptr)),
    init_handle_(std::exchange(other.init_handle_, nullptr)),
    initialize_(std::exchange(other.initialize_, nullptr)),
    prepare_(std::exchange(other.prepare_, nullptr)),
    forward_(std::exchange(other.forward_, nullptr)) {}

SpineTileCompilerEmitCArtifact & SpineTileCompilerEmitCArtifact::operator=(
    SpineTileCompilerEmitCArtifact && other) noexcept {
    if (this != &other) {
        Reset();
        shared_object_      = std::move(other.shared_object_);
        init_shared_object_ = std::move(other.init_shared_object_);
        forward_march_      = std::move(other.forward_march_);
        unit_               = std::move(other.unit_);
        handle_             = std::exchange(other.handle_, nullptr);
        init_handle_        = std::exchange(other.init_handle_, nullptr);
        initialize_         = std::exchange(other.initialize_, nullptr);
        prepare_            = std::exchange(other.prepare_, nullptr);
        forward_            = std::exchange(other.forward_, nullptr);
    }
    return *this;
}

SpineTileCompilerEmitCArtifact::~SpineTileCompilerEmitCArtifact() {
    Reset();
}

void SpineTileCompilerEmitCArtifact::Reset() noexcept {
    // The two handles are the same one when the units were linked together, and
    // a handle is closed exactly once.
    if (init_handle_ != nullptr && init_handle_ != handle_) {
        ::dlclose(init_handle_);
    }
    init_handle_ = nullptr;
    if (handle_ != nullptr) {
        ::dlclose(handle_);
    }
    handle_     = nullptr;
    initialize_ = nullptr;
    prepare_    = nullptr;
    forward_    = nullptr;
}

// The sources are written before they are compiled, so a write that silently
// half-succeeds would surface as a confusing compile error instead of as itself.
void WriteSource(const std::filesystem::path & path, const std::string & text) {
    std::ofstream out(path);
    if (!out) {
        SPINE_THROW_EX("cannot create generated TileCompiler source {}", path.string());
    }
    out << text;
    out.flush();
    if (!out) {
        SPINE_THROW_EX("cannot write generated TileCompiler source {}", path.string());
    }
}

// The core DSO exports kernels, whole operators, and the Spert runtime.
// RTLD_LOCAL loading and -z defs make this single-library contract explicit.
void CompileUnit(const SpineEmitCToolchain &   toolchain,
                 const std::filesystem::path & source,
                 const std::filesystem::path & object) {
    std::vector<std::string> args;
    if (toolchain.machine == "riscv64_ohos") {
        args.insert(args.end(), { "-D__OHOS__", "-stdlib=libc++", "-Wno-unused-command-line-argument" });
    }
    args.insert(args.end(), { "-std=c++17", "-fPIC", "-O2", "-c", "-I", toolchain.include, source.string(), "-o",
                              object.string() });
    RunSpineCompiler(toolchain, args);
    VerifySpineElfMachine(object, toolchain.machine);
}

void LinkUnit(const SpineEmitCToolchain &                toolchain,
              const std::vector<std::filesystem::path> & objects,
              const std::filesystem::path &              shared_object,
              bool                                       local_runtime) {
    std::vector<std::string> args;
    if (toolchain.machine == "riscv64_ohos") {
        args.insert(args.end(), { "-fuse-ld=lld", "-stdlib=libc++", "-static-libgcc", "-static-libstdc++",
                                  "-Wl,--push-state,-Bstatic", "-lgcc", "-lc++", "-lc++abi", "-Wl,--pop-state" });
    }
    args.insert(args.end(), { "-shared", "-Wl,-z,defs" });
    for (const auto & object : objects) {
        args.push_back(object.string());
    }
    args.push_back(toolchain.core_lib);
    // Only an in-process artifact may reference its local kit. Shipped Forward
    // DSOs resolve the core SONAME on the deployment machine.
    if (local_runtime) {
        args.push_back("-Wl,-rpath," + std::filesystem::path(toolchain.core_lib).parent_path().string());
    }
    args.insert(args.end(), { "-o", shared_object.string() });
    RunSpineCompiler(toolchain, args);
    VerifySpineElfMachine(shared_object, toolchain.machine);
}

SpineTileCompilerEmitCArtifact CompileSpineTileCompilerEmitC(cinn::backends::SpineEmitCUnit   unit,
                                                             std::string                      provenance,
                                                             uint64_t                         region_id,
                                                             const SpineEmitCCompileOptions & options) {
    // Where the sources and the DSOs land when the caller names no stem. The
    // system temp directory (honouring TMPDIR), not the source tree: these are
    // build products of a JIT, and a compiler that writes into its own source
    // tree is a surprise, not a feature.
    static std::atomic<uint64_t> seq{ 0 };
    const auto                   default_stem = std::filesystem::temp_directory_path() /
                              (provenance + "_" + std::to_string(::getpid()) + "_" + std::to_string(seq++));
    const auto stem = options.dump_stem.empty() ? default_stem : std::filesystem::path(options.dump_stem);
    if (stem.has_parent_path()) {
        std::filesystem::create_directories(stem.parent_path());
    }
    // The three generated files go in a directory of their own, named after this
    // compilation, which is also what makes the quoted include inside them
    // resolve without an extra -I.
    //
    // They cannot share a flat directory: the header is named after the region,
    // and a region id is the subgraph's *model* hash -- every region of one model
    // has the same one while their contents differ, so two regions would write
    // one header path and one of them would compile against the other's
    // declarations.
    const auto unit_dir  = std::filesystem::path(stem.string() + ".d");
    const auto unit_name = stem.filename().string();
    std::filesystem::create_directories(unit_dir);
    const auto header         = unit_dir / unit.header_name;
    const auto init_cc        = unit_dir / (unit_name + "_init.cc");
    const auto forward_cc     = unit_dir / (unit_name + ".cc");
    const auto init_object    = std::filesystem::path(stem.string() + "_init.o");
    const auto forward_object = std::filesystem::path(stem.string() + ".o");
    const auto init_so        = std::filesystem::path(stem.string() + "_init.so");
    const auto forward_so     = std::filesystem::path(stem.string() + ".so");
    WriteSource(header, unit.header);
    WriteSource(init_cc, unit.init_source);
    WriteSource(forward_cc, unit.forward_source);

    const auto   resolved          = options.resolved ? *options.resolved : ResolveSpineEmitCToolchains(options);
    const auto & forward_toolchain = resolved.device;
    const auto & init_toolchain    = resolved.host;

    CompileUnit(init_toolchain, init_cc, init_object);
    CompileUnit(forward_toolchain, forward_cc, forward_object);

    SpineTileCompilerEmitCArtifact artifact;
    artifact.unit_          = std::move(unit);
    artifact.forward_march_ = forward_toolchain.march;
    artifact.shared_object_ = forward_so;
    if (options.split_units) {
        // Two DSOs. The Init one exists so that the weights can be packed where
        // the compilation runs; it is not part of what a bundle ships, because
        // the runtime never calls Init.
        artifact.init_shared_object_ = init_so;
        LinkUnit(init_toolchain, { init_object }, init_so, true);
        LinkUnit(forward_toolchain, { forward_object }, forward_so, false);
    } else {
        // One DSO: both units run in this process, so they are linked together
        // and loaded once.
        LinkUnit(forward_toolchain, { init_object, forward_object }, forward_so, true);
    }

    if (!resolved.cross) {
        artifact.handle_ = ::dlopen(forward_so.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!artifact.handle_) {
            SPINE_THROW_EX("{}", ::dlerror());
        }
    }
    artifact.init_handle_ = options.split_units ? ::dlopen(init_so.c_str(), RTLD_NOW | RTLD_LOCAL) : artifact.handle_;
    if (!artifact.init_handle_) {
        SPINE_THROW_EX("{}", ::dlerror());
    }
    const auto hex = Hex(region_id);
    if (!resolved.cross) {
        using ABIVersion       = uint32_t (*)();
        const auto abi_version = Load<ABIVersion>(artifact.handle_, "SpineTileCompilerABIVersion_" + hex);
        if (abi_version() != mlir::speir::kSpineCompilerRuntimeABIVersion) {
            SPINE_THROW_EX("generated TileCompiler ABI version mismatch");
        }
        artifact.prepare_ =
            Load<SpineTileCompilerEmitCArtifact::Prepare>(artifact.handle_, "SpineTileCompilerForwardPrepare_" + hex);
        artifact.forward_ =
            Load<SpineTileCompilerEmitCArtifact::Forward>(artifact.handle_, "SpineTileCompilerForward_" + hex);
    }
    artifact.initialize_ =
        Load<SpineTileCompilerEmitCArtifact::Initialize>(artifact.init_handle_, "SpineTileCompilerInit_" + hex);
    return artifact;
}
}  // namespace spacemit::backend
