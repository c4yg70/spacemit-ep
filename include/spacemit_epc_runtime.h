// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// The standalone runtime's public surface: load a bundle produced by
// CompileSpineModel() and run it. Nothing here includes onnxruntime, and the
// library it belongs to does not link it either -- that is the whole point of
// the split. See doc/tile_compiler/spine_epc_runtime.md for the bundle format,
// the sharing/concurrency contract and the deployment requirements.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// SpineMemref / SpineDType, the descriptor vocabulary shared with the generated
// region code. This header is part of the runtime's install closure.
#include "spacemit_ep_core.h"
#include "spine_compiler_runtime_context.h"

namespace spacemit::epc {

inline constexpr uint32_t kSpineEpcRuntimeApiVersion = 1;

// One graph-boundary tensor: its name, its geometry, and the requirements a
// caller's buffer has to meet.
//
// Borrowing contract: View() builds a live SpineMemref that points at this
// descriptor's own shape/strides vectors, so both the descriptor and the IO
// storage it describes must outlive the Run call that consumes them. Nothing is
// cached -- that is what keeps a moved or destroyed descriptor from leaving a
// dangling memref behind, but it also means copying the descriptor invalidates
// any memref previously obtained from it.
struct SpineTensorDesc {
    std::string                 name;
    spacemit::core::SpineDType  dtype{ spacemit::core::SpineDType::kFloat32 };
    int64_t                     rank{ 0 };
    ::spacemit::core::SpineDims shape;
    std::vector<int64_t>        strides_bytes;  // logical zero-based, unit = bytes
    size_t                      bytes{ 0 };
    // Base addresses handed to Run must be a multiple of this. Capacity is the
    // caller's responsibility: the ABI's SpineMemref carries no capacity field,
    // so the runtime cannot verify that a buffer is actually large enough.
    size_t                      alignment{ 64 };

    spacemit::core::SpineMemref View(void * base = nullptr) const;
};

// One view inside the prepacked constant arena. index is the slot in the
// generated constant pointer table, so the manifest's list is exactly the
// serialized form of that table.
struct SpineEpcConstantView {
    int64_t     index{ 0 };
    int64_t     offset{ 0 };  // relative to the arena base
    int64_t     bytes{ 0 };
    std::string name;
};

enum class SpineWeightsVerification {
    kVerifyFull,
    kSkipWeights,
};

struct SpineModelOptions {
    // Empty means "resolve libspacemit_core.so by SONAME", which is the normal
    // deployment contract. See CreateRunOptions for the caveat: a core library
    // already loaded by SONAME cannot be replaced by a path here.
    std::string              core_lib;
    // Copy the constant arena into writable model-private memory instead of
    // mapping it read-only. This is a MODEL-level choice -- one copy shared by
    // every run context, not one per context -- and it exists for filesystems
    // where the mapping is unavailable or for debugging. A read-only mapping is
    // the default because it turns an accidental write to a constant into a
    // fault instead of silent corruption of shared state.
    bool                     copy_weights{ false };
    // Full-file SHA256 is the default. Skipping only the weights digest leaves
    // all geometry/header/length checks active; use for trusted immutable bundles.
    SpineWeightsVerification weights_verification{ SpineWeightsVerification::kVerifyFull };
};

struct SpineRunOptions {
    // Non-empty sends group dumps to <dump_dir>/ctx_<n>/. Whether any dump is
    // produced at all was decided when the bundle was compiled: instrumentation
    // is baked in, it cannot be switched on at load time.
    std::string dump_dir;
    // Non-empty enables core profiling and writes <prefix>_<timestamp>.json
    // when the context is destroyed. Requires bundle profiling instrumentation.
    std::string profile_prefix;
};

class SpineModel;
class SpineRunContext;

// The implementations behind the two handles. Kept out of this header so that a
// consumer needs neither the spert headers nor any internal type to compile
// against the runtime.
namespace detail {
struct SpineModelState;
struct SpineRunContextState;
}  // namespace detail

// A loaded bundle: the region DSO, the constant arena and every read-only
// descriptor derived from the manifest. Loading is a one-time cost; the object
// is immutable afterwards and may be shared by any number of threads, each
// driving its own SpineRunContext.
class SpineModel {
  public:
    // Throws std::runtime_error with a specific reason on any malformed,
    // inconsistent or unsupported bundle. Never returns a partially usable model.
    static std::shared_ptr<SpineModel> Load(const std::string & bundle_dir, const SpineModelOptions & options = {});

    ~SpineModel();
    SpineModel(const SpineModel &)             = delete;
    SpineModel & operator=(const SpineModel &) = delete;
    SpineModel(SpineModel &&)                  = delete;
    SpineModel & operator=(SpineModel &&)      = delete;

    const std::string &                  BundleDir() const;
    const std::vector<SpineTensorDesc> & Inputs() const;
    const std::vector<SpineTensorDesc> & Outputs() const;
    uint32_t                             GridSize() const;
    int64_t                              SiteCount() const;
    // The intermediate arena one run context allocates. It is NOT the whole
    // per-context footprint: the pointer tables, the site table and each site's
    // own context are additional, and a capacity plan that only counts this
    // number will under-provision.
    size_t                               ForwardArenaBytes() const;

    // Whether this process may run two of its contexts at once. The scratch a
    // launched tile uses belongs to a spert worker, not to us, so the answer
    // depends on the backend and on the arbiter the process configured -- it is
    // decided once at load time, exposed here, and enforced at Run time
    // regardless of what a caller believes.
    bool ConcurrencySupported(std::string * reason = nullptr) const;

    // One line naming the target the bundle was built for and what this process
    // resolved it to, for logs and for human comparison. Nothing here is
    // validated against the running system at load time.
    std::string TargetSummary() const;

    // False for zero-constant models and when verification was explicitly skipped.
    bool WeightsDigestVerified() const;

    std::unique_ptr<SpineRunContext> CreateRunContext(const SpineRunOptions & options = {});

  private:
    explicit SpineModel(std::shared_ptr<detail::SpineModelState> state);

    std::shared_ptr<detail::SpineModelState> state_;
};

// One execution context: its own intermediate arena, its own pointer tables, its
// own whole-operator site state, and its own spert stream per Run. Two contexts
// of the same model share only the read-only constant table, which is why they
// may run concurrently -- subject to ConcurrencySupported().
class SpineRunContext {
  public:
    ~SpineRunContext();
    SpineRunContext(const SpineRunContext &)             = delete;
    SpineRunContext & operator=(const SpineRunContext &) = delete;
    SpineRunContext(SpineRunContext &&)                  = delete;
    SpineRunContext & operator=(SpineRunContext &&)      = delete;

    const std::vector<SpineTensorDesc> & Inputs() const;
    const std::vector<SpineTensorDesc> & Outputs() const;

    // Bytes of the intermediate arena (allocation id 1000). Diagnostic, and the
    // dominant per-context cost, but not the total: see
    // SpineModel::ForwardArenaBytes().
    size_t ArenaBytes() const;

    // Runs one inference. Throws on every failure path -- a descriptor that does
    // not match the compiled boundary, a rejected launch, a non-zero status from
    // generated code, a failing Future. There is no partially-successful run.
    //
    // Not reentrant: a context may not be used from two threads at once, and
    // doing so is reported as an error rather than serialized silently.
    void Run(const spacemit::core::SpineMemref * inputs,
             int64_t                             input_count,
             const spacemit::core::SpineMemref * outputs,
             int64_t                             output_count);

  private:
    friend class SpineModel;
    SpineRunContext(std::shared_ptr<detail::SpineModelState> model, const SpineRunOptions & options);

    std::unique_ptr<detail::SpineRunContextState> state_;
};

}  // namespace spacemit::epc
