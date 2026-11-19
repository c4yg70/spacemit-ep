// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "spacemit_ep_core.h"

// DLPack adapter ABI, independent of the generated runtime and bundle schema.
#define SPACEMIT_EPC_ABI_VERSION 2

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SpacemitEpcSession SpacemitEpcSession;

// Status functions return 0 on success, 1 on failure. No exception crosses this
// interface. A non-null error buffer with positive capacity receives a terminated
// message (possibly truncated).
// Callers must keep handles alive for the entire call and synchronize Destroy
// with ALL other calls. Run rejects simultaneous use of the same session.
// Check the loaded library's version against SPACEMIT_EPC_ABI_VERSION before
// using the adapter.
uint32_t SpacemitEpcAbiVersion(void);
int      SpacemitEpcCreate(const char *          bundle_dir,
                           const char *          dump_dir,
                           const char *          profile_prefix,
                           SpacemitEpcSession ** session,
                           char *                error,
                           size_t                error_capacity);
void     SpacemitEpcDestroy(SpacemitEpcSession * session);
int      SpacemitEpcGetInfo(const SpacemitEpcSession * session,
                            size_t *                   input_count,
                            size_t *                   output_count,
                            uint32_t *                 grid_size,
                            char *                     error,
                            size_t                     error_capacity);
// Returns metadata with null mem.data. The session owns the read-only name,
// shape, and element strides until Destroy.
int      SpacemitEpcGetTensorInfo(const SpacemitEpcSession * session,
                                  int                        is_output,
                                  size_t                     index,
                                  SpineTensorDesc *          info,
                                  char *                     error,
                                  size_t                     error_capacity);

// Binds compact CPU tensors in manifest order. Copy the metadata's mem and
// set data to an aligned buffer of at least the advertised byte size. Each
// tensor's storage and borrowed arrays must remain valid until Run returns.
int SpacemitEpcRun(SpacemitEpcSession * session,
                   const DLTensor *     inputs,
                   size_t               input_count,
                   const DLTensor *     outputs,
                   size_t               output_count,
                   char *               error,
                   size_t               error_capacity);

#ifdef __cplusplus
}  // extern "C"

#include <memory>
#include <string>
#include <vector>

namespace spacemit::epc {

namespace detail {
struct SpineModelState;
struct SpineRunContextState;
}  // namespace detail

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

class SpineRunContext;

// A loaded bundle: the region DSO, the constant arena and every read-only
// descriptor derived from the manifest. Loading is a one-time cost; the object
// is immutable afterwards. Threads may share it with separate run contexts.
// Each process loads its own model from the same bundle.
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

    const std::string &                        BundleDir() const;
    // Model-owned names and arrays. Copy mem and set data for Run.
    const std::vector<core::SpineTensorDesc> & Inputs() const;
    const std::vector<core::SpineTensorDesc> & Outputs() const;
    uint32_t                                   GridSize() const;
    int64_t                                    SiteCount() const;
    // The intermediate arena one run context allocates. It is NOT the whole
    // per-context footprint: the pointer tables, the site table and each site's
    // own context are additional, and a capacity plan that only counts this
    // number will under-provision.
    size_t                                     ForwardArenaBytes() const;

    // One line of bundle information for diagnostics.
    std::string Info() const;

    // False for zero-constant models and when verification was explicitly skipped.
    bool WeightsDigestVerified() const;

    std::unique_ptr<SpineRunContext> CreateRunContext(const SpineRunOptions & options = {});

  private:
    explicit SpineModel(std::shared_ptr<detail::SpineModelState> state);

    std::shared_ptr<detail::SpineModelState> state_;
};

// Each run context owns its intermediate arena, pointer tables and operator
// site state. It borrows the model's read-only resources and acquires a spert
// stream per Run.
class SpineRunContext {
  public:
    ~SpineRunContext();
    SpineRunContext(const SpineRunContext &)             = delete;
    SpineRunContext & operator=(const SpineRunContext &) = delete;
    SpineRunContext(SpineRunContext &&)                  = delete;
    SpineRunContext & operator=(SpineRunContext &&)      = delete;

    // The context retains the model that owns these names and arrays.
    const std::vector<core::SpineTensorDesc> & Inputs() const;
    const std::vector<core::SpineTensorDesc> & Outputs() const;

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
    void Run(const DLTensor * inputs, int64_t input_count, const DLTensor * outputs, int64_t output_count);

  private:
    friend class SpineModel;
    SpineRunContext(std::shared_ptr<detail::SpineModelState> model, const SpineRunOptions & options);

    std::unique_ptr<detail::SpineRunContextState> state_;
};

}  // namespace spacemit::epc
#endif  // __cplusplus
