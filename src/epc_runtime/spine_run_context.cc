// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spacemit_epc_runtime.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "core/spine_exception.h"
#include "epc_runtime/spine_epc_format.h"
#include "epc_runtime/spine_model_state.h"
#include "epc_runtime/spine_run_context.h"

namespace spacemit::epc {

using spacemit::core::SpineMemref;

namespace detail {
namespace {

// The ABI hooks are free functions because every one of them receives the
// context handle, and the context -- not the allocator -- is what the profile
// and dump hooks need too.
SpineRunContextState * StateOf(int64_t handle) {
    return reinterpret_cast<SpineRunContextState *>(handle);
}

void * AllocWithIdHook(int64_t handle, int64_t id, int64_t size, int64_t type) noexcept {
    if (handle == 0) {
        return nullptr;
    }
    try {
        return StateOf(handle)->allocator.AllocateManaged(id, size, type);
    } catch (...) {
        return nullptr;
    }
}

void FreeWithIdHook(int64_t, int64_t, void *) noexcept {
    // Matches the EP: the ABI reserves this for a deferred release that never
    // happens. Id-keyed blocks are released by the id table's own teardown, and
    // generated code never calls this hook.
}

void * AllocPlainHook(int64_t handle, int64_t size, int64_t type) noexcept {
    if (handle == 0) {
        return nullptr;
    }
    try {
        return StateOf(handle)->allocator.AllocatePlain(size, type);
    } catch (...) {
        return nullptr;
    }
}

void FreePlainHook(int64_t handle, void * buffer, int64_t type) noexcept {
    if (handle == 0 || buffer == nullptr) {
        return;
    }
    try {
        StateOf(handle)->allocator.ReleasePlain(buffer, type);
    } catch (...) {
        // A release the ledger does not recognize is a caller bug. The ledger is
        // unchanged and still owns the block, so teardown frees it exactly once.
    }
}

// Both hooks must be non-null for the generated runtime_check to pass, and the
// generated code calls them whenever the bundle was compiled with
// instrumentation -- so "no dump directory configured" is a no-op here, not a
// null pointer there.
void ProfileGroupHook(int64_t handle, int64_t group_id, int64_t tid, int64_t is_begin) noexcept {
    if (handle == 0) {
        return;
    }
    auto & state = *StateOf(handle);
    if (!state.spine_profile || tid < 0 || static_cast<size_t>(tid) >= state.group_profile_starts.size()) {
        return;
    }
    try {
        auto & start = state.group_profile_starts[static_cast<size_t>(tid)];
        if (is_begin) {
            start = state.spine_profile->StartPoint(tid);
        } else {
            state.spine_profile->EndPoint(spacemit::core::KERNEL_EVENT, "tile_group_" + std::to_string(group_id), start,
                                          {}, tid);
        }
    } catch (...) {
        state.profile_error.store(true, std::memory_order_relaxed);
    }
}

std::string SanitizeForFileName(const char * name) {
    std::string sanitized(name != nullptr ? name : "");
    for (char & c : sanitized) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
                        c == '-' || c == '.';
        if (!ok) {
            c = '_';
        }
    }
    if (sanitized.empty()) {
        sanitized = "tensor";
    }
    return sanitized;
}

void DumpTensorHook(int64_t      handle,
                    int64_t      group_id,
                    const char * name,
                    const void * data,
                    int64_t      numel,
                    int64_t      elem_bytes) noexcept {
    if (handle == 0 || data == nullptr || numel <= 0 || elem_bytes <= 0) {
        return;
    }
    try {
        auto * state = StateOf(handle);
        if (state->dump_dir.empty()) {
            return;
        }
        // The sequence number is part of the name because a group can be dumped
        // more than once per run (once per worker, for instance); without it the
        // last writer would silently win.
        const int64_t sequence = state->dump_sequence.fetch_add(1, std::memory_order_relaxed);
        const auto    path =
            std::filesystem::path(state->dump_dir) / ("g" + std::to_string(group_id) + "_" + std::to_string(sequence) +
                                                      "_" + SanitizeForFileName(name) + ".bin");
        std::ofstream out(path, std::ios::binary);
        if (!out) {
            return;
        }
        out.write(static_cast<const char *>(data), numel * elem_bytes);
    } catch (...) {
        // A dump that cannot be written must not take the model run down with it.
    }
}

// The comparison runs before any derived quantity is computed, so a descriptor
// with a bogus shape pointer fails with a message instead of a segfault inside
// the comparison loop.
void ValidateMemrefShape(const SpineMemref & memref, const SpineTensorDesc & desc, const char * role, size_t index) {
    if (memref.rank != desc.rank) {
        SPINE_THROW_EX("{} {} ('{}') has rank {}, the model expects {}", role, index, desc.name, memref.rank,
                       desc.rank);
    }
    if (memref.rank > 0 && (memref.shape == nullptr || memref.strides == nullptr)) {
        SPINE_THROW_EX("{} {} ('{}') has rank {} but a null shape or stride array", role, index, desc.name,
                       memref.rank);
    }
}

void ValidateMemref(const SpineMemref & memref, const SpineTensorDesc & desc, const char * role, size_t index) {
    ValidateMemrefShape(memref, desc, role, index);
    if (memref.base == nullptr) {
        SPINE_THROW_EX("{} {} ('{}') has a null base address", role, index, desc.name);
    }
    if (reinterpret_cast<uintptr_t>(memref.base) % desc.alignment != 0) {
        SPINE_THROW_EX("{} {} ('{}') is not {}-byte aligned", role, index, desc.name, desc.alignment);
    }
    if (memref.reserved != 0) {
        SPINE_THROW_EX("{} {} ('{}') has a non-zero reserved field", role, index, desc.name);
    }
    if (memref.dtype != desc.dtype) {
        SPINE_THROW_EX("{} {} ('{}') has dtype {}, the model expects {}", role, index, desc.name,
                       static_cast<uint32_t>(memref.dtype), static_cast<uint32_t>(desc.dtype));
    }
    for (int64_t axis = 0; axis < desc.rank; ++axis) {
        if (memref.shape[axis] != desc.shape[static_cast<size_t>(axis)]) {
            SPINE_THROW_EX("{} {} ('{}') has dimension {} = {}, the model expects {}", role, index, desc.name, axis,
                           memref.shape[axis], desc.shape[static_cast<size_t>(axis)]);
        }
        if (memref.strides[axis] != desc.strides_bytes[static_cast<size_t>(axis)]) {
            SPINE_THROW_EX("{} {} ('{}') has byte stride {} = {}, the model expects {}", role, index, desc.name, axis,
                           memref.strides[axis], desc.strides_bytes[static_cast<size_t>(axis)]);
        }
    }
}

struct ByteRange {
    const char * role;
    size_t       index;
    uintptr_t    begin;
    uintptr_t    end;
};

// Stricter than the ABI requires on purpose. The ABI only asks that outputs not
// overlap each other or clobber an input; this rejects any overlap at all,
// because a model whose buffers alias is a model this runtime has no evidence
// about. A false rejection is a bug report; a missed one is wrong numbers.
void ValidateNoOverlap(const std::vector<ByteRange> & ranges) {
    for (size_t i = 0; i < ranges.size(); ++i) {
        for (size_t j = i + 1; j < ranges.size(); ++j) {
            if (ranges[i].begin < ranges[j].end && ranges[j].begin < ranges[i].end) {
                SPINE_THROW_EX("{} {} and {} {} overlap", ranges[i].role, ranges[i].index, ranges[j].role,
                               ranges[j].index);
            }
        }
    }
}

// RAII for the two Run-time counters, so that every early return and every throw
// leaves both back where they started.
class RunScope {
  public:
    explicit RunScope(std::atomic<int> & in_flight) : in_flight_(in_flight) { observed_ = in_flight_.fetch_add(1) + 1; }

    ~RunScope() { in_flight_.fetch_sub(1); }

    int Observed() const { return observed_; }

  private:
    std::atomic<int> & in_flight_;
    int                observed_{ 0 };
};

class InUseScope {
  public:
    explicit InUseScope(std::atomic<bool> & flag) : flag_(flag) {}

    ~InUseScope() { flag_.store(false, std::memory_order_release); }

  private:
    std::atomic<bool> & flag_;
};

}  // namespace

SpineRunContextState::~SpineRunContextState() {
    if (spine_profile) {
        spine_profile->EndProfiling();
    }
    // 1. The whole-operator contexts live in the site table's slots, and the
    //    generated Init is the entity that releases them on the EP path. Init
    //    never ran here, so this sweep releases each final single-block site.
    //    Serialized Prepare may replace a block and free the old one; Forward
    //    only reads metadata. Doing this before the ledgers are drained keeps the free_fn
    //    calls meaningful.
    if (ctx.contrib_operator_ctx != nullptr) {
        for (int64_t site = 0; site < ctx.contrib_operator_ctx_count; ++site) {
            if (ctx.contrib_operator_ctx[site] != nullptr && ctx.free_fn != nullptr) {
                ctx.free_fn(ctx.executor_handle, ctx.contrib_operator_ctx[site], 0);
            }
        }
    }
    // 2. The id-keyed blocks (the intermediate arena and its pointer table) and
    //    everything else that went through the plain family.
    allocator.ReleaseAllManaged();
    allocator.ReleaseAllPlain();
}

}  // namespace detail

SpineRunContext::SpineRunContext(std::shared_ptr<detail::SpineModelState> model, const SpineRunOptions & options) :
    state_(std::make_unique<detail::SpineRunContextState>()) {
    // The state is owned from the first instruction, so a failure anywhere below
    // unwinds through ~SpineRunContextState and returns every block to the pool.
    // Nothing here waits for a completed constructor.
    state_->model   = std::move(model);
    state_->options = options;

    const auto & manifest = state_->model->manifest;

    if (!options.profile_prefix.empty()) {
        if (!manifest.instrumentation_profiling) {
            SPINE_THROW_EX("the bundle was compiled without profiling instrumentation; rebuild it with --profile");
        }
        const auto now = std::time(nullptr);
        std::tm    local_time{};
        localtime_r(&now, &local_time);
        std::ostringstream file_name;
        file_name << options.profile_prefix << '_' << std::put_time(&local_time, "%Y%m%d_%H%M%S") << ".json";
        state_->group_profile_starts.resize(manifest.grid_size);
        state_->spine_profile = std::make_unique<spacemit::core::SpineProfile>(file_name.str(), manifest.grid_size);
        state_->spine_profile->StartProfiling();
    }
    if (!options.dump_dir.empty()) {
        if (!manifest.instrumentation_dump) {
            SPINE_THROW_EX(
                "the bundle was compiled without group dump instrumentation, so no dump can be produced at run "
                "time; instrumentation is fixed when the bundle is built");
        }
        const auto ordinal = state_->model->next_context_ordinal.fetch_add(1, std::memory_order_relaxed);
        state_->dump_dir   = (std::filesystem::path(options.dump_dir) / ("ctx_" + std::to_string(ordinal))).string();
        std::error_code error;
        std::filesystem::create_directories(state_->dump_dir, error);
        if (error) {
            SPINE_THROW_EX("cannot create dump directory {}: {}", state_->dump_dir, error.message());
        }
    }

    auto & ctx           = state_->ctx;
    ctx                  = {};
    ctx.abi_version      = mlir::speir::kSpineCompilerRuntimeABIVersion;
    ctx.struct_size      = sizeof(ctx);
    ctx.executor_handle  = reinterpret_cast<int64_t>(state_.get());
    ctx.num_threads      = manifest.grid_size;
    ctx.profile_group_fn = &detail::ProfileGroupHook;
    ctx.dump_tensor_fn   = &detail::DumpTensorHook;
    ctx.alloc_with_id_fn = &detail::AllocWithIdHook;
    ctx.free_with_id_fn  = &detail::FreeWithIdHook;
    ctx.alloc_fn         = &detail::AllocPlainHook;
    ctx.free_fn          = &detail::FreePlainHook;
    ctx.constant_buffer  = state_->model->constant_buffer.empty() ? nullptr : state_->model->constant_buffer.data();
    ctx.constant_buffer_count     = static_cast<int64_t>(state_->model->constant_buffer.size());
    ctx.intermediate_buffer       = nullptr;
    ctx.intermediate_buffer_count = 0;

    // The site table is the one table the skipped Init would have built that
    // belongs to the run rather than to the model. It must be zeroed: each
    // site's Prepare uses "slot is null" to decide whether to build its context,
    // so an unzeroed table would send those operators off with garbage pointers.
    if (manifest.site_count > 0) {
        const uint64_t sites = static_cast<uint64_t>(manifest.site_count);
        if (sites > std::numeric_limits<size_t>::max() / sizeof(void *)) {
            SPINE_THROW_EX("site count {} exceeds the addressable table size", manifest.site_count);
        }
        void ** table =
            static_cast<void **>(state_->allocator.AllocatePlain(static_cast<int64_t>(sites * sizeof(void *)), 0));
        if (table == nullptr) {
            SPINE_THROW_EX("cannot allocate the {}-slot whole-operator context table", manifest.site_count);
        }
        for (int64_t site = 0; site < manifest.site_count; ++site) {
            table[site] = nullptr;
        }
        ctx.contrib_operator_ctx       = table;
        ctx.contrib_operator_ctx_count = manifest.site_count;
    }

    const int32_t prepare_status = state_->model->symbols.forward_prepare(&ctx);
    if (prepare_status != 0) {
        SPINE_THROW_EX("ForwardPrepare failed with status {}; the context was not constructed", prepare_status);
    }
    state_->arena_bytes = state_->allocator.ManagedBytes();
}

SpineRunContext::~SpineRunContext() = default;

const std::vector<SpineTensorDesc> & SpineRunContext::Inputs() const {
    return state_->model->manifest.inputs;
}

const std::vector<SpineTensorDesc> & SpineRunContext::Outputs() const {
    return state_->model->manifest.outputs;
}

size_t SpineRunContext::ArenaBytes() const {
    // Only allocation id 1000, the intermediate arena. The pointer tables, the
    // site table and every site's own context are additional per-context memory
    // that this number does not cover.
    return state_->arena_bytes;
}

void SpineRunContext::Run(const SpineMemref * inputs,
                          int64_t             input_count,
                          const SpineMemref * outputs,
                          int64_t             output_count) {
    auto & state    = *state_;
    auto & model    = *state.model;
    auto & manifest = model.manifest;

    if (input_count < 0 || output_count < 0) {
        SPINE_THROW_EX("negative tensor count");
    }
    if (input_count != 0 && inputs == nullptr) {
        SPINE_THROW_EX("input_count is {} but the input array is null", input_count);
    }
    if (output_count != 0 && outputs == nullptr) {
        SPINE_THROW_EX("output_count is {} but the output array is null", output_count);
    }
    if (input_count != static_cast<int64_t>(manifest.inputs.size()) ||
        output_count != static_cast<int64_t>(manifest.outputs.size())) {
        SPINE_THROW_EX("Run was given {} inputs and {} outputs; the model takes {} and {}",
                       static_cast<long long>(input_count), static_cast<long long>(output_count),
                       static_cast<long long>(manifest.inputs.size()), static_cast<long long>(manifest.outputs.size()));
    }

    if (state.in_use.exchange(true)) {
        SPINE_THROW_EX("this run context is already in use; one context may not be used from two threads");
    }
    detail::InUseScope in_use_scope(state.in_use);

    detail::RunScope run_scope(detail::ProcessInFlightRuns());
    std::string      forbid_reason;
    const bool       exclusive_now = model.concurrency_supported && !detail::ArbiterForbidsConcurrency(&forbid_reason);
    if (!exclusive_now && run_scope.Observed() > 1) {
        SPINE_THROW_EX(
            "this process cannot run two contexts at once ({}), and {} are already in flight; runs are serialized "
            "here rather than overlapped silently",
            model.concurrency_reason, run_scope.Observed());
    }

    for (size_t i = 0; i < manifest.inputs.size(); ++i) {
        detail::ValidateMemref(inputs[i], manifest.inputs[i], "input", i);
    }
    for (size_t i = 0; i < manifest.outputs.size(); ++i) {
        detail::ValidateMemref(outputs[i], manifest.outputs[i], "output", i);
    }

    std::vector<detail::ByteRange> ranges;
    ranges.reserve(manifest.inputs.size() + manifest.outputs.size());
    for (size_t i = 0; i < manifest.inputs.size(); ++i) {
        const uintptr_t begin = reinterpret_cast<uintptr_t>(inputs[i].base);
        ranges.push_back({ "input", i, begin, begin + manifest.inputs[i].bytes });
    }
    for (size_t i = 0; i < manifest.outputs.size(); ++i) {
        const uintptr_t begin = reinterpret_cast<uintptr_t>(outputs[i].base);
        ranges.push_back({ "output", i, begin, begin + manifest.outputs[i].bytes });
    }
    detail::ValidateNoOverlap(ranges);

    // Named locals, not temporaries: the generated launch closure captures the
    // ADDRESS of each array and does not copy the elements, so both arrays have
    // to outlive the sync below -- on the throwing path too, which the
    // declaration order here guarantees.
    std::vector<const void *> in_bases(manifest.inputs.size());
    std::vector<void *>       out_bases(manifest.outputs.size());
    for (size_t i = 0; i < manifest.inputs.size(); ++i) {
        in_bases[i] = inputs[i].base;
    }
    for (size_t i = 0; i < manifest.outputs.size(); ++i) {
        out_bases[i] = outputs[i].base;
    }

    auto & ctx      = state.ctx;
    ctx.num_threads = manifest.grid_size;

    spert::Stream stream(model.backend, manifest.grid_size);
    if (!stream.valid()) {
        SPINE_THROW_EX(
            "could not acquire a stream of {} cores; a strict arbiter fails when another process holds the budget "
            "(the checkout waits up to 30 seconds before giving up)",
            manifest.grid_size);
    }
    if (stream.core_count() != manifest.grid_size) {
        SPINE_THROW_EX("the grant was truncated to {} cores, the compiled grid is {}", stream.core_count(),
                       manifest.grid_size);
    }

    spert::Future future;
    ctx.stream        = &stream;
    ctx.launch_future = &future;

    int32_t status;
    try {
        status = model.symbols.forward(
            &ctx, in_bases.empty() ? nullptr : in_bases.data(), static_cast<int64_t>(in_bases.size()),
            out_bases.empty() ? nullptr : out_bases.data(), static_cast<int64_t>(out_bases.size()));
    } catch (...) {
        // A launch may already own the arrays and profile lanes even when the
        // generated entry point fails. Finish it before releasing context use.
        future.sync();
        throw;
    }
    const spert::Status sync_status = future.sync();
    if (status != 0) {
        SPINE_THROW_EX("Forward failed with status {}", status);
    }
    if (sync_status != spert::Status::Ok) {
        SPINE_THROW_EX("the launch did not complete: {}", spert::to_string(sync_status));
    }
    if (state.profile_error.exchange(false, std::memory_order_relaxed)) {
        SPINE_THROW_EX("profile capture failed while recording a group event");
    }
    // The stream and the future go out of scope here, after the arrays above
    // them were already consumed.
}

}  // namespace spacemit::epc
