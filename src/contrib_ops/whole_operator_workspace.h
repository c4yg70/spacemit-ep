// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "core/memory.h"
#include "spacemit_epc_core.h"
#include "spert.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace mlir::speir::speoperator::workspace_detail {
inline constexpr size_t kAlignment = ::spacemit::core::kSpineMemoryAlignment;
inline constexpr size_t kLimit =
    std::min<uint64_t>(std::numeric_limits<ptrdiff_t>::max(), std::numeric_limits<int64_t>::max());
inline constexpr uint64_t kSiteHeaderMagic = 0x5350455753495445ULL;  // "SPEWSITE"

static_assert((kAlignment & (kAlignment - 1)) == 0, "workspace alignment must be a power of two");

inline size_t AlignPadding(uintptr_t value) noexcept {
    return (kAlignment - (value & (kAlignment - 1))) & (kAlignment - 1);
}

inline bool Align(size_t bytes, size_t * result) noexcept {
    const size_t padding = AlignPadding(bytes);
    if (bytes > kLimit || padding > kLimit - bytes) {
        return false;
    }
    *result = bytes + padding;
    return true;
}

inline spert::SharedBufferView AlignView(spert::SharedBufferView view) noexcept {
    if (!view.data) {
        return {};
    }
    const size_t padding = AlignPadding(reinterpret_cast<uintptr_t>(view.data));
    if (padding >= view.size) {
        return {};
    }
    return { static_cast<uint8_t *>(view.data) + padding, view.size - padding };
}

struct WorkRange {
    int64_t begin{ 0 };
    int64_t end{ 0 };
};

inline WorkRange PartitionWork(int64_t total, int64_t id, int64_t workers) noexcept {
    const int64_t quotient  = total / workers;
    const int64_t remainder = total % workers;
    const int64_t begin     = id * quotient + std::min(id, remainder);
    return { begin, begin + quotient + (id < remainder ? 1 : 0) };
}

uint64_t DefaultBackendArch();

inline bool ValidSiteSlot(const SpineCompilerRuntimeContext * runtime, int64_t ordinal) noexcept {
    return runtime && runtime->contrib_operator_ctx && runtime->alloc_fn && runtime->free_fn && ordinal >= 0 &&
           ordinal < runtime->contrib_operator_ctx_count;
}

// Unified preparation result shared by Default adapters and contrib Prepare
// entry points: immutable operator metadata plus aligned per-worker external
// scratch demand (0 when no external scratch is needed).
template <typename Context> struct Prepared {
    Context context{};
    size_t  worker_bytes{ 0 };
};

// Common standard-layout header placed at offset 0 of every Site<Context>.
// Pointer-interconvertible with Site<Context>, allowing op-agnostic shared
// workspace sizing and binding across all contrib operators.
struct SiteHeader {
    uint64_t magic;
    size_t   allocation_bytes;
    size_t   worker_bytes;      // Aligned per-worker external scratch bytes required by this site.
    void *   workspace_base;    // Aligned shared workspace base (nullptr until bound or unused).
    size_t   workspace_stride;  // Uniform aligned stride across workers in the shared workspace.
    uint32_t workers;           // Prepared worker capacity (0 = unspecified / no external pool).
};

static_assert(std::is_standard_layout_v<SiteHeader>);
static_assert(std::is_trivially_copyable_v<SiteHeader>);

// Each site slot owns its metadata block only and borrows its per-worker slice
// from the runtime's shared workspace bound via BindContribOperatorWorkspace.
template <typename Context> struct Site {
    SiteHeader header;
    Context    context;
};

template <typename Context>
int32_t Prepare(SpineCompilerRuntimeContext * runtime, int64_t ordinal, const Context & context, size_t bytes) {
    static_assert(std::is_standard_layout_v<Site<Context>>);
    static_assert(std::is_trivially_copyable_v<Site<Context>>);
    static_assert(offsetof(Site<Context>, header) == 0);
    static_assert(sizeof(Site<Context>) <= kLimit);
    if (!ValidSiteSlot(runtime, ordinal)) {
        return -1;
    }
    size_t stride = 0;
    if (!Align(bytes, &stride)) {
        return -1;
    }
    const uint32_t workers = runtime->num_threads;
    if (workers && stride && stride > (kLimit - (kAlignment - 1)) / workers) {
        return -1;
    }

    constexpr size_t required = sizeof(Site<Context>);
    auto **          slot     = &runtime->contrib_operator_ctx[ordinal];
    auto *           previous = static_cast<Site<Context> *>(*slot);
    if (previous && previous->header.magic != kSiteHeaderMagic) {
        return -1;
    }
    auto * candidate = previous;
    if (!candidate || candidate->header.allocation_bytes < required) {
        candidate = static_cast<Site<Context> *>(runtime->alloc_fn(runtime->executor_handle, required, 0));
        if (!candidate) {
            return -2;
        }
    }
    const size_t extent = candidate == previous ? previous->header.allocation_bytes : required;
    candidate->header   = { kSiteHeaderMagic, extent, stride, nullptr, 0, workers };
    candidate->context  = context;
    *slot               = candidate;
    if (previous && previous != candidate) {
        runtime->free_fn(runtime->executor_handle, previous, 0);
    }
    return 0;
}

template <typename Context> bool IsWorkspaceReady(const Site<Context> & site) noexcept {
    const auto & h = site.header;
    if (h.magic != kSiteHeaderMagic) {
        return false;
    }
    if (!h.workers || !h.worker_bytes) {
        return true;
    }
    return h.workspace_base && h.workspace_stride >= h.worker_bytes &&
           AlignPadding(reinterpret_cast<uintptr_t>(h.workspace_base)) == 0 && AlignPadding(h.workspace_stride) == 0;
}

template <typename Context>
const char * ValidateSiteForward(const spert::Context * worker,
                                 const void *           operator_ctx,
                                 const Site<Context> ** site_out,
                                 int64_t *              worker_id_out  = nullptr,
                                 int64_t *              worker_num_out = nullptr) {
    if (!worker || !operator_ctx || worker->grid_dim(1) != 1 || worker->grid_dim(2) != 1) {
        return "a prepared context and one-dimensional worker grid are required";
    }
    const auto & site = *static_cast<const Site<Context> *>(operator_ctx);
    if (!IsWorkspaceReady(site)) {
        return "shared workspace is not bound";
    }
    const auto workers = worker->grid_dim(0);
    const auto id      = worker->program_id(0);
    if (workers == 0 || id >= workers || (site.header.workers && uint64_t(workers) > site.header.workers)) {
        return "worker grid exceeds prepared capacity";
    }
    *site_out = &site;
    if (worker_id_out) {
        *worker_id_out = static_cast<int64_t>(id);
    }
    if (worker_num_out) {
        *worker_num_out = static_cast<int64_t>(workers);
    }
    return nullptr;
}

template <typename Context> spert::SharedBufferView Worker(const Site<Context> & site, int64_t id) noexcept {
    const auto & h = site.header;
    if (!h.workers || !h.worker_bytes || !h.workspace_base) {
        return {};
    }
    return { static_cast<uint8_t *>(h.workspace_base) + size_t(id) * h.workspace_stride, h.worker_bytes };
}
}  // namespace mlir::speir::speoperator::workspace_detail
