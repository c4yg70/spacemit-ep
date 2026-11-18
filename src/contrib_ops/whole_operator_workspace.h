// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "core/memory.h"
#include "spert.hpp"
#include "spine_compiler_runtime_context.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace mlir::speir::speoperator::workspace_detail {
constexpr size_t kAlignment = ::spacemit::core::kSpineMemoryAlignment;
constexpr size_t kLimit =
    std::min<uint64_t>(std::numeric_limits<ptrdiff_t>::max(), std::numeric_limits<int64_t>::max());

inline bool Align(size_t bytes, size_t * result) {
    const size_t padding = (kAlignment - bytes % kAlignment) % kAlignment;
    if (bytes > kLimit || padding > kLimit - bytes) {
        return false;
    }
    *result = bytes + padding;
    return true;
}

// The final slot owns exactly one raw block. Scratch is addressed by offsets,
// and a successful serialized Prepare may replace that block transactionally.
template <typename Context> struct Site {
    Context  context;
    size_t   allocation_bytes, scratch_offset, worker_bytes;
    uint32_t workers;
};

template <typename Context>
int32_t Prepare(SpineCompilerRuntimeContext * runtime, int64_t ordinal, const Context & context, size_t bytes) {
    static_assert(std::is_trivially_copyable_v<Site<Context>>);
    if (!runtime || !runtime->contrib_operator_ctx || !runtime->alloc_fn || !runtime->free_fn || ordinal < 0 ||
        ordinal >= runtime->contrib_operator_ctx_count) {
        return -1;
    }
    size_t stride = 0;
    if (!Align(bytes, &stride)) {
        return -1;
    }
    const size_t   header  = sizeof(Site<Context>) + kAlignment - 1;
    const uint32_t workers = runtime->num_threads;
    if (header > kLimit || (workers && stride > (kLimit - header) / workers)) {
        return -1;
    }
    const size_t required  = header + size_t(workers) * stride;
    auto **      slot      = &runtime->contrib_operator_ctx[ordinal];
    auto *       previous  = static_cast<Site<Context> *>(*slot);
    auto *       candidate = previous;
    if (!candidate || candidate->allocation_bytes < required) {
        candidate = static_cast<Site<Context> *>(runtime->alloc_fn(runtime->executor_handle, required, 0));
        if (!candidate) {
            return -2;
        }
    }
    const auto   start   = reinterpret_cast<uintptr_t>(candidate) + sizeof(Site<Context>);
    const size_t padding = (kAlignment - start % kAlignment) % kAlignment;
    const size_t extent  = candidate == previous ? previous->allocation_bytes : required;
    *candidate           = { context, extent, sizeof(Site<Context>) + padding, stride, workers };
    *slot                = candidate;
    if (previous && previous != candidate) {
        runtime->free_fn(runtime->executor_handle, previous, 0);
    }
    return 0;
}

template <typename Context> spert::SharedBufferView Worker(const Site<Context> & site, int64_t id) {
    if (!site.workers || !site.worker_bytes) {
        return {};
    }
    return { const_cast<uint8_t *>(reinterpret_cast<const uint8_t *>(&site)) + site.scratch_offset +
                 size_t(id) * site.worker_bytes,
             site.worker_bytes };
}
}  // namespace mlir::speir::speoperator::workspace_detail
