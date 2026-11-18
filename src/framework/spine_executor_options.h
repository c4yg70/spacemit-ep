// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "core/cpu_utils.h"
#include "core/profiling.h"
#include "spert.hpp"
#include "utils/utils.h"

namespace spacemit::framework {
struct SpineExecutorOptions {
    using AllocatorHandle = void *;
    using AllocateFunc    = void * (*) (AllocatorHandle, size_t);
    using DestroyFunc     = void (*)(AllocatorHandle, void *);
    AllocateFunc         allocate{ nullptr };
    DestroyFunc          release{ nullptr };
    AllocatorHandle      allocator{ nullptr };
    spert::BackendHandle backend_handle{ spert::default_backend() };
    SpineArchInfoDef     core_arch_info{ .value = 0 };
    uint64_t             model_hash{ 0 };
    int64_t              num_threads{ 1 };
    core::SpineProfile * profile{ nullptr };
    ptrdiff_t            profile_thread_offset{ 0 };
    std::string          dump_tensors_prefix;
    bool                 enable_graph_dump{ false };
};
}  // namespace spacemit::framework
