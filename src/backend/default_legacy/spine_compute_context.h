// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "core/profiling.h"
#include "spert.hpp"

namespace spacemit::operators {
struct SpineComputeContext {
    ptrdiff_t                        tid{ 0 };
    ptrdiff_t                        tnum{ 1 };
    ptrdiff_t                        tid_offset{ 0 };
    void *                           workspace{ nullptr };
    ::spacemit::core::SpineProfile * spine_profile{ nullptr };
    spert::Context *                 spert_ctx{ nullptr };

    void * GetTCMBuffer(ptrdiff_t tid) { return spert_ctx->shared_buffer().data; }

    size_t GetSharedMemSize() const { return spert_ctx->shared_buffer().size; }

    void SetWorkspaceBuffer(void * ptr) { workspace = ptr; }

    void * GetWorkspaceBuffer() { return workspace; }

    ptrdiff_t GetTid(ptrdiff_t thread_idx) const { return tid_offset + thread_idx; }

    void LocalBarrier() { spert_ctx->sync(); }
};

}  // namespace spacemit::operators
