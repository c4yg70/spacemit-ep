// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// Everything one execution context owns. Private to the runtime: the public
// handle is SpineRunContext, and its state is reachable only from the two
// translation units that implement it.

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "core/profiling.h"
#include "epc_runtime/spine_model_state.h"
#include "epc_runtime/spine_run_allocator.h"
#include "spacemit_epc.h"
#include "spacemit_epc_core.h"

namespace spacemit::epc::detail {

struct SpineRunContextState {
    std::shared_ptr<SpineModelState> model;
    SpineRunOptions                  options;

    // The four ABI hooks and the teardown path all reach their ledgers through
    // this object, which is also what the context publishes as executor_handle.
    SpineRunAllocator allocator;

    mlir::speir::SpineCompilerRuntimeContext ctx{};

    // The ABI's runtime context is written by the host before every launch, so
    // two Runs on one context would race on it. That is a caller error and is
    // reported, not serialized.
    std::atomic<bool> in_use{ false };

    std::string          dump_dir;
    std::atomic<int64_t> dump_sequence{ 0 };

    std::unique_ptr<spacemit::core::SpineProfile> spine_profile;
    std::vector<spacemit::core::SpineTimePoint>   group_profile_starts;
    std::atomic<bool>                             profile_error{ false };

    size_t arena_bytes{ 0 };

    ~SpineRunContextState();
};

}  // namespace spacemit::epc::detail
