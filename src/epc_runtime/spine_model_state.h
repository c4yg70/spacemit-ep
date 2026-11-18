// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// The state a loaded model owns, and the process-level facts a run has to
// respect. Everything here is read-only once Load returns, which is what makes
// one model shareable across threads.

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include <spert.hpp>

#include "epc_runtime/spine_epc_manifest.h"
#include "spacemit_epc_runtime.h"

namespace spacemit::epc::detail {

using spacemit::core::SpineMemref;

// The three generated entry points the runtime drives. Init is deliberately
// absent: the bundle carries prepacked weights, so the entry point that would
// pack them is never called.
struct SpineRuntimeSymbols {
    uint32_t (*abi_version)()                                                          = nullptr;
    int32_t (*forward_prepare)(void *)                                                 = nullptr;
    int32_t (*forward)(void *, const void * const *, int64_t, void * const *, int64_t) = nullptr;
};

// Whether this process has a real SpacemiT SoC under it. This is the same probe
// spert's own backend selection uses to choose between the SpacemiT platform
// backend and the generic simulation backend, so it answers exactly the question
// the concurrency decision turns on.
bool SpacemitSocPresent();

// The arbiter mode in force *now*. Read per run rather than cached at load:
// SPERT_ARBITER is read from the environment at each authorization, so a value
// cached at load time could describe a process that no longer exists.
bool ArbiterForbidsConcurrency(std::string * reason);

// Runs in flight across every model in this process.
//
// It is deliberately process-wide rather than per-model. Two models loaded from
// the same bundle are two objects but one spert runtime with one set of worker
// scratch buffers, so a per-model counter would let both proceed and both
// believe they were alone. This is the serialization backstop for an
// environment where exclusive grants cannot be assumed.
std::atomic<int> & ProcessInFlightRuns();

struct SpineModelState {
    std::string       bundle_dir;
    SpineEpcManifest  manifest;
    SpineModelOptions options;

    spert::BackendHandle backend;
    void *               core_handle{ nullptr };
    void *               dso_handle{ nullptr };

    const unsigned char * weights_base{ nullptr };
    size_t                weights_bytes{ 0 };
    void *                weights_mapping{ nullptr };
    size_t                weights_mapping_bytes{ 0 };
    bool                  weights_digest_verified{ false };

    // Borrowed, read-only, shared by every run context. Entry i is the address
    // of constant i, exactly the table the skipped Init would have published.
    std::vector<void *> constant_buffer;

    SpineRuntimeSymbols symbols;

    bool        concurrency_supported{ false };
    std::string concurrency_reason;

    // Run contexts are numbered per model so that concurrent dump directories do
    // not collide.
    std::atomic<int64_t> next_context_ordinal{ 0 };

    ~SpineModelState();

    SpineModelState()                                    = default;
    SpineModelState(const SpineModelState &)             = delete;
    SpineModelState & operator=(const SpineModelState &) = delete;
};

}  // namespace spacemit::epc::detail
