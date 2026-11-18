// SPDX-FileCopyrightText: Copyright 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "epc_runtime/spine_model_state.h"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include <dlfcn.h>
#include <sys/mman.h>

#include "core/memory.h"
#include "spine_arch_info.h"

namespace spacemit::epc::detail {
namespace {

std::atomic<int> g_process_in_flight_runs{ 0 };

// The arbiter mode is an environment string with three spellings spert
// understands; anything that is not "try" or "off" means strict, which is the
// default and the only mode in which a grant carries a cross-process lease.
bool ArbiterForbidsExclusiveGrants(std::string * reason) {
    const char * mode = std::getenv("SPERT_ARBITER");
    if (mode == nullptr || mode[0] == '\0') {
        return false;
    }
    if (std::strcmp(mode, "off") == 0) {
        if (reason != nullptr) {
            *reason = "SPERT_ARBITER=off: grants are trust-kernel and carry no lease";
        }
        return true;
    }
    if (std::strcmp(mode, "try") == 0) {
        if (reason != nullptr) {
            *reason = "SPERT_ARBITER=try: the lease is skipped when /dev/shm is unavailable";
        }
        return true;
    }
    return false;
}

}  // namespace

bool SpacemitSocPresent() {
    std::vector<SpineCoreInfo> cores;
    try {
        if (!SpineCoreInfo::GetSpineCoreInfo(cores)) {
            return false;
        }
    } catch (...) {
        return false;
    }
    return !cores.empty();
}

bool ArbiterForbidsConcurrency(std::string * reason) {
    return ArbiterForbidsExclusiveGrants(reason);
}

std::atomic<int> & ProcessInFlightRuns() {
    return g_process_in_flight_runs;
}

SpineModelState::~SpineModelState() {
    constant_buffer.clear();

    if (weights_base != nullptr) {
        if (weights_mapping != nullptr) {
            ::munmap(weights_mapping, weights_mapping_bytes);
        } else {
            ::spacemit::core::Free(const_cast<unsigned char *>(weights_base), 0);
        }
        weights_base  = nullptr;
        weights_bytes = 0;
    }

    // The DSO goes before the core library it depends on, and both go last: the
    // run contexts that hold function pointers into them are destroyed first
    // because they hold a shared_ptr to this state.
    if (dso_handle != nullptr) {
        ::dlclose(dso_handle);
        dso_handle = nullptr;
    }
    if (core_handle != nullptr) {
        ::dlclose(core_handle);
        core_handle = nullptr;
    }
}

}  // namespace spacemit::epc::detail
