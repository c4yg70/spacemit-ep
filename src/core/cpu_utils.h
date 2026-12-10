// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spert_arch_info.h"
#include <string_view>
#include <thread>
#include <vector>

#define SPINE_CACHE_LINE  64
#define SPINE_CACHE_ALIGN __attribute__((aligned(SPINE_CACHE_LINE)))

// Helpers for polling loops
#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
static inline void spine_thread_cpu_relax(void) {
    __asm__ volatile("yield" ::: "memory");
}
#elif defined(__riscv)
static inline void spine_thread_cpu_relax(void) {
    __asm__ volatile("pause " ::: "memory");
}
#else
static inline void spine_thread_cpu_relax(void) {
    std::this_thread::yield();
}
#endif

typedef uint64_t SpineCoreMaskType;

namespace spacemit::core {
// Shared by provider option parsing and compiler target selection.
struct SpineCoreTarget {
    std::string_view name;
    SpineCoreArchID  arch;
};

inline constexpr SpineCoreTarget kSpineCoreTargets[] = {
    { "spacemit-k1",      SpineCoreArchID::CoreArchA60  },
    { "spacemit-k3",      SpineCoreArchID::CoreArchA100 },
    { "spacemit-k3-x100", SpineCoreArchID::CoreArchX100 },
};

inline const char * SpineCoreArchName(SpineCoreArchID arch) {
    for (const auto & target : kSpineCoreTargets) {
        if (target.arch == arch) {
            return target.name.data();
        }
    }
    return nullptr;
}
}  // namespace spacemit::core
