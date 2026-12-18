// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/core.h"
#include "spert_arch_info.h"
#include <thread>
#include <vector>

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
