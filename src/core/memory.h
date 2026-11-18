// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#define USE_FILO_MEMORY_POOL 1

// Public allocation declarations live independently of EPC and compiler headers.
#include "spacemit_ep_core.h"

namespace spacemit::core {

// Written into every chunk header and verified by SpineMemoryCheck(), which
// walks the live chunk list of both pools. It is a corruption detector, NOT a
// leak or double-free detector: a chunk that was already unlinked is invisible
// to it.
constexpr uint64_t SPINE_MEMORY_CHECK_MAGIC_NUMBER = 0xc0ffeebeef0102ff;

void * SpineMemoryAlloc(size_t sz) noexcept;

void SpineMemoryFree(void * p) noexcept;

bool SpineMemoryCheck();

void * SpineMMZMemoryAlloc(size_t sz) noexcept;

void SpineMMZMemoryFree(void * p) noexcept;

void SpineThreadedBufAlloc(size_t size);

void * SpineThreadedBufGet();

// Test seam for the failure contract above. A non-negative countdown lets that
// many allocation attempts succeed, and the attempt after them returns nullptr
// exactly as a genuine exhaustion would; injection then switches itself off.
// Negative means "no injection". So 0 fails the very next attempt, which is the
// form every caller wants.
//
// It exists because "ask for an enormous block" is not a reproducible way to
// reach the failure path -- overcommit decides, and the machine may just die
// instead. The property under test is not the allocator's, it is the pool's:
// exhaustion must surface as nullptr rather than a crash or a std::terminate
// escaping a noexcept hook.
void SetAllocFailureCountdownForTesting(int64_t attempts);

}  // namespace spacemit::core
