// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "core/core.h"

#include <cstdint>
#include <cstdlib>
#include <memory>

namespace spacemit::core {
namespace {
static uint8_t * AllocAlignedThreadBuffer(size_t size) {
    void * ptr = nullptr;
    int    err = posix_memalign(&ptr, SPINE_CACHE_LINE, size);
    if (err != 0) {
        return nullptr;
    }
    return reinterpret_cast<uint8_t *>(ptr);
}

}  // namespace

thread_local size_t                                    ThreadedBufSize = 0;
thread_local std::unique_ptr<uint8_t, decltype(&free)> ThreadedBufHolder(nullptr, &free);

void SpineThreadedBufAlloc(size_t size) {
    if (size > ThreadedBufSize) {
        ThreadedBufHolder.reset(AllocAlignedThreadBuffer(size));
        ThreadedBufSize = size;
    }
}

void * SpineThreadedBufGet() {
    return ThreadedBufHolder.get();
}

}  // namespace spacemit::core
