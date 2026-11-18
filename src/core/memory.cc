// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "core/memory.h"

#include "core/cpu_utils.h"
#include "core/spine_exception.h"
#include "mimalloc.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <mutex>

#ifdef _WIN32
#include <Windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace spacemit::core {
namespace {
static constexpr size_t defaultAlignment = kSpineMemoryAlignment;
// The pool's promise and the kernels' assumption are two statements of the same
// thing; this is where they are tied together, at compile time.
static_assert(kSpineMemoryAlignment >= SPINE_CACHE_LINE,
              "the pool must at least satisfy the cache-line alignment the kernels assume");
static constexpr size_t defaultMMZAlignment = 256;

static constexpr size_t alignTo(size_t x, size_t y) {
    return (x + y - 1) / y * y;
}

static uint8_t * AllocAlignedThreadBuffer(size_t size) {
    void * ptr = nullptr;
    int    err = posix_memalign(&ptr, kSpineMemoryAlignment, size);
    if (err != 0) {
        return nullptr;
    }
    return reinterpret_cast<uint8_t *>(ptr);
}

struct MemoryChunk {
    static constexpr uint64_t magicCheckNum = SPINE_MEMORY_CHECK_MAGIC_NUMBER;
    // `canary` should be set as a magic value to check the existence of
    // overflow
    uint64_t                  canary;
    // the size of the MemoryChunk allocated, incluing this `MemoryChunk`
    size_t                    size;
    // type of the memory
    SpineMemoryType           type = SpineMemoryType::Default;
    // next MemoryChunk
    MemoryChunk *             prev = nullptr;
    MemoryChunk *             next = nullptr;
    // the memory for the user
    char                      buffer[0];
};
}  // namespace

std::atomic<int64_t> alloc_failure_countdown{ -1 };

bool ConsumeInjectedAllocationFailure() {
    auto remaining = alloc_failure_countdown.load(std::memory_order_relaxed);
    while (remaining >= 0) {
        if (alloc_failure_countdown.compare_exchange_weak(remaining, remaining - 1, std::memory_order_relaxed)) {
            // `remaining` is how many attempts were still allowed through, so the
            // one that arrives on zero is the one that fails.
            return remaining == 0;
        }
    }
    return false;
}

static bool checkMemoryChunkList(MemoryChunk * chunk) {
    while (chunk) {
        MemoryChunk * prev = chunk->prev;
        if (chunk->canary != MemoryChunk::magicCheckNum) {
            return false;
        }
        chunk = prev;
    }
    return true;
}

// The pool keeps one intrusive doubly-linked list of live chunks. alloc/dealloc
// are the ONLY writers of that list, and both publish a fully initialized chunk:
// a chunk is linked in only after its header is filled, so a concurrent
// SpineMemoryCheck() can never read a torn header.
template <typename DerivedT> struct SpineMemoryPoolBase {
    ~SpineMemoryPoolBase() {
        auto * cur_buffer = buffer;
        while (cur_buffer) {
            auto * pre_buffer = cur_buffer->prev;
            static_cast<DerivedT *>(this)->deallocChunk(cur_buffer);
            cur_buffer = pre_buffer;
        }
    }

    // Returns nullptr on failure: an allocation request that cannot be satisfied
    // -- because the size overflows the header arithmetic or because the
    // underlying allocator is exhausted -- must reach the caller as a null
    // pointer. Crashing here (the pre-fix behaviour wrote through a null chunk)
    // is not an option: callers of this API are noexcept hooks inside generated
    // code.
    void * alloc(size_t sz) {
        if (ConsumeInjectedAllocationFailure()) {
            return nullptr;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        constexpr size_t            header_size = alignTo(sizeof(MemoryChunk), DerivedT::Alignment);
        // Overflow check by subtraction: `sz + header_size` could wrap, the
        // comparison below cannot.
        if (sz > std::numeric_limits<size_t>::max() - header_size) {
            return nullptr;
        }
        const size_t aligned_sz = alignTo(sz + header_size, static_cast<DerivedT *>(this)->Alignment);
        auto         chunk      = static_cast<DerivedT *>(this)->allocChunk(aligned_sz);
        if (chunk == nullptr) {
            return nullptr;
        }
        chunk->canary = MemoryChunk::magicCheckNum;
        chunk->size   = aligned_sz;
        chunk->type   = DerivedT::MemoryType;
        chunk->prev   = buffer;
        chunk->next   = nullptr;
        if (buffer) {
            buffer->next = chunk;
        }
        buffer = chunk;
        return reinterpret_cast<void *>(reinterpret_cast<intptr_t>(chunk) + header_size);
    }

    void dealloc(void * ptr) {
        if (ptr == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        constexpr size_t            header_size = alignTo(sizeof(MemoryChunk), DerivedT::Alignment);
        auto * chunk = reinterpret_cast<MemoryChunk *>(reinterpret_cast<intptr_t>(ptr) - header_size);

        if (buffer == chunk) {
            buffer = chunk->prev;
        }
        if (chunk->prev) {
            chunk->prev->next = chunk->next;
        }
        if (chunk->next) {
            chunk->next->prev = chunk->prev;
        }
        static_cast<DerivedT *>(this)->deallocChunk(chunk);
    }

    MemoryChunk * buffer{ nullptr };
    std::mutex    mutex_;
};

struct SpineMemoryPool : SpineMemoryPoolBase<SpineMemoryPool> {
    using SpineMemoryPoolBase::SpineMemoryPoolBase;

    constexpr static size_t Alignment  = defaultAlignment;
    constexpr static auto   MemoryType = SpineMemoryType::Default;

    void deallocChunk(MemoryChunk * chunk) { mi_free(chunk); }

    MemoryChunk * allocChunk(size_t sz) {
        return reinterpret_cast<MemoryChunk *>(mi_malloc_aligned(sz, defaultAlignment));
    }
};

struct SpineMMZMemoryPool : SpineMemoryPoolBase<SpineMMZMemoryPool> {
    using SpineMemoryPoolBase::SpineMemoryPoolBase;

    constexpr static size_t Alignment  = defaultMMZAlignment;
    constexpr static auto   MemoryType = SpineMemoryType::MMZ;

    void deallocChunk(MemoryChunk * chunk) { mi_free(chunk); }

    // No throw: this is reached from a noexcept public entry point, so throwing
    // would turn a recoverable allocation failure into std::terminate.
    MemoryChunk * allocChunk(size_t sz) {
        return reinterpret_cast<MemoryChunk *>(mi_malloc_aligned(sz, defaultAlignment));
    }
};

SpineMemoryPool    mainMemoryPool_;
SpineMMZMemoryPool mmzMemoryPool_;

// API
void * SpineMemoryAlloc(size_t sz) noexcept {
    return mainMemoryPool_.alloc(sz);
}

void SpineMemoryFree(void * p) noexcept {
    mainMemoryPool_.dealloc(p);
}

bool SpineMemoryCheck() {
    return checkMemoryChunkList(mainMemoryPool_.buffer) && checkMemoryChunkList(mmzMemoryPool_.buffer);
}

void * SpineMMZMemoryAlloc(size_t sz) noexcept {
    return mmzMemoryPool_.alloc(sz);
}

void SpineMMZMemoryFree(void * p) noexcept {
    mmzMemoryPool_.dealloc(p);
}

void * Alloc(int64_t size_bytes, int64_t memory_type) noexcept {
    if (size_bytes <= 0) {
        return nullptr;
    }
    switch (static_cast<SpineMemoryType>(memory_type)) {
        case SpineMemoryType::Default:
            return SpineMemoryAlloc(static_cast<size_t>(size_bytes));
        case SpineMemoryType::MMZ:
            return SpineMMZMemoryAlloc(static_cast<size_t>(size_bytes));
    }
    return nullptr;
}

void SetAllocFailureCountdownForTesting(int64_t attempts) {
    alloc_failure_countdown.store(attempts, std::memory_order_relaxed);
}

void Free(void * buffer, int64_t memory_type) noexcept {
    if (buffer == nullptr) {
        return;
    }
    switch (static_cast<SpineMemoryType>(memory_type)) {
        case SpineMemoryType::Default:
            SpineMemoryFree(buffer);
            return;
        case SpineMemoryType::MMZ:
            SpineMMZMemoryFree(buffer);
            return;
    }
}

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
