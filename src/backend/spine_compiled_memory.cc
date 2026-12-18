// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/spine_compiled_memory.h"
#include "core/core.h"
#include "core/spine_exception.h"
#include <limits>

namespace spacemit::backend {
SpineCompiledMemory::~SpineCompiledMemory() {
    while (!allocations_.empty()) {
        const auto allocation = *allocations_.begin();
        ReleaseData(allocation.first, allocation.second);
    }
}

void * SpineCompiledMemory::AllocateData(size_t size, spert::MemType type) {
    SPINE_EXPECT(size > 0, "compiled allocation must have positive size");
    void * data = spert::Alloc(size, static_cast<int64_t>(type));
    SPINE_EXPECT(data, "compiled allocation failed for {} bytes", size);
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        allocations_.emplace(data, type);
    } catch (...) {
        spert::Free(data);
        throw;
    }
    return data;
}

void SpineCompiledMemory::ReleaseData(void * data, spert::MemType type) {
    if (!data) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto                        found = allocations_.find(data);
        SPINE_EXPECT(found != allocations_.end() && found->second == type, "compiled free has no matching allocation");
        allocations_.erase(found);
    }
    spert::Free(data);
}

void * SpineCompiledMemory::AllocateDataWithId(int64_t id, int64_t size, int64_t type) {
    SPINE_EXPECT(id >= 0 && size > 0 && static_cast<uint64_t>(size) <= std::numeric_limits<size_t>::max(),
                 "invalid compiled buffer id or size");
    const auto memory_type = static_cast<spert::MemType>(type);
    const auto cached      = buffers_.find(id);
    if (cached != buffers_.end() && cached->second.size == size && cached->second.type == memory_type) {
        return cached->second.data;
    }
    auto * replacement = AllocateData(static_cast<size_t>(size), memory_type);
    Buffer previous{};
    void * result = nullptr;
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        auto                        found = buffers_.find(id);
        if (found != buffers_.end() && found->second.size == size && found->second.type == memory_type) {
            result = found->second.data;
        } else {
            if (found != buffers_.end()) {
                previous = found->second;
            }
            buffers_.insert_or_assign(id, Buffer{ replacement, size, memory_type });
            result = replacement;
        }
    } catch (...) {
        ReleaseData(replacement, memory_type);
        throw;
    }
    if (result != replacement) {
        ReleaseData(replacement, memory_type);
    }
    if (previous.data) {
        ReleaseData(previous.data, previous.type);
    }
    return result;
}
}  // namespace spacemit::backend
