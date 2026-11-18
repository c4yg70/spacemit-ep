// SPDX-FileCopyrightText: Copyright 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "epc_runtime/spine_run_allocator.h"

#include <cstddef>
#include <limits>
#include <utility>

#include "core/spine_exception.h"
#include "spacemit_epc_runtime.h"

namespace spacemit::epc {

SpineRunAllocator::~SpineRunAllocator() {
    ReleaseAllManaged();
    ReleaseAllPlain();
}

void * SpineRunAllocator::AllocateManaged(int64_t id, int64_t size, int64_t type) {
    if (id < 0 || size <= 0) {
        SPINE_THROW_EX("invalid managed allocation: id {} size {}", id, size);
    }
    std::lock_guard<std::mutex> lock(mutex_);

    auto existing = managed_.find(id);
    if (existing != managed_.end()) {
        if (existing->second.size == size && existing->second.type == type) {
            return existing->second.data;
        }
        ::spacemit::core::Free(existing->second.data, existing->second.type);
        managed_bytes_ -= static_cast<size_t>(existing->second.size);
        managed_.erase(existing);
    }

    void * block = ::spacemit::core::Alloc(size, type);
    if (block == nullptr) {
        return nullptr;
    }
    try {
        managed_.emplace(id, ManagedBlock{ block, size, type });
    } catch (...) {
        // The ledger is what makes the block reachable again; without an entry
        // there is nothing that would ever free it, so release it now rather
        // than leak it out of a noexcept hook.
        ::spacemit::core::Free(block, type);
        return nullptr;
    }
    managed_bytes_ += static_cast<size_t>(size);
    return block;
}

void SpineRunAllocator::ReleaseAllManaged() {
    std::unordered_map<int64_t, ManagedBlock> blocks;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        blocks.swap(managed_);
        managed_bytes_ = 0;
    }
    for (const auto & [id, block] : blocks) {
        (void) id;
        ::spacemit::core::Free(block.data, block.type);
    }
}

void * SpineRunAllocator::AllocatePlain(int64_t size, int64_t type) {
    if (size <= 0) {
        return nullptr;
    }
    void * block = ::spacemit::core::Alloc(size, type);
    if (block == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    try {
        plain_.push_back(PlainBlock{ block, type });
    } catch (...) {
        ::spacemit::core::Free(block, type);
        return nullptr;
    }
    plain_bytes_ += static_cast<size_t>(size);
    return block;
}

void SpineRunAllocator::ReleasePlain(void * buffer, int64_t type) {
    if (buffer == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = plain_.begin(); it != plain_.end(); ++it) {
        if (it->data != buffer) {
            continue;
        }
        const int64_t recorded_type = it->type;
        plain_.erase(it);
        // Released under the lock: the ledger must not reference a block that a
        // concurrent teardown could free twice.
        ::spacemit::core::Free(buffer, recorded_type);
        (void) type;
        return;
    }
    // A pointer this allocator never handed out. Freeing it would corrupt a pool
    // someone else owns, so it is reported instead -- a silently ignored double
    // release is how a use-after-free hides.
    SPINE_THROW_EX("plain release of a pointer this run context does not own");
}

void SpineRunAllocator::ReleaseAllPlain() {
    std::vector<PlainBlock> blocks;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        blocks.swap(plain_);
        plain_bytes_ = 0;
    }
    for (const auto & block : blocks) {
        ::spacemit::core::Free(block.data, block.type);
    }
}

size_t SpineRunAllocator::ManagedBytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return managed_bytes_;
}

size_t SpineRunAllocator::PlainBytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return plain_bytes_;
}

size_t SpineRunAllocator::ManagedBlockCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return managed_.size();
}

size_t SpineRunAllocator::PlainBlockCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return plain_.size();
}

}  // namespace spacemit::epc
