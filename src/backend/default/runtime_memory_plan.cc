// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/runtime_memory_plan.h"
#include "backend/default/tensor_layout.h"

namespace spacemit::operator_impl {
bool RuntimeMemoryPlan::Overlaps(const void * base, size_t bytes) const {
    for (const auto & block : blocks_) {
        if (LayoutsOverlap(base, bytes, block.storage.get(), block.capacity)) {
            return true;
        }
    }
    return false;
}

void RuntimeMemoryPlan::Plan(const std::vector<Allocation> & allocations) {
    constexpr size_t group_bytes = 8 * 1024 * 1024;
    constexpr size_t alignment   = core::kSpineMemoryAlignment;

    struct Range {
        size_t offset, size;
    };

    struct Arena {
        size_t             high{ 0 };
        bool               large{ false };
        std::vector<Range> free;
    };

    struct Slot {
        size_t index, arena, offset, bytes, end;
    };

    std::vector<Arena>  arenas;
    std::vector<Slot>   slots, active;
    std::vector<size_t> order(allocations.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return allocations[a].begin < allocations[b].begin; });
    for (auto index : order) {
        const auto & allocation = allocations[index];
        SPINE_EXPECT(allocation.view && allocation.begin < allocation.end, "invalid runtime allocation lifetime");
        SPINE_EXPECT(allocation.bytes <= static_cast<size_t>(INT64_MAX) - alignment + 1,
                     "runtime allocation size overflow");
        if (!allocation.bytes) {
            allocation.view->base = nullptr;
            continue;
        }
        const auto bytes = (allocation.bytes + alignment - 1) / alignment * alignment;
        for (auto it = active.begin(); it != active.end();) {
            if (it->end > allocation.begin) {
                ++it;
                continue;
            }
            auto & free = arenas[it->arena].free;
            free.push_back({ it->offset, it->bytes });
            std::sort(free.begin(), free.end(), [](const Range & a, const Range & b) { return a.offset < b.offset; });
            for (size_t i = 1; i < free.size();) {
                if (free[i - 1].offset + free[i - 1].size == free[i].offset) {
                    free[i - 1].size += free[i].size;
                    free.erase(free.begin() + i);
                } else {
                    ++i;
                }
            }
            it = active.erase(it);
        }
        size_t selected = arenas.size(), offset = 0;
        // Deterministic first fit, first across reusable holes and then tails.
        for (size_t i = 0; i < arenas.size() && selected == arenas.size(); ++i) {
            auto & arena = arenas[i];
            if (arena.large != (bytes > group_bytes)) {
                continue;
            }
            for (auto it = arena.free.begin(); it != arena.free.end(); ++it) {
                if (it->size < bytes) {
                    continue;
                }
                selected = i;
                offset   = it->offset;
                if (arena.large) {
                    // Oversized blocks remain dedicated whole allocations.
                    arena.free.erase(it);
                } else {
                    it->offset += bytes;
                    it->size -= bytes;
                    if (!it->size) {
                        arena.free.erase(it);
                    }
                }
                break;
            }
        }
        if (selected == arenas.size() && bytes <= group_bytes) {
            for (size_t i = 0; i < arenas.size(); ++i) {
                if (!arenas[i].large && arenas[i].high <= group_bytes - bytes) {
                    selected = i;
                    offset   = arenas[i].high;
                    arenas[i].high += bytes;
                    break;
                }
            }
        }
        if (selected == arenas.size()) {
            arenas.push_back({ bytes, bytes > group_bytes, {} });
        }
        Slot slot{ index, selected, offset, arenas[selected].large ? arenas[selected].high : bytes, allocation.end };
        slots.push_back(slot);
        active.push_back(slot);
    }
    used_bytes_.clear();
    bytes_ = 0;
    blocks_.resize(arenas.size());
    for (size_t i = 0; i < arenas.size(); ++i) {
        const auto bytes = arenas[i].high;
        SPINE_EXPECT(bytes_ <= static_cast<size_t>(INT64_MAX) - bytes, "runtime arena size overflow");
        bytes_ += bytes;
        used_bytes_.push_back(bytes);
        if (blocks_[i].capacity < bytes) {
            auto * storage = core::SpineMemoryAlloc(bytes);
            SPINE_EXPECT(storage, "runtime arena allocation failed");
            blocks_[i].storage.reset(storage);
            blocks_[i].capacity = bytes;
        }
    }
    for (const auto & slot : slots) {
        allocations[slot.index].view->base = static_cast<uint8_t *>(blocks_[slot.arena].storage.get()) + slot.offset;
    }
}
}  // namespace spacemit::operator_impl
