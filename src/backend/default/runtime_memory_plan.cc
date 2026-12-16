// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/runtime_memory_plan.h"
#include "backend/default/tensor_layout.h"
#include "core/core.h"

namespace spacemit::operator_impl {
bool RuntimeMemoryPlan::Overlaps(const void * base, size_t bytes) const {
    for (const auto & block : blocks_) {
        if (LayoutsOverlap(base, bytes, block.storage.get(), block.capacity)) {
            return true;
        }
    }
    return false;
}

RuntimeMemoryPlan::Placement RuntimeMemoryPlan::Build(const std::vector<Allocation> & allocations) {
    constexpr size_t group_bytes = 8 * 1024 * 1024;
    constexpr size_t alignment   = SPINE_CACHE_LINE;

    struct Range {
        size_t offset, size;
    };

    struct Arena {
        size_t             high{ 0 };
        bool               large{ false };
        std::vector<Range> free;
    };

    struct LiveRange {
        size_t arena, offset, bytes, end;
    };

    Placement placement;
    placement.slots_.resize(allocations.size());
    std::vector<Arena>     arenas;
    std::vector<LiveRange> active;
    std::vector<size_t>    order(allocations.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return allocations[a].begin < allocations[b].begin; });
    for (auto index : order) {
        const auto & allocation = allocations[index];
        SPINE_EXPECT(allocation.begin < allocation.end, "invalid runtime allocation lifetime");
        SPINE_EXPECT(allocation.bytes <= static_cast<size_t>(INT64_MAX) - alignment + 1,
                     "runtime allocation size overflow");
        auto & slot = placement.slots_[index];
        slot        = { 0, 0, allocation.bytes, allocation.begin, allocation.end };
        if (!allocation.bytes) {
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
        slot.arena  = selected;
        slot.offset = offset;
        active.push_back({ selected, offset, arenas[selected].large ? arenas[selected].high : bytes, allocation.end });
    }
    placement.block_bytes_.reserve(arenas.size());
    for (const auto & arena : arenas) {
        SPINE_EXPECT(placement.bytes_ <= static_cast<size_t>(INT64_MAX) - arena.high, "runtime arena size overflow");
        placement.bytes_ += arena.high;
        placement.block_bytes_.push_back(arena.high);
    }
    return placement;
}

void RuntimeMemoryPlan::Apply(const std::vector<Allocation> & allocations, const Placement & placement) {
    // Check before changing any block. A different lifetime can invalidate
    // reuse even when its owner needs exactly the same number of bytes.
    SPINE_EXPECT(allocations.size() == placement.slots_.size(), "runtime placement allocation count changed");
    for (size_t i = 0; i < allocations.size(); ++i) {
        const auto & allocation = allocations[i];
        const auto & slot       = placement.slots_[i];
        SPINE_EXPECT(allocation.view && allocation.bytes == slot.bytes && allocation.begin == slot.begin &&
                         allocation.end == slot.end,
                     "runtime placement allocation mismatch");
    }

    blocks_.resize(placement.block_bytes_.size());
    for (size_t i = 0; i < blocks_.size(); ++i) {
        const auto bytes = placement.block_bytes_[i];
        if (blocks_[i].capacity < bytes) {
            auto * storage = spert::Alloc(bytes);
            SPINE_EXPECT(storage, "runtime arena allocation failed");
            blocks_[i].storage.reset(storage);
            blocks_[i].capacity = bytes;
        }
    }
    used_bytes_ = placement.block_bytes_;
    bytes_      = placement.bytes_;
    // A previous activation may have grown or released a block. Resolve
    // every address again, including empty owners in a reused descriptor.
    for (size_t i = 0; i < allocations.size(); ++i) {
        const auto & slot = placement.slots_[i];
        allocations[i].view->data =
            slot.bytes ? static_cast<uint8_t *>(blocks_[slot.arena].storage.get()) + slot.offset : nullptr;
    }
}

void RuntimeMemoryPlan::Plan(const std::vector<Allocation> & allocations) {
    Apply(allocations, Build(allocations));
}
}  // namespace spacemit::operator_impl
