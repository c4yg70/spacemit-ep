// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/runtime_memory_plan.h"
#include "backend/default/tensor_layout.h"
#include "core/core.h"

#include <atomic>
#include <queue>
#include <utility>

namespace spacemit::operator_impl {
namespace {

constexpr size_t kAlignment                = SPINE_CACHE_LINE;
constexpr size_t kMaxArenaBytes            = static_cast<size_t>(INT64_MAX) - (kAlignment - 1);
constexpr size_t kMaxOfflinePartitionItems = 1024;

std::atomic<uint64_t> g_next_topology_id{ 1 };

size_t AlignUp(size_t bytes) {
    return bytes ? (bytes + kAlignment - 1) / kAlignment * kAlignment : 0;
}

struct FreeRange {
    size_t start;
    size_t end;
};

struct PlacedRect {
    uint32_t c_begin;
    uint32_t c_end;
    size_t   start;
    size_t   end;
};

// Iterative range-maximum segment tree over [0, n) using size_t indexing.
class RangeMaxTree {
  public:
    explicit RangeMaxTree(const std::vector<size_t> & values) : n_(values.size()) {
        SPINE_EXPECT(n_ <= tree_.max_size() / 2, "runtime memory segment tree size overflow");
        tree_.resize(2 * n_, 0);
        for (size_t i = 0; i < n_; ++i) {
            tree_[n_ + i] = values[i];
        }
        for (size_t i = n_; i-- > 1;) {
            tree_[i] = std::max(tree_[2 * i], tree_[2 * i + 1]);
        }
    }

    size_t Query(size_t l, size_t r) const {
        SPINE_EXPECT(l < r && r <= n_, "runtime memory range query out of bounds");
        size_t best = 0;
        for (l += n_, r += n_; l < r; l >>= 1, r >>= 1) {
            if (l & 1u) {
                best = std::max(best, tree_[l++]);
            }
            if (r & 1u) {
                best = std::max(best, tree_[--r]);
            }
        }
        return best;
    }

  private:
    size_t              n_{ 0 };
    std::vector<size_t> tree_;
};

// Unified sweep-line packer supporting forward Stable-Begin (c_begin asc) and
// reverse Reverse-End (c_end desc) with coalesced free ranges and tail contraction.
template <typename SlotVec>
bool TrySweepPlace(const SlotVec &               slots,
                   const std::vector<size_t> &   aligned,
                   const std::vector<uint32_t> & rest,
                   size_t                        base_offset,
                   bool                          reverse,
                   std::vector<size_t> &         trial_offsets,
                   size_t &                      trial_peak) {
    std::vector<uint32_t> order = rest;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (!reverse) {
            if (slots[a].c_begin != slots[b].c_begin) {
                return slots[a].c_begin < slots[b].c_begin;
            }
        } else {
            if (slots[a].c_end != slots[b].c_end) {
                return slots[a].c_end > slots[b].c_end;
            }
        }
        return a < b;
    });

    struct LiveEntry {
        uint32_t key;  // c_end for forward min-heap, c_begin for reverse max-heap
        size_t   start;
        size_t   end;
    };

    const auto heap_cmp = [reverse](const LiveEntry & lhs, const LiveEntry & rhs) {
        return reverse ? (lhs.key < rhs.key) : (lhs.key > rhs.key);
    };
    std::priority_queue<LiveEntry, std::vector<LiveEntry>, decltype(heap_cmp)> live(heap_cmp);
    std::vector<FreeRange>                                                     free_ranges;
    size_t                                                                     active_high = base_offset;
    trial_peak                                                                             = base_offset;

    const auto release_range = [&](size_t start, size_t end) {
        auto pos = std::lower_bound(free_ranges.begin(), free_ranges.end(), start,
                                    [](const FreeRange & r, size_t addr) { return r.start < addr; });
        pos      = free_ranges.insert(pos, { start, end });
        if (pos != free_ranges.begin()) {
            auto prev = std::prev(pos);
            if (prev->end == pos->start) {
                prev->end = pos->end;
                pos       = free_ranges.erase(pos);
                pos       = prev;
            }
        }
        auto next = std::next(pos);
        if (next != free_ranges.end() && pos->end == next->start) {
            pos->end = next->end;
            free_ranges.erase(next);
        }
        if (!free_ranges.empty() && free_ranges.back().end == active_high) {
            active_high = free_ranges.back().start;
            free_ranges.pop_back();
        }
    };

    for (uint32_t id : order) {
        const auto & slot = slots[id];
        while (!live.empty()) {
            const auto & top     = live.top();
            const bool   expired = reverse ? (top.key >= slot.c_end) : (top.key <= slot.c_begin);
            if (!expired) {
                break;
            }
            const size_t s = top.start, e = top.end;
            live.pop();
            release_range(s, e);
        }

        const size_t bytes     = aligned[id];
        size_t       chosen    = active_high;
        bool         from_hole = false;
        for (auto it = free_ranges.begin(); it != free_ranges.end(); ++it) {
            if (it->end - it->start >= bytes) {
                chosen    = it->start;
                from_hole = true;
                it->start += bytes;
                if (it->start == it->end) {
                    free_ranges.erase(it);
                }
                break;
            }
        }
        if (chosen > kMaxArenaBytes - bytes) {
            return false;
        }
        const size_t end = chosen + bytes;
        if (!from_hole) {
            active_high = end;
        }
        trial_offsets[id] = chosen;
        trial_peak        = std::max(trial_peak, end);
        live.push({ reverse ? slot.c_begin : slot.c_end, chosen, end });
    }
    return true;
}

template <typename SlotVec>
bool TryOfflinePlace(const SlotVec &               slots,
                     const std::vector<size_t> &   aligned,
                     const std::vector<uint32_t> & order,
                     size_t                        base_offset,
                     bool                          best_fit,
                     bool                          has_best,
                     size_t                        best_peak,
                     std::vector<PlacedRect> &     placed,
                     std::vector<FreeRange> &      forbidden,
                     std::vector<size_t> &         trial_offsets,
                     size_t &                      trial_peak) {
    placed.clear();
    trial_peak = base_offset;
    for (uint32_t id : order) {
        const auto & slot  = slots[id];
        const size_t bytes = aligned[id];
        forbidden.clear();
        for (const auto & r : placed) {
            if (r.c_begin < slot.c_end && slot.c_begin < r.c_end) {
                forbidden.push_back({ r.start, r.end });
            }
        }
        std::sort(forbidden.begin(), forbidden.end(),
                  [](const FreeRange & a, const FreeRange & b) { return a.start < b.start; });

        size_t cursor     = base_offset;
        size_t chosen     = 0;
        bool   found_hole = false;
        size_t best_gap   = SIZE_MAX;
        for (const auto & span : forbidden) {
            if (span.start > cursor) {
                const size_t gap = span.start - cursor;
                if (gap >= bytes) {
                    if (!best_fit) {
                        chosen     = cursor;
                        found_hole = true;
                        break;
                    }
                    if (!found_hole || gap < best_gap) {
                        chosen     = cursor;
                        best_gap   = gap;
                        found_hole = true;
                    }
                }
            }
            cursor = std::max(cursor, span.end);
        }
        if (!found_hole) {
            chosen = cursor;
        }
        if (chosen > kMaxArenaBytes - bytes) {
            return false;
        }
        const size_t end = chosen + bytes;
        trial_peak       = std::max(trial_peak, end);
        if (has_best && trial_peak >= best_peak) {
            return false;
        }
        trial_offsets[id] = chosen;
        placed.push_back({ slot.c_begin, slot.c_end, chosen, end });
    }
    return true;
}

}  // namespace

RuntimeMemoryPlan::RuntimeMemoryPlan(RuntimeMemoryPlan && other) noexcept :
    allocator_(other.allocator_),
    storage_(std::move(other.storage_)),
    capacity_(std::exchange(other.capacity_, 0)),
    bytes_(std::exchange(other.bytes_, 0)) {}

RuntimeMemoryPlan & RuntimeMemoryPlan::operator=(RuntimeMemoryPlan && other) noexcept {
    if (this != &other) {
        storage_.reset();
        allocator_ = other.allocator_;
        storage_   = std::move(other.storage_);
        capacity_  = std::exchange(other.capacity_, 0);
        bytes_     = std::exchange(other.bytes_, 0);
    }
    return *this;
}

bool RuntimeMemoryPlan::Overlaps(const void * base, size_t bytes) const {
    return LayoutsOverlap(base, bytes, storage_.get(), capacity_);
}

RuntimeMemoryPlan::Topology RuntimeMemoryPlan::Analyze(const std::vector<Lifetime> & owners,
                                                       const std::vector<Lifetime> & workspaces) {
    Topology topology;
    topology.id_          = g_next_topology_id.fetch_add(1, std::memory_order_relaxed);
    topology.owner_count_ = owners.size();

    SPINE_EXPECT(owners.size() <= SIZE_MAX - workspaces.size(), "runtime topology slot count overflow");
    const size_t total = owners.size() + workspaces.size();
    SPINE_EXPECT(total < static_cast<size_t>(UINT32_MAX) / 2, "runtime topology slot count exceeds index range");
    if (total == 0) {
        return topology;
    }

    topology.slots_.resize(total);
    std::vector<size_t> coords;
    coords.reserve(total * 2);
    for (size_t i = 0; i < owners.size(); ++i) {
        SPINE_EXPECT(owners[i].begin < owners[i].end, "invalid runtime allocation lifetime");
        topology.slots_[i] = { owners[i].begin, owners[i].end, 0, 0 };
        coords.push_back(owners[i].begin);
        coords.push_back(owners[i].end);
    }
    for (size_t i = 0; i < workspaces.size(); ++i) {
        SPINE_EXPECT(workspaces[i].begin < workspaces[i].end && workspaces[i].end - workspaces[i].begin == 1,
                     "invalid runtime workspace lifetime");
        const size_t idx     = owners.size() + i;
        topology.slots_[idx] = { workspaces[i].begin, workspaces[i].end, 0, 0 };
        coords.push_back(workspaces[i].begin);
        coords.push_back(workspaces[i].end);
    }

    std::sort(coords.begin(), coords.end());
    coords.erase(std::unique(coords.begin(), coords.end()), coords.end());
    const size_t num_coords = coords.size();
    const size_t num_segs   = num_coords - 1;

    std::vector<int64_t> active_diff(num_coords, 0);
    std::vector<int64_t> cut_diff(num_coords, 0);
    for (auto & slot : topology.slots_) {
        const auto l =
            static_cast<uint32_t>(std::lower_bound(coords.begin(), coords.end(), slot.raw_begin) - coords.begin());
        const auto r =
            static_cast<uint32_t>(std::lower_bound(coords.begin(), coords.end(), slot.raw_end) - coords.begin());
        slot.c_begin = l;
        slot.c_end   = r;
        active_diff[l] += 1;
        active_diff[r] -= 1;
        if (r > l + 1) {
            cut_diff[l + 1] += 1;
            cut_diff[r] -= 1;
        }
    }

    std::vector<int64_t> seg_to_part(num_segs, -1);
    int64_t              active_cur = 0;
    int64_t              cut_cur    = 0;
    bool                 in_part    = false;
    for (size_t t = 0; t < num_segs; ++t) {
        active_cur += active_diff[t];
        cut_cur += cut_diff[t];
        if (active_cur == 0) {
            in_part = false;
            continue;
        }
        if (!in_part || cut_cur == 0) {
            topology.partitions_.push_back({ static_cast<uint32_t>(t), static_cast<uint32_t>(t + 1), 0, 0 });
            in_part = true;
        } else {
            topology.partitions_.back().c_end = static_cast<uint32_t>(t + 1);
        }
        seg_to_part[t] = static_cast<int64_t>(topology.partitions_.size() - 1);
    }

    std::vector<uint32_t> counts(topology.partitions_.size(), 0);
    for (const auto & slot : topology.slots_) {
        ++counts[static_cast<size_t>(seg_to_part[slot.c_begin])];
    }
    uint32_t offset = 0;
    for (size_t p = 0; p < topology.partitions_.size(); ++p) {
        topology.partitions_[p].slot_begin = offset;
        offset += counts[p];
        topology.partitions_[p].slot_end = offset;
    }
    topology.partition_slots_.resize(total);
    std::vector<uint32_t> cursor(topology.partitions_.size());
    for (size_t p = 0; p < topology.partitions_.size(); ++p) {
        cursor[p] = topology.partitions_[p].slot_begin;
    }
    for (uint32_t id = 0; id < total; ++id) {
        const auto p                           = static_cast<size_t>(seg_to_part[topology.slots_[id].c_begin]);
        topology.partition_slots_[cursor[p]++] = id;
    }
    return topology;
}

RuntimeMemoryPlan::Placement RuntimeMemoryPlan::BuildFromTopology(const Topology &            topology,
                                                                  const std::vector<size_t> & sizes,
                                                                  RuntimeMemoryBuildOptions   options) {
    SPINE_EXPECT(topology.id_ != 0 && sizes.size() == topology.SlotCount(), "runtime memory build topology mismatch");

    Placement placement;
    placement.topology_id_ = topology.id_;
    placement.owner_count_ = topology.owner_count_;
    placement.bytes_       = 0;
    const size_t n         = topology.SlotCount();
    placement.slots_.resize(n);

    std::vector<size_t> aligned(n, 0);
    for (size_t i = 0; i < n; ++i) {
        SPINE_EXPECT(sizes[i] <= kMaxArenaBytes, "runtime allocation size overflow");
        aligned[i]          = AlignUp(sizes[i]);
        placement.slots_[i] = { 0, sizes[i], topology.slots_[i].raw_begin, topology.slots_[i].raw_end };
    }

    std::vector<uint32_t>   active, universal, rest, order;
    std::vector<size_t>     trial_offsets(n, 0), best_offsets(n, 0);
    std::vector<PlacedRect> placed;
    std::vector<FreeRange>  forbidden;

    for (const auto & part : topology.partitions_) {
        active.clear();
        for (uint32_t idx = part.slot_begin; idx < part.slot_end; ++idx) {
            const uint32_t id = topology.partition_slots_[idx];
            if (aligned[id] > 0) {
                active.push_back(id);
            }
        }
        if (active.empty()) {
            continue;
        }

        // Step A: exact simultaneous-live lower bound via difference array.
        const size_t          seg_count = part.c_end - part.c_begin;
        std::vector<__int128> diff(seg_count + 1, 0);
        for (uint32_t id : active) {
            const auto & slot = topology.slots_[id];
            diff[slot.c_begin - part.c_begin] += static_cast<__int128>(aligned[id]);
            diff[slot.c_end - part.c_begin] -= static_cast<__int128>(aligned[id]);
        }
        std::vector<size_t> live(seg_count, 0);
        __int128            cur_live        = 0;
        __int128            lower_bound_128 = 0;
        for (size_t t = 0; t < seg_count; ++t) {
            cur_live += diff[t];
            SPINE_EXPECT(cur_live <= static_cast<__int128>(kMaxArenaBytes), "runtime arena size overflow");
            live[t]         = static_cast<size_t>(cur_live);
            lower_bound_128 = std::max(lower_bound_128, cur_live);
        }
        const size_t lower_bound = static_cast<size_t>(lower_bound_128);

        // Step B: place universal-conflict items contiguously at offset 0.
        uint32_t min_end   = UINT32_MAX;
        uint32_t max_begin = 0;
        for (uint32_t id : active) {
            min_end   = std::min(min_end, topology.slots_[id].c_end);
            max_begin = std::max(max_begin, topology.slots_[id].c_begin);
        }
        universal.clear();
        rest.clear();
        for (uint32_t id : active) {
            const auto & slot = topology.slots_[id];
            if (slot.c_begin < min_end && slot.c_end > max_begin) {
                universal.push_back(id);
            } else {
                rest.push_back(id);
            }
        }
        size_t base_offset = 0;
        for (uint32_t id : universal) {
            placement.slots_[id].offset = base_offset;
            base_offset += aligned[id];
        }
        if (rest.empty()) {
            placement.bytes_ = std::max(placement.bytes_, base_offset);
            continue;
        }

        // Unified candidate commit state for this partition.
        bool       has_best  = false;
        size_t     best_peak = 0;
        const auto commit    = [&](size_t peak) {
            if (!has_best || peak < best_peak) {
                best_peak = peak;
                for (uint32_t id : rest) {
                    best_offsets[id] = trial_offsets[id];
                }
                has_best = true;
            }
        };

        const auto hit_lower_bound = [&]() {
            return has_best && best_peak <= lower_bound;
        };

        // Step C: Stable-Begin and Reverse-End sweep-lines.
        size_t trial_peak = 0;
        if (TrySweepPlace(topology.slots_, aligned, rest, base_offset, /*reverse=*/false, trial_offsets, trial_peak)) {
            commit(trial_peak);
        }
        if (!hit_lower_bound() &&
            TrySweepPlace(topology.slots_, aligned, rest, base_offset, /*reverse=*/true, trial_offsets, trial_peak)) {
            commit(trial_peak);
        }

        // Step D: offline heuristic portfolio (bounded by kMaxOfflinePartitionItems).
        if (!hit_lower_bound() && rest.size() <= kMaxOfflinePartitionItems) {
            const auto duration = [&](uint32_t id) {
                return topology.slots_[id].raw_end - topology.slots_[id].raw_begin;
            };
            const auto cmp_largest = [&](uint32_t a, uint32_t b) {
                if (aligned[a] != aligned[b]) {
                    return aligned[a] > aligned[b];
                }
                const size_t da = duration(a), db = duration(b);
                if (da != db) {
                    return da > db;
                }
                if (topology.slots_[a].c_begin != topology.slots_[b].c_begin) {
                    return topology.slots_[a].c_begin < topology.slots_[b].c_begin;
                }
                return a < b;
            };

            // 1) Largest-First + LowestOffset.
            order = rest;
            std::sort(order.begin(), order.end(), cmp_largest);
            if (TryOfflinePlace(topology.slots_, aligned, order, base_offset, /*best_fit=*/false, has_best, best_peak,
                                placed, forbidden, trial_offsets, trial_peak)) {
                commit(trial_peak);
            }

            // 2) Bottleneck-Pressure-First + LowestOffset (partition-local coordinates).
            if (!hit_lower_bound()) {
                RangeMaxTree        range_max(live);
                std::vector<size_t> pressure(rest.size(), 0);
                std::vector<size_t> indices(rest.size());
                for (size_t k = 0; k < rest.size(); ++k) {
                    const auto & slot = topology.slots_[rest[k]];
                    pressure[k]       = range_max.Query(slot.c_begin - part.c_begin, slot.c_end - part.c_begin);
                    indices[k]        = k;
                }
                std::sort(indices.begin(), indices.end(), [&](size_t ia, size_t ib) {
                    if (pressure[ia] != pressure[ib]) {
                        return pressure[ia] > pressure[ib];
                    }
                    return cmp_largest(rest[ia], rest[ib]);
                });
                order.resize(rest.size());
                for (size_t k = 0; k < rest.size(); ++k) {
                    order[k] = rest[indices[k]];
                }
                if (TryOfflinePlace(topology.slots_, aligned, order, base_offset, /*best_fit=*/false, has_best,
                                    best_peak, placed, forbidden, trial_offsets, trial_peak)) {
                    commit(trial_peak);
                }
            }

            // 3) Largest-First + BestFit (static always, dynamic only if > 2% above LB).
            if (!hit_lower_bound() &&
                (!has_best || options.extended_heuristics || best_peak - lower_bound > lower_bound / 50)) {
                order = rest;
                std::sort(order.begin(), order.end(), cmp_largest);
                if (TryOfflinePlace(topology.slots_, aligned, order, base_offset, /*best_fit=*/true, has_best,
                                    best_peak, placed, forbidden, trial_offsets, trial_peak)) {
                    commit(trial_peak);
                }
            }

            // 4) Area-First + LowestOffset (static extended mode only).
            if (!hit_lower_bound() && options.extended_heuristics) {
                order = rest;
                std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                    const __int128 aa = static_cast<__int128>(aligned[a]) * static_cast<__int128>(duration(a));
                    const __int128 ab = static_cast<__int128>(aligned[b]) * static_cast<__int128>(duration(b));
                    if (aa != ab) {
                        return aa > ab;
                    }
                    return cmp_largest(a, b);
                });
                if (TryOfflinePlace(topology.slots_, aligned, order, base_offset, /*best_fit=*/false, has_best,
                                    best_peak, placed, forbidden, trial_offsets, trial_peak)) {
                    commit(trial_peak);
                }
            }
        }

        SPINE_EXPECT(has_best, "runtime arena layout exceeds representable capacity");
        for (uint32_t id : rest) {
            placement.slots_[id].offset = best_offsets[id];
        }
        placement.bytes_ = std::max(placement.bytes_, best_peak);
    }
    return placement;
}

void RuntimeMemoryPlan::EnsureCapacity(size_t required_bytes, GrowthPolicy policy) {
    if (required_bytes <= capacity_) {
        return;
    }
    size_t target = required_bytes;
    if (policy == GrowthPolicy::kGeometric && capacity_ > 0) {
        const size_t headroom = capacity_ / 4;
        const size_t grown = (headroom <= kMaxArenaBytes - capacity_) ? AlignUp(capacity_ + headroom) : kMaxArenaBytes;
        target             = std::max(target, grown);
    }

    // Free the old arena before allocating the new one to avoid a 2x overlap window.
    storage_.reset();
    capacity_ = 0;
    bytes_    = 0;

    using Storage = std::unique_ptr<void, void (*)(void *)>;
    Storage next{ allocator_.alloc(target), allocator_.free };
    if (!next && target > required_bytes) {
        target = required_bytes;
        next.reset(allocator_.alloc(target));
    }
    SPINE_EXPECT(next, "runtime arena allocation failed");
    SPINE_EXPECT(reinterpret_cast<uintptr_t>(next.get()) % kAlignment == 0, "runtime arena alignment violation");
    storage_  = std::move(next);
    capacity_ = target;
}

void RuntimeMemoryPlan::ApplyFromTopology(const Topology &                topology,
                                          const std::vector<DLTensor *> & owner_views,
                                          const std::vector<size_t> &     sizes,
                                          const Placement &               placement,
                                          GrowthPolicy                    policy) {
    SPINE_EXPECT(topology.id_ != 0 && placement.topology_id_ == topology.id_, "runtime placement topology mismatch");
    SPINE_EXPECT(owner_views.size() == placement.owner_count_ && sizes.size() == placement.slots_.size(),
                 "runtime placement allocation count changed");
    SPINE_EXPECT(placement.bytes_ <= kMaxArenaBytes, "runtime arena size overflow");
    for (size_t i = 0; i < placement.owner_count_; ++i) {
        SPINE_EXPECT(owner_views[i] != nullptr, "runtime placement owner view is null");
    }
    for (size_t i = 0; i < sizes.size(); ++i) {
        SPINE_EXPECT(sizes[i] == placement.slots_[i].bytes, "runtime placement allocation mismatch");
    }

    if (placement.bytes_ > capacity_) {
        for (auto * view : owner_views) {
            view->data = nullptr;
        }
        EnsureCapacity(placement.bytes_, policy);
    }
    bytes_      = placement.bytes_;
    auto * base = static_cast<uint8_t *>(storage_.get());
    for (size_t i = 0; i < placement.owner_count_; ++i) {
        const auto & slot    = placement.slots_[i];
        owner_views[i]->data = slot.bytes ? base + slot.offset : nullptr;
    }
}

RuntimeMemoryPlan::Placement RuntimeMemoryPlan::Build(const std::vector<Allocation> & allocations,
                                                      RuntimeMemoryBuildOptions       options) {
    std::vector<Lifetime> owners;
    std::vector<size_t>   sizes;
    owners.reserve(allocations.size());
    sizes.reserve(allocations.size());
    for (const auto & alloc : allocations) {
        owners.push_back({ alloc.begin, alloc.end });
        sizes.push_back(alloc.bytes);
    }
    const auto topology = Analyze(owners);
    return BuildFromTopology(topology, sizes, options);
}

void RuntimeMemoryPlan::Apply(const std::vector<Allocation> & allocations,
                              const Placement &               placement,
                              GrowthPolicy                    policy) {
    SPINE_EXPECT(allocations.size() == placement.owner_count_ && allocations.size() == placement.slots_.size(),
                 "runtime placement allocation count changed");
    SPINE_EXPECT(placement.bytes_ <= kMaxArenaBytes, "runtime arena size overflow");
    for (size_t i = 0; i < allocations.size(); ++i) {
        const auto & alloc = allocations[i];
        const auto & slot  = placement.slots_[i];
        SPINE_EXPECT(alloc.view && alloc.bytes == slot.bytes && alloc.begin == slot.begin && alloc.end == slot.end,
                     "runtime placement allocation mismatch");
    }

    if (placement.bytes_ > capacity_) {
        for (const auto & alloc : allocations) {
            alloc.view->data = nullptr;
        }
        EnsureCapacity(placement.bytes_, policy);
    }
    bytes_      = placement.bytes_;
    auto * base = static_cast<uint8_t *>(storage_.get());
    for (size_t i = 0; i < allocations.size(); ++i) {
        const auto & slot         = placement.slots_[i];
        allocations[i].view->data = slot.bytes ? base + slot.offset : nullptr;
    }
}

void RuntimeMemoryPlan::Plan(const std::vector<Allocation> & allocations,
                             RuntimeMemoryBuildOptions       options,
                             GrowthPolicy                    policy) {
    Apply(allocations, Build(allocations, options), policy);
}

}  // namespace spacemit::operator_impl
