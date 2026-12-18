// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/spmd_scratch_layout.h"

#include <algorithm>
#include <limits>

#include "paddle/common/enforce.h"

namespace cinn::hlir::framework {

namespace {

constexpr int64_t kSharedMemAlignment = 64;

struct PlacedInterval {
    int64_t offset;
    int64_t size;
    int64_t birth;
    int64_t death;
};

int64_t AlignUp(int64_t bytes, int64_t alignment) {
    return (bytes + alignment - 1) / alignment * alignment;
}

SpmdAllocationPlan PlaceIntervalsInOrder(const std::vector<SpmdScratchInterval> & ordered, int64_t alignment) {
    SpmdAllocationPlan          plan;
    std::vector<PlacedInterval> placed;
    placed.reserve(ordered.size());

    const auto overlaps = [](const SpmdScratchInterval & item, const PlacedInterval & p) {
        return !(item.death < p.birth || p.death < item.birth);
    };

    for (const SpmdScratchInterval & item : ordered) {
        const int64_t aligned = AlignUp(item.bytes, alignment);
        // Candidate addresses: the origin and the end of every placed block.
        // The optimum for this placement rule is always one of these (a block
        // slides down until it touches either 0 or a placed block), so the
        // scan is exact, not heuristic.
        std::vector<int64_t> candidates{ 0 };
        candidates.reserve(placed.size() + 1);
        for (const PlacedInterval & p : placed) {
            candidates.push_back(p.offset + p.size);
        }
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

        int64_t chosen = -1;
        for (const int64_t base : candidates) {
            PADDLE_ENFORCE_LE(base, std::numeric_limits<int64_t>::max() - aligned,
                              ::common::errors::InvalidArgument("buffer arena capacity overflows"));
            bool fits = true;
            for (const PlacedInterval & p : placed) {
                if (overlaps(item, p) && base < p.offset + p.size && p.offset < base + aligned) {
                    fits = false;
                    break;
                }
            }
            if (fits) {
                chosen = base;
                break;
            }
        }
        PADDLE_ENFORCE_NE(chosen, -1, ::common::errors::Fatal(
                                           "scratch placement found no legal address for buffer " + item.name));
        placed.push_back({ chosen, aligned, item.birth, item.death });
        plan.offset_by_name[item.name] = chosen;
        plan.peak_bytes                = std::max(plan.peak_bytes, chosen + aligned);
    }
    return plan;
}

}  // namespace

SpmdAllocationPlan SimulateSpmdAllocation(const std::vector<SpmdScratchInterval> & intervals) {
    return SimulateBufferAllocation(intervals, kSharedMemAlignment);
}

SpmdAllocationPlan SimulateBufferAllocation(const std::vector<SpmdScratchInterval> & intervals, int64_t alignment) {
    PADDLE_ENFORCE_GT(alignment, 0, ::common::errors::InvalidArgument("buffer alignment must be positive"));
    if (intervals.empty()) {
        return {};
    }

    // Validate all intervals up front and collect bounds for universal-conflict
    // detection: any positive-byte interval that overlaps EVERY positive-byte
    // interval (`birth <= min_death && death >= max_birth`, e.g. group-resident
    // prepared constants) can never share storage with any other buffer.
    // Placing all universal-conflict intervals contiguously at the base before
    // transient buffers is provably non-worsening and prevents smaller resident
    // constants from landing mid-arena as an immovable wall that fragments
    // transient holes (and aligns per-tensor residents with a contiguous base).
    int64_t min_death = std::numeric_limits<int64_t>::max();
    int64_t max_birth = std::numeric_limits<int64_t>::min();
    for (const SpmdScratchInterval & item : intervals) {
        PADDLE_ENFORCE_EQ(item.bytes >= 0 && item.birth <= item.death &&
                              item.bytes <= std::numeric_limits<int64_t>::max() - alignment + 1,
                          true, ::common::errors::InvalidArgument("invalid buffer placement interval"));
        if (item.bytes > 0) {
            min_death = std::min(min_death, item.death);
            max_birth = std::max(max_birth, item.birth);
        }
    }

    const auto is_universal = [&](const SpmdScratchInterval & item) {
        return item.bytes > 0 && item.birth <= min_death && item.death >= max_birth;
    };

    // Order 1: Universal-first, then largest-first (bytes desc, birth/death/name).
    // Preserves phase-chain reuse (e.g. temp_im2col [1,2], temp_pack [2,3],
    // weight [3,3]) while packing full-span residents contiguously at offset 0.
    std::vector<SpmdScratchInterval> largest_first(intervals);
    std::sort(largest_first.begin(), largest_first.end(),
              [&](const SpmdScratchInterval & a, const SpmdScratchInterval & b) {
                  const bool ua = is_universal(a);
                  const bool ub = is_universal(b);
                  if (ua != ub) {
                      return ua > ub;
                  }
                  if (a.bytes != b.bytes) {
                      return a.bytes > b.bytes;
                  }
                  if (a.birth != b.birth) {
                      return a.birth < b.birth;
                  }
                  if (a.death != b.death) {
                      return a.death < b.death;
                  }
                  return a.name < b.name;
              });
    SpmdAllocationPlan best = PlaceIntervalsInOrder(largest_first, alignment);

    // Compute exact peak simultaneous aligned live bytes (a lower bound on any
    // valid layout) and per-interval max live pressure across distinct birth
    // epochs (live bytes only increase at a buffer's birth).
    std::vector<int64_t> birth_epochs;
    birth_epochs.reserve(intervals.size());
    for (const SpmdScratchInterval & item : intervals) {
        if (item.bytes > 0) {
            birth_epochs.push_back(item.birth);
        }
    }
    if (birth_epochs.empty()) {
        return best;
    }
    std::sort(birth_epochs.begin(), birth_epochs.end());
    birth_epochs.erase(std::unique(birth_epochs.begin(), birth_epochs.end()), birth_epochs.end());

    std::vector<__int128> live_at_birth(birth_epochs.size(), 0);
    __int128              global_max_live = 0;
    for (std::size_t e = 0; e < birth_epochs.size(); ++e) {
        const int64_t t = birth_epochs[e];
        __int128      sum = 0;
        for (const SpmdScratchInterval & item : intervals) {
            if (item.bytes > 0 && item.birth <= t && t <= item.death) {
                sum += static_cast<__int128>(AlignUp(item.bytes, alignment));
            }
        }
        live_at_birth[e] = sum;
        if (sum > global_max_live) {
            global_max_live = sum;
        }
    }
    // If largest-first already hits the theoretical simultaneous-live lower
    // bound, no other order can beat it — skip the second pass.
    if (static_cast<__int128>(best.peak_bytes) <= global_max_live) {
        return best;
    }

    // Order 2: Universal-first, then bottleneck-pressure-first (intervals alive
    // at the highest-pressure epoch are placed before lower-pressure neighbors,
    // avoiding early lower-pressure placements pinning bottleneck buffers at
    // fragmented offsets). Deterministic total order; ties keep Order 1.
    std::vector<std::pair<__int128, std::size_t>> pressure_order;
    pressure_order.reserve(largest_first.size());
    for (std::size_t i = 0; i < largest_first.size(); ++i) {
        const SpmdScratchInterval & item = largest_first[i];
        __int128                    peak_pressure = 0;
        if (item.bytes > 0) {
            const auto first = std::lower_bound(birth_epochs.begin(), birth_epochs.end(), item.birth);
            for (auto it = first; it != birth_epochs.end() && *it <= item.death; ++it) {
                const auto idx = static_cast<std::size_t>(it - birth_epochs.begin());
                if (live_at_birth[idx] > peak_pressure) {
                    peak_pressure = live_at_birth[idx];
                }
            }
        }
        pressure_order.emplace_back(peak_pressure, i);
    }
    std::stable_sort(pressure_order.begin(), pressure_order.end(), [&](const auto & lhs, const auto & rhs) {
        const bool ua = is_universal(largest_first[lhs.second]);
        const bool ub = is_universal(largest_first[rhs.second]);
        if (ua != ub) {
            return ua > ub;
        }
        if (lhs.first != rhs.first) {
            return lhs.first > rhs.first;
        }
        // `largest_first` is already sorted by (bytes desc, birth, death, name).
        return lhs.second < rhs.second;
    });
    std::vector<SpmdScratchInterval> pressure_first;
    pressure_first.reserve(largest_first.size());
    for (const auto & [pressure, idx] : pressure_order) {
        pressure_first.push_back(largest_first[idx]);
    }
    SpmdAllocationPlan candidate = PlaceIntervalsInOrder(pressure_first, alignment);
    if (candidate.peak_bytes < best.peak_bytes) {
        return candidate;
    }
    return best;
}

}  // namespace cinn::hlir::framework
