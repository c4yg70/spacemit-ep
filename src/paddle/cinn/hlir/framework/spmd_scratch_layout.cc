// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/spmd_scratch_layout.h"

#include <algorithm>
#include <limits>

#include "paddle/common/enforce.h"

namespace cinn::hlir::framework {

namespace {

constexpr int64_t kSharedMemAlignment = 64;

}  // namespace

SpmdAllocationPlan SimulateSpmdAllocation(const std::vector<SpmdScratchInterval> & intervals) {
    return SimulateBufferAllocation(intervals, kSharedMemAlignment);
}

SpmdAllocationPlan SimulateBufferAllocation(const std::vector<SpmdScratchInterval> & intervals, int64_t alignment) {
    PADDLE_ENFORCE_GT(alignment, 0, ::common::errors::InvalidArgument("buffer alignment must be positive"));
    SpmdAllocationPlan plan;

    // Offline placement: the LARGEST buffer is placed first, then every buffer
    // lands at the lowest candidate address that avoids each already-placed
    // buffer whose op interval overlaps. Intervals are closed [birth, death]:
    // a buffer whose death equals another's birth is alive together at that op
    // (the reader of the dying buffer), so shared endpoints DO overlap.
    //
    // This replaces a birth-ordered first-fit over fixed-size slots, which
    // could not bridge a phase chain: the 2D-materialized conv holds
    // temp_im2col [1,2], temp_pack [2,3], weight [3,3] — the first-fit placed
    // temp_pack at the bump point between the other two, and the weight block
    // (born only after temp_im2col died) could no longer reuse temp_im2col's
    // address range, summing all three phases (493568 bytes over a 393216
    // budget). Largest-first places weight @0, temp_pack above it, and
    // temp_im2col back into weight's range (their lifetimes never overlap) —
    // the true phase peak. Buffers that all live at one op still stack
    // contiguously, matching what the old first-fit produced for them.
    //
    // The order is TOTAL (bytes desc, then birth/death/name as tie-breakers):
    // this one simulator serves both the cluster score's pricing and the alloc
    // pass's physical layout, so any input-order drift would desynchronize
    // them again.
    std::vector<SpmdScratchInterval> items(intervals);
    std::sort(items.begin(), items.end(), [](const SpmdScratchInterval & a, const SpmdScratchInterval & b) {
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

    struct Placed {
        int64_t offset;
        int64_t size;
        int64_t birth;
        int64_t death;
    };
    std::vector<Placed> placed;

    const auto overlaps = [](const SpmdScratchInterval & item, const Placed & p) {
        return !(item.death < p.birth || p.death < item.birth);
    };

    for (const SpmdScratchInterval & item : items) {
        PADDLE_ENFORCE_EQ(item.bytes >= 0 && item.birth <= item.death &&
                             item.bytes <= std::numeric_limits<int64_t>::max() - alignment + 1, true,
                          ::common::errors::InvalidArgument("invalid buffer placement interval"));
        const int64_t aligned =
            (item.bytes + alignment - 1) / alignment * alignment;
        // Candidate addresses: the origin and the end of every placed block.
        // The optimum for this placement rule is always one of these (a block
        // slides down until it touches either 0 or a placed block), so the
        // scan is exact, not heuristic.
        std::vector<int64_t> candidates{ 0 };
        candidates.reserve(placed.size() + 1);
        for (const Placed & p : placed) {
            candidates.push_back(p.offset + p.size);
        }
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

        int64_t chosen = -1;
        for (const int64_t base : candidates) {
            PADDLE_ENFORCE_LE(base, std::numeric_limits<int64_t>::max() - aligned,
                              ::common::errors::InvalidArgument("buffer arena capacity overflows"));
            bool fits = true;
            for (const Placed & p : placed) {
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

}  // namespace cinn::hlir::framework
