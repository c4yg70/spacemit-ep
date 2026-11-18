// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include <stdint.h>

namespace spacemit::storage {

template <typename T> struct Interval {
    T lower_ = 0;
    T upper_ = 0;

    T lower() const { return lower_; }

    T upper() const { return upper_; }

    bool operator==(const Interval<T> & other) const { return lower_ == other.lower_ && upper_ == other.upper_; }

    bool operator<(const Interval<T> & other) const {
        if (lower_ != other.lower_) {
            return lower_ < other.lower_;
        }
        return upper_ < other.upper_;
    }
};

using BufferIdx = int64_t;  // An index into a Problem's list of buffers.
using Capacity  = int64_t;  // A maximum memory capacity defined @ Problem level.
using Offset    = int64_t;  // A memory address (eg in bytes) assigned to a buffer.
using TimeValue = int64_t;  // An abstract unitless start/end time of a buffer.
using Area      = int64_t;  // The unitless product of a buffer's length and size.
using Lifespan  = Interval<TimeValue>;
using Window    = Interval<Offset>;

struct Gap {
    Lifespan              lifespan;  // The interval where this gap applies.
    std::optional<Window> window;    // The space (if any) consumed within this gap.
    bool                  operator==(const Gap & x) const;
};

struct Buffer {
    std::string           id;                    // A unique identifier for this buffer (used in file I/O).
    Lifespan              lifespan  = { 0, 0 };  // Half-open.
    int64_t               size      = 0;         // The amount of memory allocated during the lifespan.
    int64_t               alignment = 1;         // The lowest common denominator of assigned offsets.
    std::vector<Gap>      gaps;                  // Slots where this buffer is inactive.
    std::optional<Offset> offset;                // If present, the fixed pos. of this buffer.
    std::optional<Offset> hint;                  // If present, provides a hint to the solver.

    // The product of this buffer's size and lifespan length.
    Area area() const;

    // The size assuming that buffer 'x' needs to be placed directly above.  Might
    // be small if the windows of our gaps are low (or, if the windows of their
    // gaps are high).  Might even be absent if the gaps line up "just so."
    std::optional<int64_t> effective_size(const Buffer & x) const;

    bool operator==(const Buffer & x) const;
};

struct MemorySolution {
    std::vector<Offset> offsets;
    bool                operator==(const MemorySolution & x) const;
};

struct Problem {
    std::vector<Buffer> buffers;

    // The total size of the memory address space (i.e. the maximum amount of
    // available memory that all buffers must be packed within).  No buffer may be
    // assigned an offset such that offset + size > capacity.
    Capacity capacity = 0;

    // Extracts a solution from the offset value of each buffer, which is cleared.
    absl::StatusOr<MemorySolution> strip_solution();

    bool operator==(const Problem & x) const;
};

using CanonicalOnlyParam        = bool;
using SectionInferenceParam     = bool;
using DynamicOrderingParam      = bool;
using CheckDominanceParam       = bool;
using UnallocatedFloorParam     = bool;
using StaticPreorderingParam    = bool;
using DynamicDecompositionParam = bool;
using MonotonicFloorParam       = bool;
using HatlessPruningParam       = bool;
using PreorderingHeuristic      = std::string;

// Various settings that enable / disable certain advanced search & inference
// techniques (for benchmarking) that are employed by the solver.  Unless
// directed otherwise, users should stick with these defaults.
struct SolverParams {
    // The amount of time before the solver gives up on its search.
    absl::Duration timeout = absl::InfiniteDuration();

    // Requires that partial assignments conform to a "canonical" (i.e., non-
    // redundant) solution structure.
    CanonicalOnlyParam canonical_only = true;

    // Prunes any partial solutions in which the lower bound of some section
    // height eclipses the maximum memory capacity.
    SectionInferenceParam section_inference = true;

    // Prefer blocks with smaller viable offset values, using area to break ties.
    DynamicOrderingParam dynamic_ordering = true;

    // Prunes any partial solutions that result in some gap(s) where unallocated
    // buffers could be easily placed.
    CheckDominanceParam check_dominance = true;

    // Uses the minimum offset of unallocated buffers to establish stronger lower
    // bounds on each section's floor.
    UnallocatedFloorParam unallocated_floor = true;

    // Performs an initial sort by maximum section total, followed by area.
    StaticPreorderingParam static_preordering = true;

    // Performs dynamic temporal decomposition.
    DynamicDecompositionParam dynamic_decomposition = true;

    // Requires that the floor of the entire solution increase monotonically.
    MonotonicFloorParam monotonic_floor = true;

    // Prunes alternate solutions whenever a buffer has nothing overhead.
    HatlessPruningParam hatless_pruning = true;

    // The static preordering heuristics to attempt.
    std::vector<PreorderingHeuristic> preordering_heuristics = { "WAT", "TAW", "TWA" };
};

// Data used to help establish a static preordering of buffers.
struct PreorderData {
    Area      area;        // The total area (i.e., space x time) consumed by this buffer.
    TimeValue lower;       // When does the buffer start?
    uint64_t  overlaps;    // The number of pairwise overlaps with other buffers.
    int       sections;    // The number of sections spanned by this buffer.
    int64_t   size;        // The size of the buffer.
    int       total;       // The (maximum) total sum in any of this buffer's sections.
    TimeValue upper;       // When does the buffer end?
    int64_t   width;       // The width of this buffer's lifespan.
    BufferIdx buffer_idx;  // An index into a Problem's list of buffers.
};

class PreorderingComparator {
  public:
    explicit PreorderingComparator(const PreorderingHeuristic & h);
    bool operator()(const PreorderData & a, const PreorderData & b) const;

  private:
    PreorderingHeuristic preordering_heuristic_;
};

class Solver {
  public:
    Solver();
    virtual ~Solver() = default;
    explicit Solver(const SolverParams & params);
    absl::StatusOr<MemorySolution> Solve(const Problem & problem);

    // Returns the number of backtracks in the solver's latest invocation.
    int64_t get_backtracks() const;

    // Cancels search.
    void Cancel();

    // A naïve approach to compute an irreducible infeasible subset of buffers.
    absl::StatusOr<std::vector<BufferIdx>> ComputeIrreducibleInfeasibleSubset(const Problem & problem);

  protected:
    virtual absl::StatusOr<MemorySolution> SolveWithStartTime(const Problem & problem, absl::Time start_time);

    const SolverParams params_;
    int64_t            backtracks_ = 0;  // A counter that maintains backtrack count.
    std::atomic<bool>  cancelled_  = false;
};

}  // namespace spacemit::storage
