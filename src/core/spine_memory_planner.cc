// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "core/spine_memory_planner.h"

namespace spacemit::storage {

namespace {

enum PointType { kLeft, kLeftGap, kRightGap, kRight };

struct Point {
    BufferIdx             buffer_idx;
    TimeValue             time_value;
    PointType             point_type;
    std::optional<Window> window;

    bool operator<(const Point & x) const {
        if (time_value != x.time_value) {
            return time_value < x.time_value;
        }
        if (point_type != x.point_type) {
            return point_type < x.point_type;
        }
        return buffer_idx < x.buffer_idx;
    }
};

}  // namespace

// An index into a list of schedule "cross sections."
using SectionIdx = int;

// A count of buffers crossing between adjacent sections.
using CutCount = int;

// An interval that defines a subset of ranges (e.g., where a buffer is
// continuously active).
using SectionRange = Interval<SectionIdx>;

// Defines a range that a buffer is active and its window during this interval.
struct SectionSpan {
    SectionRange section_range;
    Window       window;
    bool         operator==(const SectionSpan & x) const;
};

// Sections store subsets of buffers that interact with one another at some
// point in time.  As an example, consider the following problem:
//
//     Buffer buffer_0 = {.lifespan = [1, 2)};
//     Buffer buffer_1 = {.lifespan = [2, 4)};
//     Buffer buffer_2 = {.lifespan = [0, 5)};
//     Buffer buffer_3 = {.lifespan = [5, 9)};
//     Problem problem = {.buffers = {buffer_0, buffer_1, buffer_2, buffer_3}};
//
// Here is a visualization of these four buffers:
//
//            t=0    t=1    t=2    t=3    t=4    t=5    t=6    t=7    t=8    t=9
//             |======|======|======|======|======|======|======|======|======|
//    offset=3 |XXXXXX|  b0  |XXXXXX|XXXXXX|XXXXXX|XXXXXX|XXXXXX|XXXXXX|XXXXXX|
//             |------|------|------|------|------|------|------|------|------|
//    offset=2 |XXXXXX|XXXXXX|      b1     |XXXXXX|XXXXXX|XXXXXX|XXXXXX|XXXXXX|
//             |------|------|------|------|------|------|------|------|------|
//    offset=1 |                b2                |XXXXXX|XXXXXX|XXXXXX|XXXXXX|
//             |------|------|------|------|------|------|------|------|------|
//    offset=0 |XXXXXX|XXXXXX|XXXXXX|XXXXXX|XXXXXX|             b3            |
//             |======|======|======|======|======|======|======|======|======|
//
// Buffers 0 and 2 interact with one another from t=0 to t=2, forming our first
// section.  From t=2 to t=4, buffers 1 and 2 are both active.  A total of four
// sections result from these interactions:
//
//             |======|======|======|======|======|======|======|======|======|
//   sections: |     sec0    |     sec1    | sec2 |            sec3           |
//             |======|======|======|======|======|======|======|======|======|

using Section = absl::flat_hash_set<BufferIdx>;

// Partitions store various preprocessed attributes for a subset of a Problem's
// buffers.  Partitions are mutually exclusive -- that is, any buffer belongs to
// exactly one partition -- and they are guaranteed not to overlap in time (so
// may be solved independently).  In our example, buffer 3 never interacts with
// the others, and so a total of two partitions are created:
//
//             |======|======|======|======|======|======|======|======|======|
// partitions: |                p0                |             p1            |
//             |======|======|======|======|======|======|======|======|======|
//
// Here is how these relationships are expressed in the Partition objects:
//
//     Partition partition_a = {
//       .buffer_idxs = {0, 1, 2},
//       .section_range = {0, 3},  // <---- up to (but not including) section 3
//     };
//     Partition partition_b = {
//       .buffer_idxs = {3},
//       .section_range = {3, 4},  // <---- up to (but not including) section 4
//     };

struct Partition {
    // The buffers participating in this partition (indexes into problem.buffers).
    std::vector<BufferIdx> buffer_idxs;

    // A half-open interval specifying which sections this partition spans.
    SectionRange section_range;

    bool operator==(const Partition & x) const;
};

// Details regarding a buffer that overlaps with another.
struct Overlap {
    BufferIdx buffer_idx     = -1;
    int64_t   effective_size = 0;

    bool operator==(const Overlap & x) const;
    bool operator<(const Overlap & x) const;
};

// The BufferData object stores various preprocessed attributes of an individual
// buffer (i.e., its relationships with sections and any overlapping buffers).
// Given the above example, buffer 2 is active from section 0 up to (but not
// including) section 3.  Likewise, it overlaps in time with two other buffers
// (0 and 1).  Hence, its buffer data would be as follows:
//
//     BufferData buffer_data_0 = {
//       .section_spans = {{.section_range = {0, 3}, .size = 1},
//       .overlaps = {0, 1}
//     };

struct BufferData {
    // Half-open intervals specifying an exhaustive list of sections that this
    // buffer participates in.  Note: just because a buffer is live during a
    // given section does not necessarily mean it is live for the full duration.
    std::vector<SectionSpan> section_spans;

    // Contains a set of buffers that overlap at some point in time with this one.
    absl::btree_set<Overlap> overlaps;

    bool operator==(const BufferData & x) const;
};

// The SweepResult object encapsulates all of the data above.  Its primary
// client is the Solver, which uses these indices when propagating offset
// updates during its recursive depth-first search.

struct SweepResult {
    // Cross sections of buffers that are "active" at particular moments in the
    // schedule.
    std::vector<Section> sections;

    // The list of (mutually-exclusive) partitions over a problem's buffers.
    std::vector<Partition> partitions;

    // Maps each buffer to various properties (e.g, sections & pairwise overlaps).
    std::vector<BufferData> buffer_data;

    // Returns a vector of length sections.size() - 1 where the ith element is the
    // number of buffers that are active in both section i and section i + 1.
    std::vector<CutCount> CalculateCuts() const;

    bool operator==(const SweepResult & x) const;
};

enum SweepPointType { SweepkRight, SweepkLeft };

struct SweepPoint {
    BufferIdx      buffer_idx;
    TimeValue      time_value;
    SweepPointType point_type;
    Window         window;
    bool           endpoint = false;
    bool           operator==(const SweepPoint & x) const;
    bool           operator<(const SweepPoint & x) const;
};

bool Gap::operator==(const Gap & x) const {
    return lifespan == x.lifespan && window == x.window;
}

bool Buffer::operator==(const Buffer & x) const {
    return id == x.id && lifespan == x.lifespan && size == x.size && alignment == x.alignment && offset == x.offset &&
           gaps == x.gaps;
}

bool MemorySolution::operator==(const MemorySolution & x) const {
    return offsets == x.offsets;
}

bool Problem::operator==(const Problem & x) const {
    return buffers == x.buffers && capacity == x.capacity;
}

Area Buffer::area() const {
    return size * (lifespan.upper() - lifespan.lower());
}

std::optional<int64_t> Buffer::effective_size(const Buffer & x) const {
    if (lifespan.upper() <= x.lifespan.lower()) {
        return std::nullopt;
    }
    if (x.lifespan.upper() <= lifespan.lower()) {
        return std::nullopt;
    }
    const Window       window   = { 0, size };
    const Window       x_window = { 0, x.size };
    std::vector<Point> points   = {
        { 0, lifespan.lower(),   kLeft,  window       },
        { 0, lifespan.upper(),   kRight, std::nullopt },
        { 1, x.lifespan.lower(), kLeft,  x_window     },
        { 1, x.lifespan.upper(), kRight, std::nullopt }
    };
    for (const Gap & gap : gaps) {
        points.push_back({ 0, gap.lifespan.lower(), kRightGap, gap.window });
        points.push_back({ 0, gap.lifespan.upper(), kLeftGap, window });
    }
    for (const Gap & gap : x.gaps) {
        points.push_back({ 1, gap.lifespan.lower(), kRightGap, gap.window });
        points.push_back({ 1, gap.lifespan.upper(), kLeftGap, x_window });
    }
    std::sort(points.begin(), points.end());
    std::optional<Window>    windows[2];
    std::optional<int64_t>   effective_size;
    std::optional<TimeValue> last_time;
    for (const Point & point : points) {
        if (last_time && point.time_value > *last_time) {  // We've moved right
            if (windows[0] && windows[1]) {                // Both buffers are active, let's check
                const int64_t diff = windows[0]->upper() - windows[1]->lower();
                if (!effective_size || *effective_size < diff) {
                    effective_size = diff;
                }
            }
        }
        last_time                 = point.time_value;
        windows[point.buffer_idx] = point.window;
    }
    return effective_size;
}

absl::StatusOr<MemorySolution> Problem::strip_solution() {
    MemorySolution solution;
    for (Buffer & buffer : buffers) {
        if (!buffer.offset) {
            return absl::NotFoundError("Buffer found with no offset");
        }
        solution.offsets.push_back(*buffer.offset);
        buffer.offset.reset();
    }
    return solution;
}

namespace {

using PreorderIdx = int;  // An index into a preordered buffer list.

constexpr int kNoOffset = -1;

// Used to incrementally maintain data about sections during search.
struct SectionData {
    Offset floor = 0;  // The lowest viable offset for any buffer in this section.
    int    total = 0;  // A sum of the total unallocated buffer sizes in the section.
};

// Data used to help establish a dynamic ordering of buffers.
struct OrderData {
    Offset      offset       = 0;
    PreorderIdx preorder_idx = 0;
};

// A record of a buffer's minimum offset value prior to a change during search.
struct OffsetChange {
    BufferIdx buffer_idx;
    Offset    min_offset;
};

// A record of a section's floor value prior to a change during search.
struct SectionChange {
    SectionIdx section_idx;
    Offset     floor;
};

// Dynamically orders buffers by minimum offset, followed by preorder index.
const auto kDynamicComparator = [](const OrderData & a, const OrderData & b) {
    if (a.offset != b.offset) {
        return a.offset < b.offset;
    }
    return a.preorder_idx < b.preorder_idx;
};

class SolverImpl {
  public:
    SolverImpl(const SolverParams & params,
               const absl::Time     start_time,
               const Problem &      problem,
               const SweepResult &  sweep_result,
               int64_t *            backtracks,
               std::atomic<bool> &  cancelled) :
        params_(params),
        start_time_(start_time),
        problem_(problem),
        sweep_result_(sweep_result),
        backtracks_(*backtracks),
        cancelled_(cancelled) {}

    absl::StatusOr<MemorySolution> Solve() {
        if (problem_.buffers.empty()) {
            return solution_;
        }
        const auto num_buffers = problem_.buffers.size();
        assignment_.offsets.resize(num_buffers, kNoOffset);
        solution_.offsets.resize(num_buffers, kNoOffset);
        min_offsets_.resize(num_buffers);
        section_data_.resize(sweep_result_.sections.size());
        for (BufferIdx buffer_idx = 0; buffer_idx < num_buffers; ++buffer_idx) {
            const BufferData & buffer_data = sweep_result_.buffer_data[buffer_idx];
            for (const SectionSpan & section_span : buffer_data.section_spans) {
                const SectionRange & section_range = section_span.section_range;
                const Window &       window        = section_span.window;
                for (SectionIdx s_idx = section_range.lower(); s_idx < section_range.upper(); ++s_idx) {
                    section_data_[s_idx].total += window.upper() - window.lower();
                }
            }
            if (const Buffer & buffer = problem_.buffers[buffer_idx]; buffer.offset) {
                min_offsets_[buffer_idx] = *buffer.offset;
            }
        }
        cuts_ = sweep_result_.CalculateCuts();
        // If multiple heuristics were specified, use round robin to try them all.
        if (params_.preordering_heuristics.size() > 1) {
            return RoundRobin();
        }
        PreorderingComparator preordering_comparator(params_.preordering_heuristics.back());
        for (const Partition & partition : sweep_result_.partitions) {
            absl::Status status = SubSolve(partition, preordering_comparator);
            if (!status.ok()) {
                return status;
            }
        }
        return solution_;
    }

  private:
    absl::StatusOr<MemorySolution> RoundRobin() {
        // We'll start with a conservative node limit (in the hopes that one of
        // them will finish quickly), then progressively increase this threshold.
        int64_t node_limit = problem_.buffers.size();
        while (true) {
            node_limit *= 2;
            absl::Status status = absl::OkStatus();
            for (const auto & heuristic : params_.preordering_heuristics) {
                PreorderingComparator preordering_comparator(heuristic);
                nodes_remaining_ = node_limit;
                status           = absl::OkStatus();
                for (const Partition & partition : sweep_result_.partitions) {
                    status = SubSolve(partition, preordering_comparator);
                    // The 'aborted' code means this strategy exhausted its node limit.
                    if (status.code() == absl::StatusCode::kAborted) {
                        break;
                    }
                    if (!status.ok()) {
                        return status;
                    }
                }
                if (status.ok()) {
                    break;
                }
            }
            if (status.ok()) {
                break;
            }
        }
        return solution_;
    }

    // Prepopulates section data for this partition, then kicks into the recursive
    // depth-first search.  Returns 'true' if a feasible solution has been found,
    // otherwise 'false'.
    absl::Status SubSolve(const Partition & partition, const PreorderingComparator & preordering_comparator) {
        std::vector<PreorderData> preordering;
        preordering.reserve(partition.buffer_idxs.size());
        for (const BufferIdx buffer_idx : partition.buffer_idxs) {
            const Buffer &                   buffer        = problem_.buffers[buffer_idx];
            int                              total         = 0;
            const BufferData &               buffer_data   = sweep_result_.buffer_data[buffer_idx];
            const std::vector<SectionSpan> & section_spans = buffer_data.section_spans;
            for (const SectionSpan & section_span : section_spans) {
                const SectionRange & section_range = section_span.section_range;
                for (SectionIdx s_idx = section_range.lower(); s_idx < section_range.upper(); ++s_idx) {
                    total = std::max(total, section_data_[s_idx].total);
                }
            }
            int sections = section_spans.back().section_range.upper() - section_spans.front().section_range.lower();
            preordering.push_back({ .area       = buffer.area(),
                                    .lower      = buffer.lifespan.lower(),
                                    .overlaps   = buffer_data.overlaps.size(),
                                    .sections   = sections,
                                    .size       = buffer.size,
                                    .total      = total,
                                    .upper      = buffer.lifespan.upper(),
                                    .width      = buffer.lifespan.upper() - buffer.lifespan.lower(),
                                    .buffer_idx = buffer_idx });
        }
        if (params_.static_preordering) {
            absl::c_sort(preordering, preordering_comparator);
        }
        std::vector<OrderData> ordering(preordering.size());
        for (PreorderIdx idx = 0; idx < preordering.size(); ++idx) {
            ordering[idx].preorder_idx = idx;
        }
        absl::StatusCode status_code = SearchSolutions(partition, preordering_comparator, preordering, ordering,
                                                       /*min_offset=*/0, /*min_preorder_idx=*/0);
        return status_code == absl::StatusCode::kOk ? absl::OkStatus() :
                                                      absl::Status(status_code, "Error encountered during search.");
    }

    // Updates section data given that 'buffer_idx' is the next item to be placed.
    std::vector<SectionChange> UpdateSectionData(const absl::flat_hash_set<SectionIdx> & affected_sections,
                                                 BufferIdx                               buffer_idx) {
        std::vector<SectionChange> section_changes;
        const Offset               offset      = assignment_.offsets[buffer_idx];
        // For any section this buffer resides in, bump up the floor & drop the sum.
        const BufferData &         buffer_data = sweep_result_.buffer_data[buffer_idx];
        for (const SectionSpan & section_span : buffer_data.section_spans) {
            const SectionRange & section_range = section_span.section_range;
            const Window &       window        = section_span.window;
            const Offset         height        = offset + window.upper();
            for (SectionIdx s_idx = section_range.lower(); s_idx < section_range.upper(); ++s_idx) {
                section_changes.push_back({ .section_idx = s_idx, .floor = section_data_[s_idx].floor });
                section_data_[s_idx].floor = height;
                section_data_[s_idx].total -= window.upper() - window.lower();
            }
        }
        // The floor of any section cannot be lower than its lowest minimum offset.
        for (const SectionIdx s_idx : affected_sections) {
            Offset min_offset = INT_MAX;
            for (const BufferIdx other_idx : sweep_result_.sections[s_idx]) {
                if (assignment_.offsets[other_idx] == kNoOffset) {
                    min_offset = std::min(min_offset, min_offsets_[other_idx]);
                }
            }
            if (min_offset != INT_MAX && section_data_[s_idx].floor < min_offset) {
                section_changes.push_back({ .section_idx = s_idx, .floor = section_data_[s_idx].floor });
                section_data_[s_idx].floor = min_offset;
            }
        }
        return section_changes;
    }

    // Restores the section data by reversing any recorded changes.
    void RestoreSectionData(const std::vector<SectionChange> & section_changes, BufferIdx buffer_idx) {
        for (auto c = section_changes.rbegin(); c != section_changes.rend(); ++c) {
            section_data_[c->section_idx].floor = c->floor;
        }
        // For any section this buffer resides in, increase the sum.
        const BufferData & buffer_data = sweep_result_.buffer_data[buffer_idx];
        for (const SectionSpan & section_span : buffer_data.section_spans) {
            const SectionRange & section_range = section_span.section_range;
            const Window &       window        = section_span.window;
            for (SectionIdx s_idx = section_range.lower(); s_idx < section_range.upper(); ++s_idx) {
                section_data_[s_idx].total += window.upper() - window.lower();
            }
        }
    }

    // Updates min offset data, given that 'buffer_idx' is the next to be placed.
    std::optional<std::vector<OffsetChange>> UpdateMinOffsets(BufferIdx                         buffer_idx,
                                                              absl::flat_hash_set<SectionIdx> & affected_sections,
                                                              bool &                            fixed_offset_failure) {
        bool                            hatless = true;
        std::vector<OffsetChange>       offset_changes;
        const Offset                    offset      = assignment_.offsets[buffer_idx];
        // For any overlap this buffer participates in, bump up its minimum offset.
        const std::vector<BufferData> & buffer_data = sweep_result_.buffer_data;
        for (const Overlap & overlap : buffer_data[buffer_idx].overlaps) {
            const BufferIdx other_idx = overlap.buffer_idx;
            if (assignment_.offsets[other_idx] != kNoOffset) {
                continue;
            }
            hatless             = false;
            const Offset height = offset + overlap.effective_size;
            if (min_offsets_[other_idx] >= height) {
                continue;
            }
            offset_changes.push_back({ .buffer_idx = other_idx, .min_offset = min_offsets_[other_idx] });
            min_offsets_[other_idx]     = height;
            const Buffer & other_buffer = problem_.buffers[other_idx];
            Offset         diff         = min_offsets_[other_idx] % other_buffer.alignment;
            if (diff > 0) {
                min_offsets_[other_idx] += other_buffer.alignment - diff;
            }
            if (other_buffer.offset && min_offsets_[other_idx] > *other_buffer.offset) {
                fixed_offset_failure = true;
            }
            if (!params_.unallocated_floor) {
                continue;  // Mutation safe.
            }
            const BufferData & buffer_data = sweep_result_.buffer_data[other_idx];
            for (const SectionSpan & section_span : buffer_data.section_spans) {
                const SectionRange & section_range = section_span.section_range;
                for (SectionIdx s_idx = section_range.lower(); s_idx < section_range.upper(); ++s_idx) {
                    affected_sections.insert(s_idx);
                }
            }
        }
        if (hatless) {
            return std::nullopt;
        }
        return offset_changes;
    }

    // Restores the minimum offsets by reversing any recorded changes.
    void RestoreMinOffsets(const std::vector<OffsetChange> & offset_changes) {
        for (auto c = offset_changes.rbegin(); c != offset_changes.rend(); ++c) {
            min_offsets_[c->buffer_idx] = c->min_offset;
        }
    }

    // Returns 'true' if this partial solution satisfies consistency & inference
    // checks, otherwise 'false'.
    bool Check(const Partition & partition, Offset offset) {
        for (SectionIdx s_idx = partition.section_range.lower(); s_idx < partition.section_range.upper(); ++s_idx) {
            // Note: by construction, the given section_data object is guaranteed to
            // have an element for every index in the partition's section_range.
            auto [floor, total] = section_data_[s_idx];
            if (params_.monotonic_floor) {
                floor = std::max(offset, floor);
            }
            if (params_.section_inference) {
                floor += total;
            }
            if (problem_.capacity < floor) {
                return false;
            }
        }
        return true;
    }

    // Orders unallocated buffers by their minimum possible offset values, using
    // buffer areas as a tie-breaker.
    std::vector<OrderData> ComputeOrdering(const std::vector<PreorderData> & preordering,
                                           const std::vector<OrderData> &    orig_ordering) {
        std::vector<OrderData> ordering;
        for (const auto [offset, preorder_idx] : orig_ordering) {
            const BufferIdx buffer_idx = preordering[preorder_idx].buffer_idx;
            // If this buffer has already been assigned, keep looking.
            if (assignment_.offsets[buffer_idx] != kNoOffset) {
                continue;
            }
            const Offset new_offset = min_offsets_[buffer_idx];
            ordering.push_back({ .offset = new_offset, .preorder_idx = preorder_idx });
        }
        if (params_.dynamic_ordering) {
            absl::c_sort(ordering, kDynamicComparator);
        }
        return ordering;
    }

    // Determines the minimum height of any unallocated buffer ... no other buffer
    // should be assigned to an offset at this value or greater.
    Offset CalcMinHeight(const std::vector<PreorderData> & preordering, const std::vector<OrderData> & ordering) {
        Offset min_height = INT_MAX;
        for (const auto [offset, preorder_idx] : ordering) {
            const BufferIdx buffer_idx = preordering[preorder_idx].buffer_idx;
            const Buffer &  buffer     = problem_.buffers[buffer_idx];
            min_height                 = std::min(min_height, offset + buffer.size);
        }
        return min_height;
    }

    // A recursive depth-first search for buffer offset assignment.  Returns 'kOk'
    // if a feasible solution has been found, otherwise 'kNotFound' or potentially
    // 'kDeadlineExceeded' / 'kAborted'.
    absl::StatusCode SearchSolutions(const Partition &                 partition,
                                     const PreorderingComparator &     preordering_comparator,
                                     const std::vector<PreorderData> & preordering,
                                     const std::vector<OrderData> &    orig_ordering,
                                     Offset                            min_offset,
                                     PreorderIdx                       min_preorder_idx) {
        if (nodes_remaining_ <= 0) {
            return absl::StatusCode::kAborted;
        }
        --nodes_remaining_;
        if (absl::Now() - start_time_ > params_.timeout || cancelled_) {
            return absl::StatusCode::kDeadlineExceeded;
        }
        const std::vector<OrderData> ordering = ComputeOrdering(preordering, orig_ordering);
        if (ordering.empty()) {
            // Store offsets for all the buffers that participate in this partition.
            for (const BufferIdx buffer_idx : partition.buffer_idxs) {
                solution_.offsets[buffer_idx] = assignment_.offsets[buffer_idx];
            }
            return absl::StatusCode::kOk;  // We've reached a leaf node.
        }
        const Offset min_height = CalcMinHeight(preordering, ordering);
        for (const auto [offset, preorder_idx] : ordering) {
            const BufferIdx buffer_idx = preordering[preorder_idx].buffer_idx;
            if (params_.canonical_only) {
                // Buffers should be placed in non-increasing order by area.
                if (offset < min_offset || (offset == min_offset && preorder_idx < min_preorder_idx)) {
                    continue;
                }
            }
            if (params_.check_dominance) {
                // Check if this solution would introduce an unnecessary gap.
                if (offset >= min_height) {
                    continue;
                }
            }
            if (const Buffer & buffer = problem_.buffers[buffer_idx]; buffer.offset) {
                if (offset > *buffer.offset) {
                    continue;
                }
            }
            assignment_.offsets[buffer_idx] = offset;
            absl::flat_hash_set<SectionIdx> affected_sections;
            bool                            fixed_offset_failure = false;
            auto offset_changes = UpdateMinOffsets(buffer_idx, affected_sections, fixed_offset_failure);
            std::vector<SectionChange> section_changes = UpdateSectionData(affected_sections, buffer_idx);
            absl::StatusCode           status_code     = absl::StatusCode::kNotFound;
            if (!fixed_offset_failure && Check(partition, offset)) {
                status_code =
                    params_.dynamic_decomposition ?
                        DynamicallyDecompose(partition, preordering_comparator, preordering, ordering, offset,
                                             preorder_idx, buffer_idx) :
                        SearchSolutions(partition, preordering_comparator, preordering, ordering, offset, preorder_idx);
            }
            RestoreSectionData(section_changes, buffer_idx);
            if (offset_changes) {
                RestoreMinOffsets(*offset_changes);
            }
            assignment_.offsets[buffer_idx] = kNoOffset;  // Mark it unallocated.
            // If a feasible solution *or* timeout, abort search.
            if (status_code != absl::StatusCode::kNotFound) {
                return status_code;
            }
            if (!offset_changes && params_.hatless_pruning) {
                break;
            }
        }
        ++backtracks_;
        return absl::StatusCode::kNotFound;  // No feasible solution found.
    }

    // Decomposes the problem into partitions and solves each independently.  If
    // any subproblem is found to be infeasible, no further search is performed.
    absl::StatusCode DynamicallyDecompose(const Partition &                 partition,
                                          const PreorderingComparator &     preordering_comparator,
                                          const std::vector<PreorderData> & preordering,
                                          const std::vector<OrderData> &    orig_ordering,
                                          Offset                            min_offset,
                                          PreorderIdx                       min_preorder_idx,
                                          BufferIdx                         buffer_idx) {
        solution_.offsets[buffer_idx]                  = assignment_.offsets[buffer_idx];
        // Reduce the cuts between sections spanned by this buffer (and store all
        // zero-cut section indices into 'cutpoints', to be solved separately).
        std::vector<SectionIdx>          cutpoints     = { partition.section_range.lower() };
        const BufferData &               buffer_data   = sweep_result_.buffer_data[buffer_idx];
        const std::vector<SectionSpan> & section_spans = buffer_data.section_spans;
        for (SectionIdx s_idx = section_spans.front().section_range.lower();
             s_idx + 1 < section_spans.back().section_range.upper(); ++s_idx) {
            if (--cuts_[s_idx] == 0) {
                cutpoints.push_back(s_idx + 1);
            }
        }
        absl::StatusCode status_code = absl::StatusCode::kOk;
        if (cutpoints.size() == 1) {
            status_code = SearchSolutions(partition, preordering_comparator, preordering, orig_ordering, min_offset,
                                          min_preorder_idx);
        } else {
            cutpoints.push_back(partition.section_range.upper());
            for (int c_idx = 1; c_idx < cutpoints.size(); ++c_idx) {
                // Determine the range of this sub-partition.
                const SectionRange     section_range = { cutpoints[c_idx - 1], cutpoints[c_idx] };
                // Determine the contents of this sub-partition.
                std::vector<BufferIdx> buffer_idxs;
                for (const BufferIdx other_idx : partition.buffer_idxs) {
                    // A minor optimization (mutants ok).
                    if (assignment_.offsets[other_idx] != kNoOffset) {
                        continue;
                    }
                    const BufferData & other_data  = sweep_result_.buffer_data[other_idx];
                    const SectionRange other_range = { other_data.section_spans.front().section_range.lower(),
                                                       other_data.section_spans.back().section_range.upper() };
                    if (!(other_range.upper() <= section_range.lower() ||
                          section_range.upper() <= other_range.lower())) {
                        buffer_idxs.push_back(other_idx);
                    }
                }
                if (buffer_idxs.empty()) {
                    continue;
                }
                // Create the sub-partition and solve it.
                const Partition sub_partition = { .buffer_idxs = buffer_idxs, .section_range = section_range };
                absl::Status    status        = SubSolve(sub_partition, preordering_comparator);
                if (!status.ok()) {
                    status_code = status.code();
                    break;
                }
            }
        }
        // Restore all section cuts to their previous values.
        for (SectionIdx s_idx = section_spans.front().section_range.lower();
             s_idx + 1 < section_spans.back().section_range.upper(); ++s_idx) {
            ++cuts_[s_idx];
        }
        return status_code;
    }

    const SolverParams & params_;
    const absl::Time     start_time_;
    const Problem &      problem_;
    const SweepResult &  sweep_result_;
    int64_t &            backtracks_;
    std::atomic<bool> &  cancelled_;

    MemorySolution           assignment_;
    MemorySolution           solution_;
    std::vector<Offset>      min_offsets_;
    std::vector<SectionData> section_data_;
    std::vector<CutCount>    cuts_;
    int64_t                  nodes_remaining_ = std::numeric_limits<int64_t>::max();
};  // class SolverImpl

}  // namespace

PreorderingComparator::PreorderingComparator(const PreorderingHeuristic & h) : preordering_heuristic_(h) {}

bool PreorderingComparator::operator()(const PreorderData & a, const PreorderData & b) const {
    for (const char & c : preordering_heuristic_) {
        if (c == 'A' && a.area != b.area) {
            return a.area > b.area;
        }
        if (c == 'C' && a.sections != b.sections) {
            return a.sections > b.sections;
        }
        if (c == 'L' && a.lower != b.lower) {
            return a.lower > b.lower;
        }
        if (c == 'O' && a.overlaps != b.overlaps) {
            return a.overlaps > b.overlaps;
        }
        if (c == 'T' && a.total != b.total) {
            return a.total > b.total;
        }
        if (c == 'U' && a.upper != b.upper) {
            return a.upper > b.upper;
        }
        if (c == 'W' && a.width != b.width) {
            return a.width > b.width;
        }
        if (c == 'Z' && a.size != b.size) {
            return a.size > b.size;
        }
    }
    return a.buffer_idx < b.buffer_idx;
}

Solver::Solver() {}

Solver::Solver(const SolverParams & params) : params_(params) {}

// Calculates partitions, and then solves each subproblem independently.  If
// any subproblem is found to be infeasible, no further search is performed.
absl::StatusOr<MemorySolution> Solver::Solve(const Problem & problem) {
    backtracks_ = 0;  // Reset the backtrack counter.
    cancelled_  = false;
    return SolveWithStartTime(problem, absl::Now());
}

int64_t Solver::get_backtracks() const {
    return backtracks_;
}

void Solver::Cancel() {
    cancelled_ = true;
}

absl::StatusOr<std::vector<BufferIdx>> Solver::ComputeIrreducibleInfeasibleSubset(const Problem & problem) {
    backtracks_                       = 0;  // Reset the backtrack counter.
    cancelled_                        = false;
    const absl::Time       start_time = absl::Now();
    std::vector<bool>      include(problem.buffers.size(), true);
    std::vector<BufferIdx> subset;
    for (auto buffer_idx = 0; buffer_idx < problem.buffers.size(); ++buffer_idx) {
        include[buffer_idx] = false;  // Try removing this buffer from the problem.
        Problem subproblem  = { .capacity = problem.capacity };
        for (BufferIdx idx = 0; idx < problem.buffers.size(); ++idx) {
            if (include[idx]) {
                subproblem.buffers.push_back(problem.buffers[idx]);
            }
        }
        auto solution = SolveWithStartTime(subproblem, start_time);
        if (absl::IsDeadlineExceeded(solution.status())) {
            return solution.status();
        }
        if ((include[buffer_idx] = solution.ok())) {
            subset.push_back(buffer_idx);
        }
    }
    return subset;
}

bool SweepPoint::operator==(const SweepPoint & x) const {
    return buffer_idx == x.buffer_idx && time_value == x.time_value && point_type == x.point_type &&
           window == x.window && endpoint == x.endpoint;
}

bool SweepPoint::operator<(const SweepPoint & x) const {
    // First, order by time, then direction (right vs. left), then buffer idx.
    if (time_value != x.time_value) {
        return time_value < x.time_value;
    }
    if (point_type != x.point_type) {
        return point_type < x.point_type;
    }
    return buffer_idx < x.buffer_idx;
}

bool SectionSpan::operator==(const SectionSpan & x) const {
    return section_range == x.section_range && window == x.window;
}

bool Partition::operator==(const Partition & x) const {
    return buffer_idxs == x.buffer_idxs && section_range == x.section_range;
}

bool Overlap::operator==(const Overlap & x) const {
    return buffer_idx == x.buffer_idx && effective_size == x.effective_size;
}

bool Overlap::operator<(const Overlap & x) const {
    if (buffer_idx != x.buffer_idx) {
        return buffer_idx < x.buffer_idx;
    }
    return effective_size < x.effective_size;
}

bool BufferData::operator==(const BufferData & x) const {
    return section_spans == x.section_spans && overlaps == x.overlaps;
}

bool SweepResult::operator==(const SweepResult & x) const {
    return sections == x.sections && partitions == x.partitions && buffer_data == x.buffer_data;
}

// For a given problem, places all start & end times into a list sorted by time
// value, then point type, then buffer index.  For a buffer with gaps, there are
// six *potential* points of interest:
//
//   A        BC       DE        F
//             |-------|
//   |--------||  gap  ||--------|
//             |-------|
//
// Point 'A' may not need to be created if it's co-occurrent with point 'B',
// points 'C' and 'D' may not need to be created unless there's a window, etc.

// // For a given problem, places all start & end times into a list sorted by time
// // value, then point type, then buffer index.
std::vector<SweepPoint> CreatePoints(const Problem & problem) {
    std::vector<SweepPoint> all_points;
    all_points.reserve(problem.buffers.size() * 2);  // Reserve 2 spots per buffer
    for (auto buffer_idx = 0; buffer_idx < problem.buffers.size(); ++buffer_idx) {
        const Buffer &                 buffer   = problem.buffers[buffer_idx];
        const Lifespan &               lifespan = buffer.lifespan;
        const Window                   window   = { 0, buffer.size };
        std::deque<SweepPoint>         points;
        absl::flat_hash_set<TimeValue> leftTimes, rightTimes;
        // Insert left & right endpoints for all *windowed* gaps.
        for (const Gap & gap : buffer.gaps) {
            if (!gap.window) {
                continue;
            }
            points.push_back({ buffer_idx, gap.lifespan.lower(), SweepkLeft, *gap.window });
            points.push_back({ buffer_idx, gap.lifespan.upper(), SweepkRight, *gap.window });
            leftTimes.insert(gap.lifespan.lower());
            rightTimes.insert(gap.lifespan.upper());
        }
        // If needed, insert new points for the buffer's start & end times.
        if (points.empty() || points.front().time_value != lifespan.lower()) {
            points.push_front({ buffer_idx, lifespan.lower(), SweepkLeft, window });
        }
        if (points.empty() || points.back().time_value != lifespan.upper()) {
            points.push_back({ buffer_idx, lifespan.upper(), SweepkRight, window });
        }
        // Mark the endpoints.
        points.front().endpoint = points.back().endpoint = true;
        rightTimes.insert(lifespan.lower());
        leftTimes.insert(lifespan.upper());
        // Insert left & right endpoints for all *non-windowed* gaps.
        for (const Gap & gap : buffer.gaps) {
            if (gap.window) {
                continue;
            }
            if (!rightTimes.contains(gap.lifespan.lower())) {
                points.push_back({ buffer_idx, gap.lifespan.lower(), SweepkRight, window });
                rightTimes.insert(gap.lifespan.lower());
            }
            if (!leftTimes.contains(gap.lifespan.upper())) {
                points.push_back({ buffer_idx, gap.lifespan.upper(), SweepkLeft, window });
                leftTimes.insert(gap.lifespan.upper());
            }
            leftTimes.insert(gap.lifespan.lower());
            rightTimes.insert(gap.lifespan.upper());
        }
        // Insert left & right endpoints for any implicitly active buffer sections.
        for (const Gap & gap : buffer.gaps) {
            if (!rightTimes.contains(gap.lifespan.lower())) {
                points.push_back({ buffer_idx, gap.lifespan.lower(), SweepkRight, window });
            }
            if (!leftTimes.contains(gap.lifespan.upper())) {
                points.push_back({ buffer_idx, gap.lifespan.upper(), SweepkLeft, window });
            }
        }
        // Add these into the list of all points.
        all_points.insert(all_points.end(), points.begin(), points.end());
    }
    std::sort(all_points.begin(), all_points.end());
    return all_points;
}

// // Maintains an "active" set of buffers to determine disjoint partitions.  For
// // each partition, records the list of buffers + pairwise overlaps + unique
// // cross sections.
SweepResult Sweep(const Problem & problem) {
    SweepResult                   result;
    const auto                    num_buffers = problem.buffers.size();
    const std::vector<SweepPoint> points      = CreatePoints(problem);
    Section                       actives, alive;
    TimeValue                     last_section_time = -1;
    SectionIdx                    last_section_idx  = 0;
    // Create a reverse index (from buffers to sections) for quick lookup.
    result.buffer_data.resize(num_buffers);
    std::vector<SectionIdx> buffer_idx_to_section_start(num_buffers, -1);
    for (const SweepPoint & point : points) {
        const BufferIdx buffer_idx = point.buffer_idx;
        const Buffer &  buffer     = problem.buffers[buffer_idx];
        if (last_section_time == -1) {
            last_section_time = point.time_value;
        }
        if (point.point_type == SweepkRight) {
            // Create a new cross section of buffers if one doesn't yet exist.
            if (last_section_time < point.time_value) {
                last_section_time = point.time_value;
                result.sections.push_back(actives);
            }
            // If it's a right endpoint, remove it from the set of active buffers.
            actives.erase(buffer_idx);
            if (point.endpoint) {
                alive.erase(buffer_idx);
            }
            const SectionRange section_range = { buffer_idx_to_section_start[buffer_idx],
                                                 (int) result.sections.size() };
            const SectionSpan  section_span  = { section_range, point.window };
            result.buffer_data[buffer_idx].section_spans.push_back(section_span);
            // If the alives are empty, the span of this partition is now known.
            if (alive.empty()) {
                result.partitions.back().section_range = { last_section_idx, (int) result.sections.size() };
                last_section_idx                       = result.sections.size();
            }
        }
        if (point.point_type == SweepkLeft) {
            // If it's a left endpoint, check if a new partition should be established
            if (alive.empty()) {
                result.partitions.push_back(Partition());
            }
            // Record any overlaps, and then add this buffer to the set of actives.
            if (point.endpoint) {
                result.partitions.back().buffer_idxs.push_back(buffer_idx);
                for (auto alive_idx : alive) {
                    const Buffer & alive                = problem.buffers[alive_idx];
                    auto           alive_effective_size = alive.effective_size(buffer);
                    if (alive_effective_size) {
                        result.buffer_data[alive_idx].overlaps.insert({ buffer_idx, *alive_effective_size });
                    }
                    auto effective_size = buffer.effective_size(alive);
                    if (effective_size) {
                        result.buffer_data[buffer_idx].overlaps.insert({ alive_idx, *effective_size });
                    }
                }
            }
            actives.insert(buffer_idx);
            // Mutants OK for following line; performance tweak to prevent reinsertion
            if (point.endpoint) {
                alive.insert(buffer_idx);
            }
            buffer_idx_to_section_start[buffer_idx] = result.sections.size();
        }
    }
    return result;
}

absl::StatusOr<MemorySolution> Solver::SolveWithStartTime(const Problem & problem, absl::Time start_time) {
    const SweepResult sweep_result = Sweep(problem);
    SolverImpl        solver_impl(params_, start_time, problem, sweep_result, &backtracks_, cancelled_);
    return solver_impl.Solve();
}

// Calculates the number of "cuts," i.e., buffers that are active between
// adjacent sections.  If there are zero cuts between sections i and i+1, it
// implies that the sections {..., i-2, i-1, i} and {i+1, i+2, ...} may be
// solved separately.
std::vector<CutCount> SweepResult::CalculateCuts() const {
    std::vector<CutCount> cuts(sections.size() - 1);
    for (const BufferData & buffer_data : buffer_data) {
        const std::vector<SectionSpan> & section_spans = buffer_data.section_spans;
        for (SectionIdx s_idx = section_spans.front().section_range.lower();
             s_idx + 1 < section_spans.back().section_range.upper(); ++s_idx) {
            ++cuts[s_idx];
        }
    }
    return cuts;
}

}  // namespace spacemit::storage
