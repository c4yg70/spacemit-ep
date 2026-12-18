// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinn::hlir::framework {

/// One scratch buffer's live range and byte demand, in the group's op-index
/// space. `birth` is the first op that WRITES the buffer; `death` is the last op
/// that READS it. Every level participates on equal footing:
///   A. constant/weight prepack  -> [0, N-1] (held whole)
///   B. op-internal lowering scratch (temp_pack / weight_tcm / temp_im2col /
///      dw_feature_tmp ...)      -> [op, op] (loop-local, naturally reusable)
///   C. intermediate data tiles  -> [producer, last_consumer] (dataflow)
struct SpmdScratchInterval {
    std::string name;
    int64_t     bytes{ 0 };
    int64_t     birth{ 0 };
    int64_t     death{ 0 };
};

/// Physical scratch layout produced by deterministic offline placement over a
/// set of live intervals. Two intervals whose [birth, death] ranges are disjoint
/// may share one byte offset, so `peak_bytes` is the lifetime PEAK (max
/// offset + size), not the sum. This is the single source of truth for both the
/// group's per-worker footprint (dispatch fail-loud check) and the byte offsets
/// CodeGenCSpine binds each buffer to.
struct SpmdAllocationPlan {
    std::unordered_map<std::string, int64_t> offset_by_name;
    int64_t                                  peak_bytes{ 0 };
};

/// Deterministic offline interval allocation with 64-byte TCM alignment.
/// Universal-conflict (full-span resident) intervals are placed first at the
/// arena base so they never fragment transient buffers; the remaining intervals
/// are evaluated under two deterministic orders (largest-first and bottleneck-
/// pressure-first) and the lower-peak layout wins (largest-first breaks ties).
/// Closed lifetimes with shared endpoints overlap. Pure and deterministic:
/// callers in the analysis phase (budget/fits/headroom) and the mechanical alloc
/// pass (offset application) MUST feed it the SAME intervals so their peak and
/// offsets agree exactly.
SpmdAllocationPlan SimulateSpmdAllocation(const std::vector<SpmdScratchInterval> & intervals);

/// Shared byte-placement mechanism; the caller owns the memory domain, its
/// alignment and lifetime epochs. This function has no TCM budget or ownership.
SpmdAllocationPlan SimulateBufferAllocation(const std::vector<SpmdScratchInterval> & intervals, int64_t alignment);

}  // namespace cinn::hlir::framework
