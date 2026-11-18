// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <ostream>
#include <string>
#include <unordered_set>
#include <variant>
#include <vector>

#include "paddle/cinn/hlir/framework/spine_bufferization.h"

namespace cinn::hlir::framework {

struct SpineGroupLoweringResults;

// Coordinates are bytes relative to the frozen Bufferization allocation.
// Different external allocations may alias; their relative base is unknown.
struct SpineStorageAccess {
    SpineBufferId        buffer_id{ 0 };
    SpineBufferOwner     owner{ SpineBufferOwner::kForward };
    int64_t              offset_bytes{ 0 };
    int64_t              element_bytes{ 1 };
    std::vector<int64_t> shape;
    std::vector<int64_t> strides_bytes;
    std::string          name;
};

SpineStorageAccess DescribeSpineStorageAccess(const SpineBufferizationResult & buffers,
                                              const SpineBufferView & view);

bool SpineStorageMayOverlap(const SpineStorageAccess & a, const SpineStorageAccess & b);

struct SpineGroupEffects {
    std::size_t                     group_index{ 0 };
    bool                            has_work{ false };
    bool                            opaque{ false };
    std::vector<SpineStorageAccess> reads;
    std::vector<SpineStorageAccess> writes;
};

// Analyze executable statement IR, including scalar expressions and local
// allocation declarations. Unknown effects stay executable and ordered.
// With no storage plan, accesses remain opaque (useful for emptiness checks).
SpineGroupEffects AnalyzeSpineGroupEffects(const ir::LoweredFunc &          function,
                                           const SpineBufferizationResult * buffers = nullptr);

enum class SpineHazardKind { kRaw, kWar, kWaw, kOpaque, kDumpReady, kDumpComplete };

struct SpineBarrierReason {
    std::size_t     before_group{ 0 };
    std::size_t     after_group{ 0 };
    SpineHazardKind kind{ SpineHazardKind::kOpaque };
    std::string     before_access;
    std::string     after_access;
};

struct SpineRunGroupStep {
    std::size_t group_index;
};

struct SpineBarrierStep {
    std::vector<SpineBarrierReason> reasons;
};

struct SpineDumpGroupStep {
    std::size_t group_index;
};

using SpineExecutionStep = std::variant<SpineRunGroupStep, SpineBarrierStep, SpineDumpGroupStep>;

struct SpineGroupExecutionPlan {
    std::vector<SpineGroupEffects>  effects;
    std::vector<SpineExecutionStep> steps;
    // Extra ABI roots from eliminated groups: external slots and initializers.
    std::unordered_set<std::string> retained_arguments;
    bool                            enable_group_dump{ false };
    void                            Dump(std::ostream & out) const;
};

SpineGroupExecutionPlan BuildSpineGroupExecutionPlan(std::vector<SpineGroupEffects> effects,
                                                     bool                           enable_group_dump = false);
SpineGroupExecutionPlan BuildSpineGroupExecutionPlan(const SpineGroupLoweringResults & groups,
                                                     const SpineBufferizationResult &  buffers,
                                                     bool                              enable_group_dump = false);
// Check executable coverage, ordering, and that every hazard is covered by an
// unconditional planned barrier. Diagnostic synchronization is checked too.
void                    ValidateSpineGroupExecutionPlan(const SpineGroupExecutionPlan & plan);

}  // namespace cinn::hlir::framework
