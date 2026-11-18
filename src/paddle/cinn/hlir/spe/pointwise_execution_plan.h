// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/cinn/hlir/spe/pointwise_execution_policy.h"
#include "paddle/cinn/ir/stmt.h"
#include <array>
#include <map>
#include <optional>
#include <vector>

namespace cinn::hlir::spe {
// Actual enclosing For ranges; all coordinates are in iteration units.
struct PointwiseLoopRange {
    ir::Var  variable;
    ir::Expr min, extent;
};

// Geometry comes from the emitted ABI. Pitches are bytes; this profile
// currently admits signed int8 only, so column elements also count bytes.
struct PointwiseExecutionGeometry {
    int64_t                rows{ 0 }, cols{ 0 };
    std::array<int64_t, 3> pitches{};
    std::array<bool, 3>    ddr{};
    int64_t                workers{ 0 };
};

struct PointwiseExecutionPlan {
    int64_t             row_chunk{ 0 };
    int64_t             cols{ 0 };
    int64_t             vector_elements{ 0 };
    std::array<bool, 3> stage{};
    int64_t             scratch_bytes{ 0 };
    double              direct_us{ 0 }, planned_us{ 0 };
};

// No allocation or IR mutation. Unknown/broadcast rectangles are ineligible.
std::optional<PointwiseExecutionGeometry> DescribePointwiseExecution(const Binary2DCall &                    call,
                                                                     const std::vector<PointwiseLoopRange> & loops,
                                                                     const std::array<bool, 3> &             ddr,
                                                                     int64_t                                 workers);
// Ranked profitable candidates. The group coordinator must validate each
// candidate with the complete group lifetime/placement analysis before use.
std::vector<PointwiseExecutionPlan>       PlanPointwiseExecution(const PointwiseExecutionGeometry &    geometry,
                                                                 const framework::TargetCapabilities & caps,
                                                                 const PointwiseExecutionProfile &     profile);

struct MaterializedPointwiseExecution {
    ir::stmt::BlockRef      body;
    std::vector<ir::Buffer> scratch;
};

MaterializedPointwiseExecution MaterializePointwiseExecution(const Binary2DCall &           call,
                                                             const PointwiseExecutionPlan & plan,
                                                             const std::string &            site_name);
}  // namespace cinn::hlir::spe
