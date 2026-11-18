// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <vector>

#include "paddle/cinn/common/target.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/axis_role_analysis.h"
#include "paddle/pir/include/core/program.h"
#include "paddle/pir/include/core/value.h"

namespace cinn::utils { class TaskPool; }

namespace cinn::dialect::ir {

/// Stage-6 entry point: rewrite the program so each budget group is a
/// `pd_op.parallel_dispatch` region. The group's DDR boundaries are explicit
/// view ops — every input is wrapped in a `pd_op.extract_tensor` (offsets/sizes
/// = the read sub-slice, identity today) and every output in a
/// `pd_op.insert_tensor` write-back — and the outputs are `cf.yield`ed into the
/// op results, so cross-group values flow as top-level SSA. The grouping
/// decision lives entirely in the IR; there is no side-channel struct.
///
/// The lowering driver reads the materialized regions back off the program
/// directly (`SpineGroupLoweringDriver::Run(program, outputs)`). There is
/// deliberately no `Collect*` pass that would de-sugar the IR into a config
/// struct only to rebuild it in the driver.
///
/// `graph_outputs` is in/out: it is consumed to identify which values are graph
/// outputs, and updated in place so each entry points at the parallel_dispatch
/// result that supersedes the original value (`ReplaceAllUsesWith` rewires the
/// uses but leaves the caller's value handles stale — the caller needs the new
/// handle to bind the external output slot correctly).
///
/// `axis_roles` is the program-level table from RunAxisRoleAnalysis — the SAME
/// facts the lowering consumes. The fusion/tile search reads each anchor's
/// output roles from it; an anchor without an entry fails loud (the analysis is
/// total over the program, so a miss is a wiring bug, never a "treat it as all
/// spatial" situation).
/// `pool` is the TEMPORARY compile pool owned by the caller
/// (TileCompilerLowerWithMetadata); nullptr scores every interval inline. The
/// pool never outlives the compile and is never shared between regions.
void RunGroupCluster(::pir::Program *                          program,
                     std::vector<::pir::Value> &               graph_outputs,
                     const common::Target &                     target,
                     uint32_t                                   num_threads,
                     const cinn::dialect::ir::AxisRoleMap &     axis_roles,
                     cinn::utils::TaskPool *                    pool = nullptr);

}  // namespace cinn::dialect::ir
