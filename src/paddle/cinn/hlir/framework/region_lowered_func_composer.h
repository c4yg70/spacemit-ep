// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <vector>

#include "paddle/cinn/hlir/framework/spine_group_lowering.h"
#include "paddle/cinn/hlir/framework/spine_group_execution_plan.h"

namespace cinn::hlir::framework {

/// One output tensor a group writes back to DDR, recorded so the generated
/// EmitC forward body can dump it between groups (compile-option gated). `name`
/// is the buffer name as it appears in the composed function's argument list
/// (BuildSpineEmitCRequest maps it to a slot); `numel`/`elem_bytes` size the
/// byte copy.
struct GroupDumpTensor {
    std::string name;
    int64_t     numel{ 0 };
    int64_t     elem_bytes{ 0 };
};

/// The dump targets of one group, in program order. Empty tensors (e.g. a
/// zero-copy group) mean nothing is dumped for that group.
struct GroupDumpPlan {
    int64_t                       group_index{ 0 };
    std::vector<GroupDumpTensor>  tensors;
};

struct RegionLoweredFuncComposerResult {
    struct ArgumentBinding {
        std::string  name;
        ::pir::Value value;
        bool         output{ false };
    };

    ir::LoweredFunc              func;
    std::size_t                  local_scratch_bytes{ 0 };
    std::vector<ArgumentBinding> argument_bindings;
    // Per-group DDR output tensors, for the compile-option-gated group dump.
    std::vector<GroupDumpPlan>   group_dump_plan;
};

/// Compose independently lowered groups according to a validated execution
/// plan. Only RunGroup steps copy bodies; barriers stay outside tile guards.
class RegionLoweredFuncComposer {
  public:
    RegionLoweredFuncComposer() = default;

    RegionLoweredFuncComposerResult ComposeWithMetadata(const SpineGroupLoweringResults & groups,
                                                        const SpineGroupExecutionPlan & plan,
                                                        bool enable_group_profiling = false) const;

    ir::LoweredFunc Compose(const SpineGroupLoweringResults & groups,
                            const SpineGroupExecutionPlan & plan) const;

};

}  // namespace cinn::hlir::framework
