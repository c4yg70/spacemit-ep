// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Reduced from upstream .../transforms/general/dead_code_elimination_pass.cc.
// The framework Scope part (erasing variables after DCE) was dropped; this
// migration only erases dead IR ops.

#include "paddle/fluid_meta/pir/transforms/general/dead_code_elimination_pass.h"

#include <cstdint>
#include <vector>

#include <glog/logging.h>

#include "paddle/fluid_meta/pir/dialect/operator/ir/control_flow_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/pir/include/core/block.h"
#include "paddle/pir/include/core/op_trait.h"
#include "paddle/pir/include/core/program.h"
#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {

class DeadCodeEliminationPass : public Pass {
  public:
    DeadCodeEliminationPass() : Pass("dead_code_elimination_pass", 0) {}

    void Run(Operation * op) override {
        int64_t num_erasers{ 0 };
        bool    updated{ true };
        while (updated) {
            int64_t pre_num_erasers = num_erasers;
            EraseOp(*op->GetParentProgram()->block(), &num_erasers);
            updated = pre_num_erasers != num_erasers;
        }
        AddStatistics(num_erasers);
    }

  private:
    void EraseOp(const Block & block, int64_t * num_erasers) {
        std::vector<Operation *> deleted_ops;
        for (auto & op : block) {
            if (op.HasTrait<SideEffectTrait>() || op.isa<paddle::dialect::DataOp>() ||
                op.isa<paddle::dialect::WhileOp>()) {
                continue;
            }
            if (op.use_empty()) {
                deleted_ops.push_back(&op);
            }
        }

        for (auto * op : deleted_ops) {
            op->Erase();
            VLOG(4) << "erase op: " << op->name();
            (*num_erasers)++;
        }

        if (deleted_ops.empty()) {
            for (auto & op : block) {
                for (size_t i = 0; i < op.num_regions(); ++i) {
                    auto & inner_region = op.region(i);
                    for (auto & inner_block : inner_region) {
                        EraseOp(inner_block, num_erasers);
                    }
                }
            }
        } else {
            EraseOp(block, num_erasers);
        }
    }
};

std::unique_ptr<Pass> CreateDeadCodeEliminationPass() {
    return std::make_unique<DeadCodeEliminationPass>();
}

}  // namespace pir

REGISTER_IR_PASS(dead_code_elimination_pass, pir::DeadCodeEliminationPass);
