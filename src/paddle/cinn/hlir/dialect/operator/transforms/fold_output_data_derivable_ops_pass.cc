// Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "paddle/cinn/hlir/dialect/operator/transforms/fold_output_data_derivable_ops_pass.h"

#include <algorithm>
#include <limits>
#include <queue>

#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/utils/general_functions.h"
#include "paddle/pir/include/pattern_rewrite/pattern_rewrite_driver.h"

namespace cinn {
namespace dialect {
namespace ir {

void EraseOpRecursively(pir::Operation *       op,
                        pir::PatternRewriter & rewriter) {  // NOLINT
    std::queue<pir::Operation *>         ops_queue;
    std::unordered_set<pir::Operation *> erased;
    ops_queue.push(op);
    while (!ops_queue.empty()) {
        auto cur_op = ops_queue.front();
        ops_queue.pop();
        if (erased.count(cur_op)) {
            continue;
        }
        bool no_result_used = true;
        for (const pir::Value & op_result : cur_op->results()) {
            if (op_result.use_count() != 0) {
                no_result_used = false;
                break;
            }
        }
        if (no_result_used) {
            for (const pir::Value & operand_source : cur_op->operands_source()) {
                auto producer_op = operand_source.defining_op();
                if (!producer_op) {
                    continue;
                }
                ops_queue.push(producer_op);
            }
            rewriter.EraseOp(cur_op);
            erased.insert(cur_op);
        }
    }
}

class FoldFullAssignValueOpsPattern : public pir::OpRewritePattern<paddle::dialect::AssignValue_Op> {
  public:
    using pir::OpRewritePattern<paddle::dialect::AssignValue_Op>::OpRewritePattern;

    bool MatchAndRewrite(paddle::dialect::AssignValue_Op op, pir::PatternRewriter & rewriter) const override {
        auto * pre_op = op.operand_source(0).defining_op();
        if (!pre_op || !pre_op->isa<paddle::dialect::FullOp>() || !op.operand_source(0).HasOneUse()) {
            return false;
        }
        auto new_assign_value_op = rewriter.Build<paddle::dialect::AssignValueOp>(op.attributes());
        rewriter.ReplaceAllUsesWith(op.result(0), new_assign_value_op->result(0));
        rewriter.EraseOp(op);
        rewriter.EraseOp(pre_op);
        return true;
    }
};

template <typename AssignValueOpType>
class FoldAssignValueCastOpsPattern : public pir::OpRewritePattern<AssignValueOpType> {
  public:
    using pir::OpRewritePattern<AssignValueOpType>::OpRewritePattern;

    bool MatchAndRewrite(AssignValueOpType op, pir::PatternRewriter & rewriter) const override {
        if (op.result(0).use_count() != 1) {
            return false;
        }
        if (op.num_operands() == 1 && op.operand_source(0).use_count() > 1) {
            return false;
        }
        auto cast_op = op.result(0).first_use().owner()->template dyn_cast<paddle::dialect::CastOp>();
        // Replacing the literal's dtype can remove a required conversion before the cast.
        if (!cast_op || cast_op.result(0).type() != op.result(0).type()) {
            return false;
        }
        rewriter.ReplaceAllUsesWith(cast_op.result(0), op.result(0));
        rewriter.EraseOp(cast_op);
        return true;
    }
};

class FoldOutputDataDerivableOps : public pir::RewritePattern {
  private:
    static inline const std::unordered_set<std::string> special_ops = {
        "pd_op.full", "pd_op.assign_value", "pd_op.assign_value_", "pd_op.assign", "pd_op.memcpy",
    };

  public:
    explicit FoldOutputDataDerivableOps(pir::IrContext * context) :
        RewritePattern(MatchAnyOpTypeTag(), 1 /*benefit*/, context, {} /*generated_names*/) {}

    bool MatchAndRewrite(pir::Operation * op, pir::PatternRewriter & rewriter) const override {
        if (special_ops.count(op->name()) || op->num_results() == 0) {
            return false;
        }
        struct ConstantResult {
            pir::Value           result;
            std::vector<int64_t> shape, values;
        };
        std::vector<ConstantResult> constants;
        for (pir::Value result : op->results()) {
            if (result.use_count() == 0) {
                continue;
            }
            if (!result.type().isa<pir::DenseTensorType>()) {
                return false;
            }
            auto & analysis = pir::ShapeAnalysisManager::Instance().Get(op->GetParentProgram());
            const auto & shape_or_data = analysis.GetShapeOrDataForValue(result);
            ConstantResult constant{ result, {}, {} };
            int64_t count = 1;
            for (const auto & dim : shape_or_data.shape()) {
                if (!dim.isa<int64_t>()) {
                    return false;
                }
                const auto extent = dim.dyn_cast<int64_t>();
                if (extent < 0 || (extent > 0 && count > std::numeric_limits<int64_t>::max() / extent)) {
                    return false;
                }
                constant.shape.push_back(extent);
                count *= extent;
            }
            const auto & data = shape_or_data.data();
            if (!data || data->size() != static_cast<uint64_t>(count)) {
                return false;
            }
            constant.values.reserve(data->size());
            for (const auto & item : *data) {
                if (!item.isa<int64_t>()) {
                    return false;
                }
                constant.values.push_back(item.dyn_cast<int64_t>());
            }
            if (!constant.values.empty() &&
                std::all_of(constant.values.begin(), constant.values.end(),
                            [value = constant.values.front()](int64_t item) { return item == value; })) {
                constant.values.resize(1);
            }
            constants.push_back(std::move(constant));
        }
        if (constants.empty()) {
            return false;
        }
        for (const auto & constant : constants) {
            const auto replacement = rewriter.Build<paddle::dialect::AssignValueOp>(
                constant.shape, pir::GetValueDtype(constant.result), constant.values, phi::CPUPlace());
            rewriter.ReplaceAllUsesWith(constant.result, replacement.out());
        }
        EraseOpRecursively(op, rewriter);
        return true;
    }
};

class FoldOutputDataDerivableOpsPass : public pir::PatternRewritePass {
  public:
    FoldOutputDataDerivableOpsPass() : pir::PatternRewritePass("fold_output_data_derivable_ops_pass", 1) {}

    pir::RewritePatternSet InitializePatterns(pir::IrContext * context) override {
        pir::RewritePatternSet ps(context);
        ps.Add<FoldFullAssignValueOpsPattern>(context);
        ps.Add<FoldAssignValueCastOpsPattern<paddle::dialect::AssignValue_Op>>(context);
        ps.Add<FoldAssignValueCastOpsPattern<paddle::dialect::AssignValueOp>>(context);
        ps.Add<FoldOutputDataDerivableOps>(context);
        return ps;
    }

    bool CanApplyOn(pir::Operation * op) const override { return op->num_regions() > 0; }
};

std::unique_ptr<pir::Pass> CreateFoldOutputDataDerivableOpsPass() {
    return std::make_unique<FoldOutputDataDerivableOpsPass>();
}

}  // namespace ir
}  // namespace dialect
}  // namespace cinn
