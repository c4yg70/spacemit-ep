// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/dialect/operator/transforms/spine_matmul_rows_pass.h"

#include <algorithm>
#include <limits>

#include "paddle/cinn/hlir/framework/target_capabilities.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace cinn::dialect::ir {
namespace {
using ::pir::Block;
using ::pir::BoolAttribute;
using ::pir::Builder;
using ::pir::CreateOpBefore;
using ::pir::Float16Type;
using ::pir::Float32Type;
using ::pir::IsNamed;
using ::pir::MakeTensorType;
using ::pir::ModuleOp;
using ::pir::Operation;
using ::pir::Pass;
using ::pir::QuantizationContext;
using ::pir::ReplaceValueAndOutputs;
using ::pir::StrAttribute;
using ::pir::Value;
using ::pir::ValueDims;
using ::pir::ValueDtype;
using ::pir::kGraphOutputsAttr;
using ::pir::kQuantizationContextAttr;
namespace static_tensor = ::pir::static_tensor;

bool IsOutput(Value value, const std::vector<Value> * outputs) {
    return outputs && std::find(outputs->begin(), outputs->end(), value) != outputs->end();
}

bool FloatPrecision(Operation * op) {
    const auto precision = op->attribute("precision");
    return !precision || (precision.isa<StrAttribute>() && precision.dyn_cast<StrAttribute>().AsString() == "float");
}

bool MatchRows(Operation * op, const QuantizationContext * constants, int64_t * rows) {
    if (!IsNamed(op, "pd_op.matmul") || !constants || op->num_results() != 1 || op->num_operands() < 2 ||
        !FloatPrecision(op) || !constants->IsInitializer(op->operand_source(1))) return false;
    const auto lhs = ValueDims(op->operand_source(0));
    const auto rhs = ValueDims(op->operand_source(1));
    const auto out = ValueDims(op->result(0));
    const auto dtype = ValueDtype(op->operand_source(0));
    if ((!dtype.isa<Float16Type>() && !dtype.isa<Float32Type>()) ||
        ValueDtype(op->operand_source(1)) != dtype || ValueDtype(op->result(0)) != dtype ||
        lhs.size() <= 2 || rhs.size() != 2 || out.size() != lhs.size()) return false;
    // A singleton batch already exposes every row through M. Flattening it
    // would recreate the exporter views removed by MatmulViewFoldPass.
    if (static_tensor::SingletonBatches(lhs)) return false;
    const auto tx = op->attribute("transA");
    const auto ty = op->attribute("transB");
    if ((tx && (!tx.isa<BoolAttribute>() || tx.dyn_cast<BoolAttribute>().data())) ||
        (ty && !ty.isa<BoolAttribute>())) return false;
    const bool transposed_rhs = ty && ty.dyn_cast<BoolAttribute>().data();
    if (rhs[transposed_rhs ? 1 : 0] != lhs.back() || rhs[transposed_rhs ? 0 : 1] != out.back()) return false;
    *rows = 1;
    for (size_t i = 0; i < lhs.size(); ++i) {
        if (lhs[i] <= 0 || out[i] <= 0) return false;
        if (i + 1 == lhs.size()) break;
        if (lhs[i] != out[i] || *rows > std::numeric_limits<int64_t>::max() / lhs[i]) return false;
        *rows *= lhs[i];
    }
    if (*rows > std::numeric_limits<int64_t>::max() / lhs.back() ||
        *rows > std::numeric_limits<int64_t>::max() / out.back()) return false;
    // Gemm C may broadcast by row or batch. Only the existing per-column
    // contract remains unchanged when the activation prefixes are collapsed.
    if (op->num_operands() > 2 && op->operand_source(2) &&
        ValueDims(op->operand_source(2)) != std::vector<int64_t>{ out.back() }) return false;
    return true;
}

// Keep a private, shape-preserving epilogue next to its matrix so later
// specialization still sees MatMul -> activation. Scalar Clip bounds retain
// their independent bindings and may be defined between the two operations.
Operation * PrivateActivation(Operation * mm, const std::vector<Value> * outputs) {
    const auto value = mm->result(0);
    if (!value.HasOneUse() || IsOutput(value, outputs)) return nullptr;
    auto * op = value.use_begin()->owner();
    if ((!IsNamed(op, "pd_op.relu") && !IsNamed(op, "pd_op.clip")) || !FloatPrecision(op) ||
        op->operand_source(0) != value || op->num_results() != 1 ||
        ValueDims(op->result(0)) != ValueDims(value) || ValueDtype(op->result(0)) != ValueDtype(value)) return nullptr;
    for (uint32_t i = 1; i < op->num_operands(); ++i) {
        if (!op->operand_source(i)) continue;
        const auto dims = ValueDims(op->operand_source(i));
        if (!std::all_of(dims.begin(), dims.end(), [](int64_t d) { return d == 1; })) return nullptr;
    }
    return op;
}

class MatmulRowsPass : public Pass {
  public:
    explicit MatmulRowsPass(const common::Target & target)
        : Pass("matmul_rows_pass", 2), caps_(hlir::framework::MakeTargetCapabilities(target)) {}

    bool CanApplyOn(Operation * op) const override { return op->isa<ModuleOp>(); }

    void Run(Operation * module) override {
        auto & block = module->dyn_cast<ModuleOp>().block();
        auto * outputs = Has(kGraphOutputsAttr) ? &Get<std::vector<Value>>(kGraphOutputsAttr) : nullptr;
        auto * constants = Has(kQuantizationContextAttr) ? &Get<QuantizationContext>(kQuantizationContextAttr) : nullptr;
        std::vector<Operation *> matrices;
        for (auto & op : block) {
            if (IsNamed(&op, "pd_op.matmul")) matrices.push_back(&op);
        }
        Builder builder(module->ir_context(), &block);
        for (auto * mm : matrices) {
            int64_t rows = 0;
            if (!MatchRows(mm, constants, &rows)) continue;
            const auto shape = ValueDims(mm->operand_source(0));
            const int64_t m = shape[shape.size() - 2];
            const int64_t batches = rows / m;
            const int64_t mb = hlir::framework::DecideInnerTileMMT4D(caps_, mm).mb;
            // Rewrite only when joining independent batch rows eliminates a
            // padded microblock. Division/remainders avoid rounded-sum overflow;
            // batches * ceil(m/mb) cannot exceed the already validated rows.
            const auto blocks = [mb](int64_t n) { return n / mb + (n % mb != 0); };
            if (batches * blocks(m) <= blocks(rows)) continue;
            const auto original_shape = ValueDims(mm->result(0));
            auto * activation = PrivateActivation(mm, outputs);
            builder.set_insertion_point(mm);
            const auto lhs = builder.Build<paddle::dialect::ReshapeOp>(
                mm->operand_source(0), std::vector<int64_t>{ rows, ValueDims(mm->operand_source(0)).back() });
            std::vector<Value> operands;
            for (uint32_t i = 0; i < mm->num_operands(); ++i) operands.push_back(mm->operand_source(i));
            operands[0] = lhs.result(0);
            const auto matrix_type = MakeTensorType(module->ir_context(), ValueDtype(mm->result(0)),
                                                    { rows, original_shape.back() });
            auto attrs = mm->attributes();
            auto * folded = CreateOpBefore(mm, block, mm->name(), operands, attrs, matrix_type);
            auto * endpoint = mm;
            if (activation) {
                operands.clear();
                for (uint32_t i = 0; i < activation->num_operands(); ++i) operands.push_back(activation->operand_source(i));
                operands[0] = folded->result(0);
                attrs = activation->attributes();
                folded = CreateOpBefore(activation, block, activation->name(), operands, attrs, matrix_type);
                endpoint = activation;
            }
            builder.set_insertion_point(endpoint);
            const auto restored = builder.Build<paddle::dialect::ReshapeOp>(folded->result(0), original_shape);
            // Only an external activation with multiple non-singleton row axes
            // needs the rank-default [batch..., spatial, channel] boundary on
            // the restoring reshape. Single non-singleton row axes (such as
            // sequence-first [S, 1, C]) and producer-defined activations must
            // keep their proven row roles through ordinary reshape propagation
            // instead of overwriting them with a batch/spatial fallback.
            size_t non_singleton_row_axes = 0;
            for (size_t i = 0; i + 1 < original_shape.size(); ++i) {
                if (original_shape[i] > 1) ++non_singleton_row_axes;
            }
            if (non_singleton_row_axes > 1 && !mm->operand_source(0).defining_op()) {
                using Role = paddle::dialect::AxisRole;
                std::vector<Role> roles(original_shape.size(), Role::kBatch);
                roles[roles.size() - 2] = Role::kSpatial;
                roles.back() = Role::kChannel;
                paddle::dialect::SetReshapeResultRoles(restored.operation(), roles);
            }
            ReplaceValueAndOutputs(endpoint->result(0), restored.result(0), outputs);
            if (activation) activation->Erase();
            mm->Erase();
        }
    }

  private:
    hlir::framework::TargetCapabilities caps_;
};

}  // namespace

std::unique_ptr<::pir::Pass> CreateMatmulRowsPass(const common::Target & target) {
    return std::make_unique<MatmulRowsPass>(target);
}

}  // namespace cinn::dialect::ir
