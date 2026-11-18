// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Per-op, per-axis semantic role tags for the kernel-only path. The role of an
// axis (batch / spatial / channel / reduce / singleton) is the single source of
// truth that downstream consumers — SPMD parallelism, isolation mapping, loop
// schedule, and zero-copy views — all derive from, instead of hand-writing
// `nhwc ? 3 : 1` in three separate places.
//
// AxisRoleInterface is the PIR interface the analysis pass dyn_casts to. It is
// a read-only analysis: it declares an op's output-axis signature without
// rewriting the op.

#pragma once

#include <optional>
#include <vector>

#include "paddle/pir/include/core/op_base.h"
#include "paddle/pir/include/core/operation.h"

namespace paddle {
namespace dialect {

/// The semantic role of a single axis.
enum class AxisRole {
    kBatch,      // batch dimension (N): SPMD does not split, zero-copy may split/merge
    kSpatial,    // spatial dimension (H/W): SPMD may split, zero-copy does not (tiling/halo conflict)
    kChannel,    // channel dimension (C): zero-copy may split/merge
    kReduce,     // reduction axis collapsed to size-1 (the H/W a global pool reduces)
    kSingleton,  // broadcast size-1 axis
};

// A semantic rewrite may preserve a removed operation's output-axis signature
// on its restoring reshape. This declares logical result roles only: it does
// not prove physical contiguity or constrain the reshape's input roles.
inline constexpr char kReshapeResultRolesAttr[] = "result_axis_roles";
// Optional normal reshape attribute: Int32 AxisRole entries in result-axis order.
// Absence declares no roles; an empty array declares a rank-zero result.
void SetReshapeResultRoles(pir::Operation * op, const std::vector<AxisRole> & roles);
std::optional<std::vector<AxisRole>> GetReshapeResultRoles(const pir::Operation * op);
std::optional<std::vector<AxisRole>> GetReshapeResultRoles(const pir::AttributeMap & attrs, pir::Type result_type);
// Validate before inference/rewrites: retired semantic keys are ambiguous because
// old grouped PIR types encoded capacity. No implicit migration is supported.
void VerifyShapeDeclarations(const pir::Operation * root);

/// The per-op output-axis signature. Default implementations return an empty
/// signature ("no axis roles declared"); the analysis pass fails loud when it
/// meets an op with an empty signature instead of silently guessing.
template <typename ConcreteOp>
std::vector<AxisRole> OutputRolesImpl(pir::Operation *) {
    return {};
}

class AxisRoleInterface : public pir::OpInterfaceBase<AxisRoleInterface> {
  public:
    using OutputRolesFn = std::vector<AxisRole> (*)(pir::Operation *);

    struct Concept {
        explicit Concept(OutputRolesFn output_roles) : output_roles(output_roles) {}
        OutputRolesFn output_roles;
    };

    template <typename ConcreteOp>
    struct Model : public Concept {
        static std::vector<AxisRole> OutputRolesModel(pir::Operation * op) {
            return OutputRolesImpl<ConcreteOp>(op);
        }
        Model() : Concept(OutputRolesModel) {}
    };

    AxisRoleInterface(const pir::Operation * op, Concept * impl)
        : pir::OpInterfaceBase<AxisRoleInterface>(op), impl_(impl) {}

    std::vector<AxisRole> OutputRoles(pir::Operation * op) const { return impl_->output_roles(op); }

  private:
    Concept * impl_;
};

}  // namespace dialect
}  // namespace paddle

IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::AxisRoleInterface)
