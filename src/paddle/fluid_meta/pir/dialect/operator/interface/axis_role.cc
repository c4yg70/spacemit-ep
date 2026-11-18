// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"

#include "paddle/common/enforce.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"

namespace paddle::dialect {
namespace {

void ValidateRoles(pir::Type result_type, const std::vector<AxisRole> & roles) {
    const auto type = result_type.dyn_cast<pir::DenseTensorType>();
    PADDLE_ENFORCE_EQ(type && static_cast<size_t>(type.dims().size()) == roles.size(), true,
                      ::common::errors::InvalidArgument("reshape result roles must match its dense result rank"));
    for (const auto role : roles) {
        PADDLE_ENFORCE_EQ(role == AxisRole::kBatch || role == AxisRole::kSpatial || role == AxisRole::kChannel ||
                              role == AxisRole::kReduce || role == AxisRole::kSingleton, true,
                          ::common::errors::InvalidArgument("reshape result contains an invalid axis role"));
    }
}

void RequireReshape(const pir::Operation * op) {
    PADDLE_ENFORCE_EQ(op->name() == "pd_op.reshape" && op->num_results() == 1, true,
                      ::common::errors::InvalidArgument("explicit result roles require a single-result reshape"));
}

}  // namespace

void SetReshapeResultRoles(pir::Operation * op, const std::vector<AxisRole> & roles) {
    RequireReshape(op);
    PADDLE_ENFORCE_EQ(op->HasAttribute("spine.reshape_result_roles"), false,
                      ::common::errors::InvalidArgument("legacy reshape roles are unsupported; regenerate the PIR"));
    ValidateRoles(op->result(0).type(), roles);
    std::vector<pir::Attribute> attrs;
    for (auto role : roles) attrs.push_back(pir::Int32Attribute::get(op->ir_context(), static_cast<int32_t>(role)));
    op->set_attribute(kReshapeResultRolesAttr, pir::ArrayAttribute::get(op->ir_context(), attrs));
}

std::optional<std::vector<AxisRole>> GetReshapeResultRoles(const pir::AttributeMap & attributes, pir::Type result_type) {
    PADDLE_ENFORCE_EQ(attributes.count("spine.reshape_result_roles"), 0UL,
                      ::common::errors::InvalidArgument("legacy reshape roles are unsupported; regenerate the PIR"));
    const auto found = attributes.find(kReshapeResultRolesAttr);
    if (found == attributes.end()) return std::nullopt;
    const auto attrs = found->second.dyn_cast<pir::ArrayAttribute>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(attrs), true,
                      ::common::errors::InvalidArgument("reshape result roles must be an array"));
    std::vector<AxisRole> roles;
    for (auto attr : attrs.AsVector()) {
        const auto role = attr.dyn_cast<pir::Int32Attribute>();
        PADDLE_ENFORCE_EQ(static_cast<bool>(role), true,
                          ::common::errors::InvalidArgument("reshape result role must be an int32 enum"));
        roles.push_back(static_cast<AxisRole>(role.data()));
    }
    ValidateRoles(result_type, roles);
    return roles;
}

std::optional<std::vector<AxisRole>> GetReshapeResultRoles(const pir::Operation * op) {
    PADDLE_ENFORCE_EQ(op->HasAttribute("spine.reshape_result_roles"), false,
                      ::common::errors::InvalidArgument("legacy reshape roles are unsupported; regenerate the PIR"));
    if (!op->HasAttribute(kReshapeResultRolesAttr)) return std::nullopt;
    RequireReshape(op);
    return GetReshapeResultRoles(op->attributes(), op->result(0).type());
}

void VerifyShapeDeclarations(const pir::Operation * root) {
    PADDLE_ENFORCE_EQ(root->HasAttribute("spine.logical_result_shapes"), false,
                      ::common::errors::InvalidArgument("legacy logical shape metadata is unsupported; regenerate the PIR"));
    (void)GetReshapeResultRoles(root);
    for (const auto & region : *root)
        for (const auto & block : region)
            for (const auto & op : block) VerifyShapeDeclarations(&op);
}

}  // namespace paddle::dialect

IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::AxisRoleInterface)
