// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Reduced from upstream paddle/fluid/pir/dialect/operator/ir/manual_op.cc.

#include "paddle/fluid_meta/pir/dialect/operator/ir/manual_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/op_yaml_info.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/control_flow_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/trait/inplace.h"

namespace paddle {
namespace dialect {

const char   AssertOp::ERROR_INFO_ATTR_NAME[] = "error_info";
const char * AssertOp::attributes_name[1]     = { "summarize" };

}  // namespace dialect
}  // namespace paddle

IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::ExpandOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::AssignOut_Op)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::ShapeBroadcastOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::FusedGemmEpilogueOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::WhileOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::AssertOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::OpYamlInfoInterface)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::InplaceTrait)
