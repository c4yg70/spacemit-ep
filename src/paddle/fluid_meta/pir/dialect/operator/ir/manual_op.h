// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Reduced from upstream paddle/fluid/pir/dialect/operator/ir/manual_op.h.
// Only the manual ops the CINN lowering references are kept, and stripped of the
// interface/trait bases (OpYamlInfoInterface / InferMetaInterface / VjpInterface /
// GetKernelTypeForVarInterface / InplaceTrait) that the lowering never calls.

#pragma once

#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"

namespace paddle {
namespace dialect {

class ExpandOp : public pir::Op<ExpandOp> {
  public:
    using Op::Op;

    static const char * name() { return "pd_op.expand"; }

    static constexpr uint32_t      attributes_num  = 0;
    static constexpr const char ** attributes_name = nullptr;

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument,  // NOLINT
                      pir::Value               x,
                      pir::Value               shape) {
        BuildPdOperation(builder, argument, x, shape);
    }

    pir::Value x() { return operand_source(0); }

    pir::Value shape() { return operand_source(1); }

    pir::Value out() { return result(0); }
};

class AssignOut_Op : public pir::Op<AssignOut_Op> {
  public:
    using Op::Op;

    static const char * name() { return "pd_op.assign_out_"; }

    static constexpr uint32_t      attributes_num  = 0;
    static constexpr const char ** attributes_name = nullptr;

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument,  // NOLINT
                      pir::Value               x,
                      pir::Value               output) {
        BuildPdOperation(builder, argument, x, output);
    }

    pir::Value x() { return operand_source(0); }

    pir::Value output() { return operand_source(1); }

    pir::Value out() { return result(0); }
};

class ShapeBroadcastOp : public pir::Op<ShapeBroadcastOp> {
  public:
    using Op::Op;

    static const char * name() { return "pd_op.shape_broadcast"; }

    static constexpr uint32_t      attributes_num  = 0;
    static constexpr const char ** attributes_name = nullptr;

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument,  // NOLINT
                      pir::Value               x,
                      pir::Value               y) {
        BuildPdOperation(builder, argument, x, y);
    }

    pir::Value x() { return operand_source(0); }

    pir::Value y() { return operand_source(1); }

    pir::Value out() { return result(0); }
};

class FusedGemmEpilogueOp : public pir::Op<FusedGemmEpilogueOp> {
  public:
    using Op::Op;

    static const char * name() { return "pd_op.fused_gemm_epilogue"; }

    static constexpr uint32_t      attributes_num  = 0;
    static constexpr const char ** attributes_name = nullptr;

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument,  // NOLINT
                      pir::Value               x,
                      pir::Value               y,
                      pir::Value               bias,
                      pir::AttributeMap        attributes) {
        argument.AddInput(x);
        argument.AddInput(y);
        argument.AddInput(bias);
        argument.AddAttributes(std::move(attributes));
        argument.AddOutput(x.type());
        argument.AddOutput(x.type());
    }

    pir::Value x() { return operand_source(0); }

    pir::Value y() { return operand_source(1); }

    pir::Value bias() { return operand_source(2); }

    pir::Value out() { return result(0); }

    pir::Value reserve_space() { return result(1); }
};

}  // namespace dialect
}  // namespace paddle

IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::ExpandOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::AssignOut_Op)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::ShapeBroadcastOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::FusedGemmEpilogueOp)
