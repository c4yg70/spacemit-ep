// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Reduced from upstream paddle/fluid/pir/dialect/operator/ir/control_flow_op.h.
// Only WhileOp and AssertOp are kept (the ops the CINN lowering references),
// stripped of the Vjp/InferSymbolicShape/OpYamlInfo interface bases.

#pragma once

#include <vector>

#include "paddle/pir/include/core/block.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/op_base.h"
#include "paddle/pir/include/core/operation_utils.h"

namespace paddle {
namespace dialect {

class WhileOp : public pir::Op<WhileOp> {
  public:
    using Op::Op;

    static const char * name() { return "pd_op.while"; }

    static constexpr uint32_t      attributes_num  = 0;
    static constexpr const char ** attributes_name = nullptr;

    pir::Block & body() { return (*this)->region(0).front(); }

    pir::Value cond() { return operand_source(0); }

    const pir::Block::ArgsType & block_args() { return body().args(); }
};

class AssertOp : public pir::Op<AssertOp> {
  public:
    using Op::Op;
    static const char ERROR_INFO_ATTR_NAME[];

    static const char * name() { return "pd_op.assert"; }

    static constexpr uint32_t attributes_num = 1;
    static const char *       attributes_name[1];

    static void Build(pir::Builder &           builder,   // NOLINT
                      pir::OperationArgument & argument,  // NOLINT
                      pir::Value               cond_,
                      pir::Value               data_,
                      int64_t                  summarize) {
        argument.AddInput(cond_);
        argument.AddInput(data_);
        argument.AddAttribute("summarize", pir::Int64Attribute::get(builder.ir_context(), summarize));
    }

    pir::Value cond() { return operand_source(0); }

    pir::Value data() { return operand_source(1); }
};

}  // namespace dialect
}  // namespace paddle

IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::WhileOp)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::AssertOp)
