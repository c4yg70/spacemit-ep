// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Adapted from upstream .../operator/interface/op_yaml_info.h.

#pragma once

#include <string>
#include <tuple>
#include <vector>

#include "paddle/fluid_meta/pir/dialect/operator/utils/op_yaml_info_util.h"
#include "paddle/pir/include/core/op_base.h"

using OpInfoTuple = std::tuple<std::vector<paddle::dialect::OpInputInfo>,
                               std::vector<paddle::dialect::OpAttributeInfo>,
                               std::vector<paddle::dialect::OpOutputInfo>,
                               paddle::dialect::OpRunTimeInfo,
                               std::string>;

namespace paddle {
namespace dialect {

class OpYamlInfoInterface : public pir::OpInterfaceBase<OpYamlInfoInterface> {
  public:
    struct Concept {
        explicit Concept(OpInfoTuple (*get_op_info)(const std::string & op_name)) : get_op_info_(get_op_info) {}

        OpInfoTuple (*get_op_info_)(const std::string & op_name);
    };

    template <class ConcreteOp> struct Model : public Concept {
        static OpInfoTuple GetOpInfo(const std::string & op_name) { return ConcreteOp::GetOpInfo(); }

        Model() : Concept(GetOpInfo) {}
    };

    OpYamlInfoInterface(const pir::Operation * op, Concept * impl) :
        pir::OpInterfaceBase<OpYamlInfoInterface>(op),
        impl_(impl) {}

    OpInfoTuple GetOpInfo() { return impl_->get_op_info_(operation_->name()); }

  private:
    Concept * impl_;
};

}  // namespace dialect
}  // namespace paddle

IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::OpYamlInfoInterface)
