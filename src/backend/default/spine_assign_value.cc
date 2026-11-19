// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"

namespace spacemit::operator_impl {
namespace {
class AssignValueItem final : public OperatorItem {
  public:
    AssignValueItem(void * handle, IRHandleType type) :
        OperatorItem(handle, type),
        operation_(static_cast<::pir::Operation *>(handle)) {}

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const std::vector<SpineTensorInfo> & outputs,
                                                    const NativeKernelOptions &) override {
        auto literal = ::paddle::dialect::ReadAssignValueData(*operation_);
        SPINE_EXPECT(inputs.empty() && outputs.size() == 1 && outputs.front().ElementCount() == literal.count &&
                         static_cast<size_t>(core::DTypeBytes(outputs.front().dtype)) == literal.element_bytes,
                     "Default assign_value result metadata differs from its literal");
        return CreateAssignValueDispatch(std::move(literal.bytes));
    }

  private:
    const ::pir::Operation * operation_;
};
}  // namespace

std::unique_ptr<OperatorItem> CreateAssignValueItem(void * handle, IRHandleType type) {
    SPINE_EXPECT(handle && type == IRHandleType::kPirOperation, "Default assign_value requires a PIR operation");
    return std::make_unique<AssignValueItem>(handle, type);
}
}  // namespace spacemit::operator_impl
