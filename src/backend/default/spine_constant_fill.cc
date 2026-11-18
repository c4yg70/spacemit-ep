// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"

namespace spacemit::operator_impl {
namespace {
class ConstantFillItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<TensorSpec> &,
                                                    const std::vector<TensorSpec> &,
                                                    const NativeKernelOptions &) override {
        return CreatePreparationDispatch("pd_op.constant_fill");
    }
};
}  // namespace

std::unique_ptr<OperatorItem> CreateConstantFillItem(void * handle, IRHandleType type) {
    return std::make_unique<ConstantFillItem>(handle, type);
}
}  // namespace spacemit::operator_impl
