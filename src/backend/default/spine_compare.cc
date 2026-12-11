// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"

namespace spacemit::operator_impl {
namespace {
class CompareItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        ValidateDataSlots(*this, 2);
        return CreateCompareDispatch(OpType(), inputs[0], inputs[1], output, options);
    }
};
}  // namespace

std::unique_ptr<OperatorItem> CreateCompareItem(void * handle, IRHandleType type) {
    return std::make_unique<CompareItem>(handle, type);
}
}  // namespace spacemit::operator_impl
