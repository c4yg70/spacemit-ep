// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"

namespace spacemit::operator_impl {
namespace {
class Shape64Item final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> &,
                                                    const SpineTensorInfo &,
                                                    const NativeKernelOptions &) override {
        return CreateShape64Dispatch();
    }
};
}  // namespace

std::unique_ptr<OperatorItem> CreateShape64Item(void * handle, IRHandleType type) {
    return std::make_unique<Shape64Item>(handle, type);
}
}  // namespace spacemit::operator_impl
