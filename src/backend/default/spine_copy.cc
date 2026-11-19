// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"

namespace spacemit::operator_impl {
namespace {
class CopyItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> &,
                                                    const std::vector<SpineTensorInfo> &,
                                                    const NativeKernelOptions &) override {
        return CreatePreparationDispatch("pd_op.copy");
    }
};
}  // namespace

std::unique_ptr<OperatorItem> CreateCopyItem(void * handle, IRHandleType type) {
    return std::make_unique<CopyItem>(handle, type);
}
}  // namespace spacemit::operator_impl
