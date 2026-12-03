// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"

namespace spacemit::operator_impl {
namespace {
class WhereItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> &,
                                                    const SpineTensorInfo &     output,
                                                    const NativeKernelOptions & options) override {
        return CreateWhereDispatch(output, options);
    }
};
}  // namespace

std::unique_ptr<OperatorItem> CreateWhereItem(void * handle, IRHandleType type) {
    return std::make_unique<WhereItem>(handle, type);
}
}  // namespace spacemit::operator_impl
