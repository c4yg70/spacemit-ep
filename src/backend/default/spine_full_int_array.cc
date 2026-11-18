// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"

namespace spacemit::operator_impl {
namespace {
class FullIntArrayItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<TensorSpec> &,
                                                    const std::vector<TensorSpec> &,
                                                    const NativeKernelOptions &) override {
        return CreatePreparationDispatch("pd_op.full_int_array");
    }
};
}  // namespace

std::unique_ptr<OperatorItem> CreateFullIntArrayItem(void * handle, IRHandleType type) {
    return std::make_unique<FullIntArrayItem>(handle, type);
}
}  // namespace spacemit::operator_impl
