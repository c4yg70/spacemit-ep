// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"

namespace spacemit::operator_impl {
namespace {
class DynamicQuantizeItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<TensorSpec> & inputs,
                                                    const std::vector<TensorSpec> & output,
                                                    const NativeKernelOptions &     options) override {
        return CreateDynamicQuantizeDispatch(*this, inputs, output, options);
    }
};
}  // namespace

std::unique_ptr<OperatorItem> CreateDynamicQuantizeItem(void * handle, IRHandleType type) {
    return std::make_unique<DynamicQuantizeItem>(handle, type);
}
}  // namespace spacemit::operator_impl
