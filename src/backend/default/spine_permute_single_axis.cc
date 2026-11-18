// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"

namespace spacemit::operator_impl {
namespace {
class PermuteItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<TensorSpec> & inputs,
                                                    const TensorSpec &              output,
                                                    const NativeKernelOptions &     options) override {
        ValidateDataSlots(*this, 1);
        return CreatePermuteDispatch(*this, inputs, output, options);
    }
};

class PermuteExpandSingleAxisItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<TensorSpec> &,
                                                    const TensorSpec &,
                                                    const NativeKernelOptions &) override {
        return CreatePermuteExpandDispatch();
    }
};
}  // namespace

std::unique_ptr<OperatorItem> CreatePermuteItem(void * handle, IRHandleType type) {
    return std::make_unique<PermuteItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreatePermuteExpandSingleAxisItem(void * handle, IRHandleType type) {
    return std::make_unique<PermuteExpandSingleAxisItem>(handle, type);
}
}  // namespace spacemit::operator_impl
