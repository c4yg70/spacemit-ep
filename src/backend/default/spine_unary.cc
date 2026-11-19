// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"

namespace spacemit::operator_impl {
namespace {
class UnaryItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return GetStringAttribute("precision") == "int8" ||
                       (!inputs.empty() && inputs[0].dtype == core::dtype::kInt8 && HasInput(3)) ?
                   CreateUnaryInt8Dispatch(*this, inputs, output, options) :
                   CreateUnaryDispatch(*this, inputs, output, options);
    }
};
}  // namespace

std::unique_ptr<OperatorItem> CreateUnaryItem(void * handle, IRHandleType type) {
    return std::make_unique<UnaryItem>(handle, type);
}
}  // namespace spacemit::operator_impl
