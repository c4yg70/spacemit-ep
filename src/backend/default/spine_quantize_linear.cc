// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"

namespace spacemit::operator_impl {
namespace {
class QuantizeLinearItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateQuantizeDispatch(*this, inputs, output, options);
    }
};

class DequantizeLinearItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateDequantizeDispatch(*this, inputs, output, options);
    }
};

class RequantizeLinearItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateRequantizationDispatch(*this, inputs, output, options);
    }
};
}  // namespace

std::unique_ptr<OperatorItem> CreateQuantizeLinearItem(void * handle, IRHandleType type) {
    return std::make_unique<QuantizeLinearItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateDequantizeLinearItem(void * handle, IRHandleType type) {
    return std::make_unique<DequantizeLinearItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateRequantizeLinearItem(void * handle, IRHandleType type) {
    return std::make_unique<RequantizeLinearItem>(handle, type);
}
}  // namespace spacemit::operator_impl
