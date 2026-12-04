// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"

namespace spacemit::operator_impl {
namespace {
class MatmulMmt4dItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateMatmulMmt4dDispatch(*this, inputs, output, options);
    }
};

class MatmulMmt4dConstantItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateMatmulMmt4dConstantDispatch(*this, inputs, output, options);
    }
};

class MatmulMmt4dPackWeightItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreatePreparationPackDispatch(*this, inputs, output, options);
    }
};
}  // namespace

std::unique_ptr<OperatorItem> CreateMatmulMmt4dItem(void * handle, IRHandleType type) {
    return std::make_unique<MatmulMmt4dItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateMatmulMmt4dConstantItem(void * handle, IRHandleType type) {
    return std::make_unique<MatmulMmt4dConstantItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateMatmulMmt4dPackWeightItem(void * handle, IRHandleType type) {
    return std::make_unique<MatmulMmt4dPackWeightItem>(handle, type);
}
}  // namespace spacemit::operator_impl
