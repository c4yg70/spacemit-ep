// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"
#include "backend/default/spine_spatial.h"

namespace spacemit::operator_impl {
namespace {
class Conv1DTransposeMmt4dItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateConvTransposeDispatch(*this, inputs, output, options);
    }
};

class Conv1DTransposePackWeightItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreatePreparationPackDispatch(*this, inputs, output, options);
    }
};

class Conv2DTransposeMmt4dItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateConvTransposeDispatch(*this, inputs, output, options);
    }
};

class Conv2DTransposePackWeightItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreatePreparationPackDispatch(*this, inputs, output, options);
    }
};

class Conv3DTransposeMmt4dItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateConvTransposeDispatch(*this, inputs, output, options);
    }
};

class Conv3DTransposePackWeightItem final : public OperatorItem {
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

std::unique_ptr<OperatorItem> CreateConv1DTransposeMmt4dItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv1DTransposeMmt4dItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateConv1DTransposePackWeightItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv1DTransposePackWeightItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateConv2DTransposeMmt4dItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv2DTransposeMmt4dItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateConv2DTransposePackWeightItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv2DTransposePackWeightItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateConv3DTransposeMmt4dItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv3DTransposeMmt4dItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateConv3DTransposePackWeightItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv3DTransposePackWeightItem>(handle, type);
}
}  // namespace spacemit::operator_impl
