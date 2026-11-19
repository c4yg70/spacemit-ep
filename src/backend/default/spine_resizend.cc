// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"
#include "backend/default/spine_spatial.h"

namespace spacemit::operator_impl {
namespace {
class Resize1DItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateResizeDispatch(*this, inputs, output, options);
    }
};

class Resize2DItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateResizeDispatch(*this, inputs, output, options);
    }
};

class Resize3DItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateResizeDispatch(*this, inputs, output, options);
    }
};
}  // namespace

std::unique_ptr<OperatorItem> CreateResize1DItem(void * handle, IRHandleType type) {
    return std::make_unique<Resize1DItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateResize2DItem(void * handle, IRHandleType type) {
    return std::make_unique<Resize2DItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateResize3DItem(void * handle, IRHandleType type) {
    return std::make_unique<Resize3DItem>(handle, type);
}
}  // namespace spacemit::operator_impl
