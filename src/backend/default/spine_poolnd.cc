// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"
#include "backend/default/spine_spatial.h"

namespace spacemit::operator_impl {
namespace {
class Pool1DMaxItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreatePoolNdWindowDispatch(*this, inputs, output, options);
    }
};

class Pool1DAvgItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreatePoolNdWindowDispatch(*this, inputs, output, options);
    }
};

class Pool3DMaxItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreatePoolNdWindowDispatch(*this, inputs, output, options);
    }
};

class Pool3DAvgItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreatePoolNdWindowDispatch(*this, inputs, output, options);
    }
};

class Pool2DMaxItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateAlgorithmPoolDispatch(*this, inputs, output, options);
    }
};

class Pool2DAvgItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateAlgorithmPoolDispatch(*this, inputs, output, options);
    }
};

class PoolNdGlobalMaxItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateGlobalPoolDispatch(*this, inputs, output, options);
    }
};

class PoolNdGlobalAvgItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateGlobalPoolDispatch(*this, inputs, output, options);
    }
};
}  // namespace

std::unique_ptr<OperatorItem> CreatePool1DMaxItem(void * handle, IRHandleType type) {
    return std::make_unique<Pool1DMaxItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreatePool1DAvgItem(void * handle, IRHandleType type) {
    return std::make_unique<Pool1DAvgItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreatePool3DMaxItem(void * handle, IRHandleType type) {
    return std::make_unique<Pool3DMaxItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreatePool3DAvgItem(void * handle, IRHandleType type) {
    return std::make_unique<Pool3DAvgItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreatePool2DMaxItem(void * handle, IRHandleType type) {
    return std::make_unique<Pool2DMaxItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreatePool2DAvgItem(void * handle, IRHandleType type) {
    return std::make_unique<Pool2DAvgItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreatePoolNdGlobalMaxItem(void * handle, IRHandleType type) {
    return std::make_unique<PoolNdGlobalMaxItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreatePoolNdGlobalAvgItem(void * handle, IRHandleType type) {
    return std::make_unique<PoolNdGlobalAvgItem>(handle, type);
}
}  // namespace spacemit::operator_impl
