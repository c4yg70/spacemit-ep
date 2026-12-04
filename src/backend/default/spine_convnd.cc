// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"
#include "backend/default/spine_spatial.h"

namespace spacemit::operator_impl {
namespace {
class Conv1DIm2colMmt4dItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateConvMmt4dDispatch(*this, inputs, output, options);
    }
};

class Conv1DMmt4dPackWeightItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreatePreparationPackDispatch(*this, inputs, output, options);
    }
};

class Conv2DIm2colMmt4dItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateConvMmt4dDispatch(*this, inputs, output, options);
    }
};

class Conv2DIm2colMmt4dWithBinaryItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateConvMmt4dDispatch(*this, inputs, output, options);
    }
};

class Conv2DMmt4dPackWeightItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreatePreparationPackDispatch(*this, inputs, output, options);
    }
};

class Conv3DIm2colMmt4dItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateConvMmt4dDispatch(*this, inputs, output, options);
    }
};

class Conv3DMmt4dPackWeightItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreatePreparationPackDispatch(*this, inputs, output, options);
    }
};

class Conv1DDirectItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateConv1dDirectDispatch(*this, inputs, output, options);
    }
};

class Conv1DDirectPackWeightItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreatePreparationPackDispatch(*this, inputs, output, options);
    }
};

class Conv2DDirectItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateConv2dDirectDispatch(*this, inputs, output, options);
    }
};

class Conv2DDirectPackWeightItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreatePreparationPackDispatch(*this, inputs, output, options);
    }
};

class Conv2DDwItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateAlgorithmDepthwiseDispatch(*this, inputs, output, options);
    }
};

class Conv2DDwPackWeightItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreatePreparationPackDispatch(*this, inputs, output, options);
    }
};

class Conv2DExpandIm2colMmt4dItem final : public SpatialOperatorItem {
  public:
    using SpatialOperatorItem::SpatialOperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateConvExpandMmt4dDispatch(*this, inputs, output, options);
    }
};

class ColSumItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateColSumDispatch(*this, inputs, output, options);
    }
};

class ColScaleItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateColScaleDispatch(*this, inputs, output, options);
    }
};

class ColsumColscaleHpItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const std::vector<SpineTensorInfo> & outputs,
                                                    const NativeKernelOptions &          options) override {
        return CreateColsumColscaleHpDispatch(*this, inputs, outputs, options);
    }
};

}  // namespace

std::unique_ptr<OperatorItem> CreateConv1DIm2colMmt4dItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv1DIm2colMmt4dItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateConv1DMmt4dPackWeightItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv1DMmt4dPackWeightItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateConv2DIm2colMmt4dItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv2DIm2colMmt4dItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateConv2DMmt4dPackWeightItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv2DMmt4dPackWeightItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateConv3DIm2colMmt4dItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv3DIm2colMmt4dItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateConv3DMmt4dPackWeightItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv3DMmt4dPackWeightItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateConv1DDirectItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv1DDirectItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateConv1DDirectPackWeightItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv1DDirectPackWeightItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateConv2DDirectItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv2DDirectItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateConv2DDirectPackWeightItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv2DDirectPackWeightItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateConv2DDwItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv2DDwItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateConv2DDwPackWeightItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv2DDwPackWeightItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateConv2DExpandIm2colMmt4dItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv2DExpandIm2colMmt4dItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateColSumItem(void * handle, IRHandleType type) {
    return std::make_unique<ColSumItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateColScaleItem(void * handle, IRHandleType type) {
    return std::make_unique<ColScaleItem>(handle, type);
}

std::unique_ptr<OperatorItem> CreateColsumColscaleHpItem(void * handle, IRHandleType type) {
    return std::make_unique<ColsumColscaleHpItem>(handle, type);
}

}  // namespace spacemit::operator_impl

namespace spacemit::operator_impl {
std::unique_ptr<OperatorItem> CreateConv2DIm2colMmt4dWithBinaryItem(void * handle, IRHandleType type) {
    return std::make_unique<Conv2DIm2colMmt4dWithBinaryItem>(handle, type);
}
}  // namespace spacemit::operator_impl
