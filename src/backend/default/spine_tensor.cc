// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"

namespace spacemit::operator_impl {
namespace {
class CastItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        return CreateCastDispatch(*this, inputs, output, options);
    }
};

class FlattenItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> &,
                                                    const SpineTensorInfo &,
                                                    const NativeKernelOptions &) override {
        return CreateFlattenDispatch();
    }
};

class ReshapeItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> &,
                                                    const SpineTensorInfo &,
                                                    const NativeKernelOptions &) override {
        return CreateReshapeDispatch();
    }
};

class SqueezeItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> &,
                                                    const SpineTensorInfo &,
                                                    const NativeKernelOptions &) override {
        return CreateSqueezeDispatch();
    }
};

class UnsqueezeItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> &,
                                                    const SpineTensorInfo &,
                                                    const NativeKernelOptions &) override {
        return CreateUnsqueezeDispatch();
    }
};

class AssignItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> &,
                                                    const SpineTensorInfo &,
                                                    const NativeKernelOptions &) override {
        return CreateAssignDispatch();
    }
};
}  // namespace

std::unique_ptr<OperatorItem> CreateCastItem(void * h, IRHandleType t) {
    return std::make_unique<CastItem>(h, t);
}

std::unique_ptr<OperatorItem> CreateFlattenItem(void * h, IRHandleType t) {
    return std::make_unique<FlattenItem>(h, t);
}

std::unique_ptr<OperatorItem> CreateReshapeItem(void * h, IRHandleType t) {
    return std::make_unique<ReshapeItem>(h, t);
}

std::unique_ptr<OperatorItem> CreateSqueezeItem(void * h, IRHandleType t) {
    return std::make_unique<SqueezeItem>(h, t);
}

std::unique_ptr<OperatorItem> CreateUnsqueezeItem(void * h, IRHandleType t) {
    return std::make_unique<UnsqueezeItem>(h, t);
}

std::unique_ptr<OperatorItem> CreateAssignItem(void * h, IRHandleType t) {
    return std::make_unique<AssignItem>(h, t);
}

}  // namespace spacemit::operator_impl
