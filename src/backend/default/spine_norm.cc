// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"

namespace spacemit::operator_impl {
namespace {
template <auto factory> class NormItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const std::vector<SpineTensorInfo> & outputs,
                                                    const NativeKernelOptions &          options) override {
        if constexpr (std::is_invocable_v<decltype(factory), const OperatorItem &, const std::vector<SpineTensorInfo> &,
                                          const std::vector<SpineTensorInfo> &, const NativeKernelOptions &>) {
            return factory(*this, inputs, outputs, options);
        } else {
            SPINE_EXPECT(outputs.size() == 1, "Normalization requires one output");
            return factory(*this, inputs, outputs.front(), options);
        }
    }
};
}  // namespace

std::unique_ptr<OperatorItem> CreateLayerNormItem(void * handle, IRHandleType type) {
    return std::make_unique<NormItem<CreateLayerNormDispatch>>(handle, type);
}

std::unique_ptr<OperatorItem> CreateRmsNormItem(void * handle, IRHandleType type) {
    return std::make_unique<NormItem<CreateRmsNormDispatch>>(handle, type);
}

std::unique_ptr<OperatorItem> CreateSimplifiedLayerNormItem(void * handle, IRHandleType type) {
    return std::make_unique<NormItem<CreateSimplifiedLayerNormDispatch>>(handle, type);
}

std::unique_ptr<OperatorItem> CreateSkipSimplifiedLayerNormItem(void * handle, IRHandleType type) {
    return std::make_unique<NormItem<CreateSkipSimplifiedLayerNormDispatch>>(handle, type);
}

std::unique_ptr<OperatorItem> CreateInstanceNormItem(void * handle, IRHandleType type) {
    return std::make_unique<NormItem<CreateInstanceNormDispatch>>(handle, type);
}

std::unique_ptr<OperatorItem> CreateBatchNormItem(void * handle, IRHandleType type) {
    return std::make_unique<NormItem<CreateBatchNormDispatch>>(handle, type);
}

std::unique_ptr<OperatorItem> CreateGroupNormItem(void * handle, IRHandleType type) {
    return std::make_unique<NormItem<CreateGroupNormDispatch>>(handle, type);
}
}  // namespace spacemit::operator_impl
