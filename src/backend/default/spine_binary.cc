// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"

namespace spacemit::operator_impl {
void ValidateBinaryGeometry(const OperatorItem &                 item,
                            const std::vector<SpineTensorInfo> & inputs,
                            const SpineTensorInfo &              output) {
    // Canonical PRelu broadcasts slope into X, never X into slope. Validate
    // the concrete geometry again when previously symbolic dimensions bind.
    if (item.OpType() == "pd_op.prelu" &&
        (inputs.size() < 2 || inputs[1].shape.size() > inputs[0].shape.size() || output.shape != inputs[0].shape)) {
        SPINE_THROW_INVALID_ARGUMENT("pd_op.prelu slope must broadcast into the data shape");
    }
}

namespace {
class BinaryItem final : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) override {
        ValidateBinaryGeometry(*this, inputs, output);
        if (GetStringAttribute("precision") == "int8" || HasInput(2)) {
            return CreateInt8BinaryDispatch(*this, inputs, output, options);
        }
        ValidateDataSlots(*this, 2);
        return CreateBinaryDispatch(OpType(), inputs[0], inputs[1], output, options);
    }
};
}  // namespace

std::unique_ptr<OperatorItem> CreateBinaryItem(void * handle, IRHandleType type) {
    return std::make_unique<BinaryItem>(handle, type);
}

}  // namespace spacemit::operator_impl
