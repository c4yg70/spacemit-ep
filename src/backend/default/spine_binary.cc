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

std::unique_ptr<ComputeDispatch> SelectBinaryDispatch(const DispatchInputs & args) {
    const auto & output = args.SingleOutput();
    ValidateBinaryGeometry(args.item, args.inputs, output);
    if (args.item.GetStringAttribute("precision") == "int8" || args.item.HasInput(2)) {
        return CreateInt8BinaryDispatch(args.item, args.inputs, output, args.options);
    }
    ValidateDataSlots(args.item, 2);
    return CreateBinaryDispatch(args.item.OpType(), args.inputs[0], args.inputs[1], output, args.options);
}
}  // namespace spacemit::operator_impl
