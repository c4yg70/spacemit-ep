// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"

namespace spacemit::operator_impl {
std::unique_ptr<ComputeDispatch> SelectUnaryDispatch(const DispatchInputs & args) {
    const auto & output = args.SingleOutput();
    const auto   dtype  = args.inputs.front().dtype;
    if (args.item.GetStringAttribute("precision") == "int8" || (dtype == core::dtype::kInt8 && args.item.HasInput(3))) {
        return CreateUnaryInt8Dispatch(args.item, args.inputs, output, args.options);
    }
    if (args.item.OpType() == "pd_op.clip") {
        return CreateClipDispatch(args.item, args.inputs, output, args.options);
    }
    return CreateUnaryDispatch(args.item, args.inputs, output, args.options);
}
}  // namespace spacemit::operator_impl
