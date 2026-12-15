// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"

namespace spacemit::operator_impl {
std::unique_ptr<ComputeDispatch> SelectAssignValueDispatch(const DispatchInputs & args) {
    auto literal = ::paddle::dialect::ReadAssignValueData(args.item.Operation());
    SPINE_EXPECT(args.inputs.empty() && args.outputs.size() == 1 &&
                     args.outputs.front().ElementCount() == literal.count &&
                     static_cast<size_t>(core::DTypeBytes(args.outputs.front().dtype)) == literal.element_bytes,
                 "Default assign_value result metadata differs from its literal");
    return CreatePreparationDispatch(args.item.OpType(), args.outputs.front().dtype, std::move(literal.bytes));
}
}  // namespace spacemit::operator_impl
