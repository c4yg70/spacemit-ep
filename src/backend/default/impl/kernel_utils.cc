// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default/impl/native_kernel_utils.h"

#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
size_t TensorBytes(const TensorSpec & tensor) {
    const auto bytes = core::SpineDTypeToBytes(tensor.dtype);
    if (bytes <= 0) {
        SPINE_THROW_INVALID_ARGUMENT("unsupported native tensor dtype");
    }
    return static_cast<size_t>(detail::Multiply(detail::Product(tensor.shape), bytes));
}

void ValidateDataSlots(const OperatorItem & item, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (!item.HasInput(i)) {
            SPINE_THROW_INVALID_ARGUMENT("missing Default {} data input", item.OpType());
        }
    }
    for (size_t i = count; i < item.InputCount(); ++i) {
        if (item.HasInput(i)) {
            SPINE_THROW_INVALID_ARGUMENT("Default {} quantization encoding is not migrated", item.OpType());
        }
    }
}
}  // namespace spacemit::operator_impl
