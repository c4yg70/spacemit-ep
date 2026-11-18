// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include <unordered_set>
#include <vector>
#include "paddle/pir/include/core/block.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/value.h"

namespace pir {
// Shape-only views retain one semantic value version. Copy is deliberately
// excluded: equal values need not have interchangeable writable storage.
bool IsBufferView(const Operation * op);
bool IsInplaceConvAdd(const Operation * op);
Value ExactViewRoot(Value value);
// Inplace results introduce new versions in their residual's storage.
Value InplaceStorageRoot(Value value);
bool CanOverwriteBuffer(Value residual, Operation * at,
                        const std::vector<Value> & outputs,
                        const std::unordered_set<Value> & immutable,
                        const std::vector<Value> & reads);
std::unordered_set<Value> InplaceStorageRoots(const Block & block);
}  // namespace pir
