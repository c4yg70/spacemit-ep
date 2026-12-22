// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/value.h"

namespace pir {
// Shape-only views retain one semantic value version.
bool IsBufferView(const Operation * op);
Value ExactViewRoot(Value value);
}  // namespace pir
