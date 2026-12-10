// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <memory>
#include "paddle/pir/include/pass/pass.h"

namespace pir {

// Fold Shape/Slice/Concat-derived dynamic shape operands of pd_op.reshape into
// static Int64Array shape attributes (using 0 to copy matching input axes).
std::unique_ptr<::pir::Pass> CreateShapeReshapeFoldPass();

}  // namespace pir
