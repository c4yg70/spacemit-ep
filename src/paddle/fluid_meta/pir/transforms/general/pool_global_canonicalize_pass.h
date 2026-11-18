// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/pir/include/pass/pass.h"

namespace pir {
std::unique_ptr<Pass> CreatePoolGlobalCanonicalizePass();
}  // namespace pir
