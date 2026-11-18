// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Minimal CPU execution context for the generic scalar kernels.

#pragma once

#include "paddle/phi_meta/common/place.h"

namespace phi {

struct CPUContext {
    CPUContext() = default;

    explicit CPUContext(const CPUPlace &) {}

    const CPUPlace & GetPlace() const { return place_; }

  private:
    CPUPlace place_;
};

}  // namespace phi
