// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/phi_meta/common/scalar.h"

#include <ostream>

namespace paddle::experimental {

bool operator==(const Scalar & lhs, const Scalar & rhs) {
    return lhs.operator==(rhs);
}
bool operator!=(const Scalar & lhs, const Scalar & rhs) {
    return lhs.operator!=(rhs);
}

std::ostream & operator<<(std::ostream & os, const Scalar & s) {
    return os << s.ToString();
}

}  // namespace paddle::experimental
