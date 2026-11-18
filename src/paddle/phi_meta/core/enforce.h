// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// phi_meta enforce: re-export paddle/common/enforce.h, the bare PADDLE_ENFORCE
// macro, and the phi::enforce namespace (which upstream defines in
// phi/core/enforce.h).

#pragma once

#include "paddle/common/enforce.h"

namespace phi {
namespace enforce {
inline bool is_error(bool stat) {
    return !stat;
}
}  // namespace enforce
}  // namespace phi

#ifndef PADDLE_ENFORCE
#define PADDLE_ENFORCE(COND, ...)      \
    do {                               \
        if (!(COND)) {                 \
            PADDLE_THROW(__VA_ARGS__); \
        }                              \
    } while (0)
#endif
