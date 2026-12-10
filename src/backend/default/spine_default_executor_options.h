// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "utils/utils.h"

namespace spacemit::operator_impl {
struct SpineDefaultExecutorOptions {
    bool    disable_float16_epilogue{ false };
    int64_t dense_accuracy_level{ 0 };
};
}  // namespace spacemit::operator_impl
