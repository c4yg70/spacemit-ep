// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "utils/utils.h"

namespace spacemit::operator_impl {
struct SpineDefaultExecutorOptions {
    static constexpr int64_t kDefaultShapeBucketSize = 5;
    bool                     disable_float16_epilogue{ false };
    bool                     disable_quick_gelu{ false };
    int64_t                  dense_accuracy_level{ 1 };
    int64_t                  shape_bucket_size{ kDefaultShapeBucketSize };
};
}  // namespace spacemit::operator_impl
