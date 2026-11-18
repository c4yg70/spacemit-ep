// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "utils/utils.h"

namespace spacemit::operators {
struct SpineDefaultLegacyExecutorOptions {
    bool                     disable_float16_epilogue{ false };
    bool                     enable_blocklayout{ false };
    bool                     is_qdq_model{ false };
    int64_t                  dense_accuracy_level{ 0 };
    std::vector<std::string> disable_passes;
};
}  // namespace spacemit::operators
