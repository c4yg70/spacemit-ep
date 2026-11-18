// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

namespace spacemit::backend {

enum class SpineMlirConvImplementation {
    Direct,
    Im2Col,
    Depthwise,
    Group,
};

struct SpineMlirConvSelection {
    int64_t group;
    int64_t input_channels;
    int64_t output_channels;
    int64_t kernel_h;
    int64_t kernel_w;
    int64_t stride_h;
    int64_t stride_w;
    int64_t dilation_h;
    int64_t dilation_w;
    bool    weight_is_constant;
    bool    is_f16;
};

SpineMlirConvImplementation SelectSpineMlirConvImplementation(const SpineMlirConvSelection & selection);
const char *                SpineMlirConvImplementationName(SpineMlirConvImplementation implementation);

enum class SpineMlirMatMulImplementation {
    Constant,
    Online,
    Mv,
};

struct SpineMlirMatMulSelection {
    int64_t m;
    bool    b_is_constant;
};

SpineMlirMatMulImplementation SelectSpineMlirMatMulImplementation(const SpineMlirMatMulSelection & selection);
const char *                  SpineMlirMatMulImplementationName(SpineMlirMatMulImplementation implementation);

}  // namespace spacemit::backend
