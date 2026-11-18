// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <math.h>

namespace spacemit::operators {

enum ConvPoolShape : size_t { SHAPE_UNKNOWN = 0, SHAPE_1D = 1, SHAPE_2D = 2, SHAPE_3D = 3 };

enum SpineConvDispatchAlgorithm : int64_t {
    SpineConvDispatchNoneEnum         = 0,
    SpineConvDispatchDWConv2DEnum     = 1,
    SpineConvDispatchDirectConv2DEnum = 2,
    SpineConvDispatchMMT4DEnum        = 3,
    SpineConvDispatchMMT4DExpandEnum  = 4
};

enum SpinePoolAlgorithm : int64_t {
    SpinePoolNoneEnum = 0,
    SpinePoolMaxEnum  = 1,
    SpinePoolAvgEnum  = 2,
    SpinePoolSumEnum  = 3
};

enum SpineTransposeDispatchAlgorithm : int64_t {
    SpineTransposeDispatchNoneEnum   = 0,
    SpineTransposeDispatchSingleAxis = 1
};

}  // namespace spacemit::operators
