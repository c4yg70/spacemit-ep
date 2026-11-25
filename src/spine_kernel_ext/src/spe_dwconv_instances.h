// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Row-table DWConv exports only square, symmetric geometries.
#define SPE_DEPTHWISE_GEOMETRIES(VISIT, ...) \
    VISIT(__VA_ARGS__, 3, 1, 1)              \
    VISIT(__VA_ARGS__, 3, 2, 1)              \
    VISIT(__VA_ARGS__, 5, 1, 1)              \
    VISIT(__VA_ARGS__, 5, 2, 1)              \
    VISIT(__VA_ARGS__, 3, 1, 2)              \
    VISIT(__VA_ARGS__, 7, 1, 1)

#define SPE_DEPTHWISE_INSTANCES(VISIT, TYPE, EPILOGUE)  \
    SPE_DEPTHWISE_GEOMETRIES(VISIT, TYPE, EPILOGUE, 16) \
    SPE_DEPTHWISE_GEOMETRIES(VISIT, TYPE, EPILOGUE, 32) \
    SPE_DEPTHWISE_GEOMETRIES(VISIT, TYPE, EPILOGUE, 64) \
    SPE_DEPTHWISE_GEOMETRIES(VISIT, TYPE, EPILOGUE, 128)
