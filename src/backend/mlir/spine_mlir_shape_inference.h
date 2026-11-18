// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "framework/spine_graph.h"
#include "framework/spine_tensor_info.h"

namespace spacemit::backend {
struct MlirShapeInput {
    framework::SpineTensorInfo info;
    const void *               data{ nullptr };
};

using MlirShapeInputs = std::map<std::string, MlirShapeInput>;
using MlirTensorInfos = std::map<std::string, framework::SpineTensorInfo>;

// Computes semantic metadata only. No kernels, allocations, packing or nested
// executors are involved. Runtime metadata is written back for MLIR lowerings.
MlirTensorInfos InferMlirGraphShapes(framework::SpineGraph & graph, const MlirShapeInputs & inputs);
}  // namespace spacemit::backend
