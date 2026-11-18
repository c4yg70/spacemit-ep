// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "backend/spine_compiled_memory.h"
#include "framework/spine_graph_io.h"
#include "speir/Runtime/ABI/SpineMlir.h"

namespace spacemit::backend {
// This is the handle used by generated code. It intentionally has no executor
// pointer: callback lifetime and allocation ownership belong to the backend.
struct SpineMlirRuntimeResources {
    explicit SpineMlirRuntimeResources(const framework::SpineExecutorOptions & options) : memory(options) {}

    SpineCompiledMemory memory;
};

struct MlirMemref {
    explicit MlirMemref(const framework::SpineGraphTensor & tensor);
    SpineMLIRMemref view{};
    core::SpineDims sizes, strides;
};
}  // namespace spacemit::backend
