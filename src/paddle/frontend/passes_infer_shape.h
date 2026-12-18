// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/fluid_meta/pir/transforms/general/tensor_data_context.h"

namespace pir {
class Program;
struct ShapeInputData;
}

namespace cinn::tile_compiler {
struct SpineGraphImportResult;

enum class ShapePhase { kPrepare, kBound };

// Preserve SSA identity. Preparation can retain symbols, binding requires a
// concrete result for every dense value, including each dynamic Reshape.
void RunPassesInferShape(SpineGraphImportResult & graph, ShapePhase phase,
                         const ::pir::TensorDataContext::RuntimeDataScope * runtime = nullptr);

// Only the pre-structure prepare walk can reuse the early folder's immutable inputs.
void RunPassesInferShape(SpineGraphImportResult & graph, ::pir::ShapeInputData & inputs);

// Preparation for pass pipelines and hand-built PIR without an import result.
void RunPassesInferShape(::pir::Program * program, const ::pir::TensorDataContext * tensor_data = nullptr);
}  // namespace cinn::tile_compiler
