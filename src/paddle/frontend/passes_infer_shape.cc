// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/frontend/passes_infer_shape.h"

#include "core/spine_exception.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/fluid_meta/pir/transforms/general/shape_inference_pass.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/pir/include/pass/pass_manager.h"

namespace cinn::tile_compiler {
namespace {
void Infer(::pir::Program * program, const ::pir::TensorDataContext * data, ShapePhase phase,
           const ::pir::TensorDataContext::RuntimeDataScope * runtime, ::pir::ShapeInputData * inputs = nullptr) {
    if (!program || (phase == ShapePhase::kPrepare && runtime))
        SPINE_THROW_INVALID_ARGUMENT("Shape inference requires a program and accepts runtime data only while bound");
    ::paddle::dialect::VerifyShapeDeclarations(program->module_op().operation());
    ::pir::PassManager pm(program->module_op().ir_context());
    pm.AddPass(::pir::CreateShapeInferencePass(data, phase == ShapePhase::kBound, runtime, inputs));
    SPINE_EXPECT(pm.Run(program), "PIR shape inference failed");
}
}  // namespace

void RunPassesInferShape(SpineGraphImportResult & graph, ShapePhase phase,
                         const ::pir::TensorDataContext::RuntimeDataScope * runtime) {
    Infer(graph.program.get(), &graph.tensor_data, phase, runtime);
}

void RunPassesInferShape(SpineGraphImportResult & graph, ::pir::ShapeInputData & inputs) {
    Infer(graph.program.get(), &graph.tensor_data, ShapePhase::kPrepare, nullptr, &inputs);
}

void RunPassesInferShape(::pir::Program * program, const ::pir::TensorDataContext * tensor_data) {
    Infer(program, tensor_data, ShapePhase::kPrepare, nullptr);
}

}  // namespace cinn::tile_compiler
