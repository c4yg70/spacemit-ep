// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/frontend/passes_infer_shape.h"
#include "paddle/frontend/frontend_optimize.h"

#include "paddle/frontend/passes_frontend_common.h"
#include "paddle/frontend/passes_target_specialization.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"

#include "paddle/fluid_meta/pir/transforms/general/qdq_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_propagate_pass.h"

#include "paddle/fluid_meta/pir/dialect/operator/ir/normalization_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_dead_code_elimination_pass.h"
#include "paddle/pir/include/pass/pass_manager.h"

namespace cinn::tile_compiler {

void FrontendOptimizer::InferShape(::pir::Program * program) {
    RunPassesInferShape(program);
}

void FrontendOptimizer::Optimize(SpineGraphImportResult & imported, const common::Target & target,
                                 bool disable_float16_epilogue) {
    for (auto & op : *imported.program->block()) {
        const auto source = imported.operation_sources.find(op.id());
        if (source == imported.operation_sources.end()) continue;
        for (auto result : op.results()) {
            result.set_property(::pir::kSourceNodeProperty,
                                { const_cast<::spacemit::framework::SpineNode *>(source->second), [](void *) {} });
        }
    }
    RunPassesFrontendCommon(imported);
    // Native pointwise and runtime-RHS integer MatMul are Default consumer
    // capabilities. Keep the shared binder's capability set for TileCompiler.
    ::pir::PassManager pm(imported.program->module_op().ir_context());
    auto with_outputs = [&](std::unique_ptr<::pir::Pass> pass) {
        pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &imported.outputs);
        pass->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr, &imported.quantization_context);
        pass->SetNotOwned<std::vector<::pir::Value>>(::pir::kQuantizationInitializersAttr, &imported.initializers);
        return pass;
    };
    pm.AddPass(with_outputs(::pir::CreateQdqPropagatePass(/*default_consumer=*/true)));
    pm.AddPass(with_outputs(::pir::CreateQdqFusionPass([&](const ::pir::Operation * compute, const ::pir::Operation * q) {
        return ::pir::SupportsDefaultReductionQdq(compute, q, imported.quantization_context) ||
               (compute && q && paddle::dialect::IsExtendedNormalization(compute->name())) ||
               ::pir::SupportsRuntimeMatmulQdq(compute, q, imported.quantization_context) ||
               ::pir::SupportsDefaultPointwiseQdq(compute, q, imported.quantization_context);
    })));
    // Max transport may expose a different output encoding; the ordinary
    // binder folds that DQ/Q to requantize without widening its compute set.
    pm.AddPass(with_outputs(::pir::CreateQdqFusionPass()));
    pm.AddPass(with_outputs(::pir::CreateGraphDeadCodeEliminationPass()));
    pm.Run(imported.program.get());
    hlir::framework::RunPassesTargetSpecialization(imported, target, {}, disable_float16_epilogue, /*enable_inplace_conv_add=*/true,
                                                       /*default_consumer=*/true);
    imported.operation_sources.clear();
    const auto collect_sources = [&](auto && self, ::pir::Block & block) -> void {
        for (auto & op : block) {
            for (auto result : op.results()) {
                auto * source = result.property(::pir::kSourceNodeProperty);
                if (source) imported.operation_sources.emplace(op.id(), static_cast<::spacemit::framework::SpineNode *>(source));
            }
            for (uint32_t r = 0; r < op.num_regions(); ++r) {
                for (auto & nested : op.region(r)) self(self, nested);
            }
        }
    };
    collect_sources(collect_sources, *imported.program->block());
    // New constants have SSA-owned data rather than names in the source graph.
    imported.initializer_names.resize(imported.initializers.size());
}

}  // namespace cinn::tile_compiler
