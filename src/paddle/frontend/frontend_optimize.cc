// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/frontend/passes_infer_shape.h"
#include "paddle/frontend/frontend_optimize.h"

#include "paddle/frontend/passes_frontend_common.h"
#include "paddle/frontend/passes_target_specialization.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"

namespace cinn::tile_compiler {

void FrontendOptimizer::InferShape(::pir::Program * program) {
    RunPassesInferShape(program);
}

void FrontendOptimizer::Optimize(SpineGraphImportResult & imported, const common::Target & target,
                                 bool disable_float16_epilogue, int64_t dense_accuracy_level) {
    for (auto & op : *imported.program->block()) {
        const auto source = imported.operation_sources.find(op.id());
        if (source == imported.operation_sources.end()) continue;
        for (auto result : op.results()) {
            result.set_property(::pir::kSourceNodeProperty,
                                { const_cast<::spacemit::framework::SpineNode *>(source->second), [](void *) {} });
        }
    }
    FrontendPassOptions frontend_options;
    frontend_options.default_qdq_propagation = true;
    frontend_options.fp32_attention_to_fp16 = (dense_accuracy_level == 1);
    frontend_options.qdq_fusion.default_consumer = true;
    frontend_options.qdq_fusion.dynamic_matmul = true;
    RunPassesFrontendCommon(imported, frontend_options);

    hlir::framework::TargetSpecializationOptions specialization_options;
    specialization_options.disable_float16_epilogue = disable_float16_epilogue;
    specialization_options.enable_inplace_conv_add = true;
    specialization_options.default_consumer = true;
    hlir::framework::RunPassesTargetSpecialization(imported, target, specialization_options);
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
