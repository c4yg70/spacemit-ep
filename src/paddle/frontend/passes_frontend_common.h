// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/frontend/spine_graph_importer.h"

namespace cinn::tile_compiler {

struct QdqFusionOptions {
    // Controls explicit QdqFusionPass registrations, not composite matching or
    // separately scheduled quantization legalization/propagation passes.
    bool enabled{true};
    bool default_consumer{false};
    bool dynamic_matmul{false};
};

struct FrontendPassOptions {
    bool infer_shapes{true};
    bool default_qdq_propagation{false};
    bool fp32_attention_to_fp16{false};
    QdqFusionOptions qdq_fusion;
};

// Structural passes only. Applies options.enabled to the shared binder;
// consumer-specific fusion and propagation belong to RunPassesFrontendCommon.
void RunPassesFrontendStructure(::pir::Program * program,
                                const std::vector<::pir::Value> & graph_outputs,
                                ::pir::QuantizationContext * constants = nullptr,
                                std::vector<::pir::Value> * initializers = nullptr,
                                const std::vector<::pir::Value> * graph_inputs = nullptr,
                                const QdqFusionOptions & options = {},
                                bool fp32_attention_to_fp16 = false);

// Shared semantic pipeline: optional shape inference, structural optimization,
// optional shape inference, then the requested consumer-specific QDQ tail.
// Graph ports and initializer handles are updated when passes replace their SSA values.
void RunPassesFrontendCommon(::pir::Program * program,
                             const std::vector<::pir::Value> & graph_outputs,
                             ::pir::QuantizationContext * constants = nullptr,
                             std::vector<::pir::Value> * initializers = nullptr,
                             const std::vector<::pir::Value> * graph_inputs = nullptr,
                             const FrontendPassOptions & options = {});
void RunPassesFrontendCommon(SpineGraphImportResult & imported, const FrontendPassOptions & options = {});

}  // namespace cinn::tile_compiler
