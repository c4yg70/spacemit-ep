// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "framework/spine_graph.h"
#include "utils/utils.h"

#include "paddle/cinn/hlir/framework/tile_compiler.h"
#include "paddle/frontend/spine_graph_importer.h"

namespace spacemit::framework {

class SpineNode;
}  // namespace spacemit::framework

namespace spacemit::backend {

using ::spacemit::framework::SpineGraphIOTensor;
using ::spacemit::framework::SpineNode;

class SpineTileCompilerSession {
  public:
    struct Binding {
        std::string          name;
        SpineGraphIOTensor * tensor{ nullptr };
    };

    // The fused subgraph's deterministic content hash (CompileOptions::model_hash). It names
    // every symbol the region's generated unit exports and is what the EPC
    // manifest records as the region id: a function of the subgraph, not of the
    // process, so that the same model always compiles to the same DSO.
    uint64_t                                                        region_id{ 0 };
    cinn::tile_compiler::SpineGraphImportResult                     imported;
    std::vector<Binding>                                            runtime_inputs;
    std::vector<Binding>                                            initializers;
    // Tensor descriptors for frontend-folded constants. Their bytes are owned
    // by imported.quantization_context for the entire compiled session.
    std::vector<std::shared_ptr<SpineGraphIOTensor>>                folded_initializers;
    std::vector<Binding>                                            runtime_outputs;
    std::unique_ptr<cinn::hlir::framework::TileCompilerLowerResult> lowered;
    std::vector<int64_t>                                            inferred_shape_key;
    std::vector<int64_t>                                            dispatched_shape_key;
    bool                                                            shape_inferred{ false };
    bool                                                            dispatched{ false };
};
}  // namespace spacemit::backend
