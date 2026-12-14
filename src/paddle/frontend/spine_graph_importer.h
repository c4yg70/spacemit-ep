// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Frontend entry point: imports a SpineGraph (an ONNX-like region subgraph
// produced by the partitioner) into a Paddle PIR Program.
//
// Shared by Default semantic execution and the TileCompiler pipeline.

#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "paddle/fluid_meta/pir/transforms/general/tensor_data_context.h"

#include "paddle/pir/include/core/program.h"
#include "paddle/pir/include/core/value.h"
#include "spacemit_ep_core.h"

namespace spacemit::framework {
class SpineGraph;
class SpineNode;
}  // namespace spacemit::framework

namespace cinn {
namespace tile_compiler {

::pir::Type DTypeToPirType(DLDataType dtype, ::pir::IrContext * ctx);
DLDataType  PirTypeToDType(::pir::Type dtype);

// Binding names stay aligned with their Value vectors. Synthesized constants
// have an empty source name and are bound through their owned context bytes.
struct SpineGraphImportResult {
    std::unique_ptr<::pir::Program> program;
    std::vector<::pir::Value>       inputs;
    std::vector<::pir::Value>       outputs;
    ::pir::TensorDataContext      tensor_data;
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
    // Maps canonical PIR symbol names (e.g. "S0") allocated for ONNX input
    // dim_param annotations back to their original ONNX symbolic dim names.
    std::unordered_map<std::string, std::string> symbolic_dim_names;
    // Non-owning diagnostic properties on results borrow the source graph.
};

/// Converts a SpineGraph into a PIR Program whose operations use canonical
/// pd_op.* names (registered by paddle::dialect::RegisterOperatorDialect). Graph inputs and
/// initializers become block arguments; nodes become operations in
/// topological order.
class SpineGraphImporter {
  public:
    // Production imports always own the complete, immutable graph payloads.
    static SpineGraphImportResult Import(const ::spacemit::framework::SpineGraph & graph);

    // Analysis fixtures may supply partial sidecars and metadata-only weights.
    // Such a result is not suitable for execution.
    using InitializerData = std::unordered_map<std::string, std::vector<uint8_t>>;
    static SpineGraphImportResult ImportForAnalysis(const ::spacemit::framework::SpineGraph & graph,
                                                    const InitializerData & data = {});

    /// Pre-flight: return the pd_op.* name `onnx_op_type` maps to, or nullptr
    /// if it is unsupported. Lets callers reject a graph before importing.
    static const std::string * LookupPdOp(const std::string & onnx_op_type);
};

}  // namespace tile_compiler
}  // namespace cinn
