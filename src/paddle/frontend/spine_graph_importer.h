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

#include "paddle/fluid_meta/pir/transforms/general/quantization_context.h"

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

enum class ActivationLayout { kChannelsFirst, kChannelsLast };

struct SpineGraphImportOptions {
    // Legacy TileCompiler regions have already undergone layout conversion.
    // The explicit ORT NHWC Conv domain overrides this source-layout default.
    ActivationLayout activation_layout = ActivationLayout::kChannelsLast;
    // TileCompiler retains unit storage plus semantic scalar markers.
    // Consumers that execute logical tensors directly opt into rank zero.
    bool preserve_logical_scalar = false;
    // Default executes BOOL destinations as booleans. The TileCompiler Cast
    // ABI currently accepts only the byte-storage type used by SpineGraph.
    bool preserve_logical_cast_output = false;
};

// Binding names stay aligned with their Value vectors. Synthesized constants
// have an empty source name and are bound through their owned context bytes.
struct SpineGraphImportResult {
    std::unique_ptr<::pir::Program> program;
    std::vector<::pir::Value>       inputs;
    std::vector<::pir::Value>       initializers;
    std::vector<::pir::Value>       outputs;
    ::pir::QuantizationContext      quantization_context;
    std::vector<std::string> input_names;
    std::vector<std::string> initializer_names;
    std::vector<std::string> output_names;
    // Maps canonical PIR symbol names (e.g. "S0") allocated for ONNX input
    // dim_param annotations back to their original ONNX symbolic dim names.
    std::unordered_map<std::string, std::string> symbolic_dim_names;
    // Source graph must outlive this result. IDs avoid allocator-address reuse
    // after structural passes erase operations; semantic compute clones preserve
    // the original source while synthesized auxiliary operations have no source.
    std::unordered_map<uint64_t, const ::spacemit::framework::SpineNode *> operation_sources;
};

/// Converts a SpineGraph into a PIR Program whose operations use canonical
/// pd_op.* names (registered by paddle::dialect::RegisterOperatorDialect). Graph inputs and
/// initializers become block arguments; nodes become operations in
/// topological order.
class SpineGraphImporter {
  public:
    /// Import `graph` and return a new PIR Program together with the graph
    /// input/output values. Throws std::invalid_argument on an unsupported op
    /// type or data type. Quantization folding requires native-endian bytes
    /// for the initializer names it reads; returned context owns those bytes.
    static SpineGraphImportResult Import(
        const ::spacemit::framework::SpineGraph &                   graph,
        const std::unordered_map<std::string, std::vector<uint8_t>> & initializer_data = {},
        SpineGraphImportOptions options = {});

    /// Pre-flight: return the pd_op.* name `onnx_op_type` maps to, or nullptr
    /// if it is unsupported. Lets callers reject a graph before importing.
    static const std::string * LookupPdOp(const std::string & onnx_op_type);
};

}  // namespace tile_compiler
}  // namespace cinn
