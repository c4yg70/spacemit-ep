// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <onnxruntime_c_api.h>

#include "framework/spine_graph.h"

namespace onnxruntime::spacemit::frontend {

struct OrtGraphImportResult {
    std::unique_ptr<::spacemit::framework::SpineGraph> graph;
    // Borrowed only for the current callback. Never stored in SpineGraph.
    std::vector<const OrtNode *>                       nodes_by_spine_index;
    // Valid ONNX features the engine cannot represent must remain on ORT.
    std::map<size_t, std::string>                      unsupported_nodes;
};

struct OrtGraphBindings {
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
};

// Capability graphs may borrow initializer readers until GetCapability returns.
// BorrowForCompile applies only to backends that consume the source during the Compile callback.
enum class OrtImportMode { Owned, Capability, BorrowForCompile };

class OrtGraphImporter {
  public:
    static OrtStatus * Import(const OrtApi &         api,
                              const OrtGraph &       source,
                              OrtGraphImportResult & result,
                              OrtImportMode          mode = OrtImportMode::Owned);
    static OrtStatus * ReadBindings(const OrtApi &                            api,
                                    const OrtNode &                           fused_node,
                                    const ::spacemit::framework::SpineGraph & graph,
                                    OrtGraphBindings &                        result);
};

}  // namespace onnxruntime::spacemit::frontend
