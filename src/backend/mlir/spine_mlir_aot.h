// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "backend/mlir/spine_mlir_shape_inference.h"
#include "backend/mlir/spine_mlir_types.h"

namespace spacemit::epc {
class SpineEpcSink;
struct SpineEpcArtifacts;
}  // namespace spacemit::epc

namespace spacemit::backend {
// Links the MLIR object behind the EPC Forward ABI and exports the resulting
// region. The I/O names and constant slots match the order used by the builder.
void ExportMlirEpcBundle(epc::SpineEpcSink &              sink,
                         const framework::SpineGraph &    graph,
                         const ConstantIndexMap &         constant_indices,
                         const std::vector<std::string> & inputs,
                         const std::vector<std::string> & outputs,
                         const MlirTensorInfos &          infos,
                         const std::filesystem::path &    node_object,
                         const std::string &              entry_symbol,
                         const std::string &              riscv_cxx,
                         const std::string &              ccpkg_dir,
                         epc::SpineEpcArtifacts           artifacts);
}  // namespace spacemit::backend
