// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "backend/mlir/spine_mlir_executor_options.h"
#include "backend/mlir/spine_mlir_shape_inference.h"
#include "backend/mlir/spine_mlir_types.h"
#include "framework/spine_graph_executor.h"
#include "speir/Runtime/ABI/SpineMlir.h"

namespace mlir {
class ModuleOp;
}

namespace spacemit::backend {
struct SpineMlirRuntimeResources;

class SpineMlirGraphExecutor final : public framework::SpineGraphExecutor {
  public:
    SpineMlirGraphExecutor(std::unique_ptr<framework::SpineGraph>  graph,
                           const framework::SpineExecutorOptions & options,
                           const SpineMlirExecutorOptions &        mlir_options = {});
    ~SpineMlirGraphExecutor() override;
    void         Compile() override;
    absl::Status Predict() override;

  private:
    void         BuildModule(const MlirTensorInfos & infos);
    void         CompileMlirSo(mlir::ModuleOp module, const MlirTensorInfos & infos);
    void         LoadMlirSo();
    void         UnloadMlirSo();
    absl::Status RunSynchronous(spert::Stream & stream);

    SpineMlirExecutorOptions                   mlir_options_;
    std::unique_ptr<SpineMlirRuntimeResources> resources_;
    SpineMlirRuntimeContext                    runtime_ctx_{
        SPINE_MLIR_ABI_VERSION,
        0,
        0,
        0,
                           { 0, 0, 0, 0 }
    };
    std::vector<int64_t>     compiled_signature_;
    std::vector<std::string> runtime_inputs_, runtime_outputs_;
    ConstantIndexMap         constant_index_map_;
    std::string              mlir_entry_symbol_, mlir_module_path_, mlir_so_path_;
    void *                   mlir_so_handle_{ nullptr };
    SpineMlirBindConstFn     mlir_bind_const_fn_{ nullptr };
    SpineMlirRunFn           mlir_run_fn_{ nullptr };
    bool                     constants_bound_{ false };
    bool                     failed_{ false };
};
}  // namespace spacemit::backend
