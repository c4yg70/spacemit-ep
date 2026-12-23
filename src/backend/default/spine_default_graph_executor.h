// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/native_kernel.h"
#include "backend/default/spine_default_executor_options.h"
#include "framework/spine_graph_executor.h"

namespace spacemit::operator_impl {
class OperatorItem;

class SpineDefaultGraphExecutor final : public framework::SpineGraphExecutor {
  public:
    SpineDefaultGraphExecutor(std::unique_ptr<framework::SpineGraph>,
                              const framework::SpineExecutorOptions &,
                              const SpineDefaultExecutorOptions & = {});
    ~SpineDefaultGraphExecutor() override;
    void                                       Compile() override;
    void                                       PrepareForRun() override;
    std::unique_ptr<SpineDefaultGraphExecutor> CreateReplica(const std::string & name,
                                                             const framework::SpineExecutorOptions &) const;
    absl::Status                               Predict() override;
    std::string                                DumpProgram() const;
    size_t                                     OperatorCount() const;
    const OperatorItem &                       OperatorAt(size_t) const;
    // Each stage lists OperatorAt indices in worker execution order.
    const std::vector<std::vector<size_t>> &   ExecutionStages() const;
    size_t                                     PreparedConstantCount() const;
    const void *                               PreparedConstantData(size_t index) const;
    size_t                                     AdoptedConstantBytes() const;
    // Active plan logical demand for the unified arena (intermediates + workspaces).
    size_t                                     TemporaryBytes() const;
    // Retained high-water physical capacity of the unified arena for this replica.
    size_t                                     ArenaCapacityBytes() const;
    // Active plan logical peak concurrent aligned workspace demand (already included in TemporaryBytes).
    size_t                                     WorkspaceBytes() const;
    // Count historical plan restorations, excluding consecutive uses of the active plan.
    size_t                                     ShapeCacheHits() const;

  private:
    NativeKernelOptions KernelOptions() const;
    void                Instantiate();
    void                PrepareShape(const std::vector<core::SpineDims> & snapshot, bool use_declared_shapes);
    void                RefreshOutputs();
    void                BindForwardPlan();
    void                ResetCompiledState();
    void                BindRuntimeBuffers(uint32_t workers);
    struct CompiledPartition;
    std::shared_ptr<const CompiledPartition> partition_;
    struct Impl;
    std::unique_ptr<Impl>       impl_;
    SpineDefaultExecutorOptions compile_options_;
};
}  // namespace spacemit::operator_impl
