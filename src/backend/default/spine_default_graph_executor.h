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
    void                 Compile() override;
    absl::Status         Predict() override;
    std::string          DumpProgram() const;
    size_t               OperatorCount() const;
    const OperatorItem & OperatorAt(size_t) const;
    size_t               PreparationOperatorCount() const;
    const OperatorItem & PreparationOperatorAt(size_t) const;
    size_t               TemporaryBytes() const;
    std::vector<size_t>  TemporaryBlockBytes() const;
    size_t               WorkspaceBytes() const;

  private:
    NativeKernelOptions KernelOptions() const;
    void                CompileProgram();
    void                ReCompile(const std::vector<core::SpineDims> & snapshot);
    void                KernelDispatch();
    void                KernelReDispatch();
    void                ResetCompiledState();
    void                BindRuntimeBuffers(uint32_t workers);
    struct Impl;
    std::unique_ptr<Impl>       impl_;
    SpineDefaultExecutorOptions compile_options_;
    std::vector<int64_t>        input_signature_;
};
}  // namespace spacemit::operator_impl
