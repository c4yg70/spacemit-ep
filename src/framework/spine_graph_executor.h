// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "framework/spine_executor_options.h"
#include "framework/spine_graph.h"

namespace spacemit::framework {
class SpineGraphExecutor {
  public:
    struct RuntimeInputBinding {
        size_t               index;
        SpineGraphIOTensor * tensor;
    };

    SpineGraphExecutor(std::unique_ptr<SpineGraph> graph, const SpineExecutorOptions & options);
    virtual ~SpineGraphExecutor();
    SpineGraphExecutor(const SpineGraphExecutor &)             = delete;
    SpineGraphExecutor & operator=(const SpineGraphExecutor &) = delete;
    virtual void         Compile()                             = 0;

    // JIT backends compile against bound inputs. Default compiles up front
    // and uses this separate entry point only to prepare a concrete shape.
    virtual void PrepareForRun() { Compile(); }

    virtual absl::Status Predict() = 0;
    void                 BindInputs(const std::vector<const DLTensor *> & inputs);
    void                 BindOutputs(const std::vector<const DLTensor *> & outputs);
    void                 SetOrderedInputs(std::vector<std::string> names);
    void                 SetOrderedOutputs(std::vector<std::string> names);

    const std::vector<std::string> & GetOrderedInputs() const { return ordered_inputs_; }

    const std::vector<std::string> & GetOrderedOutputs() const { return ordered_outputs_; }

    const std::vector<RuntimeInputBinding> & GetRuntimeInputs() const { return runtime_input_bindings_; }

    bool                    IsInitializerTensor(const std::string & name) const;
    const DLTensor &        GetOutputInfo(size_t index) const;
    const SpineTensorInfo & GetOutputInfo(const std::string & name) const;
    SpineGraphIOTensor *    GetOutput(const std::string & name) const;
    SpineGraphIOTensor &    Input(const std::string & name) const;
    SpineGraphIOTensor &    Output(const std::string & name) const;

    const SpineGraph & GetGraph() const { return *subgraph_; }

    const std::string & GetGraphName() const { return subgraph_->Name(); }

    int64_t GetThreadNum() const { return options_.num_threads; }

    spert::BackendHandle GetBackendHandle() const { return options_.backend_handle; }

    uint64_t GetCoreInfoU64() const { return options_.core_arch_info.value; }

    SpineCoreArchID GetCoreArchID() const { return options_.core_arch_info.fields.core_arch_id; }

    size_t GetSharedMemSize() const { return spert::backend_info(GetBackendHandle()).shared_mem_size; }

    void SetProfileHandle(core::SpineProfile * profile) { options_.profile = profile; }

    void SetProfileThreadOffset(ptrdiff_t offset) { options_.profile_thread_offset = offset; }

  protected:
    std::vector<int64_t>                                       InputSignature() const;
    void                                                       MaybeDumpSubgraph() const;
    std::unique_ptr<SpineGraph>                                subgraph_;
    SpineExecutorOptions                                       options_;
    std::vector<std::string>                                   ordered_inputs_, ordered_outputs_;
    std::map<std::string, std::unique_ptr<SpineGraphIOTensor>> graph_inputs_, graph_outputs_;

  private:
    std::vector<RuntimeInputBinding> runtime_input_bindings_;
};
}  // namespace spacemit::framework
