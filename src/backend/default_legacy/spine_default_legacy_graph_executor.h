// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default_legacy/spine_compute_context.h"
#include "backend/default_legacy/spine_default_legacy_executor_options.h"
#include "backend/default_legacy/spine_operator.h"
#include "backend/default_legacy/spine_tensor.h"
#include "core/spine_memory_planner.h"
#include "framework/spine_graph_executor.h"

namespace spacemit::operators {
using ::spacemit::framework::SpineTensor;

class SpineDefaultLegacyGraphExecutor final : public framework::SpineGraphExecutor {
  public:
    SpineDefaultLegacyGraphExecutor(std::unique_ptr<framework::SpineGraph>    graph,
                                    const framework::SpineExecutorOptions &   options,
                                    const SpineDefaultLegacyExecutorOptions & compile_options = {});
    ~SpineDefaultLegacyGraphExecutor() override;
    void             Compile() override;
    absl::Status     Predict() override;
    bool             IsDynamic();
    void             ReCompile();
    void             MemoryReCompile();
    void             AddKernels();
    void             AddOutputs();
    bool             IsOutput(SpineTensor & tensor);
    OnnxTensorData * GetMemory(SpineTensor & tensor);
    void             SetMemory(SpineTensor & tensor, const OnnxTensorInfo & info, void * buffer);
    void             AllocateOnnxTensorData(OnnxTensorData & data, bool fake_allocate = false);
    void *           AllocateData(size_t size, core::SpineMemoryType type = core::SpineMemoryType::Default);
    void             ReleaseData(void * buffer, core::SpineMemoryType type = core::SpineMemoryType::Default);
    void             AllocateWorkspaceBuffer(size_t size);

    void * GetWorkspaceBuffer() { return workspace_buffer_; }

    SpineDefaultLegacyExecutorOptions * GetCompileOptions() { return &compile_options_; }

    SpineComputeContext * GetComputeContexts() { return spine_compute_contexts_.data(); }

    SpineComputeContext * InitializeComputeContexts();

    utils::spine_hash_map<std::string, OnnxTensorData> & GetIntermediates() { return intermediates_; }

    OnnxTensorData & GetNullTensorDominator() { return null_tensor_dominator_; }

    utils::spine_hash_map<OnnxTensorData *, SpineTensor *> & GetMapOfTensorDataToTensor() {
        return tensordata_to_spine_tensor_;
    }

    SpineOperator * GetOperator(const framework::SpineNode & node) const;
    void            SetOperator(const framework::SpineNode & node, SpineOperator * op);

  private:
    void                              CompileInputs(const utils::spine_hash_map<std::string, OnnxTensorData> & inputs);
    void                              MemoryReCompileSequential();
    void                              MemoryReCompileWithReuse();
    void                              SetMemoryStructure();
    bool                              HasInitializerName(const std::string & name) const;
    const OnnxTensorData *            GetInitializerData(const std::string & name) const;
    void                              BindInitializerData(const std::string & name, const OnnxTensorData & data);
    void                              TrackAllocation(void * data, core::SpineMemoryType type);
    bool                              UntrackAllocation(void * data, core::SpineMemoryType type);
    void                              ReleaseTrackedAllocations();
    void                              LaunchKernelDispatch(SpineOperator & op, spert::Stream & stream);
    SpineDefaultLegacyExecutorOptions compile_options_;
    std::string                       shape_key_;
    std::unordered_set<std::string>   shape_inputs_;
    bool                              failed_{ false };
    bool                              initialized_{ false };
    std::vector<int64_t>              input_signature_;
    std::vector<SpineComputeContext>  spine_compute_contexts_;
    void *                            workspace_buffer_{ nullptr };
    size_t                            workspace_buffer_size_{ 0 };
    utils::spine_hash_map<OnnxTensorData *, SpineTensor *>           tensordata_to_spine_tensor_;
    std::vector<std::unique_ptr<SpineOperator>>                      spine_operators_;
    std::vector<int64_t>                                             spine_operators_execution_order_;
    std::unordered_map<size_t, SpineOperator *>                      operators_by_node_;
    OnnxTensorData                                                   null_tensor_dominator_;
    utils::spine_hash_map<std::string, OnnxTensorData>               inputs_, intermediates_, initializer_views_;
    std::vector<OnnxTensorData *>                                    valid_intermediate_memorys_;
    std::vector<std::pair<void *, size_t>>                           valid_intermediate_buffers_;
    utils::spine_hash_map<std::string, OnnxTensorData *>             outputs_;
    storage::Problem                                                 memory_structure_;
    int64_t                                                          total_buffer_size_{ 0 };
    std::vector<std::pair<std::string, std::pair<int64_t, int64_t>>> buffer_distribution_;
    std::mutex                                                       allocation_mutex_;
    utils::spine_hash_map<void *, core::SpineMemoryType>             tracked_allocations_;
};
}  // namespace spacemit::operators
