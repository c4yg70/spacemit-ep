// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include "backend/default_legacy/spine_operator.h"
#include "spacemit_ep_plugin.h"

namespace spacemit {
namespace plugin {

// ============================================================================
// PluginPredictDispatch — adapter that calls user_operator_->Predict().
// Used when a plugin provides computation via Predict() instead of a
// standalone SpineComputeDispatch.
// ============================================================================

class PluginPredictDispatch : public ::spacemit::operators::SpineComputeDispatch {
  public:
    /// @param bridge  PluginOperatorBridge whose user_operator_->Predict() to call.
    ///                Must outlive this dispatch.
    PluginPredictDispatch(::spacemit::operators::SpineDefaultLegacyGraphExecutor & executor,
                          PluginOperatorBridge *                                   bridge);

    void Dispatch(::spacemit::operators::SpineDefaultLegacyGraphExecutor & executor,
                  ::spacemit::operators::SpineOperator *                   op) override;
    void operator()(::spacemit::operators::SpineComputeContext *       context,
                    ::spacemit::operators::SpineOperatorPackedTensor * input_tensors,
                    int64_t                                            input_tensor_size,
                    ::spacemit::operators::SpineOperatorPackedTensor * output_tensors,
                    int64_t                                            output_tensor_size,
                    void *                                             prologue_args,
                    void *                                             epilogue_args) override;

    void ReDispatch(::spacemit::operators::SpineDefaultLegacyGraphExecutor & executor,
                    ::spacemit::operators::SpineOperator *                   op) override;
    bool Support(::spacemit::operators::SpineDefaultLegacyGraphExecutor & executor,
                 ::spacemit::operators::SpineOperator *                   op) override;
    bool SpecialLayout(::spacemit::operators::SpineDefaultLegacyGraphExecutor & executor,
                       ::spacemit::operators::SpineOperator *                   op) override;
    void ReCompileLayout(::spacemit::operators::SpineDefaultLegacyGraphExecutor & executor,
                         ::spacemit::operators::SpineOperator *                   op) override;
    void ReCompileLayoutPost(::spacemit::operators::SpineDefaultLegacyGraphExecutor & executor,
                             ::spacemit::operators::SpineOperator *                   op) override;

  private:
    PluginOperatorBridge * bridge_;
};

// ============================================================================
// 插件算子桥接类（继承 SpineOperator）
// ============================================================================

class PluginOperatorBridge : public ::spacemit::operators::SpineOperator {
  public:
    using OperatorFactory = std::function<std::unique_ptr<SpineCustomOperator>()>;

    PluginOperatorBridge(::spacemit::operators::SpineDefaultLegacyGraphExecutor & subgraph_executor,
                         ::spacemit::framework::SpineNode &                       node,
                         OperatorFactory                                          factory,
                         PluginOperatorKind kind = PluginOperatorKind::FullOperator);

    ~PluginOperatorBridge() override;

    // Accessors for C API wrappers
    SpinePluginNode & GetPluginNode() { return plugin_node_; }

    SpinePluginTensor & GetInputTensorWrapper(size_t index) { return input_tensors_wrapper_[index]; }

    SpinePluginTensor & GetOutputTensorWrapper(size_t index) { return output_tensors_wrapper_[index]; }

    size_t GetInputTensorCount() const { return input_tensors_wrapper_.size(); }

    size_t GetOutputTensorCount() const { return output_tensors_wrapper_.size(); }

    ::spacemit::operators::SpineDefaultLegacyGraphExecutor * GetCurrentExecutor() const { return current_executor_; }

    // Thread-context accessors for SpinePluginContext
    ptrdiff_t GetCurrentTid() const { return current_tid_; }

    ptrdiff_t GetCurrentTnum() const { return current_tnum_; }

    ptrdiff_t GetCurrentTidOffset() const { return current_tid_offset_; }

    void Compile(::spacemit::operators::SpineDefaultLegacyGraphExecutor & subgraph_executor) override;
    void ReCompile(::spacemit::operators::SpineDefaultLegacyGraphExecutor & subgraph_executor) override;
    void KernelDispatch(::spacemit::operators::SpineDefaultLegacyGraphExecutor & subgraph_executor) override;
    void Predict(::spacemit::operators::SpineComputeContext * context) override;

    /// Returns true if a plugin-provided dispatch is active (never a NoOp stub).
    bool HasPluginDispatch() const override { return has_user_dispatch_; }

    /// Returns the plugin operator kind.
    PluginOperatorKind GetKind() const { return kind_; }

    /// Access the user operator for dispatch adapters.
    SpineCustomOperator * GetUserOperator() const { return user_operator_.get(); }

    /// Access the plugin context (for dispatch adapters bridging to SpineCustomDispatch).
    SpinePluginContext & GetPluginContext() { return plugin_context_; }

    /// Refresh the thread-context fields (tid/tnum/offset) from a compute context.
    /// Called by dispatch adapters before invoking user compute code.
    void UpdateThreadContext(::spacemit::operators::SpineComputeContext * context);

    /// Re-point the bridge's packed input/output tensors at the live tensors the
    /// EP passes into compute. For Track 2 overlays the native operator owns the
    /// memory-planned tensors, so the bridge's own bindings (captured at overlay
    /// creation, before final memory planning) can be stale. The plugin wrappers
    /// hold pointers into input_tensors_/output_tensors_, so updating those in
    /// place keeps the wrappers valid without re-resizing.
    void SyncTensorsFromCompute(::spacemit::operators::SpineOperatorPackedTensor * input_tensors,
                                int64_t                                            input_tensor_size,
                                ::spacemit::operators::SpineOperatorPackedTensor * output_tensors,
                                int64_t                                            output_tensor_size);

    /// Custom dispatch installed by the user via SpinePluginContext::SetCustomDispatch().
    /// When set, PluginPredictDispatch calls custom_dispatch_->operator()() instead of Predict().
    /// Owned by the bridge after SetCustomDispatch(); released with the bridge unless
    /// the internal compute dispatch is transferred to a native operator.
    std::unique_ptr<SpineCustomDispatch> custom_dispatch_;

  private:
    /// Bind existing input/output tensors from the executor (no shape inference, no SetMemory).
    /// Used for DispatchOnly plugins after the native operator has set up output memory.
    void BindExistingTensors(::spacemit::operators::SpineDefaultLegacyGraphExecutor & subgraph_executor);

    std::unique_ptr<SpineCustomOperator>                     user_operator_;
    SpinePluginContext                                       plugin_context_;
    SpinePluginNode                                          plugin_node_;
    std::vector<SpinePluginTensor>                           input_tensors_wrapper_;
    std::vector<SpinePluginTensor>                           output_tensors_wrapper_;
    ptrdiff_t                                                current_tid_        = 0;
    ptrdiff_t                                                current_tnum_       = 1;
    ptrdiff_t                                                current_tid_offset_ = 0;
    ::spacemit::operators::SpineDefaultLegacyGraphExecutor * current_executor_   = nullptr;
    bool                                                     has_user_dispatch_  = false;
    PluginOperatorKind                                       kind_               = PluginOperatorKind::FullOperator;
};

}  // namespace plugin
}  // namespace spacemit
