// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include "backend/default_legacy/spine_operator.h"
#include "spacemit_ep_plugin.h"

namespace spacemit {
namespace plugin {

// Compute dispatches may expose a different packed slot set than the graph.
struct PluginCallContext {
    PluginOperatorBridge &                       bridge;
    const operators::SpineComputeContext *       thread       = nullptr;
    const operators::SpineOperatorPackedTensor * inputs       = nullptr;
    size_t                                       input_count  = 0;
    const operators::SpineOperatorPackedTensor * outputs      = nullptr;
    size_t                                       output_count = 0;
};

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

    operators::SpineDefaultLegacyGraphExecutor * GetCurrentExecutor() const { return current_executor_; }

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

    void Compute(PluginCallContext call);

    /// Custom dispatch installed by the user via SpinePluginContext::SetCustomDispatch().
    /// When set, PluginPredictDispatch calls custom_dispatch_->operator()() instead of Predict().
    /// Owned by the bridge after SetCustomDispatch(); released with the bridge unless
    /// the internal compute dispatch is transferred to a native operator.
    std::unique_ptr<SpineCustomDispatch> custom_dispatch_;

  private:
    friend class PluginPredictDispatch;

    /// Bind existing input/output tensors from the executor (no shape inference, no SetMemory).
    /// Used for DispatchOnly plugins after the native operator has set up output memory.
    void BindExistingTensors(::spacemit::operators::SpineDefaultLegacyGraphExecutor & subgraph_executor);

    std::unique_ptr<SpineCustomOperator>                     user_operator_;
    SpinePluginContext                                       plugin_context_;
    SpinePluginNode                                          plugin_node_;
    PluginCallContext                                        setup_context_{ *this };
    ::spacemit::operators::SpineDefaultLegacyGraphExecutor * current_executor_  = nullptr;
    bool                                                     has_user_dispatch_ = false;
    PluginOperatorKind                                       kind_              = PluginOperatorKind::FullOperator;
};

}  // namespace plugin
}  // namespace spacemit
