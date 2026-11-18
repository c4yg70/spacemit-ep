// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/plugin/spacemit_plugin_bridge.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "framework/spacemit_plugin_registry.h"

#include "backend/default_legacy/spine_dispatch_overlay_manager.h"
#include "backend/default_legacy/spine_tensor.h"
#include "framework/spine_graph.h"
#include "utils/utils.h"

// ============================================================================
// PluginPredictDispatch — adapter that calls bridge->user_operator_->Predict().
// ============================================================================

namespace spacemit {
namespace plugin {

PluginPredictDispatch::PluginPredictDispatch(::spacemit::operators::SpineDefaultLegacyGraphExecutor & executor,
                                             PluginOperatorBridge *                                   bridge) :
    ::spacemit::operators::SpineComputeDispatch(executor),
    bridge_(bridge) {}

void PluginPredictDispatch::Dispatch(::spacemit::operators::SpineDefaultLegacyGraphExecutor & executor,
                                     ::spacemit::operators::SpineOperator *                   op) {
    (void) executor;
    (void) op;
}

void PluginPredictDispatch::operator()(::spacemit::operators::SpineComputeContext *       context,
                                       ::spacemit::operators::SpineOperatorPackedTensor * input_tensors,
                                       int64_t                                            input_tensor_size,
                                       ::spacemit::operators::SpineOperatorPackedTensor * output_tensors,
                                       int64_t                                            output_tensor_size,
                                       void *                                             prologue_args,
                                       void *                                             epilogue_args) {
    // If the user installed a custom dispatch via ctx.SetCustomDispatch() in
    // KernelDispatch(), call its operator()(); otherwise fall back to Predict().
    if (bridge_->custom_dispatch_ != nullptr) {
        bridge_->UpdateThreadContext(context);
        bridge_->SyncTensorsFromCompute(input_tensors, input_tensor_size, output_tensors, output_tensor_size);
        (*bridge_->custom_dispatch_)(bridge_->GetPluginContext());
        return;
    }
    // Single-threaded path: call Predict directly via the bridge.
    bridge_->Predict(context);
}

void PluginPredictDispatch::ReDispatch(::spacemit::operators::SpineDefaultLegacyGraphExecutor & executor,
                                       ::spacemit::operators::SpineOperator *                   op) {
    if (bridge_->custom_dispatch_) {
        bridge_->custom_dispatch_->ReDispatch(bridge_->GetPluginContext());
    }
}

bool PluginPredictDispatch::Support(::spacemit::operators::SpineDefaultLegacyGraphExecutor & executor,
                                    ::spacemit::operators::SpineOperator *                   op) {
    (void) executor;
    (void) op;
    return bridge_->custom_dispatch_ ? bridge_->custom_dispatch_->Support(bridge_->GetPluginContext()) : true;
}

bool PluginPredictDispatch::SpecialLayout(::spacemit::operators::SpineDefaultLegacyGraphExecutor & executor,
                                          ::spacemit::operators::SpineOperator *                   op) {
    return false;
}

void PluginPredictDispatch::ReCompileLayout(::spacemit::operators::SpineDefaultLegacyGraphExecutor & executor,
                                            ::spacemit::operators::SpineOperator *                   op) {}

void PluginPredictDispatch::ReCompileLayoutPost(::spacemit::operators::SpineDefaultLegacyGraphExecutor & executor,
                                                ::spacemit::operators::SpineOperator *                   op) {}

// ============================================================================
// PluginOperatorBridge
// ============================================================================

PluginOperatorBridge::PluginOperatorBridge(::spacemit::operators::SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                           ::spacemit::framework::SpineNode &                       node,
                                           OperatorFactory                                          factory,
                                           PluginOperatorKind                                       kind) :
    ::spacemit::operators::SpineOperator(subgraph_executor, node),
    kind_(kind) {
    user_operator_ = factory();

    plugin_node_.internal_ptr_    = &node;
    plugin_context_.internal_ptr_ = this;

    current_executor_ = &subgraph_executor;

    // 立即调用 Compile 初始化
    Compile(subgraph_executor);
}

PluginOperatorBridge::~PluginOperatorBridge() = default;

void PluginOperatorBridge::BindExistingTensors(
    ::spacemit::operators::SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    // Bind input tensors from existing executor memory (read-only, no SetMemory).
    for (size_t i = 0; i < input_tensors_.size(); i++) {
        input_tensors_[i].tensor = subgraph_executor.GetMemory(GetNode()->Input(i));
    }
    // Bind output tensors from existing executor memory.
    // For DispatchOnly, output memory was already set up by the native operator.
    for (size_t i = 0; i < output_tensors_.size(); i++) {
        output_tensors_[i].tensor = subgraph_executor.GetMemory(GetNode()->Output(i));
    }
}

void PluginOperatorBridge::Compile(::spacemit::operators::SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    current_executor_ = &subgraph_executor;

    input_tensors_.resize(GetNode()->InputCount());
    output_tensors_.resize(GetNode()->OutputCount());

    input_tensors_wrapper_.resize(input_tensors_.size());
    output_tensors_wrapper_.resize(output_tensors_.size());

    // 初始化包装器的 internal_ptr_ 指向
    for (size_t i = 0; i < input_tensors_wrapper_.size(); i++) {
        input_tensors_wrapper_[i].internal_ptr_ = &input_tensors_[i];
    }
    for (size_t i = 0; i < output_tensors_wrapper_.size(); i++) {
        output_tensors_wrapper_[i].internal_ptr_ = &output_tensors_[i];
    }

    try {
        user_operator_->Compile(plugin_context_);
    } catch (const std::exception & e) {
        std::cerr << "[SpacemiT-EP] Plugin operator Compile threw: " << e.what();
        throw;
    }

    // DispatchOnly plugins skip ReCompile — no shape inference.
    // Instead, bind existing tensors from the executor (which were set up by the native operator).
    if (kind_ == PluginOperatorKind::DispatchOnly) {
        BindExistingTensors(subgraph_executor);
    } else {
        // FullOperator: run ReCompile for shape inference + output memory allocation.
        ReCompile(subgraph_executor);
    }
}

void PluginOperatorBridge::ReCompile(::spacemit::operators::SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    current_executor_ = &subgraph_executor;

    // DispatchOnly plugins must not shape-infer — ReCompile is a no-op for them.
    if (kind_ == PluginOperatorKind::DispatchOnly) {
        return;
    }
    // 更新输入张量包装器
    for (size_t i = 0; i < input_tensors_.size(); i++) {
        input_tensors_[i].tensor = subgraph_executor.GetMemory(GetNode()->Input(i));
    }

    // 先让用户 ReCompile 通过 SetOutputTensorInfo → SetMemory 分配输出内存
    // （镜像 SpineUnaryOperator::ReCompile 模式）
    try {
        user_operator_->ReCompile(plugin_context_);
    } catch (const std::exception & e) {
        std::cerr << "[SpacemiT-EP] Plugin operator ReCompile threw: " << e.what();
        throw;
    }

    // 然后再获取已分配的输出内存
    for (size_t i = 0; i < output_tensors_.size(); i++) {
        output_tensors_[i].tensor = subgraph_executor.GetMemory(GetNode()->Output(i));
    }
}

void PluginOperatorBridge::KernelDispatch(::spacemit::operators::SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    current_executor_ = &subgraph_executor;

    try {
        user_operator_->KernelDispatch(plugin_context_);
    } catch (const std::exception & e) {
        std::cerr << "[SpacemiT-EP] Plugin operator KernelDispatch threw: " << e.what();
        throw;
    }

    // Install PluginPredictDispatch and wire internal_ptr_ on the custom dispatch
    // (if set) so Dispatch/ReDispatch/Support defaults can access internal state.
    auto * ppd = new PluginPredictDispatch(subgraph_executor, this);
    if (custom_dispatch_) {
        custom_dispatch_->internal_ptr_ = ppd;
    }
    SetComputeDispatch(ppd);
    has_user_dispatch_ = (custom_dispatch_ != nullptr);
}

void PluginOperatorBridge::UpdateThreadContext(::spacemit::operators::SpineComputeContext * context) {
    if (context) {
        current_tid_        = context->tid;
        current_tnum_       = context->tnum;
        current_tid_offset_ = context->tid_offset;
    }
}

void PluginOperatorBridge::SyncTensorsFromCompute(::spacemit::operators::SpineOperatorPackedTensor * input_tensors,
                                                  int64_t                                            input_tensor_size,
                                                  ::spacemit::operators::SpineOperatorPackedTensor * output_tensors,
                                                  int64_t output_tensor_size) {
    // The plugin tensor wrappers point into input_tensors_/output_tensors_, so
    // copy the live packed tensors into them in place. This keeps a Track 2
    // overlay reading the native operator's memory-planned buffers instead of
    // the (possibly stale) bindings captured at overlay creation. The native
    // operator may pack a different number of inputs than the bridge bound
    // (e.g. scale/bias folded into the kernel epilogue), so copy the overlap.
    if (input_tensors && input_tensor_size > 0) {
        size_t count = std::min(static_cast<size_t>(input_tensor_size), input_tensors_.size());
        for (size_t i = 0; i < count; ++i) {
            input_tensors_[i] = input_tensors[i];
        }
    }
    if (output_tensors && output_tensor_size > 0) {
        size_t count = std::min(static_cast<size_t>(output_tensor_size), output_tensors_.size());
        for (size_t i = 0; i < count; ++i) {
            output_tensors_[i] = output_tensors[i];
        }
    }
}

void PluginOperatorBridge::Predict(::spacemit::operators::SpineComputeContext * context) {
    UpdateThreadContext(context);
    if (custom_dispatch_ != nullptr) {
        ::spacemit::operators::SpineOperator::Predict(context);
        return;
    }
    try {
        user_operator_->Predict(plugin_context_);
    } catch (const std::exception & e) {
        std::cerr << "[SpacemiT-EP] Plugin operator Predict threw: " << e.what();
        throw;
    }
}

// ============================================================================
// PluginCapabilityBridge
// ============================================================================

void RegisterDefaultLegacyPluginOperators() {
    const auto registered_operators_ = ::spacemit::framework::PluginRegistry::Instance().Registrations();

    for (const auto & op_info : registered_operators_) {
        std::string full_name = op_info.domain.empty() ? op_info.op_type : (op_info.domain + "." + op_info.op_type);

        if (op_info.kind == PluginOperatorKind::DispatchOnly) {
            // ── AddDispatch: dispatch-only overlay (Track 2) ──
            // Op type MUST match an existing EP built-in type.
            // Does NOT register to op_manager — only to SpineDispatchOverlayManager.
            if (!::spacemit::operators::SpineOperatorManager::HasOperator(op_info.op_type)) {
                SPINE_THROW_EX(
                    "[SpacemiT-EP] AddDispatch(\"{0}\") from plugin \"{1}\": "
                    "op_type \"{0}\" does not match any EP built-in operator. "
                    "Use AddOperator() for custom operator types.",
                    op_info.op_type, op_info.plugin_name);
            }

            ::spacemit::operators::SpineDispatchOverlayManager::Instance().RegisterOverlay(
                op_info.op_type, op_info.domain, op_info.plugin_name,
                [factory = op_info.factory](
                    ::spacemit::operators::SpineDefaultLegacyGraphExecutor & ex,
                    ::spacemit::framework::SpineNode & node) -> std::unique_ptr<::spacemit::operators::SpineOperator> {
                    return std::make_unique<PluginOperatorBridge>(ex, node, factory, PluginOperatorKind::DispatchOnly);
                });

            std::cerr << "[SpacemiT-EP] registered dispatch-only overlay for '" << full_name << "' from "
                      << op_info.plugin_name << " v" << op_info.plugin_version;
        } else {
            // ── AddOperator / Add: full operator + dispatch (Track 1) ──
            // Op type MUST NOT conflict with EP built-in types.
            if (::spacemit::operators::SpineOperatorManager::HasOperator(op_info.op_type)) {
                SPINE_THROW_EX(
                    "[SpacemiT-EP] AddOperator(\"{0}\") from plugin \"{1}\": "
                    "op_type \"{0}\" already exists in EP built-in operators. "
                    "Use AddDispatch() to replace an existing operator's dispatch.",
                    op_info.op_type, op_info.plugin_name);
            }

            // 2. Register factory to SpineOperatorManager
            auto factory_lambda =
                [factory = op_info.factory](
                    ::spacemit::operators::SpineDefaultLegacyGraphExecutor & ex,
                    ::spacemit::framework::SpineNode & node) -> std::unique_ptr<::spacemit::operators::SpineOperator> {
                return std::make_unique<PluginOperatorBridge>(ex, node, factory);
            };
            ::spacemit::operators::SpineOperatorManager::RegisterPluginOperator(full_name, factory_lambda);
            if (!op_info.domain.empty()) {
                ::spacemit::operators::SpineOperatorManager::RegisterPluginOperator(op_info.op_type, factory_lambda);
            }

            std::cerr << "[SpacemiT-EP] registered plugin op '" << full_name << "' from " << op_info.plugin_name << " v"
                      << op_info.plugin_version;
        }
    }
}

void UnregisterDefaultLegacyPluginOperators(const std::string & plugin_name) {
    const auto registered_operators_ = ::spacemit::framework::PluginRegistry::Instance().Registrations();

    ::spacemit::operators::SpineDispatchOverlayManager::Instance().UnregisterPlugin(plugin_name);

    for (const auto & op_info : registered_operators_) {
        if (op_info.plugin_name != plugin_name) {
            continue;
        }
        const std::string full_name =
            op_info.domain.empty() ? op_info.op_type : (op_info.domain + "." + op_info.op_type);
        if (op_info.kind == PluginOperatorKind::DispatchOnly) {
            continue;
        }
        ::spacemit::operators::SpineOperatorManager::UnregisterPluginOperator(full_name);
        if (!op_info.domain.empty()) {
            ::spacemit::operators::SpineOperatorManager::UnregisterPluginOperator(op_info.op_type);
        }
    }
}

}  // namespace plugin
}  // namespace spacemit
