// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <math.h>

#include "backend/default_legacy/spine_compute_dispatch.h"
#include "backend/default_legacy/spine_operator_def.h"
#include "backend/default_legacy/spine_operator_schedule.h"
#include "backend/default_legacy/spine_tensor.h"
#include "core/core.h"
#include "spacemit_ep_core.h"
#include "utils/node_helper.h"
#include "utils/utils.h"

namespace spacemit::operators {
struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
}  // namespace spacemit::operators

namespace spacemit::framework {
class SpineNode;
class SpineNodeArg;
}  // namespace spacemit::framework

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::operators::OnnxTensorData;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

enum class QuantMode {
    Normal,
    QDQRequant,
    DQOnly,
};

class SpineOperator {
  public:
    explicit SpineOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineNode & node);
    virtual ~SpineOperator() = default;

    virtual void Predict(SpineComputeContext * context);

    virtual void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) = 0;

    virtual void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) = 0;

    virtual void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) = 0;

    virtual void KernelReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor);

    virtual void ReCompileLayout(SpineDefaultLegacyGraphExecutor & subgraph_executor);

    virtual void ReCompileLayoutPost(SpineDefaultLegacyGraphExecutor & subgraph_executor);

    bool PredictThreadEnabled(ptrdiff_t tid) {
        if (compute_dispatch_) {
            return compute_dispatch_->GetThreadMask() & (1ULL << tid);
        } else {
            return true;
        }
    };

    bool PredictSingleThread() {
        if (compute_dispatch_) {
            return compute_dispatch_->GetThreadMask() == 0x01;
        } else {
            return false;
        }
    }

    SpineComputeDispatch * GetComputeDispatch() const { return compute_dispatch_.get(); }

    SpineNode * GetNode() const { return node_; }

    size_t InputTensorCount() const { return input_tensors_.size(); }

    size_t OutputTensorCount() const { return output_tensors_.size(); }

    SpineOperatorPackedTensor & GetInputTensor(size_t index) { return input_tensors_[index]; }

    SpineOperatorPackedTensor & GetOutputTensor(size_t index) { return output_tensors_[index]; }

    bool IsFoldConstant() const { return is_fold_constant_; }

    bool IsStaticConst() const { return is_static_const_; }

    void SetStaticConst(bool is_static_const) { is_static_const_ = is_static_const; }

    virtual void DoFoldConstant(SpineDefaultLegacyGraphExecutor & subgraph_executor) {}

    bool IsStaticQuantized() const { return is_static_quantized_; }

    bool IsDynamicQuantized() const { return is_dynamic_quantized_; }

    uint8_t * GetKernelPrologue() const { return kernel_prologue_args_.get(); }

    uint8_t * GetKernelEpilogue() const { return kernel_epilogue_args_.get(); }

    void SetKernelPrologue(uint8_t * prologue) { kernel_prologue_args_.reset(prologue); }

    void SetKernelEpilogue(uint8_t * epilogue) { kernel_epilogue_args_.reset(epilogue); }

    const int64_t use_count() const {
        int use_count = std::atomic_load_explicit(&use_count_, std::memory_order_relaxed);
        return use_count;
    }

    bool is_overlap() const { return overlap_; }

    void delete_use() { std::atomic_fetch_sub_explicit(&use_count_, 1, std::memory_order_seq_cst); }

    void append_use() { std::atomic_fetch_add_explicit(&use_count_, 1, std::memory_order_seq_cst); }

    void set_overlap() { overlap_ = true; }

    bool CheckQDQCommon(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                        int64_t                           input_count_ref  = -1,
                        int64_t                           output_count_ref = -1);

    QuantMode CheckQuantModeCommon(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                   int64_t                           input_count_ref  = -1,
                                   int64_t                           output_count_ref = -1,
                                   bool                              enable_dq_only   = false);

    QuantMode GetQuantMode() const { return quant_mode_; }

    void SetComputeDispatch(SpineComputeDispatch * dispatch) { compute_dispatch_.reset(dispatch); }

    /// Release ownership of the current compute dispatch.
    /// Returns the raw pointer; caller takes ownership.
    SpineComputeDispatch * ReleaseComputeDispatch() { return compute_dispatch_.release(); }

    /// Keep auxiliary plugin operator(s) alive when their dispatch is installed on this operator.
    /// Used for AddDispatch flow: the executor installs the plugin's Predict dispatch
    /// on the native operator, and keeps the plugin operator alive here for Predict() to call back.
    void AdoptDispatchPlugin(std::unique_ptr<SpineOperator> plugin_operator) {
        dispatch_plugins_.push_back(std::move(plugin_operator));
    }

    /// Returns true if the operator was created with a plugin-provided dispatch.
    /// PluginOperatorBridge overrides this; built-in operators return false by default.
    virtual bool HasPluginDispatch() const { return false; }

    size_t PostPredictOperatorSize() const { return post_predict_operators_.size(); }

    SpineOperator * GetPostPredictOperator(int64_t index) { return post_predict_operators_[index].get(); }

    void AppendPostUnpackOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor);

    bool CheckRoundTripCast(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                            int64_t                           input_count_ref  = -1,
                            int64_t                           output_count_ref = -1);

    bool TryOverlap(size_t input_index = 0, size_t output_index = 0);

  public:
    static void GetScaleAndZeroPoint(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                     SpineNode *                       node,
                                     float &                           scale,
                                     int32_t &                         zero_point);

    static void GetScaleAndZeroPoint(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                     SpineNode *                       node,
                                     SpineOperatorPackedTensor *       packed_tensor);

    static bool CheckIsDeqLinear(SpineNodeArg & node_arg);

    static bool CheckIsQLinear(SpineNodeArg & node_arg);

    // For Attributes Get
    static SpineDims GetAttributes(SpineNode *              node,
                                   const std::string &      attr_name,
                                   std::optional<SpineDims> default_value);

    static int64_t GetAttributes(SpineNode * node, const std::string & attr_name, std::optional<int64_t> default_value);

    static float GetAttributes(SpineNode * node, const std::string & attr_name, std::optional<float> default_value);

    static std::string GetAttributes(SpineNode *                node,
                                     const std::string &        attr_name,
                                     std::optional<std::string> default_value);

    static SpineDims GetKernelShape(SpineNode * node);

    static SpineDims GetPads(SpineNode * node, ConvPoolShape shape);

    static SpineDims GetStrides(SpineNode * node, ConvPoolShape shape);

    static SpineDims GetDilations(SpineNode * node, ConvPoolShape shape);

    static SpineDims GetAxes(SpineNode * node, SpineDims default_axes = {});

    static ::spacemit::utils::AutoPadType GetAutoPad(SpineNode * node);

    static int64_t GetGroup(SpineNode * node);

    static int64_t GetAxis(SpineNode * node, int64_t default_axis);

    static void GetClipMinMax(SpineNode * node, std::optional<std::pair<float, float>> & clip_min_max);

    static void GetLeakyReluAlpha(SpineNode * node, std::optional<float> & leakyrelu_alpha);

    static void GetPreMinMax(SpineNode * node, std::optional<std::pair<float, float>> & pre_min_max);

  protected:
    std::vector<SpineOperatorPackedTensor> input_tensors_;

    std::vector<SpineOperatorPackedTensor> output_tensors_;

    std::vector<std::unique_ptr<SpineOperator>> post_operators_;

    std::vector<std::unique_ptr<SpineOperator>> post_predict_operators_;

    QuantMode quant_mode_{ QuantMode::Normal };

    bool is_static_quantized_{ false };

    bool is_dynamic_quantized_{ false };

    bool is_static_const_{ false };

    bool is_fold_constant_{ false };

  private:
    SpineNode * node_ = nullptr;

    std::unique_ptr<SpineComputeDispatch> compute_dispatch_;

    /// Plugin operators whose dispatch was installed on the parent operator.
    /// Must outlive the parent operator.
    std::vector<std::unique_ptr<SpineOperator>> dispatch_plugins_;

    std::unique_ptr<uint8_t> kernel_prologue_args_{ nullptr };
    std::unique_ptr<uint8_t> kernel_epilogue_args_{ nullptr };

    std::atomic<int> use_count_ = 0;

    bool overlap_ = false;
};

class SpineOperatorManager {
  public:
    SpineOperatorManager();

    static void RegisterOperator(
        const std::string &                                                                           op,
        std::function<std::unique_ptr<SpineOperator>(SpineDefaultLegacyGraphExecutor &, SpineNode &)> creator);

    static std::unique_ptr<SpineOperator> CreateOperator(SpineDefaultLegacyGraphExecutor & ex, SpineNode & node);

    /// Check whether a creator is already registered for this op_type.
    /// Used by the plugin system to decide Track 1 vs Track 2.
    static bool HasOperator(const std::string & op_type);

    // ── Plugin operator manager (separate from built-in operators) ──

    /// Register a plugin operator (AddOperator — op type must not conflict with EP built-ins).
    static void RegisterPluginOperator(
        const std::string &                                                                           op,
        std::function<std::unique_ptr<SpineOperator>(SpineDefaultLegacyGraphExecutor &, SpineNode &)> creator);

    /// Check whether a plugin operator is registered for this op_type.
    static bool HasPluginOperator(const std::string & op_type);

    /// Remove a plugin operator factory before unloading its plugin library.
    static void UnregisterPluginOperator(const std::string & op);

    /// Create a plugin operator if registered (returns nullptr if not found).
    static std::unique_ptr<SpineOperator> CreatePluginOperator(SpineDefaultLegacyGraphExecutor & ex, SpineNode & node);

  private:
    std::unordered_map<std::string,
                       std::function<std::unique_ptr<SpineOperator>(SpineDefaultLegacyGraphExecutor &, SpineNode &)>>
        creators_;
};

#define SPINE_OPERATOR_CLS_DECL        __attribute__((used))
#define SPINE_OPERATOR_CLS_CONSTRUCTOR __attribute__((constructor, used))

#define ADD_SPINE_OPERATOR_IMPL(op_name, cls)                                                                        \
    SPINE_OPERATOR_CLS_CONSTRUCTOR void RegisterSpineOperatorFor##op_name() {                                        \
        SpineOperatorManager::RegisterOperator(                                                                      \
            #op_name, [](SpineDefaultLegacyGraphExecutor & ex, SpineNode & node) -> std::unique_ptr<SpineOperator> { \
                return std::make_unique<cls>(ex, node);                                                              \
            });                                                                                                      \
    }

}  // namespace spacemit::operators
