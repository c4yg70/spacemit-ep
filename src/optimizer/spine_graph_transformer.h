// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2021 Intel Corporation. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "framework/spine_graph.h"
#include "spert_arch_info.h"
#include "utils/utils.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;

class SpineGraphTransformer {
  public:
    void Apply(SpineGraph & subgraph);

    SpineGraphTransformer(bool                             disable_float16_epilogue,
                          bool                             is_qdq_model,
                          int64_t                          accuracy_level,
                          const std::vector<std::string> & disable_passes,
                          SpineArchInfoDef                 core_arch_info,
                          size_t                           shared_mem_size) :
        disable_float16_epilogue_(disable_float16_epilogue),
        is_qdq_model_(is_qdq_model),
        accuracy_level_(accuracy_level),
        disable_passes_(disable_passes.begin(), disable_passes.end()),
        core_arch_info_(core_arch_info),
        shared_mem_size_(shared_mem_size) {}

    SpineCoreArchID GetCoreArchID() const { return core_arch_info_.fields.core_arch_id; }

    size_t GetSharedMemSize() const { return shared_mem_size_; }

    static bool CheckNodeEqual(SpineNode * lhs_node, SpineNode * rhs_node);

    static void ResolveFusion(SpineGraph &               subgraph,
                              std::vector<size_t>        old_indices,
                              std::unique_ptr<SpineNode> new_node);

    static bool CheckQDQPost(SpineNode * node);

    static int64_t GetDownStreamNodes(SpineGraph &,
                                      SpineNode *,
                                      std::vector<SpineNode *> &,
                                      std::vector<int64_t> &,
                                      int64_t);

    static SpineNode * GetUpStreamNode(SpineGraph &, SpineNode *, int64_t);

    static bool AddQDQPreMinmaxParams(SpineGraph &                subgraph,
                                      const std::vector<size_t> & fusion_indices,
                                      SpineNode *                 new_node);

    template <typename T> static T GetTensorValue(const SpineGraph & subgraph, const std::string & initializer_name) {
        const auto & value = *subgraph.GetConstantInitializer(initializer_name);
        if constexpr (std::is_same_v<T, float>) {
            return value.has_raw_data() ? *reinterpret_cast<const T *>(value.raw_data().data()) : value.float_data()[0];
        } else if constexpr (std::is_same_v<T, _spe_fp16_>) {
            if (value.has_raw_data()) {
                return *reinterpret_cast<const T *>(value.raw_data().data());
            }

            T        result{};
            uint16_t fp16_bits = static_cast<uint16_t>(value.int32_data()[0]);
            std::memcpy(&result, &fp16_bits, sizeof(fp16_bits));
            return result;
        } else {
            return value.has_raw_data() ? *reinterpret_cast<const T *>(value.raw_data().data()) : value.int32_data()[0];
        }
    }

    // Read an integer constant initializer (INT64 or INT32, dense or raw_data)
    // into a vector<int64_t>. Returns true and fills `out` on success; returns
    // false (leaving `out` cleared) when the initializer is missing or has an
    // unsupported data type.
    static bool GetIntInitializerData(const SpineGraph &     view,
                                      const std::string &    initializer_name,
                                      std::vector<int64_t> & out);

    // Preserve finite log probabilities without materializing an underflowed Sigmoid.
    static void NormalizeLogSigmoid(SpineGraph & subgraph);

    // ONNX spells Reshape's target shape and Squeeze/Unsqueeze/ReduceMean/ReduceSum axes as a
    // runtime operand (a constant initializer), while pd_op.reshape / squeeze /
    // unsqueeze carry them as an IntArray attribute that both static InferMeta
    // and symbolic InferSymbolicShape read. Fold a constant shape/axes
    // initializer into the corresponding attribute; also fold Slice steps so
    // capability checks can prove positive strides. The frontend shape
    // passes can resolve this metadata (this is graph normalisation, not a lowering
    // special-case).
    static void FoldShapeOpConstantAttrs(SpineGraph & subgraph);

    // Remove only statically proven empty Slice contributions to Concat.
    static void EliminateEmptyConcatInputs(SpineGraph & subgraph);
    // DynamicQuantizeLSTM -> DequantizeLinear + Transpose[0,2,1] + LSTM.
    // Shared semantic normalization before backend partitioning; also safe to
    // invoke through Apply() or directly because the rewrite is idempotent.
    static void DecomposeDynamicQuantizeLSTM(SpineGraph & subgraph);

  private:
    void QLinearLeaglization(SpineGraph & subgraph);
    void DynamicQuantizationLeaglization(SpineGraph & subgraph);
    void TransposeConvExpand(SpineGraph & subgraph);
    void ActivationFusion(SpineGraph & subgraph);
    void SwishFusion(SpineGraph & subgraph);
    void ConvBinaryFusion(SpineGraph & subgraph);
    void DecomposeSum(SpineGraph & subgraph);
    void CSELeaglization(SpineGraph & subgraph);
    void DecomposeDynamicQuantizeMatMul(SpineGraph & subgraph);
    void MatMulIntegerFusion(SpineGraph & subgraph);
    void BlockWiseAnalysis(SpineGraph & subgraph);
    void SimplifyPool(SpineGraph & subgraph);
    void TransposeOptimization(SpineGraph & subgraph);
    void CastMovement(SpineGraph & subgraph);
    void TransposeMatMulOptimization(SpineGraph & subgraph);
    void MatMulTransposeFusion(SpineGraph & subgraph);
    void GatherMatMulOptimization(SpineGraph & subgraph);
    void PackedAttentionFusion(SpineGraph & subgraph);
    void IdentityTransposeOptimization(SpineGraph & subgraph);
    void BatchGemmFusion(SpineGraph & subgraph);
    void RedundantQDQElimination(SpineGraph & subgraph);
    void AttentionFusion(SpineGraph & subgraph);
    void TransposeLeaglized(SpineGraph & subgraph);
    void NanGuardElimination(SpineGraph & subgraph);
    void MarkDQBiasFoldConstant(SpineGraph & subgraph);
    bool IsPassDisabled(const std::string & pass_name) const;

  private:
    bool                                           disable_float16_epilogue_{ false };
    bool                                           is_qdq_model_{ false };
    int64_t                                        accuracy_level_{ 0 };
    ::spacemit::utils::spine_hash_set<std::string> disable_passes_{};
    SpineArchInfoDef                               core_arch_info_{ .value = 0 };
    size_t                                         shared_mem_size_{ 0 };
};

}  // namespace spacemit::optimizer
