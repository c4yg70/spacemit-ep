// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/frontend/passes_frontend_common.h"
#include "paddle/fluid_meta/pir/transforms/general/einsum_legalize_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/matmul_integer_legalize_pass.h"
#include "paddle/frontend/passes_infer_shape.h"

#include <vector>

#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/normalization_utils.h"

#include "paddle/fluid_meta/pir/transforms/general/attention_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/attention_precision_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/matmul_dequant_fusion_pass.h"

#include "paddle/fluid_meta/pir/transforms/general/constant_folding_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/external_port_copy_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_dead_code_elimination_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/identity_op_clean_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_propagate_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/pool_global_canonicalize_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/adjacent_reduction_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/remove_redundant_transpose_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/se_module_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/gelu_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/layernorm_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/matmul_canonicalize_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/shape_reshape_fold_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/tensor_view_canonicalize_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/concat_slice_elimination_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/scalar_gather_to_slice_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/shared_weight_batch_merge_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/swish_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/yolo_decode_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/yolo_decode_transpose_elimination_pass.h"
#include "paddle/pir/include/pass/pass_manager.h"

namespace cinn {
namespace tile_compiler {

void RunPassesFrontendStructure(::pir::Program *                  program,
                                const std::vector<::pir::Value> & graph_outputs,
                                ::pir::QuantizationContext *      constants,
                                std::vector<::pir::Value> *       initializers,
                                const std::vector<::pir::Value> * graph_inputs,
                                const QdqFusionOptions &         options,
                                bool                             fp32_attention_to_fp16) {
    ::paddle::dialect::VerifyShapeDeclarations(program->module_op().operation());
    ::pir::PassManager pm(program->module_op().ir_context());

    // Any pass that may erase an op whose result is a graph output (constant
    // folding, transpose simplification, identity clean, swish/SE fusion, DCE)
    // must carry the graph-output list so it can re-point the external handles
    // before erasing — otherwise a later pass seeded from a dangling handle
    // erases the whole graph. Attach the list to every such pass.
    auto with_outputs = [&](std::unique_ptr<::pir::Pass> pass) {
        pass->SetNotOwned<std::vector<::pir::Value>>(pir::kGraphOutputsAttr,
                                                     const_cast<std::vector<::pir::Value> *>(&graph_outputs));
        if (constants) {
            pass->SetNotOwned<::pir::QuantizationContext>(pir::kQuantizationContextAttr, constants);
        }
        if (initializers) {
            pass->SetNotOwned<std::vector<::pir::Value>>(pir::kQuantizationInitializersAttr, initializers);
        }
        return pass;
    };

    // Fold Shape/Slice/Concat-derived Reshape targets before composite matching
    // so downstream passes observe concrete head/channel extents.
    pm.AddPass(with_outputs(pir::CreateShapeReshapeFoldPass()));

    // Lower source contractions before composite matching and QDQ binding.
    pm.AddPass(with_outputs(pir::CreateEinsumLegalizePass()));
    pm.AddPass(with_outputs(pir::CreateMatmulIntegerLegalizePass(options.dynamic_matmul)));

    // Expose global reductions before composite matching and QDQ binding.
    pm.AddPass(with_outputs(pir::CreateAdjacentReductionFusionPass()));
    pm.AddPass(with_outputs(pir::CreatePoolGlobalCanonicalizePass()));

    // Composite matchers may cross internal QDQ. Bind only their final
    // boundaries afterward; ordinary QDQ round trips remain observable.
    pm.AddPass(with_outputs(pir::CreateSwishFusionPass()));
    pm.AddPass(with_outputs(pir::CreateGeluFusionPass()));
    pm.AddPass(with_outputs(pir::CreateLayerNormFusionPass()));
    pm.AddPass(with_outputs(pir::CreateAttentionFusionPass()));
    pm.AddPass(with_outputs(pir::CreateSEModuleFusionPass()));
    pm.AddPass(with_outputs(pir::CreateYoloDecodeFusionPass()));
    // DISABLED, deliberately. The decoder exists from here on, so its branches
    // can give up the layout transpose the EP inserted for a channel-major raw,
    // and the rewrite itself is verified (TileCompilerFrontendYoloDecodeLayoutTest
    // drives it directly). But it moves the decoder to a position-major raw, and
    // on K3 that costs the operator more than the three i8 transposes it removes:
    // measured on yolov8n.q at [1,144,8400], the decode goes 0.54ms -> 0.96ms
    // (f32, 8 cores) while the whole model goes 13.54ms -> 14.2ms. Keep the pass
    // and its tests; enable both again only with a position-major decoder that
    // does not reorder in the operator. See doc/tile_compiler/operator_call.md.
    // pm.AddPass(with_outputs(pir::CreateYoloDecodeTransposeEliminationPass()));
    pm.AddPass(with_outputs(pir::CreateQdqLegalizePass()));
    pm.AddPass(with_outputs(pir::CreateQdqPropagatePass()));
    if (options.enabled) {
        pm.AddPass(with_outputs(pir::CreateQdqFusionPass()));
    }
    pm.AddPass(with_outputs(pir::CreateConstantFoldingPass()));
    pm.AddPass(with_outputs(pir::CreateRemoveRedundantTransposePass()));
    pm.AddPass(with_outputs(pir::CreateMatmulTransposeFoldPass()));
    // Preserve native Gather through attention matching and scale absorption.
    pm.AddPass(with_outputs(pir::CreateScalarGatherToSlicePass()));
    pm.AddPass(with_outputs(pir::CreateTensorViewCanonicalizePass()));
    pm.AddPass(with_outputs(pir::CreateConcatSliceEliminationPass()));
    pm.AddPass(with_outputs(pir::CreateGraphDeadCodeEliminationPass()));
    // Bias fusion exposes terminal Split views for whole-chain folding.
    pm.AddPass(with_outputs(pir::CreateMatmulSplitBiasPass()));
    pm.AddPass(with_outputs(pir::CreateMatmulViewFoldPass()));
    pm.AddPass(with_outputs(pir::CreateTensorViewCanonicalizePass()));
    // Atomic view ops (concat / split) must never straddle a caller port: an
    // edge that is a graph input or a graph output gets its own pd_op.copy so
    // the view op stays a pure alias and the data movement becomes an ordinary
    // tileable group. Runs after every fusion/legalize pass has fixed the
    // operand set and before identity clean, which still folds a single-operand
    // concat onto its (already copied) operand. See external_port_copy_pass.h.
    if (graph_inputs != nullptr) {
        pm.AddPass(with_outputs(pir::CreateExternalPortCopyPass(*graph_inputs)));
    }
    pm.AddPass(with_outputs(pir::CreateIdentityOpCleanPass()));
    // Precision policy follows structural/QDQ binding, before the final shape pass.
    pm.AddPass(with_outputs(pir::CreateAttentionPrecisionPass(fp32_attention_to_fp16)));
    pm.AddPass(with_outputs(pir::CreateMatmulDequantFusionPass()));
    // Real-output MatMul fusion can expose a new floating Split at a caller port.
    if (graph_inputs != nullptr) {
        pm.AddPass(with_outputs(pir::CreateExternalPortCopyPass(*graph_inputs)));
    }
    pm.AddPass(with_outputs(pir::CreateGraphDeadCodeEliminationPass()));

    pm.Run(program);
}

void RunPassesFrontendCommon(::pir::Program *                  program,
                             const std::vector<::pir::Value> & graph_outputs,
                             ::pir::QuantizationContext *      constants,
                             std::vector<::pir::Value> *       initializers,
                             const std::vector<::pir::Value> * graph_inputs,
                             const FrontendPassOptions &      options) {
    // Fold Shape/Slice/Gather/Concat-derived Reshape targets before the initial
    // symbolic shape pass so copied dynamic axes keep their original symbols
    // instead of minting fresh Broadcast trees across deep residual chains.
    {
        ::pir::PassManager pm(program->module_op().ir_context());
        auto fold = pir::CreateShapeReshapeFoldPass();
        fold->SetNotOwned<std::vector<::pir::Value>>(pir::kGraphOutputsAttr,
                                                     const_cast<std::vector<::pir::Value> *>(&graph_outputs));
        if (constants) fold->SetNotOwned<::pir::QuantizationContext>(pir::kQuantizationContextAttr, constants);
        if (initializers) fold->SetNotOwned<std::vector<::pir::Value>>(pir::kQuantizationInitializersAttr, initializers);
        pm.AddPass(std::move(fold));
        pm.Run(program);
    }
    if (options.infer_shapes) RunPassesInferShape(program);
    RunPassesFrontendStructure(program, graph_outputs, constants, initializers, graph_inputs, options.qdq_fusion,
                               options.fp32_attention_to_fp16);
    if (options.infer_shapes) RunPassesInferShape(program);

    const bool consumer_fusion = options.qdq_fusion.enabled &&
                                 (options.qdq_fusion.default_consumer || options.qdq_fusion.dynamic_matmul);

    auto with_outputs = [&](std::unique_ptr<::pir::Pass> pass) {
        pass->SetNotOwned<std::vector<::pir::Value>>(pir::kGraphOutputsAttr,
                                                     const_cast<std::vector<::pir::Value> *>(&graph_outputs));
        if (constants) pass->SetNotOwned<::pir::QuantizationContext>(pir::kQuantizationContextAttr, constants);
        if (initializers) pass->SetNotOwned<std::vector<::pir::Value>>(pir::kQuantizationInitializersAttr, initializers);
        return pass;
    };

    if (options.default_qdq_propagation || consumer_fusion) {
        // Keep consumer extensions after the second inference: moving them into
        // the structural binder changes Default's canonicalization order.
        ::pir::PassManager pm(program->module_op().ir_context());
        if (options.default_qdq_propagation) {
            pm.AddPass(with_outputs(pir::CreateQdqPropagatePass(/*default_consumer=*/true)));
        }
        if (consumer_fusion) {
            // A nonempty rejecting predicate keeps dynamic-only binding scoped;
            // an empty predicate would select the ordinary binder instead.
            auto accepts = [constants, default_consumer = options.qdq_fusion.default_consumer](
                               const ::pir::Operation * compute, const ::pir::Operation * q) {
                return default_consumer && constants &&
                       ((!q && (pir::IsQdqConvolution(compute) || (compute && compute->name() == "pd_op.matmul"))) ||
                        pir::SupportsDefaultReductionQdq(compute, q, *constants) ||
                        (compute && q && paddle::dialect::IsExtendedNormalization(compute->name())) ||
                        pir::SupportsRuntimeMatmulQdq(compute, q, *constants) ||
                        pir::SupportsDefaultPointwiseQdq(compute, q, *constants));
            };
            pm.AddPass(with_outputs(pir::CreateQdqFusionPass(std::move(accepts), options.qdq_fusion.dynamic_matmul)));
        }
        // Max transport may expose a different output encoding; the ordinary
        // binder folds that DQ/Q to requantize without widening its compute set.
        if (options.qdq_fusion.enabled) pm.AddPass(with_outputs(pir::CreateQdqFusionPass()));
        pm.AddPass(with_outputs(pir::CreateGraphDeadCodeEliminationPass()));
        pm.Run(program);
    }

    // Run shared-weight batch merge after every QDQ propagation/fusion round
    // (both structural and Default consumer-specific) so inserted axis-0
    // Concat/Split views never block Q/DQ binding or demote INT8 ops to float.
    // AttentionPrecisionPass and MatmulDequantFusionPass already ran in
    // RunPassesFrontendStructure before batch merge and need not re-run: batch
    // merge only combines already-fused ops in its batch-independent whitelist
    // (which excludes Attention) and does not expose new MatMul+DQ patterns.
    int64_t            merged_regions = 0;
    ::pir::PassManager merge_pm(program->module_op().ir_context());
    merge_pm.AddPass(with_outputs(pir::CreateSharedWeightBatchMergePass({}, &merged_regions)));
    merge_pm.Run(program);

    if (merged_regions > 0) {
        ::pir::PassManager cleanup_pm(program->module_op().ir_context());
        cleanup_pm.AddPass(with_outputs(pir::CreateConcatSliceEliminationPass()));
        cleanup_pm.AddPass(with_outputs(pir::CreateGraphDeadCodeEliminationPass()));
        if (graph_inputs != nullptr) {
            cleanup_pm.AddPass(with_outputs(pir::CreateExternalPortCopyPass(*graph_inputs)));
        }
        cleanup_pm.AddPass(with_outputs(pir::CreateIdentityOpCleanPass()));
        cleanup_pm.AddPass(with_outputs(pir::CreateGraphDeadCodeEliminationPass()));
        cleanup_pm.Run(program);
        if (options.infer_shapes) RunPassesInferShape(program);
    }
}

void RunPassesFrontendCommon(SpineGraphImportResult & imported, const FrontendPassOptions & options) {
    RunPassesFrontendCommon(imported.program.get(), imported.outputs, &imported.quantization_context,
                            &imported.initializers, &imported.inputs, options);
}

}  // namespace tile_compiler
}  // namespace cinn
