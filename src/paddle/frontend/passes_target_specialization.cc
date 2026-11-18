// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/frontend/passes_target_specialization.h"
#include <fstream>
#include <unordered_set>
#include "paddle/cinn/hlir/framework/operator_call.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/gather_utils.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_epilogue_fusion_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_conv_add_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_dead_code_elimination_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_op_specialization_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_matmul_rows_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_prepack_hoist_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_weight_copy_pass.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/common_subexpression_elimination_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_dialect.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_op.h"
#include "paddle/pir/include/pass/pass_manager.h"

namespace cinn::hlir::framework {
namespace {

// Validate semantic contracts before mutation. Unknown dimensions remain legal;
// TileCompiler's lowering consumer separately requires concrete storage.
void ValidateOperationContracts(const ::pir::Block & block) {
    for (const auto & op : block) {
        if (FindOperatorCallSpec(op.name())) ValidateWholeOperator(op, false);
        if (op.name() == "pd_op.gather") ::paddle::dialect::ValidateGatherOperation(op, false);
        if (op.name() == "pd_op.quantize_linear" || op.name() == "pd_op.dequantize_linear") {
            PADDLE_ENFORCE_EQ(op.num_operands() == 3 && op.num_results() == 1 &&
                              op.operand_source(0) && op.operand_source(1) && op.operand_source(2), true,
                              ::common::errors::InvalidArgument("Q/DQ requires data, scale, zero point and one result"));
            const auto integer = op.name() == "pd_op.quantize_linear" ? op.result(0) : op.operand_source(0);
            PADDLE_ENFORCE_EQ(::pir::ValueDtype(integer) == ::pir::ValueDtype(op.operand_source(2)), true,
                              ::common::errors::InvalidArgument("Q/DQ integer data and zero point dtypes must match"));
            PADDLE_ENFORCE_EQ(::pir::ValueDims(op.operand_source(1)) == ::pir::ValueDims(op.operand_source(2)), true,
                              ::common::errors::InvalidArgument("Q/DQ scale and zero point shapes must match"));
        }
        for (uint32_t r = 0; r < op.num_regions(); ++r)
            for (const auto & nested : op.region(r)) ValidateOperationContracts(nested);
    }
}

// Check SSA dominance across init regions before handing the graph to grouping.
// An init result is visible only after its body: captures of that result would
// create a cycle even though all Value handles themselves remain valid.
void VerifyStage2Block(::pir::Block *                    block,
                       std::unordered_set<::pir::Value>  available,
                       const std::vector<::pir::Value> * outputs = nullptr) {
    for (auto arg : block->args()) {
        available.insert(arg);
    }
    for (auto & op : *block) {
        for (uint32_t i = 0; i < op.num_operands(); ++i) {
            auto input = op.operand_source(i);
            PADDLE_ENFORCE_EQ(!input || available.count(input) != 0, true,
                              ::common::errors::InvalidArgument("Stage-2 operand does not dominate %s", op.name()));
        }
        for (uint32_t r = 0; r < op.num_regions(); ++r) {
            for (auto & nested : op.region(r)) {
                VerifyStage2Block(&nested, available);
            }
        }
        if (auto init = op.dyn_cast<::paddle::dialect::ModuleInitOp>()) {
            PADDLE_ENFORCE_EQ(!init.body()->empty() && init.body()->back().isa<::pir::YieldOp>(), true,
                              ::common::errors::InvalidArgument("Stage-2 module_init requires cf.yield"));
            auto & yield = init.body()->back();
            PADDLE_ENFORCE_EQ(yield.num_operands(), init.num_results(),
                              ::common::errors::InvalidArgument("Stage-2 init yield/result count mismatch"));
            for (uint32_t i = 0; i < init.num_results(); ++i) {
                PADDLE_ENFORCE_EQ(yield.operand_source(i).type() == init.result(i).type(), true,
                                  ::common::errors::InvalidArgument("Stage-2 init yield/result type mismatch"));
            }
        }
        if (op.isa<::paddle::dialect::CopyOp>()) {
            PADDLE_ENFORCE_EQ(op.num_operands() == 1 && op.num_results() == 1, true,
                              ::common::errors::InvalidArgument("Stage-2 copy requires one input and output"));
            const auto input = op.operand_source(0).type().dyn_cast<::pir::DenseTensorType>();
            const auto output = op.result(0).type().dyn_cast<::pir::DenseTensorType>();
            PADDLE_ENFORCE_EQ(input && output && input.dims() == output.dims() && input.dtype() == output.dtype(), true,
                              ::common::errors::InvalidArgument("Stage-2 copy must preserve logical shape and dtype"));
        }
        for (uint32_t i = 0; i < op.num_results(); ++i) {
            available.insert(op.result(i));
        }
    }
    if (outputs) {
        for (auto output : *outputs) {
            PADDLE_ENFORCE_EQ(output && available.count(output) != 0, true,
                              ::common::errors::InvalidArgument("Stage-2 graph output is not a live top-level value"));
        }
    }
}

}  // namespace

void RunPassesTargetSpecialization(tile_compiler::SpineGraphImportResult & imported, const common::Target & target, const std::string & dump_ir_prefix,
                           bool disable_float16_epilogue, bool enable_inplace_conv_add, bool default_consumer) {
    ::pir::Program *            program = imported.program.get();
    std::vector<::pir::Value> & outputs = imported.outputs;
    PADDLE_ENFORCE_NOT_NULL(program, ::common::errors::InvalidArgument("Shared Stage2: null program"));
    ::paddle::dialect::VerifyShapeDeclarations(program->module_op().operation());
    ValidateOperationContracts(*program->block());

    // Stage-2 pass pipeline: normalize shared matrix rows only when the target
    // block geometry proves padding savings, then specialize generic conv2d / matmul into
    // the mmt4d algorithm-family ops (mb/nb/kb/epilogue materialized as op
    // attrs), fold a trailing relu into the epilogue, deduplicate the
    // identical pure ops those two passes materialize (each relu/relu6 conv
    // emits its own zero/limit pd_op.full bound), copy external initializers
    // into internally-owned buffers (pd_op.copy), then hoist the constant-fed
    // weight packs and copies into a pd_op.module_init region. These run BEFORE
    // grouping so the grouping/lowering layer sees only algorithm ops +
    // elementwise.
    // The prepack-hoist pass materializes a cf.yield (module_init region), so the
    // control-flow dialect must be registered first (same rule as RunGroupCluster).
    ::pir::IrContext::Instance()->GetOrRegisterDialect<::pir::ControlFlowDialect>();
    {
        ::pir::PassManager pm(::pir::IrContext::Instance());
        auto rows = dialect::ir::CreateMatmulRowsPass(target);
        rows->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &outputs);
        rows->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr,
                                                     &imported.quantization_context);
        pm.AddPass(std::move(rows));
        auto specialize = dialect::ir::CreateOpSpecializationPass(target, disable_float16_epilogue, default_consumer);
        specialize->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &outputs);
        specialize->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr,
                                                            &imported.quantization_context);
        pm.AddPass(std::move(specialize));
        auto epilogue = dialect::ir::CreateEpilogueFusionPass();
        epilogue->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &outputs);
        epilogue->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr,
                                                         &imported.quantization_context);
        pm.AddPass(std::move(epilogue));
        if (enable_inplace_conv_add) {
            auto residual = dialect::ir::CreateConvAddFusionPass(target, disable_float16_epilogue);
            residual->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &outputs);
            residual->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphInputsAttr, &imported.inputs);
            residual->SetNotOwned<std::vector<::pir::Value>>(::pir::kQuantizationInitializersAttr,
                                                             &imported.initializers);
            residual->SetNotOwned<::pir::QuantizationContext>(::pir::kQuantizationContextAttr,
                                                              &imported.quantization_context);
            pm.AddPass(std::move(residual));
        }
        auto dead = ::pir::CreateGraphDeadCodeEliminationPass();
        dead->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &outputs);
        dead->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphInputsAttr, &imported.inputs);
        dead->SetNotOwned<std::vector<::pir::Value>>(::pir::kQuantizationInitializersAttr, &imported.initializers);
        pm.AddPass(std::move(dead));
        // Graph inputs/initializers/outputs are referenced from OUTSIDE the IR
        // (binding tables later in this function), so the CSE must never erase
        // an op defining one of them.
        auto cse = ::pir::CreateCommonSubexpressionEliminationPass();
        cse->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &outputs);
        cse->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphInputsAttr, &imported.inputs);
        cse->SetNotOwned<std::vector<::pir::Value>>(::pir::kQuantizationInitializersAttr, &imported.initializers);
        pm.AddPass(std::move(cse));
        auto weight_copy = dialect::ir::CreateWeightCopyPass(imported.initializers);
        weight_copy->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &outputs);
        pm.AddPass(std::move(weight_copy));
        auto hoist = dialect::ir::CreatePrepackHoistPass(imported.initializers);
        hoist->SetNotOwned<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr, &outputs);
        pm.AddPass(std::move(hoist));
        PADDLE_ENFORCE_EQ(pm.Run(program), true,
                          ::common::errors::Fatal("spine stage-2 pass pipeline failed"));
    }

    VerifyStage2Block(program->block(), {}, &outputs);

    // Stage-2 dump: the algorithm ops (conv2d_im2col_mmt4d / conv2d_dw /
    // matmul_mmt4d_constant) and the hoisted module_init are materialized, but
    // grouping has not run yet — this is the pre-grouping PIR snapshot.
    if (!dump_ir_prefix.empty()) {
        std::ofstream dump(dump_ir_prefix + "_2_pir.txt");
        program->Print(dump);
    }
}

}  // namespace cinn::hlir::framework
