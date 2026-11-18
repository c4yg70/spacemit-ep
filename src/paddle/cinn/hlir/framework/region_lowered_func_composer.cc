// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/region_lowered_func_composer.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "paddle/cinn/hlir/framework/pir/spine_op_lowering_impl.h"
#include "paddle/cinn/ir/stmt.h"
#include "paddle/cinn/ir/utils/ir_copy.h"
#include "paddle/cinn/ir/utils/stmt_converter.h"
#include "paddle/cinn/optim/replace_var_with_expr.h"
#include "paddle/cinn/runtime/intrinsic.h"
#include "paddle/common/enforce.h"

namespace cinn::hlir::framework {
namespace {

using ::cinn::ir::Argument;
using ::cinn::ir::Expr;
using ::cinn::ir::LoweredFunc;
using ::cinn::ir::stmt::BlockRef;
using ::cinn::ir::stmt::For;
using ::cinn::ir::stmt::StmtRef;

struct LoopInfo {
    For         loop;
    LoweredFunc function;
};

LoopInfo ValidateGroup(const SpineGroupLoweringResult & group, const Expr & predicate) {
    PADDLE_ENFORCE_EQ(group.device_func.defined(), true,
                      ::common::errors::InvalidArgument("RegionLoweredFuncComposer received an undefined group {}",
                                                        group.group_index));
    PADDLE_ENFORCE_EQ(
        predicate.defined(), true,
        ::common::errors::InvalidArgument("RegionLoweredFuncComposer group {} has no predicate", group.group_index));
    PADDLE_ENFORCE_EQ(predicate.is_constant(), true,
                      ::common::errors::InvalidArgument("RegionLoweredFuncComposer group {} has a dynamic predicate",
                                                        group.group_index));
    PADDLE_ENFORCE_EQ(
        predicate.as_bool(), true,
        ::common::errors::InvalidArgument("RegionLoweredFuncComposer group {} predicate is false", group.group_index));
    PADDLE_ENFORCE_EQ(
        group.device_func->body_block.defined(), true,
        ::common::errors::InvalidArgument("RegionLoweredFuncComposer group {} has no body block", group.group_index));
    ValidateSpineGroupParallelStructure(group.device_func);

    std::vector<For> loops;
    for (const StmtRef & stmt : group.device_func->body_block->stmts()) {
        if (stmt.isa<For>()) {
            loops.push_back(stmt.as<For>());
        }
    }
    PADDLE_ENFORCE_EQ(loops.size(), 1UL,
                      ::common::errors::InvalidArgument(
                          "RegionLoweredFuncComposer group {} must have exactly one top-level loop, got {}",
                          group.group_index, loops.size()));
    PADDLE_ENFORCE_EQ(loops.front()->is_parallel(), true,
                      ::common::errors::InvalidArgument(
                          "RegionLoweredFuncComposer group {} top-level loop is not parallel", group.group_index));
    return { loops.front(), group.device_func };
}

void AppendUniqueExpr(std::vector<Expr> * dst, const std::vector<Expr> & src) {
    for (const Expr & expr : src) {
        if (std::find(dst->begin(), dst->end(), expr) == dst->end()) {
            dst->push_back(expr);
        }
    }
}

}  // namespace

RegionLoweredFuncComposerResult RegionLoweredFuncComposer::ComposeWithMetadata(
    const SpineGroupLoweringResults & groups_result, const SpineGroupExecutionPlan & plan,
    bool enable_group_profiling) const {
    ValidateSpineGroupExecutionPlan(plan);
    const bool enable_group_dump = plan.enable_group_dump;
    const auto & groups = groups_result.groups;
    PADDLE_ENFORCE_GT(groups.size(), 0UL,
                      ::common::errors::InvalidArgument("RegionLoweredFuncComposer requires at least one group"));

    PADDLE_ENFORCE_EQ(plan.effects.size(), groups.size(),
                      ::common::errors::InvalidArgument("Spine execution plan/group count mismatch"));
    std::vector<LoopInfo> infos;
    infos.reserve(groups.size());
    // Per-worker scratch footprint. Each group's SpmdAllocTempBuffersPass
    // assigns its temp-buffer offsets starting from 0, and the group bodies run
    // sequentially inside the merged parallel loop, so the offsets overlap by
    // design and the region needs the LARGEST group's footprint, not their sum.
    // Reporting 0 here would let the kernels write past the scratch allocation.
    std::size_t scratch_bytes = 0;
    for (std::size_t i = 0; i < groups.size(); ++i) {
        PADDLE_ENFORCE_EQ(
            groups[i].group_index, i,
            ::common::errors::InvalidArgument("RegionLoweredFuncComposer group index {} is out of order; expected {}",
                                              groups[i].group_index, i));
        if (plan.effects[i].has_work) scratch_bytes = std::max(scratch_bytes, groups[i].local_scratch_bytes);
        infos.push_back(ValidateGroup(groups[i], groups[i].device_predicate));
        PADDLE_ENFORCE_EQ(plan.effects[i].has_work, AnalyzeSpineGroupEffects(groups[i].device_func).has_work,
                          ::common::errors::InvalidArgument("Spine execution effects are stale at group {}", i));
    }

    const For & first_loop = infos.front().loop;
    for (std::size_t i = 1; i < infos.size(); ++i) {
        const For & loop = infos[i].loop;
        PADDLE_ENFORCE_EQ(
            loop->min(), first_loop->min(),
            ::common::errors::InvalidArgument("RegionLoweredFuncComposer loop minimum differs at group {}", i));
        PADDLE_ENFORCE_EQ(
            loop->extent(), first_loop->extent(),
            ::common::errors::InvalidArgument("RegionLoweredFuncComposer loop extent differs at group {}", i));
        PADDLE_ENFORCE_EQ(
            loop->for_type(), first_loop->for_type(),
            ::common::errors::InvalidArgument("RegionLoweredFuncComposer loop type differs at group {}", i));
        PADDLE_ENFORCE_EQ(
            loop->device_api(), first_loop->device_api(),
            ::common::errors::InvalidArgument("RegionLoweredFuncComposer device API differs at group {}", i));
    }

    LoweredFunc composed = ir::_LoweredFunc_::Make("spine_region", {}, ir::Block::Make({}));
    composed->device_api = infos.front().function->device_api;
    composed->cuda_axis_info = infos.front().function->cuda_axis_info;
    std::vector<Argument>                        merged_args;
    std::unordered_map<std::string, std::size_t> arg_indices;
    std::vector<::cinn::ir::Buffer>              merged_temp_bufs;
    std::unordered_set<std::string>              temp_names;
    std::vector<::cinn::ir::TempSpaceInfo>       merged_temp_spaces;

    for (std::size_t group_index = 0; group_index < infos.size(); ++group_index) {
        const auto & info = infos[group_index];
        const bool active = plan.effects[group_index].has_work;
        const LoweredFunc &          function = info.function;
        std::unordered_map<int, int> arg_index_map;
        for (std::size_t old_idx = 0; old_idx < function->args.size(); ++old_idx) {
            const Argument & arg = function->args[old_idx];
            if (!active && !plan.retained_arguments.count(arg.name())) continue;
            auto [it, inserted]  = arg_indices.emplace(arg.name(), merged_args.size());
            if (inserted) {
                merged_args.push_back(arg);
            } else {
                PADDLE_ENFORCE_EQ(merged_args[it->second].type(), arg.type(),
                                  ::common::errors::InvalidArgument(
                                      "RegionLoweredFuncComposer argument {} has inconsistent types", arg.name()));
                // A value produced by one group and consumed by a later group
                // is written by the composed body, so promote it to an output
                // rather than rejecting the IO mismatch.
                if (merged_args[it->second].io != arg.io) {
                    merged_args[it->second].io = ir::Argument::IO::kOutput;
                }
            }
            arg_index_map.emplace(static_cast<int>(old_idx), static_cast<int>(it->second));
        }
        if (!active) continue;
        for (const auto & info_item : function->temp_spaces) {
            auto index_it = arg_index_map.find(info_item.arg_idx());
            PADDLE_ENFORCE_NE(index_it, arg_index_map.end(),
                              ::common::errors::InvalidArgument(
                                  "RegionLoweredFuncComposer temp space references an unknown argument"));
            merged_temp_spaces.emplace_back(info_item.size(), index_it->second, info_item.need_zero_init());
        }
        for (const auto & buf : function->temp_bufs) {
            if (temp_names.insert(buf->name).second) {
                merged_temp_bufs.push_back(buf);
            }
        }
    }

    const ir::Var        shared_tile = first_loop->loop_var();
    std::vector<StmtRef> merged_body;
    // Group-boundary profiling / dump intrinsics (compile-option gated).
    // CodeGenCSpine renders `spe_profile_group` into a per-tile host-hook call
    // (tid = the tile's program id) and `spe_dump_group` into one dump-tensor
    // call per recorded output tensor (tile 0 only).
    const auto emit_profile = [&merged_body, &shared_tile](int64_t group_id, int64_t is_begin) {
        merged_body.push_back(ir::stmt::Evaluate(runtime::IntrinsicCall(
            cinn::common::Void(), "spe_profile_group", { Expr(group_id), Expr(shared_tile), Expr(is_begin) })));
    };
    const auto emit_dump = [&merged_body](int64_t group_id) {
        merged_body.push_back(
            ir::stmt::Evaluate(runtime::IntrinsicCall(cinn::common::Void(), "spe_dump_group", { Expr(group_id) })));
    };
    for (const auto & step : plan.steps) {
        if (std::holds_alternative<SpineBarrierStep>(step)) {
            merged_body.push_back(ir::stmt::Evaluate(runtime::IntrinsicCall(common::Void(), "spert_sync", {})));
        } else if (const auto * dump = std::get_if<SpineDumpGroupStep>(&step)) {
            emit_dump(static_cast<int64_t>(dump->group_index));
        } else {
            const auto i = std::get<SpineRunGroupStep>(step).group_index;
            // Copy the statement tree itself: IRCopy(LoweredFunc) shares its
            // body_block, so substituting that copy would mutate source groups.
            auto body = ir::ir_utils::IRCopy(infos[i].loop->body());
            optim::ReplaceVarWithExpr(body, infos[i].loop->loop_var(), Expr(shared_tile));
            if (enable_group_profiling) emit_profile(static_cast<int64_t>(i), 1);
            for (const StmtRef & stmt : body->stmts()) merged_body.push_back(stmt);
            if (enable_group_profiling) emit_profile(static_cast<int64_t>(i), 0);
        }
    }
    const auto planned_barriers = std::count_if(plan.steps.begin(), plan.steps.end(), [](const auto & step) {
        return std::holds_alternative<SpineBarrierStep>(step);
    });
    const auto emitted_barriers = std::count_if(merged_body.begin(), merged_body.end(), [](const auto & stmt) {
        if (!stmt.template isa<ir::stmt::Evaluate>()) return false;
        const auto * call = stmt.template as<ir::stmt::Evaluate>()->value().template As<ir::Call>();
        return call != nullptr && call->name == "spert_sync";
    });
    PADDLE_ENFORCE_EQ(emitted_barriers, planned_barriers,
                      ::common::errors::InvalidArgument("Spine composer did not emit the synchronization plan"));

    BlockRef body(merged_body);
    For      merged_loop(shared_tile, first_loop->min(), first_loop->extent(), first_loop->for_type(),
                         first_loop->device_api(), body);
    merged_loop->set_vectorize_info(first_loop->vectorize_info());
    merged_loop->set_bind_info(first_loop->bind_info());
    composed->body_block         = BlockRef({ merged_loop });
    composed->body               = ir::ConvertStmtBlockToExprBlock(composed->body_block);
    composed->name               = "spine_region";
    composed->args               = std::move(merged_args);
    composed->temp_bufs          = std::move(merged_temp_bufs);
    composed->temp_spaces        = std::move(merged_temp_spaces);
    composed->num_output_tensors = 0;
    for (const Argument & arg : composed->args) {
        composed->num_output_tensors += arg.is_output() ? 1 : 0;
    }
    for (std::size_t i = 0; i < infos.size(); ++i) {
        if (!plan.effects[i].has_work) continue;
        AppendUniqueExpr(&composed->argument_prepare_exprs, infos[i].function->argument_prepare_exprs);
        AppendUniqueExpr(&composed->buffer_data_cast_exprs, infos[i].function->buffer_data_cast_exprs);
        AppendUniqueExpr(&composed->alloc_output_buffer_exprs, infos[i].function->alloc_output_buffer_exprs);
        AppendUniqueExpr(&composed->dealloc_output_buffer_exprs, infos[i].function->dealloc_output_buffer_exprs);
    }

    RegionLoweredFuncComposerResult result;
    result.func                = std::move(composed);
    result.local_scratch_bytes = scratch_bytes;
    // Record each group's DDR output tensors so the generated EmitC can dump
    // them between groups. The names are the device function's buffer-argument
    // names (identical to the composed function's merged args, which is what
    // BuildSpineEmitCRequest maps back to slots). Zero-copy groups contribute an
    // empty plan — they write nothing.
    if (enable_group_dump) {
        result.group_dump_plan.reserve(groups.size());
        for (const auto & group : groups) {
            GroupDumpPlan dump_plan;
            dump_plan.group_index = static_cast<int64_t>(group.group_index);
            if (!plan.effects[group.group_index].has_work) {
                result.group_dump_plan.push_back(std::move(dump_plan));
                continue;
            }
            for (const Argument & arg : group.device_func->args) {
                if (!arg.is_buffer() || !arg.is_output()) {
                    continue;
                }
                const auto buffer = arg.buffer_arg();
                dump_plan.tensors.push_back(GroupDumpTensor{ arg.name(), buffer->numel(), buffer->dtype.bytes() });
            }
            result.group_dump_plan.push_back(std::move(dump_plan));
        }
    }
    std::unordered_map<std::string, RegionLoweredFuncComposerResult::ArgumentBinding> bindings;
    for (const auto & group : groups) {
        for (const auto & binding : group.argument_values) {
            auto [it, inserted] = bindings.emplace(binding.first, RegionLoweredFuncComposerResult::ArgumentBinding{
                                                                      binding.first, binding.second, false });
            if (!inserted) {
                it->second.output = it->second.output ||
                                    std::find_if(group.outputs.begin(), group.outputs.end(), [&](const auto & value) {
                                        return value == binding.second;
                                    }) != group.outputs.end();
            }
        }
    }
    for (const auto & arg : result.func->args) {
        auto it = bindings.find(arg.name());
        if (it == bindings.end() && !arg.name().empty() && arg.name().front() == '_') {
            it = bindings.find(arg.name().substr(1));
        }
        if (it != bindings.end()) {
            auto binding   = it->second;
            binding.name   = arg.name();
            binding.output = arg.is_output();
            result.argument_bindings.push_back(std::move(binding));
        }
    }
    return result;
}

ir::LoweredFunc RegionLoweredFuncComposer::Compose(const SpineGroupLoweringResults & groups,
                                                   const SpineGroupExecutionPlan & plan) const {
    return ComposeWithMetadata(groups, plan).func;
}

}  // namespace cinn::hlir::framework
