// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/cinn/optim/pointwise_execution_pass.h"
#include "paddle/cinn/hlir/framework/spine_group_execution_plan.h"
#include "paddle/cinn/hlir/spe/pointwise_execution_plan.h"
#include "paddle/cinn/hlir/spe/tile_access_lowering.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/cinn/optim/spmd_alloc_temp_buffers_pass.h"
#include <unordered_set>

namespace cinn::optim {
namespace {
namespace fw  = hlir::framework;
namespace spe = hlir::spe;

class PointwiseExecutionPass final : public FuncPass {
  public:
    PointwiseExecutionPass(const fw::TargetCapabilities &          capabilities,
                           const fw::SpineBufferizationResult &    buffers,
                           std::optional<fw::SpmdAllocationPlan> * approved) :
        FuncPass("pointwise_execution"),
        capabilities_(capabilities),
        buffers_(buffers),
        approved_(approved) {}

    LogicalResult Run(ir::LoweredFunc fn) override {
        approved_->reset();
        locals_.clear();
        next_site_ = 0;
        if (fn->body_block->stmts().size() != 1 || !fn->body_block->stmts()[0].isa<ir::stmt::For>()) {
            return LogicalResult::success();
        }
        const auto worker = fn->body_block->stmts()[0].as<ir::stmt::For>();
        const auto extent = fw::SimplifyTileExpr(worker->extent());
        if (!worker->is_parallel() || !extent.As<ir::IntImm>()) {
            return LogicalResult::success();
        }
        for (const auto & buffer : fn->temp_bufs) {
            locals_.insert(buffer->name);
        }
        std::vector<spe::PointwiseLoopRange> loops;
        Visit(fn->body_block, fn, worker->body(), extent.as_int64(), &loops);
        if (*approved_) {
            spe::VerifyTileLoopBounds(fn->body_block);
        }
        return LogicalResult::success();
    }

  private:
    struct Storage {
        bool                        local{ false };
        std::string                 root;
        const fw::SpineBufferView * view{ nullptr };
    };

    std::optional<Storage> ResolveStorage(const ir::Expr & expression) const {
        const auto * tensor = expression.as_tensor();
        if (!tensor || !tensor->buffer.defined()) {
            return std::nullopt;
        }
        if (locals_.count(tensor->buffer->name)) {
            return Storage{ true, tensor->buffer->name, nullptr };
        }
        const fw::SpineBufferView * found = nullptr;
        for (const auto & view : buffers_.views()) {
            // An arena buffer may back many views: only exact tensor identity
            // describes the frozen logical span used for overlap analysis.
            if (view.tensor->name != tensor->name) {
                continue;
            }
            if (found) {
                return std::nullopt;
            }
            found = &view;
        }
        if (!found) {
            return std::nullopt;
        }
        return Storage{ false, tensor->buffer->name, found };
    }

    bool DescribeStorage(const spe::Binary2DCall & call, std::array<bool, 3> * ddr) const {
        std::array<Storage, 3> storage;
        for (size_t i = 0; i < storage.size(); ++i) {
            const auto s = ResolveStorage(call.addresses[i].tensor);
            if (!s) {
                return false;
            }
            storage[i] = *s;
            (*ddr)[i]  = !s->local;
        }
        // Export copies belong to this output's producer. Input producers'
        // copies do not change this call's layout or effects.
        if (storage[2].view) {
            const auto * producer = storage[2].view->value.defining_op();
            if (producer && !buffers_.Copies(producer).empty()) {
                return false;
            }
        }
        for (size_t i = 0; i < 2; ++i) {
            if (storage[i].local != storage[2].local) {
                continue;
            }
            if (storage[i].local) {
                if (storage[i].root == storage[2].root) {
                    return false;
                }
            } else if (fw::SpineStorageMayOverlap(fw::DescribeSpineStorageAccess(buffers_, *storage[i].view),
                                                  fw::DescribeSpineStorageAccess(buffers_, *storage[2].view))) {
                return false;
            }
        }
        return true;
    }

    void Visit(ir::stmt::BlockRef                     block,
               ir::LoweredFunc                        fn,
               const ir::stmt::BlockRef &             worker_body,
               int64_t                                workers,
               std::vector<spe::PointwiseLoopRange> * loops) {
        if (!block.defined()) {
            return;
        }
        // Keep a snapshot of original sites. Never re-plan newly emitted calls.
        const auto                     original = block->stmts();
        std::vector<ir::stmt::StmtRef> kept;
        for (size_t index = 0; index < original.size(); ++index) {
            const auto & stmt = original[index];
            if (stmt.isa<ir::stmt::For>()) {
                const auto loop = stmt.as<ir::stmt::For>();
                loops->push_back({ loop->loop_var(), loop->min(), loop->extent() });
                Visit(loop->body(), fn, worker_body, workers, loops);
                loops->pop_back();
            } else if (stmt.isa<ir::stmt::IfThenElse>()) {
                const auto branch = stmt.as<ir::stmt::IfThenElse>();
                Visit(branch->true_case(), fn, worker_body, workers, loops);
                Visit(branch->false_case(), fn, worker_body, workers, loops);
            }
            std::vector<ir::stmt::StmtRef> replacement{ stmt };
            if (stmt.isa<ir::stmt::Evaluate>()) {
                const auto * kernel = stmt.as<ir::stmt::Evaluate>()->value().As<ir::Call>();
                const auto   call   = kernel ? spe::Binary2DCall::Decode(*kernel) : std::nullopt;
                if (call && !call->attrs.count("spe.pointwise_row_chunk")) {
                    const auto          profile = spe::ResolvePointwiseExecutionProfile(*call, capabilities_);
                    std::array<bool, 3> ddr;
                    if (profile && DescribeStorage(*call, &ddr)) {
                        const auto geometry = spe::DescribePointwiseExecution(*call, *loops, ddr, workers);
                        if (geometry) {
                            for (const auto & plan : spe::PlanPointwiseExecution(*geometry, capabilities_, *profile)) {
                                const auto site         = fn->name + "_pointwise_" + std::to_string(next_site_++);
                                const auto materialized = spe::MaterializePointwiseExecution(*call, plan, site);
                                auto       trial        = kept;
                                trial.insert(trial.end(), materialized.body->stmts().begin(),
                                             materialized.body->stmts().end());
                                trial.insert(trial.end(), original.begin() + index + 1, original.end());
                                block->set_stmts(trial);
                                const auto prior_size = fn->temp_bufs.size();
                                fn->temp_bufs.insert(fn->temp_bufs.end(), materialized.scratch.begin(),
                                                     materialized.scratch.end());
                                const auto layout = ComputeSpmdScratchLayout(fn->temp_bufs, worker_body);
                                if (layout.peak_bytes <= capabilities_.PerCoreTcmBytes()) {
                                    replacement = materialized.body->stmts();
                                    *approved_  = layout;
                                    VLOG(3) << "pointwise staged rows=" << plan.row_chunk << " cols=" << plan.cols
                                            << " group_peak=" << layout.peak_bytes;
                                    break;
                                }
                                VLOG(3) << "pointwise rejected rows=" << plan.row_chunk
                                        << " group_peak=" << layout.peak_bytes
                                        << " capacity=" << capabilities_.PerCoreTcmBytes();
                                fn->temp_bufs.resize(prior_size);
                                trial = kept;
                                trial.insert(trial.end(), original.begin() + index, original.end());
                                block->set_stmts(trial);
                            }
                        }
                    }
                }
            }
            kept.insert(kept.end(), replacement.begin(), replacement.end());
        }
        block->set_stmts(kept);
    }

    fw::TargetCapabilities                  capabilities_;
    const fw::SpineBufferizationResult &    buffers_;
    std::optional<fw::SpmdAllocationPlan> * approved_;
    std::unordered_set<std::string>         locals_;
    size_t                                  next_site_{ 0 };
};
}  // namespace

std::unique_ptr<FuncPass> CreatePointwiseExecutionPass(const fw::TargetCapabilities &          capabilities,
                                                       const fw::SpineBufferizationResult &    buffers,
                                                       std::optional<fw::SpmdAllocationPlan> * approved_layout) {
    return std::make_unique<PointwiseExecutionPass>(capabilities, buffers, approved_layout);
}
}  // namespace cinn::optim
