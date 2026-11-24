// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/spine_bufferization.h"

#include <algorithm>
#include <unordered_set>

#include "paddle/cinn/hlir/framework/pir/op_lowering_util.h"
#include "paddle/cinn/hlir/framework/pir/utils.h"
#include "paddle/cinn/hlir/framework/spine_zero_copy_analysis.h"
#include "paddle/cinn/hlir/framework/spmd_scratch_layout.h"
#include "paddle/cinn/lang/placeholder.h"
#include "paddle/common/enforce.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_type.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "core/cpu_utils.h"

namespace cinn::hlir::framework {
namespace {

bool Metadata(::pir::Value value) {
    if (!value) {
        return true;
    }
    auto * op = value.defining_op();
    return op && pir::CompatibleInfo::IsMetadataOnlyOp(*op);
}


}  // namespace

bool SpineBufferizationResult::IsGroupLocalConcat(const ::pir::Operation & op) const {
    if (op.name() != "pd_op.concat") return false;
    PADDLE_ENFORCE_EQ(op.num_results(), 1U,
                      ::common::errors::InvalidArgument("concat requires one result"));
    return !Contains(op.result(0));
}

int64_t SpineBufferView::SpanBytes() const {
    if (ViewElementCount(shape) == 0) {
        return 0;
    }
    int64_t last = 0;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        last = CheckedAddBytes(last, CheckedMulBytes(shape[i] - 1, strides_elements[i]));
    }
    return CheckedMulBytes(CheckedAddBytes(last, 1), dtype.bytes());
}

bool SpineBufferizationResult::Contains(::pir::Value value) const {
    return value_views_.count(value) != 0;
}

SpineBufferViewId SpineBufferizationResult::ViewId(::pir::Value value) const {
    return value_views_.at(value);
}

SpineBufferViewId SpineBufferizationResult::ViewId(const std::string & name) const {
    return named_views_.at(name);
}

const ir::Tensor & SpineBufferizationResult::Tensor(::pir::Value value) const {
    return View(ViewId(value)).tensor;
}

const std::vector<SpineCopyAction> & SpineBufferizationResult::Copies(const ::pir::Operation * op) const {
    static const std::vector<SpineCopyAction> empty;
    auto                                      it = copies_.find(op);
    return it == copies_.end() ? empty : it->second;
}

const std::vector<SpineReadSegment> & SpineBufferizationResult::ReadSegments(const ::pir::Operation * op, uint32_t operand) const {
    static const std::vector<SpineReadSegment> empty;
    const auto found = read_segments_.find(op);
    if (found == read_segments_.end()) return empty;
    const auto slot = found->second.find(operand);
    return slot == found->second.end() ? empty : slot->second;
}

const std::vector<SpineWriteSegment> & SpineBufferizationResult::WriteSegments(const ::pir::Operation * op,
                                                                               uint32_t                 result) const {
    static const std::vector<SpineWriteSegment> empty;
    const auto found = write_segments_.find(op);
    if (found == write_segments_.end()) return empty;
    const auto slot = found->second.find(result);
    return slot == found->second.end() ? empty : slot->second;
}

SpineBufferViewId SpineBufferizationResult::InitOrigin(SpineBufferViewId id) const {
    std::unordered_set<SpineBufferViewId> seen;
    for (;;) {
        PADDLE_ENFORCE_LT(id, views_.size(), ::common::errors::InvalidArgument("Init alias view is out of range"));
        PADDLE_ENFORCE_EQ(seen.insert(id).second, true,
                          ::common::errors::InvalidArgument("Init alias origin is cyclic"));
        const auto found = init_aliases_.find(id);
        if (found == init_aliases_.end()) return id;
        id = found->second;
    }
}

void SpineBufferizationResult::VerifyInitAliases() const {
    for (const auto & [id, source_id] : init_aliases_) {
        const auto & root = View(InitOrigin(id));
        const auto & source = View(source_id);
        const auto & view = View(id);
        const auto strides = ReshapeViewStrides(source, view.shape);
        PADDLE_ENFORCE_EQ(view.value != source.value && view.dtype == source.dtype &&
                              view.buffer_id == source.buffer_id && view.offset_bytes == source.offset_bytes &&
                              view.SpanBytes() == source.SpanBytes() && strides && *strides == view.strides_elements,
                          true, ::common::errors::InvalidArgument("Init alias does not preserve its source storage"));
        const auto owner = Buffer(root.buffer_id).owner;
        PADDLE_ENFORCE_EQ(owner == SpineBufferOwner::kInit || owner == SpineBufferOwner::kInitializer, true,
                          ::common::errors::InvalidArgument("Init alias has no constant origin"));
        if (owner == SpineBufferOwner::kInitializer) {
            PADDLE_ENFORCE_EQ(view.offset_bytes, 0,
                              ::common::errors::InvalidArgument("borrowed Init alias must retain the initializer base"));
            for (const auto & group : groups_) {
                for (auto input : group.inputs) {
                    PADDLE_ENFORCE_NE(ViewId(input), id,
                                      ::common::errors::InvalidArgument("borrowed Init alias reached Forward"));
                }
            }
        }
    }
}

class SpineBufferizationBuilder {
  public:
    explicit SpineBufferizationBuilder(const cinn::dialect::ir::AxisRoleMap & roles) : roles_(roles) {}

    SpineBufferizationResult Run(const ::pir::Program &            program,
                                 const std::vector<::pir::Value> & inputs,
                                 const std::vector<::pir::Value> & initializers,
                                 const std::vector<::pir::Value> & outputs, bool enable_group_dump) {
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            External(inputs[i], SpineBufferOwner::kInput, i);
        }
        for (std::size_t i = 0; i < initializers.size(); ++i) {
            External(initializers[i], SpineBufferOwner::kInitializer, i);
        }
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            External(outputs[i], SpineBufferOwner::kOutput, i);
        }
        Index(program);
        // Group dumps can observe logical outputs even after their last real
        // reader. Disable read-side segmented composition and keep conservative
        // materializations when instrumentation is enabled.
        SpineZeroCopyContext zero_copy{ result_, roles_, producers_, outputs, extra_outputs_, true, !enable_group_dump };
        RunSpineZeroCopyAnalysis(zero_copy);
        Allocate(enable_group_dump);
        Materialize();
        result_.Verify();
        return std::move(result_);
    }

  private:
    SpineBufferViewId NewView(::pir::Value value, SpineBufferOwner owner) {
        auto type = value.type().dyn_cast<paddle::dialect::DenseTensorType>();
        PADDLE_ENFORCE_EQ(static_cast<bool>(type), true,
                          ::common::errors::InvalidArgument("bufferization requires a dense tensor value"));
        SpineBufferView view;
        view.buffer_id        = result_.buffers_.size();
        view.value            = value;
        view.dtype            = pir::CompatibleInfo::ConvertIRType(type.dtype());
        view.shape            = ::common::vectorize<int64_t>(type.dims());
        view.strides_elements = DenseElementStrides(view.shape);
        result_.buffers_.push_back({ owner, -1, view.SpanBytes(), 0, 0, 0 });
        auto id = result_.views_.size();
        result_.views_.push_back(std::move(view));
        result_.value_views_.emplace(value, id);
        return id;
    }

    void External(::pir::Value value, SpineBufferOwner owner, int64_t index) {
        const bool existing                                           = result_.Contains(value);
        const auto id                                                 = NewView(value, owner);
        result_.buffers_[result_.views_[id].buffer_id].external_index = index;
        if (existing && owner == SpineBufferOwner::kOutput) {
            extra_outputs_.emplace_back(value, id);
        }
    }

    SpineBufferViewId Ensure(::pir::Value value, SpineBufferOwner owner = SpineBufferOwner::kForward) {
        return result_.Contains(value) ? result_.ViewId(value) : NewView(value, owner);
    }

    void Index(const ::pir::Program & program) {
        for (auto & top : *program.block()) {
            if (auto init = top.dyn_cast<paddle::dialect::ModuleInitOp>()) {
                auto yield = init.body()->back().dyn_cast<::pir::YieldOp>();
                PADDLE_ENFORCE_EQ(yield.num_operands(), init.num_results(),
                                  ::common::errors::InvalidArgument("bufferization init yield/result mismatch"));
                for (uint32_t i = 0; i < init.num_results(); ++i) {
                    const auto id                                 = Ensure(init.result(i), SpineBufferOwner::kInit);
                    result_.value_views_[yield.operand_source(i)] = id;
                }
                for (auto & op : *init.body()) {
                    if (op.isa<::pir::YieldOp>() || pir::CompatibleInfo::IsMetadataOnlyOp(op)) {
                        continue;
                    }
                    result_.init_ops_.push_back(&op);
                    for (auto v : op.results()) {
                        Ensure(v, SpineBufferOwner::kInit);
                        if (!Metadata(v)) {
                            result_.init_outputs_.push_back(result_.ViewId(v));
                        }
                    }
                    for (auto v : op.operands_source()) {
                        if (!Metadata(v)) {
                            PADDLE_ENFORCE_EQ(result_.Contains(v), true,
                                              ::common::errors::InvalidArgument("init input has no storage binding"));
                        }
                    }
                }
                continue;
            }
            auto pd = top.dyn_cast<paddle::dialect::ParallelDispatchOp>();
            if (!pd) {
                continue;
            }
            SpineGroupBufferInterface group;
            group.dispatch = &top;
            auto yield     = pd.body()->back().dyn_cast<::pir::YieldOp>();
            PADDLE_ENFORCE_EQ(yield && yield.num_operands() == pd.num_results(), true,
                              ::common::errors::InvalidArgument("bufferization dispatch yield/result mismatch"));
            std::unordered_map<::pir::Value, ::pir::Value> destinations;
            for (uint32_t i = 0; i < pd.num_results(); ++i) {
                Ensure(pd.result(i));
                destinations.emplace(yield.operand_source(i), pd.result(i));
                result_.value_views_[yield.operand_source(i)] = result_.ViewId(pd.result(i));
                group.outputs.push_back(pd.result(i));
            }
            for (auto & op : *pd.body()) {
                if (auto insert = op.dyn_cast<paddle::dialect::InsertTensorOp>()) {
                    const auto target            = destinations.at(insert.operand_source(0));
                    const auto source            = insert.operand_source(2);
                    auto [it, added]             = group.output_full_values.emplace(source, target);
                    result_.value_views_[source] = result_.ViewId(it->second);
                    if (!added && target != it->second) {
                        extra_outputs_.emplace_back(source, result_.ViewId(target));
                    }
                } else if (!op.isa<paddle::dialect::ExtractTensorOp>() && !op.isa<::pir::YieldOp>() &&
                           !pir::CompatibleInfo::IsMetadataOnlyOp(op)) {
                    group.compute_ops.push_back(&op);
                }
            }
            std::unordered_set<::pir::Value> seen;
            for (auto & op : *pd.body()) {
                if (auto extract = op.dyn_cast<paddle::dialect::ExtractTensorOp>()) {
                    if (!Metadata(extract.operand_source(0))) {
                        const auto source = extract.operand_source(0);
                        PADDLE_ENFORCE_EQ(result_.Contains(source), true,
                                          ::common::errors::InvalidArgument("group input has no storage binding"));
                        result_.value_views_[extract.result(0)] = result_.ViewId(source);
                        if (seen.insert(source).second) {
                            group.inputs.push_back(source);
                        }
                    }
                }
            }
            for (auto * op : group.compute_ops) {
                // An unused split section need not escape its atomic group,
                // but still has the same full source-view geometry.
                if (op->name() == "pd_op.split") {
                    for (auto v : op->results()) {
                        Ensure(v);
                    }
                }
                for (auto v : op->results()) {
                    if (result_.Contains(v)) {
                        producers_[result_.ViewId(v)] = op;
                    }
                }
                for (auto v : op->operands_source()) {
                    if (Metadata(v)) {
                        continue;
                    }
                    PADDLE_ENFORCE_EQ(result_.Contains(v) || v.defining_op() != nullptr, true,
                                      ::common::errors::InvalidArgument("captured input has no storage binding"));
                    if (result_.Contains(v) && !group.output_full_values.count(v)) {
                        auto canonical = result_.View(result_.ViewId(v)).value;
                        if (seen.insert(canonical).second) {
                            group.inputs.push_back(canonical);
                        }
                    }
                }
            }
            result_.groups_.push_back(std::move(group));
        }
        PADDLE_ENFORCE_EQ(result_.groups_.empty(), false,
                          ::common::errors::InvalidArgument("bufferization requires a dispatch group"));
    }

    void Allocate(bool enable_group_dump) {
        const auto        end = static_cast<int64_t>(result_.groups_.size());
        std::vector<bool> live(result_.buffers_.size(), false);
        for (std::size_t i = 0; i < result_.buffers_.size(); ++i) {
            auto & b = result_.buffers_[i];
            if (b.owner == SpineBufferOwner::kForward || b.owner == SpineBufferOwner::kInit) {
                b.capacity_bytes = 0;
            } else {
                live[i] = true;
            }
            b.birth = b.owner == SpineBufferOwner::kInit ? static_cast<int64_t>(result_.init_ops_.size()) : end;
            b.death = 0;
        }
        for (const auto & view : result_.views_) {
            auto &     buffer   = result_.buffers_[view.buffer_id];
            const auto required = CheckedAddBytes(view.offset_bytes, view.SpanBytes());
            if (buffer.owner == SpineBufferOwner::kForward || buffer.owner == SpineBufferOwner::kInit) {
                buffer.capacity_bytes = std::max(buffer.capacity_bytes, required);
            } else {
                PADDLE_ENFORCE_LE(required, buffer.capacity_bytes,
                                  ::common::errors::InvalidArgument("buffer view exceeds caller buffer capacity"));
            }
        }
        const auto touch = [&](SpineBufferViewId id, int64_t epoch) {
            const auto buffer_id = result_.View(id).buffer_id;
            auto &     buffer    = result_.buffers_[buffer_id];
            live[buffer_id]      = true;
            if (buffer.owner == SpineBufferOwner::kInit) {
                epoch = result_.init_ops_.size();
            }
            buffer.birth = std::min(buffer.birth, epoch);
            buffer.death = std::max(buffer.death, epoch);
        };
        for (std::size_t g = 0; g < result_.groups_.size(); ++g) {
            const auto & group = result_.groups_[g];
            if (enable_group_dump) {
                for (auto v : group.inputs) {
                    touch(result_.ViewId(v), g);
                }
                for (auto v : group.outputs) {
                    touch(result_.ViewId(v), g);
                }
            }
            for (auto * op : group.compute_ops) {
                if (!IsStorageViewOp(*op) || result_.IsGroupLocalConcat(*op)) {
                    for (uint32_t slot = 0; slot < op->num_results(); ++slot) {
                        const auto v = op->result(slot);
                        if (!result_.Contains(v)) {
                            continue;
                        }
                        const auto & segments = result_.WriteSegments(op, slot);
                        if (segments.empty()) {
                            touch(result_.ViewId(v), g);
                        } else {
                            for (const auto & segment : segments) {
                                touch(segment.destination, g);
                            }
                        }
                    }
                    for (uint32_t slot = 0; slot < op->num_operands(); ++slot) {
                        const auto v = op->operand_source(slot);
                        if (!result_.Contains(v)) {
                            continue;
                        }
                        const auto & segments = result_.ReadSegments(op, slot);
                        if (segments.empty()) {
                            touch(result_.ViewId(v), g);
                        } else {
                            for (const auto & segment : segments) {
                                touch(segment.source, g);
                            }
                        }
                    }
                }
                for (const auto & copy : result_.Copies(op)) {
                    touch(copy.source, g);
                    touch(copy.destination, g);
                }
            }
        }
        for (std::size_t epoch = 0; epoch < result_.init_ops_.size(); ++epoch) {
            const auto touch_init = [&](::pir::Value value) {
                if (!result_.Contains(value)) {
                    return;
                }
                const auto buffer_id = result_.View(result_.ViewId(value)).buffer_id;
                auto &     buffer    = result_.buffers_[buffer_id];
                if (buffer.owner != SpineBufferOwner::kInit) {
                    return;
                }
                live[buffer_id] = true;
                buffer.birth    = std::min(buffer.birth, static_cast<int64_t>(epoch));
                buffer.death    = std::max(buffer.death, static_cast<int64_t>(epoch));
            };
            for (auto value : result_.init_ops_[epoch]->results()) {
                touch_init(value);
            }
            for (auto value : result_.init_ops_[epoch]->operands_source()) {
                touch_init(value);
            }
        }
        // Forward buffers bypassed by segmented reads or copy forwarding have no
        // runtime reader or writer; keep their views as logical metadata only
        // and omit them from the forward arena.
        for (std::size_t i = 0; i < result_.buffers_.size(); ++i) {
            auto & buffer = result_.buffers_[i];
            if (buffer.owner == SpineBufferOwner::kForward && !live[i]) {
                buffer.owner          = SpineBufferOwner::kUnmaterialized;
                buffer.capacity_bytes = 0;
                buffer.birth          = 0;
                buffer.death          = 0;
            }
        }
        AllocateArena(SpineBufferOwner::kForward, end, result_.forward_arena_bytes_, result_.forward_lifetimes_);
        AllocateArena(SpineBufferOwner::kInit, result_.init_ops_.size(), result_.constant_arena_bytes_,
                      result_.constant_lifetimes_);
        std::vector<bool> used(result_.buffers_.size(), false);
        for (const auto & view : result_.views_) {
            used[view.buffer_id] = true;
        }
        std::vector<SpineBufferId>   remap(result_.buffers_.size());
        std::vector<SpineBufferPlan> buffers;
        for (std::size_t id = 0; id < result_.buffers_.size(); ++id) {
            if (used[id]) {
                remap[id] = buffers.size();
                buffers.push_back(result_.buffers_[id]);
            }
        }
        for (auto & view : result_.views_) {
            view.buffer_id = remap[view.buffer_id];
        }
        result_.buffers_ = std::move(buffers);
    }

    void AllocateArena(SpineBufferOwner                   owner,
                       int64_t                            end,
                       int64_t &                          arena_bytes,
                       std::vector<SpineBufferLifetime> & lifetimes) {
        // Related views share one root interval conservatively; independent
        // roots reuse storage only after the previous epoch's completion.
        std::vector<SpmdScratchInterval> intervals;
        for (std::size_t i = 0; i < result_.buffers_.size(); ++i) {
            auto & buffer = result_.buffers_[i];
            if (buffer.owner == owner && buffer.capacity_bytes != 0) {
                intervals.push_back({ std::to_string(i), buffer.capacity_bytes, buffer.birth, buffer.death });
            }
        }
        // Executor DDR allocations use SPINE_CACHE_LINE (SpineMemoryPool).
        // TCM callers keep their own alignment through SimulateSpmdAllocation.
        const auto layout = SimulateBufferAllocation(intervals, SPINE_CACHE_LINE);
        arena_bytes       = layout.peak_bytes;
        for (const auto & [name, offset] : layout.offset_by_name) {
            result_.buffers_[std::stoull(name)].arena_offset_bytes = offset;
        }
        for (std::size_t id = 0; id < result_.buffers_.size(); ++id) {
            const auto & b = result_.buffers_[id];
            if (b.owner == owner && b.capacity_bytes != 0) {
                lifetimes.push_back({ b.arena_offset_bytes, b.capacity_bytes, b.birth, b.death });
            }
        }
        // Publish a single byte Buffer for this arena. Distinct logical
        // roots were placement constraints, not additional runtime allocations.
        const auto arena = result_.buffers_.size();
        result_.buffers_.push_back({ owner, -1, layout.peak_bytes, 0, 0, end });
        for (auto & view : result_.views_) {
            const auto & old = result_.buffers_[view.buffer_id];
            if (old.owner != owner) {
                continue;
            }
            view.offset_bytes = CheckedAddBytes(view.offset_bytes, old.arena_offset_bytes);
            view.buffer_id    = arena;
        }
    }

    void Materialize() {
        for (std::size_t id = 0; id < result_.views_.size(); ++id) {
            auto &               view = result_.views_[id];
            const auto           name = "spine_view_" + std::to_string(id);
            std::vector<ir::Dim> shape;
            for (auto d : view.shape) {
                shape.emplace_back(name, symbol::DimExpr{ d });
            }
            // CINN represents a scalar allocation as [1]. The bufferization
            // view keeps its PIR rank; that compatibility axis is not logical.
            view.tensor = shape.empty() ?
                              lang::CreatePlaceHolder(std::vector<ir::Expr>{ ir::Expr(int64_t(1)) }, view.dtype, name) :
                              lang::CreatePlaceHolder(shape, view.dtype, name);
            for (auto s : view.strides_elements) {
                view.tensor->buffer->strides.emplace_back(s);
            }
            view.tensor->buffer->elem_offset = ir::Expr(int64_t(0));
            result_.named_views_.emplace(name, id);
            result_.named_views_.emplace(view.tensor->buffer->name, id);
        }
    }

    SpineBufferizationResult                                        result_;
    const cinn::dialect::ir::AxisRoleMap &                          roles_;
    std::unordered_map<SpineBufferViewId, const ::pir::Operation *> producers_;
    std::vector<std::pair<::pir::Value, SpineBufferViewId>>         extra_outputs_;
};

void SpineBufferizationResult::Verify() const {
    VerifyInitAliases();
    for (const auto & view : views_) {
        PADDLE_ENFORCE_EQ(view.shape.size(), view.strides_elements.size(),
                          ::common::errors::InvalidArgument("buffer view stride rank mismatch"));
        if (Buffer(view.buffer_id).owner != SpineBufferOwner::kUnmaterialized) {
            PADDLE_ENFORCE_LE(CheckedAddBytes(view.offset_bytes, view.SpanBytes()),
                              Buffer(view.buffer_id).capacity_bytes,
                              ::common::errors::InvalidArgument("buffer view exceeds its allocation"));
        }
        PADDLE_ENFORCE_EQ(view.offset_bytes % view.dtype.bytes(), 0,
                          ::common::errors::InvalidArgument("buffer view offset is not element aligned"));
    }
    for (const auto & [op, copies] : copies_) {
        for (const auto & copy : copies) {
            const auto & src = View(copy.source);
            auto         dst = View(copy.destination);
            PADDLE_ENFORCE_NE(Buffer(src.buffer_id).owner == SpineBufferOwner::kUnmaterialized ||
                                  Buffer(dst.buffer_id).owner == SpineBufferOwner::kUnmaterialized,
                              true,
                              ::common::errors::InvalidArgument("buffer copy references an unmaterialized buffer"));
            if (!copy.destination_start.empty()) {
                PADDLE_ENFORCE_EQ(copy.full_window, true,
                                  ::common::errors::InvalidArgument("subregion copy requires the full source window"));
                PADDLE_ENFORCE_EQ(copy.destination_start.size() == dst.shape.size() && src.shape.size() == dst.shape.size(), true,
                                  ::common::errors::InvalidArgument("copy subregion rank mismatch"));
                for (size_t axis = 0; axis < dst.shape.size(); ++axis) {
                    const auto start = copy.destination_start[axis];
                    PADDLE_ENFORCE_EQ(start >= 0 && start <= dst.shape[axis] &&
                                          src.shape[axis] <= dst.shape[axis] - start, true,
                                      ::common::errors::InvalidArgument("copy subregion exceeds destination"));
                    dst.offset_bytes = CheckedAddBytes(
                        dst.offset_bytes,
                        CheckedMulBytes(CheckedMulBytes(start, dst.strides_elements[axis]), dst.dtype.bytes()));
                }
                dst.shape = src.shape;
            }
            PADDLE_ENFORCE_EQ(
                src.shape == dst.shape && src.dtype == dst.dtype, true,
                ::common::errors::InvalidArgument("buffer copy endpoints must have identical logical domains"));
            PADDLE_ENFORCE_EQ(BufferViewsDisjoint(src, dst), true,
                              ::common::errors::InvalidArgument("buffer copy must not overwrite a live alias"));
        }
    }
    for (const auto & [op, slots] : read_segments_) {
        for (const auto & [slot, segments] : slots) {
            const auto & logical = View(ViewId(op->operand_source(slot)));
            int64_t covered = 0;
            for (size_t i = 0; i < segments.size(); ++i) {
                const auto & piece = View(segments[i].source);
                PADDLE_ENFORCE_NE(Buffer(piece.buffer_id).owner == SpineBufferOwner::kUnmaterialized, true,
                                  ::common::errors::InvalidArgument("segmented read leaf references an unmaterialized buffer"));
                const auto & origin = segments[i].origin;
                PADDLE_ENFORCE_EQ(piece.dtype == logical.dtype && piece.shape.size() == logical.shape.size() &&
                                  origin.size() == logical.shape.size(), true,
                                  ::common::errors::InvalidArgument("segmented read rank/dtype mismatch"));
                for (size_t axis = 0; axis < origin.size(); ++axis) {
                    PADDLE_ENFORCE_EQ(origin[axis] >= 0 && origin[axis] <= logical.shape[axis] &&
                                      piece.shape[axis] <= logical.shape[axis] - origin[axis], true,
                                      ::common::errors::InvalidArgument("segmented read outside logical operand"));
                }
                covered = CheckedAddCount(covered, ViewElementCount(piece.shape));
                for (size_t j = 0; j < i; ++j) {
                    bool disjoint = false;
                    const auto & other = View(segments[j].source);
                    for (size_t axis = 0; axis < origin.size(); ++axis) {
                        disjoint |= origin[axis] + piece.shape[axis] <= segments[j].origin[axis] ||
                                    segments[j].origin[axis] + other.shape[axis] <= origin[axis];
                    }
                    PADDLE_ENFORCE_EQ(disjoint, true,
                                      ::common::errors::InvalidArgument("segmented read rectangles overlap"));
                }
            }
            PADDLE_ENFORCE_EQ(covered, ViewElementCount(logical.shape),
                              ::common::errors::InvalidArgument("segmented read does not cover operand"));
        }
    }
    for (const auto & [op, slots] : write_segments_) {
        for (const auto & [slot, segments] : slots) {
            const auto & logical = View(ViewId(op->result(slot)));
            int64_t      covered = 0;
            for (size_t i = 0; i < segments.size(); ++i) {
                const auto & piece = View(segments[i].destination);
                PADDLE_ENFORCE_NE(
                    Buffer(piece.buffer_id).owner == SpineBufferOwner::kUnmaterialized, true,
                    ::common::errors::InvalidArgument("segmented write leaf references an unmaterialized buffer"));
                const auto & origin = segments[i].origin;
                PADDLE_ENFORCE_EQ(piece.dtype == logical.dtype && piece.shape.size() == logical.shape.size() &&
                                      origin.size() == logical.shape.size(),
                                  true, ::common::errors::InvalidArgument("segmented write rank/dtype mismatch"));
                for (size_t axis = 0; axis < origin.size(); ++axis) {
                    PADDLE_ENFORCE_EQ(origin[axis] >= 0 && origin[axis] <= logical.shape[axis] &&
                                          piece.shape[axis] <= logical.shape[axis] - origin[axis],
                                      true, ::common::errors::InvalidArgument("segmented write outside logical output"));
                }
                covered = CheckedAddCount(covered, ViewElementCount(piece.shape));
                for (size_t j = 0; j < i; ++j) {
                    bool         disjoint = false;
                    const auto & other    = View(segments[j].destination);
                    for (size_t axis = 0; axis < origin.size(); ++axis) {
                        disjoint |= origin[axis] + piece.shape[axis] <= segments[j].origin[axis] ||
                                    segments[j].origin[axis] + other.shape[axis] <= origin[axis];
                    }
                    PADDLE_ENFORCE_EQ(disjoint, true,
                                      ::common::errors::InvalidArgument("segmented write rectangles overlap"));
                    PADDLE_ENFORCE_EQ(BufferViewsDisjoint(piece, other), true,
                                      ::common::errors::InvalidArgument("segmented write physical destinations overlap"));
                }
            }
            PADDLE_ENFORCE_EQ(covered, ViewElementCount(logical.shape),
                              ::common::errors::InvalidArgument("segmented write does not cover output"));
        }
    }
    const auto verify_placements = [&](const auto & lifetimes, int64_t arena_bytes) {
        for (std::size_t i = 0; i < lifetimes.size(); ++i) {
            const auto & a = lifetimes[i];
            PADDLE_ENFORCE_LE(CheckedAddBytes(a.offset_bytes, a.size_bytes), arena_bytes,
                              ::common::errors::InvalidArgument("buffer placement exceeds arena"));
            for (std::size_t j = 0; j < i; ++j) {
                const auto & b       = lifetimes[j];
                const bool   live    = a.birth <= b.death && b.birth <= a.death;
                const bool   overlap = a.offset_bytes < CheckedAddBytes(b.offset_bytes, b.size_bytes) &&
                                     b.offset_bytes < CheckedAddBytes(a.offset_bytes, a.size_bytes);
                PADDLE_ENFORCE_EQ(live && overlap, false,
                                  ::common::errors::InvalidArgument("live buffer placements overlap"));
            }
        }
    };
    verify_placements(forward_lifetimes_, forward_arena_bytes_);
    verify_placements(constant_lifetimes_, constant_arena_bytes_);
}

void SpineBufferizationResult::Dump(std::ostream & out) const {
    for (std::size_t id = 0; id < views_.size(); ++id) {
        const auto alias = init_aliases_.find(id);
        if (alias != init_aliases_.end()) {
            out << "init_alias view=" << id << " source=" << alias->second << " origin=" << InitOrigin(id) << "\n";
        }
    }
    for (const auto & decision : section_decisions_) { out << decision << "\n"; }
    out << "spine_bufferization forward_arena_bytes=" << forward_arena_bytes_
        << " constant_arena_bytes=" << constant_arena_bytes_ << "\n";
    for (const auto & life : forward_lifetimes_) {
        out << "placement offset_bytes=" << life.offset_bytes << " bytes=" << life.size_bytes << " live=[" << life.birth
            << "," << life.death << "]\n";
    }
    for (const auto & life : constant_lifetimes_) {
        out << "constant_placement offset_bytes=" << life.offset_bytes << " bytes=" << life.size_bytes << " live=["
            << life.birth << "," << life.death << "]\n";
    }
    for (std::size_t i = 0; i < buffers_.size(); ++i) {
        const auto & b = buffers_[i];
        out << "buffer " << i << " owner=" << static_cast<int>(b.owner) << " external=" << b.external_index
            << " bytes=" << b.capacity_bytes << " arena_offset=" << b.arena_offset_bytes << " live=[" << b.birth << ","
            << b.death << "]\n";
    }
    for (std::size_t i = 0; i < views_.size(); ++i) {
        const auto & v = views_[i];
        out << "view " << i << " buffer=" << v.buffer_id << " offset_bytes=" << v.offset_bytes << " dtype=" << v.dtype;
        out << " shape=[";
        for (auto x : v.shape) {
            out << x << ",";
        }
        out << "] strides_elements=[";
        for (auto x : v.strides_elements) {
            out << x << ",";
        }
        out << "]\n";
    }
    for (const auto * op : init_ops_) {
        for (const auto & copy : Copies(op)) {
            out << "copy init op=" << op->name() << " source=" << copy.source
                << " destination=" << copy.destination << " destination_start=[";
            for (auto start : copy.destination_start) out << start << ",";
            out << "] full_window=" << copy.full_window << "\n";
        }
    }
    for (std::size_t g = 0; g < groups_.size(); ++g) {
        for (auto * op : groups_[g].compute_ops) {
            for (uint32_t slot = 0; slot < op->num_operands(); ++slot) {
                for (const auto & segment : ReadSegments(op, slot)) {
                    out << "read_segment group=" << g << " op=" << op->name() << " slot=" << slot
                        << " source=" << segment.source << " origin=[";
                    for (auto origin : segment.origin) out << origin << ",";
                    out << "]\n";
                }
            }
            for (uint32_t slot = 0; slot < op->num_results(); ++slot) {
                for (const auto & segment : WriteSegments(op, slot)) {
                    out << "write_segment group=" << g << " op=" << op->name() << " slot=" << slot
                        << " destination=" << segment.destination << " origin=[";
                    for (auto origin : segment.origin) out << origin << ",";
                    out << "]\n";
                }
            }
            for (const auto & copy : Copies(op)) {
                out << "copy group=" << g << " op=" << op->name() << " source=" << copy.source
                    << " destination=" << copy.destination << " full_window=" << copy.full_window << "\n";
            }
        }
    }
}

SpineBufferizationResult RunSpineBufferization(const ::pir::Program &                 program,
                                               const std::vector<::pir::Value> &      inputs,
                                               const std::vector<::pir::Value> &      initializers,
                                               const std::vector<::pir::Value> &      outputs,
                                               const cinn::dialect::ir::AxisRoleMap & axis_roles, bool enable_group_dump) {
    return SpineBufferizationBuilder(axis_roles).Run(program, inputs, initializers, outputs, enable_group_dump);
}

}  // namespace cinn::hlir::framework
