// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/spine_bufferization.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <unordered_set>

#include "paddle/cinn/hlir/framework/pir/op_lowering_util.h"
#include "paddle/cinn/hlir/framework/pir/utils.h"
#include "paddle/cinn/hlir/framework/operator_call.h"
#include "paddle/cinn/hlir/framework/spmd_scratch_layout.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/cinn/lang/placeholder.h"
#include "paddle/common/ddim.h"
#include "paddle/common/enforce.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_type.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "core/cpu_utils.h"

namespace cinn::hlir::framework {
namespace {

int64_t Add(int64_t a, int64_t b) {
    PADDLE_ENFORCE_EQ(a >= 0 && b >= 0 && a <= std::numeric_limits<int64_t>::max() - b, true,
                      ::common::errors::InvalidArgument("bufferization byte addition overflows"));
    return a + b;
}

int64_t Mul(int64_t a, int64_t b) {
    PADDLE_ENFORCE_EQ(a >= 0 && b >= 0 && (b == 0 || a <= std::numeric_limits<int64_t>::max() / b), true,
                      ::common::errors::InvalidArgument("bufferization extent multiplication overflows"));
    return a * b;
}

std::vector<int64_t> DenseStrides(const std::vector<int64_t> & shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (std::size_t i = shape.size(); i > 1; --i) {
        strides[i - 2] = Mul(strides[i - 1], shape[i - 1]);
    }
    return strides;
}

int64_t Numel(const std::vector<int64_t> & shape) {
    int64_t n = 1;
    for (auto d : shape) {
        n = Mul(n, d);
    }
    return n;
}

bool Metadata(::pir::Value value) {
    if (!value) {
        return true;
    }
    auto * op = value.defining_op();
    return op && pir::CompatibleInfo::IsMetadataOnlyOp(*op);
}

bool Reshape(const ::pir::Operation & op) {
    const auto & n = op.name();
    return n == "pd_op.reshape" || n == "pd_op.flatten" || n == "pd_op.squeeze" || n == "pd_op.unsqueeze";
}

bool ViewOp(const ::pir::Operation & op) {
    return Reshape(op) || op.name() == "pd_op.split" || op.name() == "pd_op.concat" || op.name() == "pd_op.slice";
}

int64_t Axis(const ::pir::Operation & op, std::size_t rank) {
    const auto attr = op.attribute("axis");
    PADDLE_ENFORCE_EQ(attr.isa<::pir::Int32Attribute>() || attr.isa<::pir::Int64Attribute>(), true,
                      ::common::errors::InvalidArgument("bufferization split/concat requires an integer axis"));
    int64_t    axis = attr.isa<::pir::Int32Attribute>() ? attr.dyn_cast<::pir::Int32Attribute>().data() :
                                                          attr.dyn_cast<::pir::Int64Attribute>().data();
    if (axis < 0) {
        axis += rank;
    }
    PADDLE_ENFORCE_EQ(axis >= 0 && axis < static_cast<int64_t>(rank), true,
                      ::common::errors::InvalidArgument("bufferization split/concat axis is out of range"));
    return axis;
}

// Match contiguous chunks from the innermost axis. This permits folding S/S
// while preserving a channel gap, but never flattens across that gap.
std::optional<std::vector<int64_t>> ReshapeStrides(const SpineBufferView & source, const std::vector<int64_t> & shape) {
    if (Numel(source.shape) != Numel(shape)) {
        return std::nullopt;
    }
    // A scalar and any unit-element shape have the same single storage
    // element. There is no innermost stride to inspect on a rank-zero view.
    if (Numel(shape) <= 1) {
        return DenseStrides(shape);
    }
    std::vector<int64_t> result(shape.size());
    int64_t              j            = static_cast<int64_t>(shape.size()) - 1;
    int64_t              chunk_stride = source.strides_elements.back();
    int64_t              source_count = 1, dest_count = 1;
    for (int64_t i = static_cast<int64_t>(source.shape.size()) - 1; i >= 0; --i) {
        source_count = Mul(source_count, source.shape[i]);
        if (i == 0 || (source.shape[i - 1] != 1 && source.strides_elements[i - 1] != Mul(source_count, chunk_stride))) {
            while (j >= 0 && (dest_count < source_count || shape[j] == 1)) {
                result[j]  = Mul(dest_count, chunk_stride);
                dest_count = Mul(dest_count, shape[j--]);
            }
            if (dest_count != source_count) {
                return std::nullopt;
            }
            if (i > 0) {
                chunk_stride = source.strides_elements[i - 1];
            }
            source_count = dest_count = 1;
        }
    }
    return j == -1 ? std::optional<std::vector<int64_t>>(result) : std::nullopt;
}

bool SameLayout(const SpineBufferView & a, const SpineBufferView & b) {
    return a.buffer_id == b.buffer_id && a.offset_bytes == b.offset_bytes && a.dtype == b.dtype && a.shape == b.shape &&
           a.strides_elements == b.strides_elements;
}

bool Disjoint(const SpineBufferView & a, const SpineBufferView & b) {
    if (a.buffer_id != b.buffer_id || a.SpanBytes() == 0 || b.SpanBytes() == 0) {
        return true;
    }
    if (Add(a.offset_bytes, a.SpanBytes()) <= b.offset_bytes || Add(b.offset_bytes, b.SpanBytes()) <= a.offset_bytes) {
        return true;
    }
    // Equal row grids with distinct contiguous channel sections can overlap
    // in bounding span while touching disjoint bytes in every row.
    if (a.dtype != b.dtype || a.strides_elements != b.strides_elements || a.shape.size() < 2 ||
        a.strides_elements.back() != 1) {
        return false;
    }
    const auto row = Mul(a.strides_elements[a.shape.size() - 2], a.dtype.bytes());
    if (row == 0) {
        return false;
    }
    for (std::size_t i = 0; i + 1 < a.shape.size(); ++i) {
        if (Mul(a.strides_elements[i], a.dtype.bytes()) % row != 0) {
            return false;
        }
    }
    const auto ao = a.offset_bytes % row, bo = b.offset_bytes % row;
    const auto ae = Add(ao, Mul(a.shape.back(), a.dtype.bytes()));
    const auto be = Add(bo, Mul(b.shape.back(), b.dtype.bytes()));
    return ae <= row && be <= row && (ae <= bo || be <= ao);
}

}  // namespace

bool SpineBufferizationResult::IsGroupLocalConcat(const ::pir::Operation & op) const {
    if (op.name() != "pd_op.concat") return false;
    PADDLE_ENFORCE_EQ(op.num_results(), 1U,
                      ::common::errors::InvalidArgument("concat requires one result"));
    return !Contains(op.result(0));
}

int64_t SpineBufferView::SpanBytes() const {
    if (Numel(shape) == 0) {
        return 0;
    }
    int64_t last = 0;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        last = Add(last, Mul(shape[i] - 1, strides_elements[i]));
    }
    return Mul(Add(last, 1), dtype.bytes());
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
        const auto strides = ReshapeStrides(source, view.shape);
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
                                 const std::vector<::pir::Value> & outputs) {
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
        PlanInitViews(outputs);
        result_.VerifyInitAliases();
        PlanViews(false);
        for (std::size_t id = 0; id < result_.views_.size(); ++id) {
            NormalizeSection(id);
        }
        // Destinations are fixed before their producers lower. Traverse consumers
        // first so a chain of concatenations inherits its final output pitch.
        for (auto g = result_.groups_.rbegin(); g != result_.groups_.rend(); ++g) {
            for (auto * op : g->compute_ops) {
                if (op->name() == "pd_op.concat" && !result_.IsGroupLocalConcat(*op)) {
                    RedirectConcat(*op);
                    RedirectSectionFamilies(*op);
                }
            }
        }
        PlanViews(true);
        for (auto * op : result_.init_ops_) {
            if (op->name() == "pd_op.concat") RecordConcatCopies(*op);
        }
        RecordExtraOutputs();
        PADDLE_ENFORCE_EQ(ValidateSectionStorage().empty(), true,
                          ::common::errors::InvalidArgument("committed section layout failed final replay"));
        ForwardSliceCopies();
        Allocate();
        Materialize();
        result_.Verify();
        return std::move(result_);
    }

  private:
    void PlanInitViews(const std::vector<::pir::Value> & outputs) {
        std::unordered_set<SpineBufferViewId> forward_views;
        for (auto output : outputs) forward_views.insert(result_.ViewId(output));
        for (const auto & group : result_.groups_) {
            for (auto input : group.inputs) forward_views.insert(result_.ViewId(input));
        }
        for (auto * op : result_.init_ops_) {
            if (!Reshape(*op)) continue;
            const auto source_id = result_.ViewId(op->operand_source(0));
            const auto source = result_.View(source_id);
            const auto id = result_.ViewId(op->result(0));
            auto candidate = result_.View(id);
            PADDLE_ENFORCE_EQ(source.dtype == candidate.dtype && Numel(source.shape) == Numel(candidate.shape), true,
                              ::common::errors::InvalidArgument("Init shape view must preserve dtype and element count"));
            const auto owner = result_.Buffer(source.buffer_id).owner;
            const auto strides = ReshapeStrides(source, candidate.shape);
            const bool borrowed = owner == SpineBufferOwner::kInitializer;
            const bool owned = owner == SpineBufferOwner::kInit;
            if (strides && (owned || (borrowed && source.offset_bytes == 0 && !forward_views.count(id))) &&
                result_.Buffer(candidate.buffer_id).owner == SpineBufferOwner::kInit) {
                candidate.buffer_id = source.buffer_id;
                candidate.offset_bytes = source.offset_bytes;
                candidate.strides_elements = *strides;
                if (candidate.SpanBytes() == source.SpanBytes() && LayoutAccepted(id, candidate)) {
                    result_.views_[id] = std::move(candidate);
                    result_.init_aliases_.emplace(id, source_id);
                    continue;
                }
            }
            RecordReshapeCopy(*op);
        }
    }

    void RecordExtraOutputs() {
        for (const auto & [value, destination] : extra_outputs_) {
            const auto source = result_.ViewId(value);
            auto       found  = producers_.find(source);
            auto *     op     = found == producers_.end() ? result_.groups_.back().compute_ops.back() : found->second;
            result_.copies_[op].push_back({ source, destination, found == producers_.end() || ViewOp(*op) });
        }
    }

    SpineBufferViewId NewView(::pir::Value value, SpineBufferOwner owner) {
        auto type = value.type().dyn_cast<paddle::dialect::DenseTensorType>();
        PADDLE_ENFORCE_EQ(static_cast<bool>(type), true,
                          ::common::errors::InvalidArgument("bufferization requires a dense tensor value"));
        SpineBufferView view;
        view.buffer_id = result_.buffers_.size();
        view.value     = value;
        view.dtype     = pir::CompatibleInfo::ConvertIRType(type.dtype());
        view.shape     = ::common::vectorize<int64_t>(type.dims());
        view.strides_elements = DenseStrides(view.shape);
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

    bool LayoutAccepted(SpineBufferViewId id, const SpineBufferView & view) const {
        // Check consumers of this full value, not downstream users of a
        // containing Concat. This also covers ordinary redirects and joins.
        for (const auto & group : result_.groups_) {
            for (const auto * op : group.compute_ops) {
                if (ViewOp(*op) && !result_.IsGroupLocalConcat(*op)) { continue; }
                for (uint32_t slot = 0; slot < op->num_operands(); ++slot) {
                    const auto value = op->operand_source(slot);
                    if (result_.Contains(value) && result_.ViewId(value) == id &&
                        !spe::AcceptsSectionStorage(*op, slot, false, view.dtype, view.shape, view.strides_elements)) {
                        return false;
                    }
                }
            }
        }
        const auto producer = producers_.find(id);
        if (producer != producers_.end()) {
            for (uint32_t slot = 0; slot < producer->second->num_results(); ++slot) {
                const auto value = producer->second->result(slot);
                if (result_.Contains(value) && result_.ViewId(value) == id &&
                    !spe::AcceptsSectionStorage(*producer->second, slot, true, view.dtype, view.shape, view.strides_elements))
                    return false;
            }
        }
        const auto dense      = DenseStrides(view.shape);
        bool       contiguous = true;
        for (size_t axis = 0; axis < view.shape.size(); ++axis) {
            contiguous &= view.shape[axis] <= 1 || view.strides_elements[axis] == dense[axis];
        }
        if (contiguous) {
            return true;
        }
        if (producer == producers_.end()) {
            return true;
        }
        if (FindOperatorCallSpec(producer->second->name())) {
            // Whole operators consume explicit physical strides. The group
            // lowerer separately proves disjoint output byte ranges.
            return true;
        }
        // View descriptors may change rank without introducing any new kernel
        // access. Their consumers still receive the retained physical strides.
        if (Reshape(*producer->second)) {
            return true;
        }
        if (spe::SupportsStridedPointwiseOutput(*producer->second, view.shape, view.strides_elements)) {
            return true;
        }
        const auto roles = roles_.find(producer->second);
        if (roles == roles_.end()) {
            return false;
        }
        using R = paddle::dialect::AxisRole;
        if (roles->second == std::vector<R>{ R::kBatch, R::kSpatial, R::kSpatial, R::kChannel }) {
            return view.shape.size() == 4 && view.strides_elements[3] == 1 &&
                   view.strides_elements[1] == Mul(view.shape[2], view.strides_elements[2]);
        }
        // Non-spatial row tensors accept a contiguous channel run. Other
        // layouts retain their existing dense materialization.
        return view.shape.size() == 2 && roles->second.size() == 2 && roles->second.back() == R::kChannel &&
               view.strides_elements.back() == 1;
    }

    SpineBufferView Section(const SpineBufferView & parent,
                            const SpineBufferView & child,
                            int64_t                 axis,
                            int64_t                 prefix) const {
        auto view      = child;
        view.buffer_id = parent.buffer_id;
        view.offset_bytes =
            Add(parent.offset_bytes, Mul(Mul(prefix, parent.strides_elements[axis]), parent.dtype.bytes()));
        view.strides_elements = parent.strides_elements;
        return view;
    }

    void AliasOrCopy(SpineBufferViewId        id,
                     const SpineBufferView &  candidate,
                     const ::pir::Operation * op,
                     bool                     record) {
        auto &     dest  = result_.views_[id];
        const auto owner = result_.Buffer(dest.buffer_id).owner;
        if (owner == SpineBufferOwner::kForward && LayoutAccepted(id, candidate)) {
            dest = candidate;
        } else if (record && !SameLayout(dest, candidate)) {
            const auto source_id = result_.views_.size();
            result_.views_.push_back(candidate);
            result_.copies_[op].push_back({ source_id, id, true });
        }
    }

    void RecordReshapeCopy(const ::pir::Operation & op) {
        const auto source_id = result_.ViewId(op.operand_source(0));
        const auto & source = result_.View(source_id);
        auto write = result_.View(result_.ViewId(op.result(0)));
        PADDLE_ENFORCE_EQ(source.dtype == write.dtype, true,
                          ::common::errors::InvalidArgument("reshape copy requires matching dense element types"));
        PADDLE_ENFORCE_EQ(Numel(source.shape), Numel(write.shape),
                          ::common::errors::InvalidArgument("reshape copy must preserve the full element count"));
        // Retain the destination's identity and storage, but copy through the
        // source rank. A materialized destination needs a real producer.
        write.shape = source.shape;
        write.strides_elements = DenseStrides(write.shape);
        const auto write_id = result_.views_.size();
        result_.views_.push_back(std::move(write));
        result_.copies_[&op].push_back({ source_id, write_id, true });
    }

    void PlanViews(bool record) {
        for (const auto & group : result_.groups_) {
            for (auto * op : group.compute_ops) {
                if (!ViewOp(*op) || result_.IsGroupLocalConcat(*op)) {
                    continue;
                }
                for (auto value : op->results()) {
                    PADDLE_ENFORCE_EQ(result_.Contains(value), true,
                                      ::common::errors::InvalidArgument("view result has no full-output mapping"));
                }
                const auto src_id = result_.ViewId(op->operand_source(0));
                const auto source = result_.View(src_id);
                if (op->name() == "pd_op.split") {
                    int64_t prefix = 0;
                    auto    axis   = Axis(*op, source.shape.size());
                    for (auto value : op->results()) {
                        const auto id        = result_.ViewId(value);
                        const auto candidate = Section(source, result_.View(id), axis, prefix);
                        prefix               = Add(prefix, candidate.shape[axis]);
                        AliasOrCopy(id, candidate, op, record);
                    }
                    PADDLE_ENFORCE_EQ(prefix, source.shape[axis],
                                      ::common::errors::InvalidArgument("split sections do not cover their source"));
                } else if (op->name() == "pd_op.slice") {
                    const auto id              = result_.ViewId(op->result(0));
                    auto       candidate       = result_.View(id);
                    candidate.buffer_id        = source.buffer_id;
                    candidate.offset_bytes     = source.offset_bytes;
                    candidate.strides_elements = source.strides_elements;
                    const auto axes            = op->attribute("axes").dyn_cast<::pir::ArrayAttribute>().AsVector();
                    const auto starts          = op->attribute("starts").dyn_cast<::pir::ArrayAttribute>().AsVector();
                    const auto steps           = op->attribute("strides").dyn_cast<::pir::ArrayAttribute>().AsVector();
                    PADDLE_ENFORCE_EQ(axes.size() == starts.size() && axes.size() == steps.size(), true,
                                      ::common::errors::InvalidArgument("Slice parameter length mismatch"));
                    for (size_t i = 0; i < axes.size(); ++i) {
                        const auto axis  = axes[i].dyn_cast<::pir::Int64Attribute>().data();
                        const auto start = starts[i].dyn_cast<::pir::Int64Attribute>().data();
                        const auto step = steps[i].dyn_cast<::pir::Int64Attribute>().data();
                        PADDLE_ENFORCE_EQ(
                            axis >= 0 && axis < static_cast<int64_t>(source.shape.size()) && start >= 0 && step > 0 &&
                                start < source.shape[axis] && candidate.shape[axis] > 0 &&
                                candidate.shape[axis] - 1 <= (source.shape[axis] - 1 - start) / step,
                            true, ::common::errors::InvalidArgument("Slice requires normalized positive-step bounds"));
                        candidate.strides_elements[axis] = Mul(source.strides_elements[axis], step);
                        candidate.offset_bytes =
                            Add(candidate.offset_bytes,
                                Mul(Mul(start, source.strides_elements[axis]), source.dtype.bytes()));
                    }
                    AliasOrCopy(id, candidate, op, record);
                } else if (Reshape(*op)) {
                    const auto id = result_.ViewId(op->result(0));
                    PADDLE_ENFORCE_EQ(
                        source.dtype == result_.View(id).dtype, true,
                        ::common::errors::InvalidArgument("zero-copy view requires matching dense element types"));
                    PADDLE_ENFORCE_EQ(
                        Numel(source.shape), Numel(result_.View(id).shape),
                        ::common::errors::InvalidArgument("zero-copy view must preserve the full element count"));
                    const auto strides = ReshapeStrides(source, result_.View(id).shape);
                    if (strides) {
                        auto candidate             = result_.View(id);
                        candidate.buffer_id        = source.buffer_id;
                        candidate.offset_bytes     = source.offset_bytes;
                        candidate.strides_elements = *strides;
                        AliasOrCopy(id, candidate, op, record);
                    } else if (record) {
                        RecordReshapeCopy(*op);
                    }
                } else {
                    const auto id     = result_.ViewId(op->result(0));
                    auto       output = result_.View(id);
                    const auto axis   = Axis(*op, output.shape.size());
                    // Reassemble an existing set of sections, without redirecting
                    // a caller's fixed output to a different external buffer.
                    if (result_.Buffer(output.buffer_id).owner == SpineBufferOwner::kForward && !locked_views_.count(id)) {
                        auto joined             = output;
                        joined.buffer_id        = source.buffer_id;
                        joined.offset_bytes     = source.offset_bytes;
                        joined.strides_elements = source.strides_elements;
                        int64_t prefix          = 0;
                        bool    ready           = true;
                        for (auto v : op->operands_source()) {
                            const auto & in = result_.View(result_.ViewId(v));
                            ready &= SameLayout(in, Section(joined, in, axis, prefix));
                            prefix = Add(prefix, in.shape[axis]);
                        }
                        if (ready && LayoutAccepted(id, joined)) {
                            result_.views_[id] = output = joined;
                        }
                    }
                    if (!record) {
                        continue;
                    }
                    RecordConcatCopies(*op);
                }
            }
        }
    }

    void RecordConcatCopies(const ::pir::Operation & op) {
        PADDLE_ENFORCE_EQ(op.num_results(), 1U, ::common::errors::InvalidArgument("concat requires one result"));
        const auto output_id = result_.ViewId(op.result(0));
        const auto output = result_.View(output_id);
        const auto axis = Axis(op, output.shape.size());
        const bool init = result_.Buffer(output.buffer_id).owner == SpineBufferOwner::kInit;
        int64_t prefix = 0;
        for (auto value : op.operands_source()) {
            const auto input_id = result_.ViewId(value);
            const auto input = result_.View(input_id);
            PADDLE_ENFORCE_EQ(input.shape.size(), output.shape.size(),
                              ::common::errors::InvalidArgument("concat rank mismatch"));
            PADDLE_ENFORCE_EQ(input.dtype, output.dtype, ::common::errors::InvalidArgument("concat dtype mismatch"));
            for (size_t i = 0; i < output.shape.size(); ++i) {
                PADDLE_ENFORCE_EQ(input.shape[i] > 0 && output.shape[i] > 0 &&
                                      (i == static_cast<size_t>(axis) || input.shape[i] == output.shape[i]), true,
                                  ::common::errors::InvalidArgument("concat shape mismatch"));
            }
            PADDLE_ENFORCE_LE(input.shape[axis], output.shape[axis] - prefix,
                              ::common::errors::InvalidArgument("concat section exceeds output"));
            auto write = Section(output, input, axis, prefix);
            if (init) {
                std::vector<int64_t> start(output.shape.size(), 0);
                start[axis] = prefix;
                result_.copies_[&op].push_back({input_id, output_id, true, std::move(start)});
            } else if (!SameLayout(input, write)) {
                const auto write_id = result_.views_.size();
                result_.views_.push_back(std::move(write));
                result_.copies_[&op].push_back({input_id, write_id, true});
            }
            prefix = Add(prefix, input.shape[axis]);
        }
        PADDLE_ENFORCE_EQ(prefix, output.shape[axis],
                          ::common::errors::InvalidArgument("concat sections do not cover output"));
    }

    void RedirectConcat(const ::pir::Operation & op) {
        const auto output = result_.View(result_.ViewId(op.result(0)));
        const auto axis   = Axis(op, output.shape.size());
        int64_t    prefix = 0;
        for (auto value : op.operands_source()) {
            const auto id        = result_.ViewId(value);
            auto &     in        = result_.views_[id];
            const auto candidate = Section(output, in, axis, prefix);
            prefix               = Add(prefix, in.shape[axis]);
            const auto producer  = producers_.find(id);
            if (producer == producers_.end() || ViewOp(*producer->second) ||
                result_.Buffer(in.buffer_id).owner != SpineBufferOwner::kForward || redirected_.count(id) ||
                in.buffer_id == output.buffer_id || !LayoutAccepted(id, candidate)) {
                continue;
            }
            // Keep a private source if another view already depends on its
            // layout. Such sections still use the common copy action path.
            bool shared = false;
            for (std::size_t other = 0; other < result_.views_.size(); ++other) {
                if (other != id && result_.views_[other].buffer_id == in.buffer_id) {
                    shared = true;
                }
            }
            if (shared) {
                continue;
            }
            // A later ordinary redirect must preserve every committed family.
            if (!protected_roots_.empty()) {
                auto trial = *this;
                trial.result_.views_[id] = candidate;
                if (!trial.CheckSectionReplay().empty()) { continue; }
            }
            in = candidate;
            redirected_.insert(id);
        }
    }

    struct SectionAlias {
        SpineBufferViewId root;
        int64_t start;
    };

    std::optional<SectionAlias> NormalizeSection(SpineBufferViewId id) {
        if (auto found = section_aliases_.find(id); found != section_aliases_.end()) {
            return found->second;
        }
        const auto finish = [&](std::optional<SectionAlias> alias) {
            section_aliases_[id] = alias;
            return alias;
        };
        const auto & view = result_.View(id);
        if ((view.shape.size() != 2 && view.shape.size() != 4) ||
            std::any_of(view.shape.begin(), view.shape.end(), [](auto d) { return d <= 0; })) {
            return finish(std::nullopt);
        }
        const auto producer = producers_.find(id);
        if (producer == producers_.end()) { return finish(std::nullopt); }
        const auto & op = *producer->second;
        if (!ViewOp(op)) { return finish(SectionAlias{ id, 0 }); }
        if (op.name() != "pd_op.split" && op.name() != "pd_op.slice") { return finish(std::nullopt); }
        const auto parent_id = result_.ViewId(op.operand_source(0));
        const auto parent_alias = NormalizeSection(parent_id);
        if (!parent_alias) { return finish(std::nullopt); }
        const auto & parent = result_.View(parent_id);
        if (parent.dtype != view.dtype || parent.shape.size() != view.shape.size()) { return finish(std::nullopt); }
        for (std::size_t axis = 0; axis + 1 < view.shape.size(); ++axis) {
            if (parent.shape[axis] != view.shape[axis]) { return finish(std::nullopt); }
        }
        const auto axis = static_cast<int64_t>(view.shape.size() - 1);
        int64_t start = 0;
        if (op.name() == "pd_op.split") {
            if (Axis(op, view.shape.size()) != axis) { return finish(std::nullopt); }
            for (auto value : op.results()) {
                const auto child = result_.ViewId(value);
                if (child == id) { break; }
                start = Add(start, result_.View(child).shape.back());
            }
        } else {
            const auto axes = op.attribute("axes").dyn_cast<::pir::ArrayAttribute>().AsVector();
            const auto starts = op.attribute("starts").dyn_cast<::pir::ArrayAttribute>().AsVector();
            const auto steps = op.attribute("strides").dyn_cast<::pir::ArrayAttribute>().AsVector();
            for (std::size_t i = 0; i < axes.size(); ++i) {
                const auto a = axes[i].dyn_cast<::pir::Int64Attribute>().data();
                const auto begin = starts[i].dyn_cast<::pir::Int64Attribute>().data();
                if (steps[i].dyn_cast<::pir::Int64Attribute>().data() != 1 || (a != axis && begin != 0)) {
                    return finish(std::nullopt);
                }
                if (a == axis) { start = begin; }
            }
        }
        if (start < 0 || Add(start, view.shape.back()) > parent.shape.back() ||
            result_.Buffer(view.buffer_id).owner != SpineBufferOwner::kForward ||
            !SameLayout(view, Section(parent, view, axis, start))) {
            return finish(std::nullopt);
        }
        return finish(SectionAlias{ parent_alias->root, Add(parent_alias->start, start) });
    }

    bool FamilyMember(SpineBufferViewId id, SpineBufferViewId root) const {
        const auto it = section_aliases_.find(id);
        return it != section_aliases_.end() && it->second && it->second->root == root;
    }

    // Validate actual DDR slots; view descriptors themselves are never writers.
    // Pairwise R/R overlap is deliberately permitted for side Slice consumers.
    std::string ValidateSectionStorage() const {
        if (protected_roots_.empty()) { return {}; }
        for (const auto & [id, expected] : locked_views_) {
            if (!SameLayout(result_.View(id), expected)) { return "view replay changed a committed layout"; }
        }
        std::vector<SpineBufferViewId> writers;
        const auto protected_view = [&](SpineBufferViewId id) {
            return protected_roots_.count(result_.View(id).buffer_id) != 0;
        };
        for (const auto & group : result_.groups_) {
            for (const auto * op : group.compute_ops) {
                std::vector<SpineBufferViewId> reads, writes;
                if (!ViewOp(*op) || result_.IsGroupLocalConcat(*op)) {
                    for (uint32_t slot = 0; slot < op->num_operands(); ++slot) {
                        const auto value = op->operand_source(slot);
                        if (!result_.Contains(value)) { continue; }
                        const auto id = result_.ViewId(value);
                        if (!protected_view(id)) { continue; }
                        const auto & v = result_.View(id);
                        if (!spe::AcceptsSectionStorage(*op, slot, false, v.dtype, v.shape, v.strides_elements)) {
                            return "unsupported read slot: " + op->name() + ":" + std::to_string(slot);
                        }
                        reads.push_back(id);
                    }
                    for (uint32_t slot = 0; slot < op->num_results(); ++slot) {
                        const auto value = op->result(slot);
                        if (!result_.Contains(value)) { continue; }
                        const auto id = result_.ViewId(value);
                        if (!protected_view(id)) { continue; }
                        const auto & v = result_.View(id);
                        if (!spe::AcceptsSectionStorage(*op, slot, true, v.dtype, v.shape, v.strides_elements)) {
                            return "unsupported write slot: " + op->name() + ":" + std::to_string(slot);
                        }
                        writes.push_back(id);
                    }
                } else {
                    for (auto value : op->results()) {
                        const auto id = result_.ViewId(value);
                        if (protected_view(id) && op->name() != "pd_op.concat" && !locked_views_.count(id)) {
                            return "untracked target view";
                        }
                    }
                }
                for (auto read : reads) {
                    for (auto write : writes) {
                        if (!Disjoint(result_.View(read), result_.View(write))) { return "kernel read/write overlap"; }
                    }
                }
                writers.insert(writers.end(), writes.begin(), writes.end());
                for (const auto & copy : result_.Copies(op)) {
                    if (!protected_view(copy.source) && !protected_view(copy.destination)) { continue; }
                    if (!Disjoint(result_.View(copy.source), result_.View(copy.destination))) { return "copy overlap"; }
                    if (protected_view(copy.destination)) { writers.push_back(copy.destination); }
                }
            }
        }
        for (std::size_t i = 0; i < writers.size(); ++i) {
            for (std::size_t j = 0; j < i; ++j) {
                if (!Disjoint(result_.View(writers[i]), result_.View(writers[j]))) { return "multiple section writers"; }
            }
        }
        return {};
    }

    std::string CheckSectionReplay() const {
        if (protected_roots_.empty()) { return {}; }
        // The speculative copy is never published: use exactly the final
        // forward rules, including synthetic copy views and extra exports.
        auto replay = *this;
        replay.PlanViews(true);
        replay.RecordExtraOutputs();
        return replay.ValidateSectionStorage();
    }

    std::string TrySectionFamily(const ::pir::Operation & concat, SpineBufferViewId root) {
        const auto output_id = result_.ViewId(concat.result(0));
        const auto & output = result_.View(output_id);
        const auto & source = result_.View(root);
        const auto axis = static_cast<int64_t>(source.shape.size() - 1);
        if (Axis(concat, output.shape.size()) != axis || source.dtype != output.dtype ||
            source.shape.size() != output.shape.size()) { return "incompatible concat axis/type"; }
        for (std::size_t a = 0; a + 1 < source.shape.size(); ++a) {
            if (source.shape[a] != output.shape[a]) { return "incompatible non-channel extent"; }
        }
        const auto producer = producers_.at(root);
        const auto role = roles_.find(producer);
        using R = paddle::dialect::AxisRole;
        if (role == roles_.end() ||
            !(role->second == std::vector<R>{ R::kBatch, R::kSpatial, R::kSpatial, R::kChannel } ||
              (role->second.size() == 2 && role->second.back() == R::kChannel))) {
            return "source is not a channel feature";
        }
        if (producer->num_results() != 1 || result_.Buffer(source.buffer_id).owner != SpineBufferOwner::kForward ||
            result_.Buffer(output.buffer_id).owner != SpineBufferOwner::kForward) { return "fixed or multi-output root"; }
        int64_t prefix = 0, covered = 0, destination = -1;
        bool ended = false;
        for (auto value : concat.operands_source()) {
            const auto id = result_.ViewId(value);
            const auto & in = result_.View(id);
            if (FamilyMember(id, root)) {
                if (ended || section_aliases_.at(id)->start != covered) { return "unordered or repeated sections"; }
                if (destination < 0) { destination = prefix; }
                if (prefix != Add(destination, covered)) { return "inconsistent destination prefix"; }
                covered = Add(covered, in.shape.back());
            } else if (destination >= 0) { ended = true; }
            prefix = Add(prefix, in.shape[axis]);
        }
        if (destination < 0 || covered != source.shape.back()) { return "partial source coverage"; }
        if (Add(destination, covered) > output.shape.back()) { return "section exceeds concat domain"; }
        const auto candidate = Section(output, source, axis, destination);
        if (locked_views_.count(root)) {
            return SameLayout(source, candidate) ? std::string{} : "competing root destination";
        }
        if (source.buffer_id == output.buffer_id) { return "source already shares target storage"; }
        if (!LayoutAccepted(root, candidate)) { return "source layout rejected"; }
        for (std::size_t id = 0; id < result_.views_.size(); ++id) {
            if (result_.View(id).buffer_id == source.buffer_id && !FamilyMember(id, root)) {
                return "unexplained source alias";
            }
        }
        for (const auto & [value, unused] : extra_outputs_) {
            if (FamilyMember(result_.ViewId(value), root)) { return "additional source export"; }
        }
        // Follow all view uses, including a materialized side Slice which has
        // a different physical root and would be missed by a buffer-id scan.
        for (const auto & group : result_.groups_) {
            for (const auto * op : group.compute_ops) {
                if (!ViewOp(*op) || op->name() == "pd_op.concat") { continue; }
                if (!FamilyMember(result_.ViewId(op->operand_source(0)), root)) { continue; }
                for (auto value : op->results()) {
                    if (!FamilyMember(result_.ViewId(value), root)) { return "unsupported or materialized side view"; }
                }
            }
        }
        auto trial = *this;
        for (std::size_t id = 0; id < result_.views_.size(); ++id) {
            if (!FamilyMember(id, root)) { continue; }
            const auto replacement = Section(candidate, result_.View(id), axis, section_aliases_.at(id)->start);
            trial.result_.views_[id] = replacement;
            trial.locked_views_[id] = replacement;
        }
        trial.locked_views_[output_id] = output;
        trial.protected_roots_.insert(output.buffer_id);
        const auto error = trial.CheckSectionReplay();
        if (!error.empty()) { return error; }
        result_.views_ = std::move(trial.result_.views_);
        locked_views_ = std::move(trial.locked_views_);
        protected_roots_ = std::move(trial.protected_roots_);
        return {};
    }

    void RedirectSectionFamilies(const ::pir::Operation & concat) {
        std::unordered_set<SpineBufferViewId> seen;
        for (auto value : concat.operands_source()) {
            const auto id = result_.ViewId(value);
            const auto alias = section_aliases_.find(id);
            if (alias == section_aliases_.end() || !alias->second || alias->second->root == id ||
                !seen.insert(alias->second->root).second) { continue; }
            const auto root = alias->second->root;
            const auto reason = TrySectionFamily(concat, root);
            result_.section_decisions_.push_back("section_root=" + std::to_string(root) + " concat_view=" +
                std::to_string(result_.ViewId(concat.result(0))) + (reason.empty() ? " accepted" : " rejected: " + reason));
        }
    }

    // Forward private, single-consumer materializations to their final copy.
    void ForwardSliceCopies() {
        std::unordered_map<SpineBufferViewId, size_t> uses;
        std::unordered_map<const ::pir::Operation *, size_t> epochs;
        for (size_t g = 0; g < result_.groups_.size(); ++g) {
            for (const auto * op : result_.groups_[g].compute_ops) {
                epochs[op] = g;
                for (auto v : op->operands_source()) {
                    if (result_.Contains(v)) ++uses[result_.ViewId(v)];
                }
            }
        }
        for (const auto & group : result_.groups_) {
            for (const auto * concat : group.compute_ops) {
                if (concat->name() != "pd_op.concat") continue;
                auto found = result_.copies_.find(concat);
                if (found == result_.copies_.end()) continue;
                for (auto & copy : found->second) {
                    const auto id = copy.source;
                    const auto producer = producers_.find(id);
                    if (producer == producers_.end() || producer->second->name() != "pd_op.slice" ||
                        uses[id] != 1 || !copy.full_window || !copy.destination_start.empty()) continue;
                    const auto * slice = producer->second;
                    auto material = result_.copies_.find(slice);
                    if (material == result_.copies_.end() || material->second.size() != 1) continue;
                    const auto first = material->second.front();
                    if (first.destination != id || !first.full_window || !first.destination_start.empty()) continue;
                    const auto & mid = result_.View(id);
                    const auto & src = result_.View(first.source);
                    const auto & dst = result_.View(copy.destination);
                    if (result_.Buffer(mid.buffer_id).owner != SpineBufferOwner::kForward ||
                        result_.Buffer(src.buffer_id).owner == SpineBufferOwner::kInit ||
                        src.shape != mid.shape || src.dtype != mid.dtype ||
                        protected_roots_.count(mid.buffer_id) || protected_roots_.count(src.buffer_id) ||
                        protected_roots_.count(dst.buffer_id) || !Disjoint(src, dst)) continue;
                    bool safe = true;
                    for (size_t other = 0; other < result_.views_.size(); ++other) {
                        if (other != id && result_.View(other).buffer_id == mid.buffer_id) safe = false;
                    }
                    for (const auto & exported : extra_outputs_) {
                        if (result_.ViewId(exported.first) == id || exported.second == id) safe = false;
                    }
                    size_t actual_reads = 0;
                    for (const auto & entry : result_.copies_) {
                        for (const auto & action : entry.second) {
                            if (action.source == id) ++actual_reads;
                            if (action.destination == id && entry.first != slice) safe = false;
                        }
                    }
                    if (actual_reads != 1 || epochs.at(slice) >= epochs.at(concat)) safe = false;
                    if (!safe) continue;
                    // Include both endpoint groups, so same-group writes cannot escape the proof.
                    for (size_t g = epochs.at(slice); g <= epochs.at(concat); ++g) {
                        for (const auto * op : result_.groups_[g].compute_ops) {
                            if (!ViewOp(*op)) {
                                for (auto v : op->results()) {
                                    if (!result_.Contains(v) || !Disjoint(src, result_.View(result_.ViewId(v)))) safe = false;
                                }
                            }
                            for (const auto & action : result_.Copies(op)) {
                                if (!Disjoint(src, result_.View(action.destination))) safe = false;
                            }
                        }
                    }
                    if (!safe) continue;
                    copy.source = first.source;
                    material->second.clear();
                }
            }
        }
    }

    void Allocate() {
        const auto end = static_cast<int64_t>(result_.groups_.size());
        for (auto & b : result_.buffers_) {
            if (b.owner == SpineBufferOwner::kForward || b.owner == SpineBufferOwner::kInit) {
                b.capacity_bytes = 0;
            }
            b.birth = b.owner == SpineBufferOwner::kInit ? static_cast<int64_t>(result_.init_ops_.size()) : end;
            b.death = 0;
        }
        for (const auto & view : result_.views_) {
            auto &     buffer   = result_.buffers_[view.buffer_id];
            const auto required = Add(view.offset_bytes, view.SpanBytes());
            if (buffer.owner == SpineBufferOwner::kForward || buffer.owner == SpineBufferOwner::kInit) {
                buffer.capacity_bytes = std::max(buffer.capacity_bytes, required);
            } else {
                PADDLE_ENFORCE_LE(required, buffer.capacity_bytes,
                                  ::common::errors::InvalidArgument("buffer view exceeds caller buffer capacity"));
            }
        }
        const auto touch = [&](SpineBufferViewId id, int64_t epoch) {
            auto & buffer = result_.buffers_[result_.View(id).buffer_id];
            if (buffer.owner == SpineBufferOwner::kInit) {
                epoch = result_.init_ops_.size();
            }
            buffer.birth = std::min(buffer.birth, epoch);
            buffer.death = std::max(buffer.death, epoch);
        };
        for (std::size_t g = 0; g < result_.groups_.size(); ++g) {
            const auto & group = result_.groups_[g];
            for (auto v : group.inputs) {
                touch(result_.ViewId(v), g);
            }
            for (auto v : group.outputs) {
                touch(result_.ViewId(v), g);
            }
            for (auto * op : group.compute_ops) {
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
                auto & buffer = result_.buffers_[result_.View(result_.ViewId(value)).buffer_id];
                if (buffer.owner != SpineBufferOwner::kInit) {
                    return;
                }
                buffer.birth = std::min(buffer.birth, static_cast<int64_t>(epoch));
                buffer.death = std::max(buffer.death, static_cast<int64_t>(epoch));
            };
            for (auto value : result_.init_ops_[epoch]->results()) {
                touch_init(value);
            }
            for (auto value : result_.init_ops_[epoch]->operands_source()) {
                touch_init(value);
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
            view.offset_bytes = Add(view.offset_bytes, old.arena_offset_bytes);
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
    std::unordered_set<SpineBufferViewId>                           redirected_;
    std::unordered_map<SpineBufferViewId, std::optional<SectionAlias>> section_aliases_;
    std::unordered_map<SpineBufferViewId, SpineBufferView> locked_views_;
    std::unordered_set<SpineBufferId> protected_roots_;
    std::vector<std::pair<::pir::Value, SpineBufferViewId>>         extra_outputs_;
};

void SpineBufferizationResult::Verify() const {
    VerifyInitAliases();
    for (const auto & view : views_) {
        PADDLE_ENFORCE_EQ(view.shape.size(), view.strides_elements.size(),
                          ::common::errors::InvalidArgument("buffer view stride rank mismatch"));
        PADDLE_ENFORCE_LE(Add(view.offset_bytes, view.SpanBytes()), Buffer(view.buffer_id).capacity_bytes,
                          ::common::errors::InvalidArgument("buffer view exceeds its allocation"));
        PADDLE_ENFORCE_EQ(view.offset_bytes % view.dtype.bytes(), 0,
                          ::common::errors::InvalidArgument("buffer view offset is not element aligned"));
    }
    for (const auto & [op, copies] : copies_) {
        for (const auto & copy : copies) {
            const auto & src = View(copy.source);
            auto dst = View(copy.destination);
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
                    dst.offset_bytes = Add(dst.offset_bytes, Mul(Mul(start, dst.strides_elements[axis]), dst.dtype.bytes()));
                }
                dst.shape = src.shape;
            }
            PADDLE_ENFORCE_EQ(
                src.shape == dst.shape && src.dtype == dst.dtype, true,
                ::common::errors::InvalidArgument("buffer copy endpoints must have identical logical domains"));
            PADDLE_ENFORCE_EQ(Disjoint(src, dst), true,
                              ::common::errors::InvalidArgument("buffer copy must not overwrite a live alias"));
        }
    }
    const auto verify_placements = [&](const auto & lifetimes, int64_t arena_bytes) {
        for (std::size_t i = 0; i < lifetimes.size(); ++i) {
            const auto & a = lifetimes[i];
            PADDLE_ENFORCE_LE(Add(a.offset_bytes, a.size_bytes), arena_bytes,
                              ::common::errors::InvalidArgument("buffer placement exceeds arena"));
            for (std::size_t j = 0; j < i; ++j) {
                const auto & b       = lifetimes[j];
                const bool   live    = a.birth <= b.death && b.birth <= a.death;
                const bool   overlap = a.offset_bytes < Add(b.offset_bytes, b.size_bytes) &&
                                     b.offset_bytes < Add(a.offset_bytes, a.size_bytes);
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
                                               const cinn::dialect::ir::AxisRoleMap & axis_roles) {
    return SpineBufferizationBuilder(axis_roles).Run(program, inputs, initializers, outputs);
}

}  // namespace cinn::hlir::framework
