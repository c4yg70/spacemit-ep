// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/spine_zero_copy_analysis.h"

#include <algorithm>
#include <limits>
#include <string>
#include <unordered_set>

#include "paddle/cinn/hlir/framework/operator_call.h"
#include "paddle/cinn/hlir/framework/pir/utils.h"
#include "paddle/cinn/hlir/framework/spine_copy_composition.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/common/enforce.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_type.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"

namespace cinn::hlir::framework {
namespace {

bool IsReshapeOp(const ::pir::Operation & op) {
    const auto & n = op.name();
    return n == "pd_op.reshape" || n == "pd_op.flatten" || n == "pd_op.squeeze" || n == "pd_op.unsqueeze";
}

int64_t Axis(const ::pir::Operation & op, std::size_t rank) {
    const auto attr = op.attribute("axis");
    PADDLE_ENFORCE_EQ(attr.isa<::pir::Int32Attribute>() || attr.isa<::pir::Int64Attribute>(), true,
                      ::common::errors::InvalidArgument("bufferization split/concat requires an integer axis"));
    int64_t axis = attr.isa<::pir::Int32Attribute>() ? attr.dyn_cast<::pir::Int32Attribute>().data() :
                                                       attr.dyn_cast<::pir::Int64Attribute>().data();
    if (axis < 0) {
        axis += rank;
    }
    PADDLE_ENFORCE_EQ(axis >= 0 && axis < static_cast<int64_t>(rank), true,
                      ::common::errors::InvalidArgument("bufferization split/concat axis is out of range"));
    return axis;
}

std::optional<std::vector<int64_t>> ReadIntArrayAttribute(const ::pir::Operation & op, const char * name) {
    if (!op.HasAttribute(name)) {
        return std::nullopt;
    }
    const auto array = op.attribute(name).dyn_cast<::pir::ArrayAttribute>();
    if (!array) {
        return std::nullopt;
    }
    std::vector<int64_t> values;
    values.reserve(array.size());
    for (const auto & item : array.AsVector()) {
        if (item.isa<::pir::Int64Attribute>()) {
            values.push_back(item.dyn_cast<::pir::Int64Attribute>().data());
        } else if (item.isa<::pir::Int32Attribute>()) {
            values.push_back(item.dyn_cast<::pir::Int32Attribute>().data());
        } else {
            return std::nullopt;
        }
    }
    return values;
}

bool BoundingIntervalsOverlap(const SpineBufferView & a, const SpineBufferView & b) {
    return a.buffer_id == b.buffer_id && a.SpanBytes() > 0 && b.SpanBytes() > 0 &&
           a.offset_bytes < CheckedAddBytes(b.offset_bytes, b.SpanBytes()) &&
           b.offset_bytes < CheckedAddBytes(a.offset_bytes, a.SpanBytes());
}

// Single source of truth for same-op R/W and whole-op bounding-span overlap.
std::string CheckOpBufferOverlap(const ::pir::Operation &           op,
                                 const SpineBufferizationResult &   result,
                                 const std::vector<SpineBufferViewId> & reads,
                                 const std::vector<SpineBufferViewId> & writes) {
    const bool whole_operator = !IsStorageViewOp(op) && FindOperatorCallSpec(op.name()) != nullptr;
    for (auto read : reads) {
        for (auto write : writes) {
            if (!BufferViewsDisjoint(result.View(read), result.View(write)) ||
                (whole_operator && BoundingIntervalsOverlap(result.View(read), result.View(write)))) {
                return "kernel read/write overlap";
            }
        }
    }
    if (whole_operator) {
        for (std::size_t i = 0; i < writes.size(); ++i) {
            for (std::size_t j = 0; j < i; ++j) {
                if (BoundingIntervalsOverlap(result.View(writes[i]), result.View(writes[j]))) {
                    return "whole-operator output bounding spans overlap";
                }
            }
        }
    }
    return {};
}

bool RowPeriodDisjoint(int64_t row_bytes, const SpineBufferView & a, const SpineBufferView & b) {
    if (row_bytes <= 1) {
        return false;
    }
    const auto interval = [row_bytes](const SpineBufferView & view) -> std::optional<std::pair<int64_t, int64_t>> {
        int64_t span = view.dtype.bytes();
        for (std::size_t axis = 0; axis < view.shape.size(); ++axis) {
            if (view.shape[axis] <= 1) {
                continue;
            }
            const auto step = CheckedMulBytes(view.strides_elements[axis], view.dtype.bytes());
            if (step >= row_bytes) {
                if (step % row_bytes != 0) {
                    return std::nullopt;
                }
            } else {
                span = CheckedAddBytes(span, CheckedMulBytes(view.shape[axis] - 1, step));
            }
        }
        const auto begin = view.offset_bytes % row_bytes;
        if (span > row_bytes - begin) {
            return std::nullopt;
        }
        return std::make_pair(begin, begin + span);
    };
    const auto x = interval(a);
    const auto y = interval(b);
    return x && y && (x->second <= y->first || y->second <= x->first);
}

SpineBufferView MakeSectionView(const SpineBufferView & parent,
                                const SpineBufferView & child,
                                int64_t                 axis,
                                int64_t                 prefix) {
    auto view      = child;
    view.buffer_id = parent.buffer_id;
    view.offset_bytes =
        CheckedAddBytes(parent.offset_bytes,
                        CheckedMulBytes(CheckedMulBytes(prefix, parent.strides_elements[axis]), parent.dtype.bytes()));
    view.strides_elements = parent.strides_elements;
    return view;
}

}  // namespace

int64_t CheckedAddBytes(int64_t a, int64_t b) {
    PADDLE_ENFORCE_EQ(a >= 0 && b >= 0 && a <= std::numeric_limits<int64_t>::max() - b, true,
                      ::common::errors::InvalidArgument("bufferization byte addition overflows"));
    return a + b;
}

int64_t CheckedAddCount(int64_t a, int64_t b) {
    PADDLE_ENFORCE_EQ(a >= 0 && b >= 0 && a <= std::numeric_limits<int64_t>::max() - b, true,
                      ::common::errors::InvalidArgument("bufferization element count addition overflows"));
    return a + b;
}

int64_t CheckedMulBytes(int64_t a, int64_t b) {
    PADDLE_ENFORCE_EQ(a >= 0 && b >= 0 && (b == 0 || a <= std::numeric_limits<int64_t>::max() / b), true,
                      ::common::errors::InvalidArgument("bufferization extent multiplication overflows"));
    return a * b;
}

int64_t ViewElementCount(const std::vector<int64_t> & shape) {
    int64_t n = 1;
    for (auto d : shape) {
        n = CheckedMulBytes(n, d);
    }
    return n;
}

std::vector<int64_t> DenseElementStrides(const std::vector<int64_t> & shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (std::size_t i = shape.size(); i > 1; --i) {
        strides[i - 2] = CheckedMulBytes(strides[i - 1], shape[i - 1]);
    }
    return strides;
}

// Match contiguous chunks from the innermost axis. This permits folding S/S
// while preserving a channel gap, but never flattens across that gap.
std::optional<std::vector<int64_t>> ReshapeViewStrides(const SpineBufferView &      source,
                                                       const std::vector<int64_t> & shape) {
    if (ViewElementCount(source.shape) != ViewElementCount(shape)) {
        return std::nullopt;
    }
    // A scalar and any unit-element shape have the same single storage
    // element. There is no innermost stride to inspect on a rank-zero view.
    if (ViewElementCount(shape) <= 1) {
        return DenseElementStrides(shape);
    }
    std::vector<int64_t> result(shape.size());
    int64_t              j            = static_cast<int64_t>(shape.size()) - 1;
    int64_t              chunk_stride = source.strides_elements.back();
    int64_t              source_count = 1;
    int64_t              dest_count   = 1;
    for (int64_t i = static_cast<int64_t>(source.shape.size()) - 1; i >= 0; --i) {
        source_count = CheckedMulBytes(source_count, source.shape[i]);
        if (i == 0 ||
            (source.shape[i - 1] != 1 && source.strides_elements[i - 1] != CheckedMulBytes(source_count, chunk_stride))) {
            while (j >= 0 && (dest_count < source_count || shape[j] == 1)) {
                result[j]  = CheckedMulBytes(dest_count, chunk_stride);
                dest_count = CheckedMulBytes(dest_count, shape[j--]);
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

bool SameBufferViewLayout(const SpineBufferView & a, const SpineBufferView & b) {
    return a.buffer_id == b.buffer_id && a.offset_bytes == b.offset_bytes && a.dtype == b.dtype && a.shape == b.shape &&
           a.strides_elements == b.strides_elements;
}

bool BufferViewsDisjoint(const SpineBufferView & a, const SpineBufferView & b) {
    if (a.buffer_id != b.buffer_id || a.SpanBytes() == 0 || b.SpanBytes() == 0) {
        return true;
    }
    if (!BoundingIntervalsOverlap(a, b)) {
        return true;
    }
    // Prove disjoint residues within a common physical row period across both
    // views' strides so single-row vs multi-row checks remain symmetric.
    for (auto stride : a.strides_elements) {
        if (RowPeriodDisjoint(CheckedMulBytes(stride, a.dtype.bytes()), a, b)) {
            return true;
        }
    }
    for (auto stride : b.strides_elements) {
        if (RowPeriodDisjoint(CheckedMulBytes(stride, b.dtype.bytes()), a, b)) {
            return true;
        }
    }
    return false;
}

bool IsStorageViewOp(const ::pir::Operation & op) {
    return IsReshapeOp(op) || op.name() == "pd_op.split" || op.name() == "pd_op.concat" || op.name() == "pd_op.slice";
}

class SpineZeroCopyAnalyzer {
  public:
    explicit SpineZeroCopyAnalyzer(SpineZeroCopyContext & context)
        : result_(context.result),
          roles_(context.roles),
          producers_(context.producers),
          outputs_(context.outputs),
          extra_outputs_(context.extra_outputs),
          allow_concat_write_through_(context.allow_concat_write_through),
          allow_segmented_reads_(context.allow_segmented_reads) {}

    void Run() {
        PlanInitViews();
        result_.VerifyInitAliases();
        PlanViews(false);
        for (std::size_t id = 0; id < result_.views_.size(); ++id) {
            NormalizeSection(id);
        }
        // Destinations are fixed before their producers lower. Traverse consumers
        // first so a chain of concatenations inherits its final output pitch.
        if (!allow_concat_write_through_) {
            result_.section_decisions_.push_back("concat_write_through=disabled");
        }
        for (auto g = result_.groups_.rbegin(); g != result_.groups_.rend(); ++g) {
            for (auto * op : g->compute_ops) {
                if (op->name() == "pd_op.concat" && !result_.IsGroupLocalConcat(*op) && allow_concat_write_through_) {
                    RedirectConcat(*op);
                    RedirectSectionFamilies(*op);
                }
            }
        }
        const auto logical_views = result_.views_.size();
        PlanViews(true);
        RecordInitCopies();
        RecordExtraOutputs();
        RedirectCopyDestinations(logical_views);
        PADDLE_ENFORCE_EQ(ValidateSectionStorage().empty(), true,
                          ::common::errors::InvalidArgument("committed section layout failed final replay"));
        ForwardSliceCopies();
        if (allow_segmented_reads_) {
            RunSpineCopyComposition(result_);
        }
    }

  private:
    struct SectionAlias {
        SpineBufferViewId root;
        int64_t           start;
    };

    void RecordReshapeCopy(const ::pir::Operation & op) {
        const auto   source_id = result_.ViewId(op.operand_source(0));
        const auto & source    = result_.View(source_id);
        auto         write     = result_.View(result_.ViewId(op.result(0)));
        PADDLE_ENFORCE_EQ(source.dtype == write.dtype, true,
                          ::common::errors::InvalidArgument("reshape copy requires matching dense element types"));
        PADDLE_ENFORCE_EQ(ViewElementCount(source.shape), ViewElementCount(write.shape),
                          ::common::errors::InvalidArgument("reshape copy must preserve the full element count"));
        // Retain the destination's identity and storage, copying through the
        // source rank. Validate that the destination view can accept source's
        // shape without crossing a physical pitch gap.
        const auto write_strides = ReshapeViewStrides(write, source.shape);
        PADDLE_ENFORCE_EQ(write_strides.has_value(), true,
                          ::common::errors::InvalidArgument(
                              "reshape copy destination layout cannot be represented in source shape"));
        write.shape            = source.shape;
        write.strides_elements = *write_strides;
        const auto write_id    = result_.views_.size();
        result_.views_.push_back(std::move(write));
        result_.copies_[&op].push_back({ source_id, write_id, true });
    }

    void PlanInitViews() {
        std::unordered_set<SpineBufferViewId> forward_views;
        for (auto output : outputs_) {
            forward_views.insert(result_.ViewId(output));
        }
        for (const auto & group : result_.groups_) {
            for (auto input : group.inputs) {
                forward_views.insert(result_.ViewId(input));
            }
        }
        for (auto * op : result_.init_ops_) {
            if (!IsReshapeOp(*op)) {
                continue;
            }
            const auto source_id = result_.ViewId(op->operand_source(0));
            const auto source    = result_.View(source_id);
            const auto id        = result_.ViewId(op->result(0));
            auto       candidate = result_.View(id);
            PADDLE_ENFORCE_EQ(source.dtype == candidate.dtype &&
                                  ViewElementCount(source.shape) == ViewElementCount(candidate.shape),
                              true,
                              ::common::errors::InvalidArgument("Init shape view must preserve dtype and element count"));
            const auto owner    = result_.Buffer(source.buffer_id).owner;
            const auto strides  = ReshapeViewStrides(source, candidate.shape);
            const bool borrowed = owner == SpineBufferOwner::kInitializer;
            const bool owned    = owner == SpineBufferOwner::kInit;
            if (strides && (owned || (borrowed && source.offset_bytes == 0 && !forward_views.count(id))) &&
                result_.Buffer(candidate.buffer_id).owner == SpineBufferOwner::kInit) {
                candidate.buffer_id        = source.buffer_id;
                candidate.offset_bytes     = source.offset_bytes;
                candidate.strides_elements = *strides;
                if (candidate.SpanBytes() == source.SpanBytes() && LayoutAccepted(id, candidate)) {
                    result_.views_[id] = std::move(candidate);
                    result_.init_aliases_.emplace(id, source_id);
                }
            }
        }
    }

    void RecordInitCopies() {
        for (auto * op : result_.init_ops_) {
            if (op->name() == "pd_op.concat") {
                RecordConcatCopies(*op);
            } else if (IsReshapeOp(*op) && !result_.init_aliases_.count(result_.ViewId(op->result(0)))) {
                RecordReshapeCopy(*op);
            }
        }
    }

    void RecordExtraOutputs() {
        const ::pir::Operation * fallback_op = nullptr;
        for (auto g = result_.groups_.rbegin(); g != result_.groups_.rend(); ++g) {
            if (!g->compute_ops.empty()) {
                fallback_op = g->compute_ops.back();
                break;
            }
        }
        for (const auto & [value, destination] : extra_outputs_) {
            const auto               source = result_.ViewId(value);
            const auto               found  = producers_.find(source);
            const ::pir::Operation * op     = found == producers_.end() ? fallback_op : found->second;
            PADDLE_ENFORCE_NOT_NULL(
                op, ::common::errors::InvalidArgument("extra output export requires at least one compute op"));
            result_.copies_[op].push_back({ source, destination, found == producers_.end() || IsStorageViewOp(*op) });
        }
    }

    bool LayoutAccepted(SpineBufferViewId id, const SpineBufferView & view) const {
        // Check consumers of this full value, not downstream users of a
        // containing Concat. This also covers ordinary redirects and joins.
        for (const auto & group : result_.groups_) {
            for (const auto * op : group.compute_ops) {
                if (IsStorageViewOp(*op) && !result_.IsGroupLocalConcat(*op)) {
                    continue;
                }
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
                    !spe::AcceptsSectionStorage(*producer->second, slot, true, view.dtype, view.shape,
                                                view.strides_elements)) {
                    return false;
                }
            }
        }
        const auto dense      = DenseElementStrides(view.shape);
        bool       contiguous = true;
        for (std::size_t axis = 0; axis < view.shape.size(); ++axis) {
            contiguous &= view.shape[axis] <= 1 || view.strides_elements[axis] == dense[axis];
        }
        if (contiguous) {
            return true;
        }
        if (producer == producers_.end()) {
            return true;
        }
        if (FindOperatorCallSpec(producer->second->name())) {
            return spe::SupportsStridedWholeOperatorOutput(*producer->second, view.shape, view.strides_elements);
        }
        // View descriptors may change rank without introducing any new kernel
        // access. Their consumers still receive the retained physical strides.
        if (IsReshapeOp(*producer->second)) {
            return true;
        }
        if (producer->second->name() == "pd_op.permute_single_axis") {
            return spe::SupportsStridedPermuteOutput(*producer->second, view.shape, view.strides_elements);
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
                   view.strides_elements[1] == CheckedMulBytes(view.shape[2], view.strides_elements[2]);
        }
        // Non-spatial 2D [N, C] and 3D sequence [B, S, C] row tensors accept a
        // contiguous channel run with non-overlapping positive outer strides.
        // Other layouts retain their existing dense materialization.
        return (view.shape.size() == 2 || view.shape.size() == 3) &&
               roles->second.size() == view.shape.size() && roles->second.back() == R::kChannel &&
               view.strides_elements.back() == 1 &&
               spe::HasNonOverlappingPositiveStrides(view.shape, view.strides_elements);
    }

    void AliasOrCopy(SpineBufferViewId        id,
                     const SpineBufferView &  candidate,
                     const ::pir::Operation * op,
                     bool                     record) {
        auto &     dest  = result_.views_[id];
        const auto owner = result_.Buffer(dest.buffer_id).owner;
        if (owner == SpineBufferOwner::kForward && LayoutAccepted(id, candidate)) {
            dest = candidate;
        } else if (record && !SameBufferViewLayout(dest, candidate)) {
            const auto source_id = result_.views_.size();
            result_.views_.push_back(candidate);
            result_.copies_[op].push_back({ source_id, id, true });
        }
    }

    void PlanViews(bool record) {
        for (const auto & group : result_.groups_) {
            for (auto * op : group.compute_ops) {
                if (!IsStorageViewOp(*op) || result_.IsGroupLocalConcat(*op)) {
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
                        const auto candidate = MakeSectionView(source, result_.View(id), axis, prefix);
                        prefix               = CheckedAddBytes(prefix, candidate.shape[axis]);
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
                    const auto axes   = ReadIntArrayAttribute(*op, "axes");
                    const auto starts = ReadIntArrayAttribute(*op, "starts");
                    const auto steps  = ReadIntArrayAttribute(*op, "strides");
                    PADDLE_ENFORCE_EQ(axes && starts && steps && axes->size() == starts->size() &&
                                          axes->size() == steps->size(),
                                      true, ::common::errors::InvalidArgument("Slice parameter length or type mismatch"));
                    for (std::size_t i = 0; i < axes->size(); ++i) {
                        const auto axis  = (*axes)[i];
                        const auto start = (*starts)[i];
                        const auto step  = (*steps)[i];
                        PADDLE_ENFORCE_EQ(
                            axis >= 0 && axis < static_cast<int64_t>(source.shape.size()) && start >= 0 && step > 0 &&
                                start < source.shape[axis] && candidate.shape[axis] > 0 &&
                                candidate.shape[axis] - 1 <= (source.shape[axis] - 1 - start) / step,
                            true, ::common::errors::InvalidArgument("Slice requires normalized positive-step bounds"));
                        candidate.strides_elements[axis] = CheckedMulBytes(source.strides_elements[axis], step);
                        candidate.offset_bytes           = CheckedAddBytes(
                            candidate.offset_bytes,
                            CheckedMulBytes(CheckedMulBytes(start, source.strides_elements[axis]), source.dtype.bytes()));
                    }
                    AliasOrCopy(id, candidate, op, record);
                } else if (IsReshapeOp(*op)) {
                    const auto id = result_.ViewId(op->result(0));
                    PADDLE_ENFORCE_EQ(
                        source.dtype == result_.View(id).dtype, true,
                        ::common::errors::InvalidArgument("zero-copy view requires matching dense element types"));
                    PADDLE_ENFORCE_EQ(
                        ViewElementCount(source.shape), ViewElementCount(result_.View(id).shape),
                        ::common::errors::InvalidArgument("zero-copy view must preserve the full element count"));
                    const auto strides = ReshapeViewStrides(source, result_.View(id).shape);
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
                            ready &= SameBufferViewLayout(in, MakeSectionView(joined, in, axis, prefix));
                            prefix = CheckedAddBytes(prefix, in.shape[axis]);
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
        const auto output    = result_.View(output_id);
        const auto axis      = Axis(op, output.shape.size());
        const bool init      = result_.Buffer(output.buffer_id).owner == SpineBufferOwner::kInit;
        int64_t    prefix    = 0;
        for (auto value : op.operands_source()) {
            const auto input_id = result_.ViewId(value);
            const auto input    = result_.View(input_id);
            PADDLE_ENFORCE_EQ(input.shape.size(), output.shape.size(),
                              ::common::errors::InvalidArgument("concat rank mismatch"));
            PADDLE_ENFORCE_EQ(input.dtype, output.dtype, ::common::errors::InvalidArgument("concat dtype mismatch"));
            for (std::size_t i = 0; i < output.shape.size(); ++i) {
                PADDLE_ENFORCE_EQ(input.shape[i] > 0 && output.shape[i] > 0 &&
                                      (i == static_cast<std::size_t>(axis) || input.shape[i] == output.shape[i]),
                                  true, ::common::errors::InvalidArgument("concat shape mismatch"));
            }
            PADDLE_ENFORCE_LE(input.shape[axis], output.shape[axis] - prefix,
                              ::common::errors::InvalidArgument("concat section exceeds output"));
            auto write = MakeSectionView(output, input, axis, prefix);
            if (init) {
                std::vector<int64_t> start(output.shape.size(), 0);
                start[axis] = prefix;
                result_.copies_[&op].push_back({ input_id, output_id, true, std::move(start) });
            } else if (!SameBufferViewLayout(input, write)) {
                const auto write_id = result_.views_.size();
                result_.views_.push_back(std::move(write));
                result_.copies_[&op].push_back({ input_id, write_id, true });
            }
            prefix = CheckedAddBytes(prefix, input.shape[axis]);
        }
        PADDLE_ENFORCE_EQ(prefix, output.shape[axis],
                          ::common::errors::InvalidArgument("concat sections do not cover output"));
    }

    void RedirectConcat(const ::pir::Operation & op);

    std::optional<SectionAlias> NormalizeSection(SpineBufferViewId id) {
        auto cached = section_aliases_.find(id);
        if (cached != section_aliases_.end()) {
            return cached->second;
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
        const auto found = producers_.find(id);
        if (found == producers_.end()) {
            return finish(std::nullopt);
        }
        const auto & op = *found->second;
        if (!IsStorageViewOp(op)) {
            return finish(SectionAlias{ id, 0 });
        }
        if (op.name() != "pd_op.split" && op.name() != "pd_op.slice") {
            return finish(std::nullopt);
        }
        const auto src_id = result_.ViewId(op.operand_source(0));
        const auto parent = NormalizeSection(src_id);
        if (!parent) {
            return finish(std::nullopt);
        }
        const auto & source = result_.View(src_id);
        if (view.dtype != source.dtype || view.shape.size() != source.shape.size()) {
            return finish(std::nullopt);
        }
        const auto axis = static_cast<int64_t>(source.shape.size()) - 1;
        for (std::size_t a = 0; a + 1 < source.shape.size(); ++a) {
            if (view.shape[a] != source.shape[a]) {
                return finish(std::nullopt);
            }
        }
        int64_t local_start = 0;
        if (op.name() == "pd_op.split") {
            if (Axis(op, source.shape.size()) != axis) {
                return finish(std::nullopt);
            }
            bool matched = false;
            for (auto value : op.results()) {
                const auto result_id = result_.ViewId(value);
                if (result_id == id) {
                    matched = true;
                    break;
                }
                local_start = CheckedAddCount(local_start, result_.View(result_id).shape.back());
            }
            if (!matched) {
                return finish(std::nullopt);
            }
        } else {
            const auto axes   = ReadIntArrayAttribute(op, "axes");
            const auto starts = ReadIntArrayAttribute(op, "starts");
            const auto steps  = ReadIntArrayAttribute(op, "strides");
            if (!axes || !starts || !steps || axes->size() != starts->size() || axes->size() != steps->size()) {
                return finish(std::nullopt);
            }
            for (std::size_t i = 0; i < axes->size(); ++i) {
                const auto slice_axis = (*axes)[i];
                const auto start      = (*starts)[i];
                const auto step       = (*steps)[i];
                if (step != 1 || (slice_axis != axis && start != 0)) {
                    return finish(std::nullopt);
                }
                if (slice_axis == axis) {
                    local_start = start;
                }
            }
        }
        // Only actual alias edges join the family (H/C alias vs materialized W).
        if (local_start < 0 || CheckedAddBytes(local_start, view.shape.back()) > source.shape.back() ||
            result_.Buffer(view.buffer_id).owner != SpineBufferOwner::kForward ||
            !SameBufferViewLayout(view, MakeSectionView(source, view, axis, local_start))) {
            return finish(std::nullopt);
        }
        return finish(SectionAlias{ parent->root, CheckedAddBytes(parent->start, local_start) });
    }

    bool FamilyMember(SpineBufferViewId id, SpineBufferViewId root) const {
        const auto it = section_aliases_.find(id);
        return it != section_aliases_.end() && it->second && it->second->root == root;
    }

    // Validate actual DDR slots; view descriptors themselves are never writers.
    // Pairwise R/R overlap is deliberately permitted for side Slice consumers.
    std::string ValidateSectionStorage() const {
        if (protected_roots_.empty()) {
            return {};
        }
        for (const auto & [id, expected] : locked_views_) {
            if (!SameBufferViewLayout(result_.View(id), expected)) {
                return "view replay changed a committed layout";
            }
        }
        std::vector<SpineBufferViewId> writers;
        const auto                     protected_view = [&](SpineBufferViewId id) {
            return protected_roots_.count(result_.View(id).buffer_id) != 0;
        };
        for (const auto & group : result_.groups_) {
            for (const auto * op : group.compute_ops) {
                std::vector<SpineBufferViewId> reads, writes;
                if (!IsStorageViewOp(*op) || result_.IsGroupLocalConcat(*op)) {
                    for (uint32_t slot = 0; slot < op->num_operands(); ++slot) {
                        const auto value = op->operand_source(slot);
                        if (!result_.Contains(value)) {
                            continue;
                        }
                        const auto id = result_.ViewId(value);
                        if (!protected_view(id)) {
                            continue;
                        }
                        const auto & v = result_.View(id);
                        if (!spe::AcceptsSectionStorage(*op, slot, false, v.dtype, v.shape, v.strides_elements)) {
                            return "unsupported read slot: " + op->name() + ":" + std::to_string(slot);
                        }
                        reads.push_back(id);
                    }
                    for (uint32_t slot = 0; slot < op->num_results(); ++slot) {
                        const auto value = op->result(slot);
                        if (!result_.Contains(value)) {
                            continue;
                        }
                        const auto id = result_.ViewId(value);
                        if (!protected_view(id)) {
                            continue;
                        }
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
                if (const auto overlap = CheckOpBufferOverlap(*op, result_, reads, writes); !overlap.empty()) {
                    return overlap;
                }
                writers.insert(writers.end(), writes.begin(), writes.end());
                for (const auto & copy : result_.Copies(op)) {
                    if (!protected_view(copy.source) && !protected_view(copy.destination)) {
                        continue;
                    }
                    if (!BufferViewsDisjoint(result_.View(copy.source), result_.View(copy.destination))) {
                        return "copy overlap";
                    }
                    if (protected_view(copy.destination)) {
                        writers.push_back(copy.destination);
                    }
                }
            }
        }
        for (std::size_t i = 0; i < writers.size(); ++i) {
            for (std::size_t j = 0; j < i; ++j) {
                if (!BufferViewsDisjoint(result_.View(writers[i]), result_.View(writers[j]))) {
                    return "multiple section writers";
                }
            }
        }
        return {};
    }

    struct TrialState;
    std::string CheckSectionReplay() const;
    std::string TrySectionFamily(const ::pir::Operation & concat, SpineBufferViewId root);

    void RedirectSectionFamilies(const ::pir::Operation & concat) {
        std::unordered_set<SpineBufferViewId> seen;
        for (auto value : concat.operands_source()) {
            const auto id    = result_.ViewId(value);
            const auto alias = section_aliases_.find(id);
            if (alias == section_aliases_.end() || !alias->second || alias->second->root == id ||
                !seen.insert(alias->second->root).second) {
                continue;
            }
            const auto root   = alias->second->root;
            const auto reason = TrySectionFamily(concat, root);
            result_.section_decisions_.push_back("section_root=" + std::to_string(root) + " concat_view=" +
                                                 std::to_string(result_.ViewId(concat.result(0))) +
                                                 (reason.empty() ? " accepted" : " rejected: " + reason));
        }
    }

    // A materialization is a destination constraint, regardless of the op
    // which introduced it. The first inverse relation is complete logical
    // reshape; partial and non-representable requests retain their copy.
    bool TryCopyDestination(const SpineCopyAction & demand, std::size_t logical_views);

    void RedirectCopyDestinations(std::size_t logical_views) {
        // A successful transaction removes at least one materialization and
        // locks its writer, so this fixed point terminates without a search cap.
        bool changed;
        do {
            std::vector<SpineCopyAction> demands;
            for (auto g = result_.groups_.rbegin(); g != result_.groups_.rend(); ++g) {
                for (auto * op : g->compute_ops) {
                    const auto & copies = result_.Copies(op);
                    demands.insert(demands.end(), copies.begin(), copies.end());
                }
            }
            changed = false;
            for (const auto & demand : demands) {
                if (TryCopyDestination(demand, logical_views)) {
                    changed = true;
                    break;
                }
            }
        } while (changed);
    }

    // Forward private, single-consumer materializations to their final copy.
    bool ViewsDisjoint(const SpineBufferView & a, const SpineBufferView & b) const {
        const auto external = [](SpineBufferOwner owner) {
            return owner == SpineBufferOwner::kInput || owner == SpineBufferOwner::kOutput ||
                   owner == SpineBufferOwner::kInitializer;
        };
        if (a.buffer_id != b.buffer_id && external(result_.Buffer(a.buffer_id).owner) &&
            external(result_.Buffer(b.buffer_id).owner)) {
            return false;
        }
        return BufferViewsDisjoint(a, b);
    }

    static bool HasSameOpOverlapOnBuffer(const SpineBufferizationResult & r, SpineBufferId buffer_id) {
        for (const auto & group : r.groups_) {
            for (const auto * op : group.compute_ops) {
                if (IsStorageViewOp(*op) && !r.IsGroupLocalConcat(*op)) {
                    continue;
                }
                std::vector<SpineBufferViewId> reads, writes;
                for (uint32_t slot = 0; slot < op->num_operands(); ++slot) {
                    const auto value = op->operand_source(slot);
                    if (!r.Contains(value)) {
                        continue;
                    }
                    const auto id = r.ViewId(value);
                    if (r.View(id).buffer_id == buffer_id) {
                        reads.push_back(id);
                    }
                }
                for (uint32_t slot = 0; slot < op->num_results(); ++slot) {
                    const auto value = op->result(slot);
                    if (!r.Contains(value)) {
                        continue;
                    }
                    const auto id = r.ViewId(value);
                    if (r.View(id).buffer_id == buffer_id) {
                        writes.push_back(id);
                    }
                }
                if (!CheckOpBufferOverlap(*op, r, reads, writes).empty()) {
                    return true;
                }
            }
        }
        return false;
    }

    void ForwardSliceCopies() {
        std::unordered_map<SpineBufferViewId, std::size_t>       uses;
        std::unordered_map<const ::pir::Operation *, std::size_t> epochs;
        for (std::size_t g = 0; g < result_.groups_.size(); ++g) {
            for (const auto * op : result_.groups_[g].compute_ops) {
                epochs[op] = g;
                for (auto v : op->operands_source()) {
                    if (result_.Contains(v)) {
                        ++uses[result_.ViewId(v)];
                    }
                }
            }
        }
        for (const auto & group : result_.groups_) {
            for (const auto * concat : group.compute_ops) {
                if (concat->name() != "pd_op.concat") {
                    continue;
                }
                auto found = result_.copies_.find(concat);
                if (found == result_.copies_.end()) {
                    continue;
                }
                for (auto & copy : found->second) {
                    const auto id       = copy.source;
                    const auto producer = producers_.find(id);
                    if (producer == producers_.end() || producer->second->name() != "pd_op.slice" || uses[id] != 1 ||
                        !copy.full_window || !copy.destination_start.empty()) {
                        continue;
                    }
                    const auto * slice    = producer->second;
                    auto         material = result_.copies_.find(slice);
                    if (material == result_.copies_.end() || material->second.size() != 1) {
                        continue;
                    }
                    const auto first = material->second.front();
                    if (first.destination != id || !first.full_window || !first.destination_start.empty()) {
                        continue;
                    }
                    const auto & mid = result_.View(id);
                    const auto & src = result_.View(first.source);
                    const auto & dst = result_.View(copy.destination);
                    if (result_.Buffer(mid.buffer_id).owner != SpineBufferOwner::kForward ||
                        result_.Buffer(src.buffer_id).owner == SpineBufferOwner::kInit || src.shape != mid.shape ||
                        src.dtype != mid.dtype || protected_roots_.count(mid.buffer_id) ||
                        protected_roots_.count(src.buffer_id) || protected_roots_.count(dst.buffer_id) ||
                        !ViewsDisjoint(src, dst)) {
                        continue;
                    }
                    bool safe = true;
                    for (std::size_t other = 0; other < result_.views_.size(); ++other) {
                        if (other != id && result_.View(other).buffer_id == mid.buffer_id) {
                            safe = false;
                        }
                    }
                    for (const auto & exported : extra_outputs_) {
                        if (result_.ViewId(exported.first) == id || exported.second == id) {
                            safe = false;
                        }
                    }
                    std::size_t actual_reads = 0;
                    for (const auto & entry : result_.copies_) {
                        for (const auto & action : entry.second) {
                            if (action.source == id) {
                                ++actual_reads;
                            }
                            if (action.destination == id && entry.first != slice) {
                                safe = false;
                            }
                        }
                    }
                    if (actual_reads != 1 || epochs.at(slice) >= epochs.at(concat)) {
                        safe = false;
                    }
                    if (!safe) {
                        continue;
                    }
                    // Include both endpoint groups, so same-group writes cannot escape the proof.
                    for (std::size_t g = epochs.at(slice); g <= epochs.at(concat); ++g) {
                        for (const auto * op : result_.groups_[g].compute_ops) {
                            if (!IsStorageViewOp(*op) || result_.IsGroupLocalConcat(*op)) {
                                for (auto v : op->results()) {
                                    if (!result_.Contains(v) ||
                                        !ViewsDisjoint(src, result_.View(result_.ViewId(v)))) {
                                        safe = false;
                                    }
                                }
                            }
                            for (const auto & action : result_.Copies(op)) {
                                if (!ViewsDisjoint(src, result_.View(action.destination))) {
                                    safe = false;
                                }
                            }
                        }
                    }
                    if (!safe) {
                        continue;
                    }
                    copy.source = first.source;
                    material->second.clear();
                }
            }
        }
    }

    SpineBufferizationResult &                                              result_;
    const cinn::dialect::ir::AxisRoleMap &                                  roles_;
    const std::unordered_map<SpineBufferViewId, const ::pir::Operation *> & producers_;
    const std::vector<::pir::Value> &                                       outputs_;
    const std::vector<std::pair<::pir::Value, SpineBufferViewId>> &         extra_outputs_;
    bool                                                                    allow_concat_write_through_{ true };
    bool                                                                    allow_segmented_reads_{ true };
    std::unordered_set<SpineBufferViewId>                                   redirected_;
    std::unordered_map<SpineBufferViewId, std::optional<SectionAlias>>      section_aliases_;
    std::unordered_map<SpineBufferViewId, SpineBufferView>                  locked_views_;
    std::unordered_set<SpineBufferId>                                       protected_roots_;
};

// Reconstruct a trial analyzer that mutates its own copy of result_.
// Non-copyable and non-movable because `context` and `analyzer` borrow `result`.
struct SpineZeroCopyAnalyzer::TrialState {
    SpineBufferizationResult result;
    SpineZeroCopyContext     context;
    SpineZeroCopyAnalyzer    analyzer;

    explicit TrialState(const SpineZeroCopyAnalyzer & origin)
        : result(origin.result_),
          context{ result, origin.roles_, origin.producers_, origin.outputs_, origin.extra_outputs_,
                   origin.allow_concat_write_through_, origin.allow_segmented_reads_ },
          analyzer(context) {
        analyzer.redirected_      = origin.redirected_;
        analyzer.section_aliases_ = origin.section_aliases_;
        analyzer.locked_views_    = origin.locked_views_;
        analyzer.protected_roots_ = origin.protected_roots_;
    }

    TrialState(const TrialState &)             = delete;
    TrialState & operator=(const TrialState &) = delete;
    TrialState(TrialState &&)                  = delete;
    TrialState & operator=(TrialState &&)      = delete;
};

void SpineZeroCopyAnalyzer::RedirectConcat(const ::pir::Operation & op) {
    const auto output = result_.View(result_.ViewId(op.result(0)));
    const auto axis   = Axis(op, output.shape.size());
    int64_t    prefix = 0;
    for (auto value : op.operands_source()) {
        const auto id        = result_.ViewId(value);
        auto &     in        = result_.views_[id];
        const auto candidate = MakeSectionView(output, in, axis, prefix);
        prefix               = CheckedAddBytes(prefix, in.shape[axis]);
        const auto producer  = producers_.find(id);
        if (producer == producers_.end() || IsStorageViewOp(*producer->second) ||
            producer->second->num_results() != 1 ||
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
        // Verify both committed section families and same-op R/W or whole-op
        // bounding-span disjointness on the concat destination buffer.
        TrialState replay(*this);
        replay.result.views_[id] = candidate;
        if (!protected_roots_.empty() && !replay.analyzer.CheckSectionReplay().empty()) {
            continue;
        }
        replay.analyzer.PlanViews(false);
        if (HasSameOpOverlapOnBuffer(replay.result, output.buffer_id)) {
            continue;
        }
        in = candidate;
        redirected_.insert(id);
    }
}

std::string SpineZeroCopyAnalyzer::CheckSectionReplay() const {
    if (protected_roots_.empty()) {
        return {};
    }
    // The speculative copy is never published: use exactly the final
    // forward rules, including synthetic copy views and extra exports.
    TrialState replay(*this);
    replay.analyzer.PlanViews(true);
    replay.analyzer.RecordExtraOutputs();
    return replay.analyzer.ValidateSectionStorage();
}

std::string SpineZeroCopyAnalyzer::TrySectionFamily(const ::pir::Operation & concat, SpineBufferViewId root) {
    const auto   output_id = result_.ViewId(concat.result(0));
    const auto & output    = result_.View(output_id);
    const auto & source    = result_.View(root);
    const auto   axis      = static_cast<int64_t>(source.shape.size() - 1);
    if (Axis(concat, output.shape.size()) != axis || source.dtype != output.dtype ||
        source.shape.size() != output.shape.size()) {
        return "incompatible concat axis/type";
    }
    for (std::size_t a = 0; a + 1 < source.shape.size(); ++a) {
        if (source.shape[a] != output.shape[a]) {
            return "incompatible non-channel extent";
        }
    }
    const auto producer_it = producers_.find(root);
    if (producer_it == producers_.end()) {
        return "missing section root producer";
    }
    const auto * producer = producer_it->second;
    const auto   role     = roles_.find(producer);
    using R               = paddle::dialect::AxisRole;
    if (role == roles_.end() ||
        !(role->second == std::vector<R>{ R::kBatch, R::kSpatial, R::kSpatial, R::kChannel } ||
          (role->second.size() == 2 && role->second.back() == R::kChannel))) {
        return "source is not a channel feature";
    }
    if (producer->num_results() != 1 || result_.Buffer(source.buffer_id).owner != SpineBufferOwner::kForward ||
        result_.Buffer(output.buffer_id).owner != SpineBufferOwner::kForward) {
        return "fixed or multi-output root";
    }
    int64_t prefix      = 0;
    int64_t covered     = 0;
    int64_t destination = -1;
    bool    ended       = false;
    for (auto value : concat.operands_source()) {
        const auto   id = result_.ViewId(value);
        const auto & in = result_.View(id);
        if (FamilyMember(id, root)) {
            const auto alias_it = section_aliases_.find(id);
            if (alias_it == section_aliases_.end() || !alias_it->second || ended || alias_it->second->start != covered) {
                return "unordered or repeated sections";
            }
            if (destination < 0) {
                destination = prefix;
            }
            if (prefix != CheckedAddCount(destination, covered)) {
                return "inconsistent destination prefix";
            }
            covered = CheckedAddCount(covered, in.shape.back());
        } else if (destination >= 0) {
            ended = true;
        }
        prefix = CheckedAddCount(prefix, in.shape[axis]);
    }
    if (destination < 0 || covered != source.shape.back()) {
        return "partial source coverage";
    }
    if (CheckedAddCount(destination, covered) > output.shape.back()) {
        return "section exceeds concat domain";
    }
    const auto candidate = MakeSectionView(output, source, axis, destination);
    if (locked_views_.count(root)) {
        return SameBufferViewLayout(source, candidate) ? std::string{} : "competing root destination";
    }
    if (source.buffer_id == output.buffer_id) {
        return "source already shares target storage";
    }
    if (!LayoutAccepted(root, candidate)) {
        return "source layout rejected";
    }
    for (std::size_t id = 0; id < result_.views_.size(); ++id) {
        if (result_.View(id).buffer_id == source.buffer_id && !FamilyMember(id, root)) {
            return "unexplained source alias";
        }
    }
    for (const auto & [value, unused] : extra_outputs_) {
        if (FamilyMember(result_.ViewId(value), root)) {
            return "additional source export";
        }
    }
    // Follow all view uses across all operand slots, including a materialized
    // side Slice which has a different physical root and would be missed by a
    // buffer-id scan.
    for (const auto & group : result_.groups_) {
        for (const auto * op : group.compute_ops) {
            if (!IsStorageViewOp(*op) || op->name() == "pd_op.concat") {
                continue;
            }
            bool uses_family = false;
            for (auto operand : op->operands_source()) {
                if (result_.Contains(operand) && FamilyMember(result_.ViewId(operand), root)) {
                    uses_family = true;
                    break;
                }
            }
            if (!uses_family) {
                continue;
            }
            for (auto value : op->results()) {
                if (!FamilyMember(result_.ViewId(value), root)) {
                    return "unsupported or materialized side view";
                }
            }
        }
    }
    TrialState trial(*this);
    for (std::size_t id = 0; id < result_.views_.size(); ++id) {
        if (!FamilyMember(id, root)) {
            continue;
        }
        const auto alias_it = section_aliases_.find(id);
        if (alias_it == section_aliases_.end() || !alias_it->second) {
            return "missing section alias metadata";
        }
        const auto replacement =
            MakeSectionView(candidate, result_.View(id), axis, alias_it->second->start);
        trial.result.views_[id]          = replacement;
        trial.analyzer.locked_views_[id] = replacement;
    }
    trial.analyzer.locked_views_[output_id] = output;
    trial.analyzer.protected_roots_.insert(output.buffer_id);
    const auto error = trial.analyzer.CheckSectionReplay();
    if (!error.empty()) {
        return error;
    }
    // Commit only views_, locked_views_, and protected_roots_: Run() is
    // actively iterating result_.groups_ and g->compute_ops, so moving the
    // whole result_ would invalidate those iterators.
    result_.views_   = std::move(trial.result.views_);
    locked_views_    = std::move(trial.analyzer.locked_views_);
    protected_roots_ = std::move(trial.analyzer.protected_roots_);
    for (auto it = section_aliases_.begin(); it != section_aliases_.end();) {
        if (it->second && it->second->root == root) {
            it = section_aliases_.erase(it);
        } else {
            ++it;
        }
    }
    return {};
}

bool SpineZeroCopyAnalyzer::TryCopyDestination(const SpineCopyAction & demand, std::size_t logical_views) {
    if (!demand.full_window || !demand.destination_start.empty()) {
        return false;
    }
    const auto source      = result_.View(demand.source);
    const auto destination = result_.View(demand.destination);
    if (source.buffer_id == destination.buffer_id || source.dtype != destination.dtype ||
        source.shape != destination.shape || result_.Buffer(source.buffer_id).owner != SpineBufferOwner::kForward) {
        return false;
    }
    const auto owner = result_.Buffer(destination.buffer_id).owner;
    if (owner != SpineBufferOwner::kForward && owner != SpineBufferOwner::kOutput) {
        return false;
    }

    std::optional<SpineBufferViewId> writer;
    for (const auto & [id, op] : producers_) {
        if (result_.View(id).buffer_id != source.buffer_id || IsStorageViewOp(*op)) {
            continue;
        }
        if (writer || op->num_results() != 1) {
            return false;
        }
        writer = id;
    }
    if (!writer || redirected_.count(*writer)) {
        return false;
    }
    const auto root     = result_.View(*writer);
    const auto relation = ReshapeViewStrides(root, source.shape);
    if (root.offset_bytes != source.offset_bytes || root.dtype != source.dtype || !relation ||
        *relation != source.strides_elements) {
        return false;
    }
    const auto inverse = ReshapeViewStrides(destination, root.shape);
    if (!inverse) {
        return false;
    }
    auto replacement             = root;
    replacement.buffer_id        = destination.buffer_id;
    replacement.offset_bytes     = destination.offset_bytes;
    replacement.strides_elements = *inverse;
    if (!LayoutAccepted(*writer, replacement)) {
        return false;
    }
    for (const auto & [value, unused] : extra_outputs_) {
        if (result_.View(result_.ViewId(value)).buffer_id == source.buffer_id) {
            return false;
        }
    }
    for (const auto & [id, unused] : locked_views_) {
        if (result_.View(id).buffer_id == source.buffer_id) {
            return false;
        }
    }

    TrialState trial(*this);
    trial.result.views_.resize(logical_views);
    trial.result.copies_.clear();
    trial.result.views_[*writer] = replacement;
    // Freeze every existing destination anchor before replay. A replay
    // which moves any anchor is rejected, never silently published.
    for (std::size_t id = 0; id < logical_views; ++id) {
        if (result_.View(id).buffer_id == destination.buffer_id) {
            trial.analyzer.locked_views_[id] = result_.View(id);
        }
    }
    trial.analyzer.PlanViews(true);
    trial.analyzer.RecordInitCopies();
    trial.analyzer.RecordExtraOutputs();
    for (std::size_t id = 0; id < logical_views; ++id) {
        if (result_.View(id).buffer_id != source.buffer_id) {
            continue;
        }
        const auto & moved = trial.result.View(id);
        if (moved.buffer_id != destination.buffer_id || !trial.analyzer.LayoutAccepted(id, moved)) {
            return false;
        }
        trial.analyzer.locked_views_[id] = moved;
    }
    trial.analyzer.protected_roots_.insert(destination.buffer_id);
    if (!trial.analyzer.ValidateSectionStorage().empty()) {
        return false;
    }

    // Replaying a side view must not introduce another materialization.
    // Match logical copy identities, since synthetic view ids are rebuilt.
    int64_t before = 0;
    int64_t after  = 0;
    for (const auto & [op, copies] : result_.copies_) {
        for (const auto & copy : copies) {
            const auto & v = result_.View(copy.source);
            before         = CheckedAddBytes(before, CheckedMulBytes(ViewElementCount(v.shape), v.dtype.bytes()));
        }
    }
    for (const auto & [op, copies] : trial.result.copies_) {
        auto remaining = result_.Copies(op);
        for (const auto & copy : copies) {
            const auto & src   = trial.result.View(copy.source);
            const auto & dst   = trial.result.View(copy.destination);
            const auto   found = std::find_if(remaining.begin(), remaining.end(), [&](const auto & old) {
                const auto & a = result_.View(old.source);
                const auto & b = result_.View(old.destination);
                return a.value == src.value && b.value == dst.value && a.shape == src.shape &&
                       b.shape == dst.shape && a.dtype == src.dtype && b.dtype == dst.dtype &&
                       old.full_window == copy.full_window && old.destination_start == copy.destination_start;
            });
            if (found == remaining.end()) {
                return false;
            }
            remaining.erase(found);
            after = CheckedAddBytes(after, CheckedMulBytes(ViewElementCount(src.shape), src.dtype.bytes()));
        }
    }
    if (after >= before) {
        return false;
    }
    result_          = std::move(trial.result);
    locked_views_    = std::move(trial.analyzer.locked_views_);
    protected_roots_ = std::move(trial.analyzer.protected_roots_);
    redirected_.insert(*writer);
    result_.section_decisions_.push_back("destination_constraint writer=" + std::to_string(*writer) +
                                         " saved_copy_bytes=" + std::to_string(before - after));
    return true;
}

void RunSpineZeroCopyAnalysis(SpineZeroCopyContext & context) { SpineZeroCopyAnalyzer(context).Run(); }

}  // namespace cinn::hlir::framework
