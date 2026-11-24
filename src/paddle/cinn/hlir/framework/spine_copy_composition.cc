// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/spine_copy_composition.h"

#include <algorithm>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "paddle/cinn/hlir/framework/spine_zero_copy_analysis.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"

namespace cinn::hlir::framework {
namespace {

constexpr size_t kMaxReadSegmentsPerOperand = 16;

struct Box {
    std::vector<int64_t> origin;
    std::vector<int64_t> shape;
};

// Verify that `base` is an injective positive-stride layout and return its axes
// sorted by ascending element stride.
std::optional<std::vector<size_t>> InjectiveOrder(const SpineBufferView & base) {
    if (base.dtype.bytes() <= 0 || base.shape.size() != base.strides_elements.size()) {
        return std::nullopt;
    }
    std::vector<size_t> order(base.shape.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return base.strides_elements[a] < base.strides_elements[b];
    });
    int64_t span = 1;
    for (auto axis : order) {
        if (base.shape[axis] <= 0 || base.strides_elements[axis] <= 0) {
            return std::nullopt;
        }
        if (base.shape[axis] > 1) {
            if (base.strides_elements[axis] < span) return std::nullopt;
            span = CheckedAddBytes(span, CheckedMulBytes(base.shape[axis] - 1, base.strides_elements[axis]));
        }
    }
    return order;
}

std::optional<std::vector<int64_t>> DecodeOrigin(const SpineBufferView & base,
                                                 const std::vector<size_t> & order,
                                                 int64_t view_offset_bytes) {
    if (view_offset_bytes < base.offset_bytes) return std::nullopt;
    int64_t delta = view_offset_bytes - base.offset_bytes;
    if (delta % base.dtype.bytes() != 0) return std::nullopt;
    delta /= base.dtype.bytes();
    std::vector<int64_t> origin(base.shape.size(), 0);
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const auto axis = *it;
        if (base.shape[axis] > 1) {
            origin[axis] = delta / base.strides_elements[axis];
            delta %= base.strides_elements[axis];
        }
        if (origin[axis] >= base.shape[axis]) return std::nullopt;
    }
    return delta == 0 ? std::optional<std::vector<int64_t>>(std::move(origin)) : std::nullopt;
}

// Decode a same-rank physical view as a unit-step rectangle in `base`.
std::optional<Box> ViewBox(const SpineBufferView & base, const SpineBufferView & view) {
    if (base.buffer_id != view.buffer_id || base.dtype != view.dtype || base.shape.size() != view.shape.size()) {
        return std::nullopt;
    }
    const auto order = InjectiveOrder(base);
    if (!order) return std::nullopt;
    for (size_t axis = 0; axis < base.shape.size(); ++axis) {
        if (view.shape[axis] <= 0 || view.strides_elements[axis] <= 0 ||
            (view.shape[axis] > 1 && view.strides_elements[axis] != base.strides_elements[axis])) {
            return std::nullopt;
        }
    }
    const auto origin = DecodeOrigin(base, *order, view.offset_bytes);
    if (!origin) return std::nullopt;
    for (size_t axis = 0; axis < base.shape.size(); ++axis) {
        if (view.shape[axis] > base.shape[axis] - (*origin)[axis]) return std::nullopt;
    }
    return Box{ *origin, view.shape };
}

// Describes how a reader view `V` (possibly split-axis reshaped from `base`)
// maps onto a canonical box `request` in `base`: each canonical axis `c` owns
// the contiguous reader axis range `[group_begin[c], group_end[c])`.
struct SplitLayout {
    Box                 request;
    std::vector<size_t> group_begin;
    std::vector<size_t> group_end;
};

std::optional<SplitLayout> MatchSplitLayout(const SpineBufferView & base, const SpineBufferView & view) {
    if (base.buffer_id != view.buffer_id || base.dtype != view.dtype ||
        view.shape.size() != view.strides_elements.size()) {
        return std::nullopt;
    }
    const size_t rc = base.shape.size();
    const size_t rv = view.shape.size();
    if (rc == rv) {
        if (const auto box = ViewBox(base, view)) {
            SplitLayout layout;
            layout.request = *box;
            layout.group_begin.resize(rc);
            layout.group_end.resize(rc);
            for (size_t c = 0; c < rc; ++c) {
                layout.group_begin[c] = c;
                layout.group_end[c]   = c + 1;
            }
            return layout;
        }
    }
    const auto order = InjectiveOrder(base);
    if (!order) return std::nullopt;
    for (size_t v = 0; v < rv; ++v) {
        if (view.shape[v] <= 0 || view.strides_elements[v] <= 0) return std::nullopt;
    }
    const auto origin = DecodeOrigin(base, *order, view.offset_bytes);
    if (!origin) return std::nullopt;

    // Validate whether reader axes `[vb, ve)` form an exact linear split of
    // canonical axis `c` starting at `(*origin)[c]`. Returns the group extent
    // along `c` if valid.
    const auto group_extent = [&](size_t c, size_t vb, size_t ve) -> std::optional<int64_t> {
        const int64_t limit = base.shape[c] - (*origin)[c];
        if (vb == ve) {
            return base.shape[c] == 1 ? std::optional<int64_t>(1) : std::nullopt;
        }
        int64_t inner = 1;
        for (size_t v = ve; v-- > vb;) {
            if (view.shape[v] > 1) {
                if (view.strides_elements[v] != CheckedMulBytes(inner, base.strides_elements[c])) {
                    return std::nullopt;
                }
            }
            inner = CheckedMulBytes(inner, view.shape[v]);
            if (inner > limit) return std::nullopt;
        }
        return inner;
    };

    // Memoized search over (c, v) partitions. Prefer non-empty groups first
    // (and among those, groups where singleton strides also match if possible).
    std::vector<std::vector<int8_t>> failed(rc + 1, std::vector<int8_t>(rv + 1, 0));
    std::vector<size_t>              g_begin(rc, 0), g_end(rc, 0);
    std::vector<int64_t>             req_shape(rc, 0);

    auto dfs = [&](auto && self, size_t c, size_t v) -> bool {
        if (c == rc) return v == rv;
        if (failed[c][v]) return false;
        // Try non-empty ranges [v, ve) before empty range [v, v).
        for (size_t ve = v + 1; ve <= rv; ++ve) {
            const auto ext = group_extent(c, v, ve);
            if (!ext) {
                // Growing `ve` only increases `inner` (or keeps it equal for
                // size-1 axes) and changes inner strides; continue trying.
                continue;
            }
            g_begin[c]   = v;
            g_end[c]     = ve;
            req_shape[c] = *ext;
            if (self(self, c + 1, ve)) return true;
        }
        if (const auto ext = group_extent(c, v, v)) {
            g_begin[c]   = v;
            g_end[c]     = v;
            req_shape[c] = *ext;
            if (self(self, c + 1, v)) return true;
        }
        failed[c][v] = 1;
        return false;
    };

    if (!dfs(dfs, 0, 0)) return std::nullopt;
    return SplitLayout{ Box{ *origin, std::move(req_shape) }, std::move(g_begin), std::move(g_end) };
}

std::optional<Box> Intersect(const Box & a, const Box & b) {
    Box result = a;
    for (size_t axis = 0; axis < a.shape.size(); ++axis) {
        result.origin[axis] = std::max(a.origin[axis], b.origin[axis]);
        const auto end = std::min(CheckedAddBytes(a.origin[axis], a.shape[axis]),
                                  CheckedAddBytes(b.origin[axis], b.shape[axis]));
        if (end <= result.origin[axis]) return std::nullopt;
        result.shape[axis] = end - result.origin[axis];
    }
    return result;
}

// Partition the 1D linear interval `[lo, hi)` inside the k-D box `dims` into
// disjoint k-D rectangles (at most 3 per nesting level: head / full body / tail).
void DecomposeIntervalRec(const std::vector<int64_t> & dims,
                          size_t idx,
                          int64_t lo,
                          int64_t hi,
                          std::vector<int64_t> & prefix_origin,
                          std::vector<int64_t> & prefix_shape,
                          std::vector<Box> & out) {
    if (idx + 1 == dims.size()) {
        prefix_origin[idx] = lo;
        prefix_shape[idx]  = hi - lo;
        out.push_back({ prefix_origin, prefix_shape });
        return;
    }
    int64_t inner = 1;
    for (size_t i = idx + 1; i < dims.size(); ++i) {
        inner = CheckedMulBytes(inner, dims[i]);
    }
    const int64_t q_lo = lo / inner;
    const int64_t r_lo = lo % inner;
    const int64_t q_hi = (hi - 1) / inner;
    const int64_t r_hi = (hi - 1) % inner + 1;
    if (q_lo == q_hi) {
        prefix_origin[idx] = q_lo;
        prefix_shape[idx]  = 1;
        DecomposeIntervalRec(dims, idx + 1, r_lo, r_hi, prefix_origin, prefix_shape, out);
        return;
    }
    int64_t full_begin = q_lo;
    if (r_lo > 0) {
        prefix_origin[idx] = q_lo;
        prefix_shape[idx]  = 1;
        DecomposeIntervalRec(dims, idx + 1, r_lo, inner, prefix_origin, prefix_shape, out);
        full_begin = q_lo + 1;
    }
    const int64_t full_end = (r_hi == inner) ? (q_hi + 1) : q_hi;
    if (full_begin < full_end) {
        prefix_origin[idx] = full_begin;
        prefix_shape[idx]  = full_end - full_begin;
        for (size_t i = idx + 1; i < dims.size(); ++i) {
            prefix_origin[i] = 0;
            prefix_shape[i]  = dims[i];
        }
        out.push_back({ prefix_origin, prefix_shape });
    }
    if (r_hi < inner) {
        prefix_origin[idx] = q_hi;
        prefix_shape[idx]  = 1;
        DecomposeIntervalRec(dims, idx + 1, 0, r_hi, prefix_origin, prefix_shape, out);
    }
}

std::vector<Box> DecomposeInterval(const std::vector<int64_t> & dims, int64_t lo, int64_t hi) {
    std::vector<Box> out;
    if (dims.empty()) {
        out.push_back({ {}, {} });
        return out;
    }
    std::vector<int64_t> origin(dims.size(), 0);
    std::vector<int64_t> shape(dims.size(), 0);
    DecomposeIntervalRec(dims, 0, lo, hi, origin, shape, out);
    return out;
}

bool PlainCopy(const SpineCopyAction & copy) {
    return copy.full_window && copy.destination_start.empty();
}

struct Edge {
    const ::pir::Operation * op;
    size_t                   epoch;
    SpineCopyAction          copy;
    size_t                   write_index;
    size_t                   edge_index;
};

struct Read {
    const ::pir::Operation * op;
    uint32_t                 slot;
    size_t                   epoch;
    SpineReadSegment         segment;
};

struct WriteSegEntry {
    const ::pir::Operation * op;
    uint32_t                 slot;
    size_t                   epoch;
    SpineWriteSegment        segment;
};

struct AnyRead {
    SpineBufferViewId     view;
    size_t                epoch;
    std::optional<size_t> edge_index;
};

struct Write {
    SpineBufferViewId view;
    size_t            epoch;
    bool              is_copy;
};

struct KernelWrite {
    SpineBufferViewId view;
    size_t            epoch;
    size_t            write_index;
};

struct WriterBox {
    Box               box;
    size_t            epoch;
    bool              is_copy;
    const Edge *      copy_edge;
    SpineBufferViewId source_view;
    size_t            write_index;
};

struct ReaderBox {
    Box               box;
    size_t            epoch;
    const Edge *      copy_edge;
    SpineBufferViewId dest_view;
};

}  // namespace

class SpineCopyComposer {
  public:
    explicit SpineCopyComposer(SpineBufferizationResult & result) : result_(result) {}

    void Run() {
        bool changed;
        do {
            changed = false;
            Index();
            for (SpineBufferId id = 0; id < result_.buffers_.size(); ++id) {
                if (TryCompose(id) || TryComposeWrite(id)) {
                    changed = true;
                    break;
                }
            }
        } while (changed);
    }

  private:
    void Index() {
        edges_.clear();
        reads_.clear();
        write_segs_.clear();
        all_reads_.clear();
        writes_.clear();
        kernel_writes_.clear();
        anchored_.clear();
        non_copy_readers_.clear();
        write_anchored_.clear();
        for (size_t epoch = 0; epoch < result_.groups_.size(); ++epoch) {
            for (const auto * op : result_.groups_[epoch].compute_ops) {
                if (!IsStorageViewOp(*op) || result_.IsGroupLocalConcat(*op)) {
                    const bool output_in_tcm = op->num_results() == 1 && !result_.Contains(op->result(0));
                    for (uint32_t slot = 0; slot < op->num_operands(); ++slot) {
                        const auto value = op->operand_source(slot);
                        if (!result_.Contains(value)) continue;
                        const auto   id        = result_.ViewId(value);
                        const auto & segments  = result_.ReadSegments(op, slot);
                        const bool   tile_copy = spe::SupportsSegmentedTileCopyInput(*op, slot, output_in_tcm);
                        if (segments.empty()) {
                            all_reads_.push_back({ id, epoch, std::nullopt });
                            non_copy_readers_.insert(result_.View(id).buffer_id);
                        } else {
                            for (const auto & segment : segments) {
                                all_reads_.push_back({ segment.source, epoch, std::nullopt });
                                non_copy_readers_.insert(result_.View(segment.source).buffer_id);
                            }
                        }
                        if (!tile_copy) {
                            anchored_.insert(result_.View(id).buffer_id);
                            continue;
                        }
                        if (segments.empty()) {
                            reads_.push_back({ op, slot, epoch,
                                { id, std::vector<int64_t>(result_.View(id).shape.size(), 0) } });
                        } else {
                            for (const auto & segment : segments) reads_.push_back({ op, slot, epoch, segment });
                        }
                    }
                    for (uint32_t slot = 0; slot < op->num_results(); ++slot) {
                        const auto value = op->result(slot);
                        if (!result_.Contains(value)) continue;
                        const auto   id            = result_.ViewId(value);
                        const bool   tile_copy_out = spe::SupportsSegmentedTileCopyOutput(*op, slot);
                        const auto & wsegs         = result_.WriteSegments(op, slot);
                        if (wsegs.empty()) {
                            const auto write_index = writes_.size();
                            writes_.push_back({ id, epoch, false });
                            kernel_writes_.push_back({ id, epoch, write_index });
                            if (tile_copy_out) {
                                write_segs_.push_back(
                                    { op, slot, epoch, { id, std::vector<int64_t>(result_.View(id).shape.size(), 0) } });
                            } else {
                                write_anchored_.insert(result_.View(id).buffer_id);
                            }
                        } else {
                            for (const auto & segment : wsegs) {
                                const auto write_index = writes_.size();
                                writes_.push_back({ segment.destination, epoch, false });
                                kernel_writes_.push_back({ segment.destination, epoch, write_index });
                                write_segs_.push_back({ op, slot, epoch, segment });
                            }
                        }
                    }
                }
                for (const auto & copy : result_.Copies(op)) {
                    const auto write_index = writes_.size();
                    const auto edge_index  = edges_.size();
                    writes_.push_back({ copy.destination, epoch, true });
                    all_reads_.push_back({ copy.source, epoch, edge_index });
                    edges_.push_back({ op, epoch, copy, write_index, edge_index });
                }
            }
        }
        for (const auto * op : result_.init_ops_) {
            for (auto value : op->operands_source()) {
                if (result_.Contains(value)) {
                    const auto buf = result_.View(result_.ViewId(value)).buffer_id;
                    anchored_.insert(buf);
                    non_copy_readers_.insert(buf);
                    write_anchored_.insert(buf);
                }
            }
            for (const auto & copy : result_.Copies(op)) {
                for (auto vid : { copy.source, copy.destination }) {
                    const auto buf = result_.View(vid).buffer_id;
                    anchored_.insert(buf);
                    non_copy_readers_.insert(buf);
                    write_anchored_.insert(buf);
                }
            }
        }
    }

    bool WriteDestStable(const SpineBufferView &            dest,
                         size_t                             begin,
                         size_t                             end,
                         const std::unordered_set<size_t> & deleted_copy_writes,
                         const std::unordered_set<size_t> & deleted_copy_edges) const {
        if (result_.Buffer(dest.buffer_id).owner == SpineBufferOwner::kInit) return false;
        for (size_t idx = 0; idx < writes_.size(); ++idx) {
            if (deleted_copy_writes.count(idx)) continue;
            const auto & write = writes_[idx];
            if (write.epoch >= begin && write.epoch <= end && !Disjoint(dest, result_.View(write.view))) {
                return false;
            }
        }
        for (const auto & read : all_reads_) {
            if (read.edge_index && deleted_copy_edges.count(*read.edge_index)) continue;
            if (read.epoch >= begin && read.epoch <= end && !Disjoint(dest, result_.View(read.view))) {
                return false;
            }
        }
        return true;
    }

    bool Disjoint(const SpineBufferView & a, const SpineBufferView & b) const {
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

    bool Stable(const SpineBufferView & source,
                size_t begin,
                size_t end,
                std::optional<size_t> exclude_write_index,
                const std::unordered_set<size_t> & deleted_copy_writes) const {
        if (result_.Buffer(source.buffer_id).owner == SpineBufferOwner::kInit) return false;
        for (size_t idx = 0; idx < writes_.size(); ++idx) {
            if (exclude_write_index && idx == *exclude_write_index) continue;
            if (deleted_copy_writes.count(idx)) continue;
            const auto & write = writes_[idx];
            if (write.epoch >= begin && write.epoch <= end && !Disjoint(source, result_.View(write.view))) {
                return false;
            }
        }
        return true;
    }

    bool TryCompose(SpineBufferId buffer) {
        if (result_.Buffer(buffer).owner != SpineBufferOwner::kForward || anchored_.count(buffer)) {
            return false;
        }
        std::vector<const Edge *> copy_writers;
        for (const auto & edge : edges_) {
            // Work backwards from implemented tile-copy sinks. No speculative
            // DDR-to-DDR composition survives without eliminating its sink.
            if (result_.View(edge.copy.source).buffer_id == buffer) return false;
            if (result_.View(edge.copy.destination).buffer_id == buffer) copy_writers.push_back(&edge);
        }
        // Every accepted transaction must remove at least one physical copy so
        // the fixed point strictly decreases copy payload and terminates.
        if (copy_writers.empty()) return false;

        std::vector<const KernelWrite *> kern_writers;
        for (const auto & kw : kernel_writes_) {
            if (result_.View(kw.view).buffer_id == buffer) kern_writers.push_back(&kw);
        }
        std::vector<const Read *> readers;
        for (const auto & read : reads_) {
            if (result_.View(read.segment.source).buffer_id == buffer) readers.push_back(&read);
        }
        if (readers.empty()) return false;

        // Require all writers (copy + kernel) to share one logical rank and dtype,
        // and select the largest view of `buffer` matching that rank/dtype as canonical.
        const auto & first_dest  = result_.View(copy_writers.front()->copy.destination);
        const size_t writer_rank = first_dest.shape.size();
        const auto   writer_type = first_dest.dtype;
        const SpineBufferView * canonical = nullptr;
        for (const auto & view : result_.views_) {
            if (view.buffer_id == buffer && view.shape.size() == writer_rank && view.dtype == writer_type &&
                (!canonical || ViewElementCount(view.shape) > ViewElementCount(canonical->shape))) {
                canonical = &view;
            }
        }
        if (!canonical) return false;

        std::vector<WriterBox>     writers;
        std::unordered_set<size_t> deleted_copy_writes;
        int64_t                    removed_bytes = 0;

        for (const auto * edge : copy_writers) {
            if (!PlainCopy(edge->copy)) return false;
            const auto & source = result_.View(edge->copy.source);
            const auto & dest   = result_.View(edge->copy.destination);
            if (source.buffer_id == buffer || source.shape != dest.shape || source.dtype != dest.dtype ||
                dest.shape.size() != writer_rank || dest.dtype != writer_type) {
                return false;
            }
            const auto box = ViewBox(*canonical, dest);
            if (!box) return false;
            for (const auto & old : writers) {
                if (Intersect(old.box, *box)) return false;
            }
            writers.push_back({ *box, edge->epoch, true, edge, edge->copy.source, edge->write_index });
            deleted_copy_writes.insert(edge->write_index);
            removed_bytes = CheckedAddBytes(removed_bytes,
                CheckedMulBytes(ViewElementCount(source.shape), source.dtype.bytes()));
        }
        if (removed_bytes <= 0) return false;

        for (const auto * kw : kern_writers) {
            const auto & dest = result_.View(kw->view);
            if (dest.shape.size() != writer_rank || dest.dtype != writer_type) return false;
            const auto box = ViewBox(*canonical, dest);
            if (!box) return false;
            for (const auto & old : writers) {
                if (Intersect(old.box, *box)) return false;
            }
            writers.push_back({ *box, kw->epoch, false, nullptr, kw->view, kw->write_index });
        }

        std::vector<SpineBufferView>                                       views;
        std::unordered_map<const Read *, std::vector<SpineReadSegment>>    replacements;
        const size_t                                                       rc = canonical->shape.size();

        for (const auto * reader : readers) {
            const auto & source = result_.View(reader->segment.source);
            const auto   layout = MatchSplitLayout(*canonical, source);
            if (!layout) return false;
            const size_t rv      = source.shape.size();
            int64_t      covered = 0;
            auto &       out_segs = replacements[reader];

            for (const auto & writer : writers) {
                const auto part = Intersect(layout->request, writer.box);
                if (!part) continue;
                if (writer.epoch >= reader->epoch) return false;
                const auto & writer_src = result_.View(writer.source_view);

                // Decompose each canonical axis's relative 1D interval over its
                // mapped reader axes.
                std::vector<std::vector<Box>> axis_pieces(rc);
                size_t                        product_count = 1;
                for (size_t c = 0; c < rc; ++c) {
                    const int64_t lo = part->origin[c] - layout->request.origin[c];
                    const int64_t hi = CheckedAddBytes(lo, part->shape[c]);
                    std::vector<int64_t> dims;
                    for (size_t v = layout->group_begin[c]; v < layout->group_end[c]; ++v) {
                        dims.push_back(source.shape[v]);
                    }
                    axis_pieces[c] = DecomposeInterval(dims, lo, hi);
                    if (axis_pieces[c].empty()) return false;
                    if (product_count > kMaxReadSegmentsPerOperand / axis_pieces[c].size()) {
                        return false;
                    }
                    product_count *= axis_pieces[c].size();
                }

                // Materialize Cartesian product of per-axis decomposed boxes.
                std::vector<size_t> choice(rc, 0);
                while (true) {
                    if (out_segs.size() >= kMaxReadSegmentsPerOperand) return false;

                    SpineBufferView leaf;
                    leaf.buffer_id        = writer_src.buffer_id;
                    leaf.dtype            = writer_src.dtype;
                    leaf.offset_bytes     = writer_src.offset_bytes;
                    leaf.shape.resize(rv);
                    leaf.strides_elements.resize(rv);
                    std::vector<int64_t> seg_origin(rv, 0);

                    for (size_t c = 0; c < rc; ++c) {
                        const auto & sub   = axis_pieces[c][choice[c]];
                        const size_t vb    = layout->group_begin[c];
                        const size_t ve    = layout->group_end[c];
                        int64_t      inner = 1;
                        int64_t      rel_c = 0;
                        for (size_t v = ve; v-- > vb;) {
                            const size_t j       = v - vb;
                            seg_origin[v]        = CheckedAddBytes(reader->segment.origin[v], sub.origin[j]);
                            leaf.shape[v]        = sub.shape[j];
                            leaf.strides_elements[v] = CheckedMulBytes(inner, writer_src.strides_elements[c]);
                            rel_c                = CheckedAddBytes(rel_c, CheckedMulBytes(sub.origin[j], inner));
                            inner                = CheckedMulBytes(inner, source.shape[v]);
                        }
                        const int64_t w_coord =
                            CheckedAddBytes(layout->request.origin[c], rel_c) - writer.box.origin[c];
                        if (w_coord < 0 || w_coord >= writer.box.shape[c]) return false;
                        leaf.offset_bytes = CheckedAddBytes(
                            leaf.offset_bytes,
                            CheckedMulBytes(CheckedMulBytes(w_coord, writer_src.strides_elements[c]),
                                            writer_src.dtype.bytes()));
                    }

                    const auto exclude = writer.is_copy ? std::nullopt : std::optional<size_t>(writer.write_index);
                    if (!Stable(leaf, writer.epoch, reader->epoch, exclude, deleted_copy_writes)) {
                        return false;
                    }
                    covered = CheckedAddBytes(covered, ViewElementCount(leaf.shape));
                    SpineReadSegment segment{ result_.views_.size() + views.size(), std::move(seg_origin) };
                    views.push_back(std::move(leaf));
                    out_segs.push_back(std::move(segment));

                    // Advance mixed-radix tuple `choice`.
                    bool advanced = false;
                    for (size_t c = rc; c-- > 0;) {
                        if (++choice[c] < axis_pieces[c].size()) {
                            advanced = true;
                            break;
                        }
                        choice[c] = 0;
                    }
                    if (!advanced) break;
                }
            }
            if (covered != ViewElementCount(source.shape)) return false;
        }

        // Rebuild each changed consumer edge once, retaining its pieces from
        // other buffers, and enforce the per-operand segment budget.
        auto plans = result_.read_segments_;
        for (const auto * reader : readers) plans[reader->op][reader->slot].clear();
        for (const auto & read : reads_) {
            const bool affected = std::any_of(readers.begin(), readers.end(), [&](const Read * reader) {
                return reader->op == read.op && reader->slot == read.slot;
            });
            if (!affected) continue;
            auto & plan = plans[read.op][read.slot];
            const auto found = replacements.find(&read);
            if (found == replacements.end()) {
                plan.push_back(read.segment);
            } else {
                plan.insert(plan.end(), found->second.begin(), found->second.end());
            }
            if (plan.size() > kMaxReadSegmentsPerOperand) return false;
            size_t max_w = 1;
            for (uint32_t out_slot = 0; out_slot < read.op->num_results(); ++out_slot) {
                max_w = std::max(max_w, result_.WriteSegments(read.op, out_slot).size());
            }
            if (plan.size() > kMaxReadSegmentsPerOperand / max_w) return false;
        }

        auto copies = result_.copies_;
        for (const auto * writer : copy_writers) {
            auto & actions = copies[writer->op];
            actions.erase(std::remove_if(actions.begin(), actions.end(), [&](const auto & copy) {
                return result_.View(copy.destination).buffer_id == buffer;
            }), actions.end());
        }
        result_.views_.insert(result_.views_.end(), views.begin(), views.end());
        result_.copies_        = std::move(copies);
        result_.read_segments_ = std::move(plans);
        result_.section_decisions_.push_back("tile_read_composition buffer=" + std::to_string(buffer) +
            " removed_copy_bytes=" + std::to_string(removed_bytes));
        return true;
    }

    // Forward dual of TryCompose: bypass a copy-read internal buffer when its
    // only writers are implemented tile-copy producers (e.g. general-axis
    // permute) and its only readers are disjoint plain copies.
    bool TryComposeWrite(SpineBufferId buffer) {
        if (result_.Buffer(buffer).owner != SpineBufferOwner::kForward || write_anchored_.count(buffer) ||
            non_copy_readers_.count(buffer)) {
            return false;
        }
        std::vector<const Edge *> copy_readers;
        for (const auto & edge : edges_) {
            // Work forwards from implemented tile-copy producers only.
            if (result_.View(edge.copy.destination).buffer_id == buffer) return false;
            if (result_.View(edge.copy.source).buffer_id == buffer) copy_readers.push_back(&edge);
        }
        if (copy_readers.empty()) return false;

        std::vector<const WriteSegEntry *> seg_writers;
        for (const auto & ws : write_segs_) {
            if (result_.View(ws.segment.destination).buffer_id == buffer) seg_writers.push_back(&ws);
        }
        if (seg_writers.empty()) return false;

        const auto & first_src   = result_.View(copy_readers.front()->copy.source);
        const size_t reader_rank = first_src.shape.size();
        const auto   reader_type = first_src.dtype;
        const SpineBufferView * canonical = nullptr;
        for (const auto & view : result_.views_) {
            if (view.buffer_id == buffer && view.shape.size() == reader_rank && view.dtype == reader_type &&
                (!canonical || ViewElementCount(view.shape) > ViewElementCount(canonical->shape))) {
                canonical = &view;
            }
        }
        if (!canonical) return false;

        std::vector<ReaderBox>     reader_boxes;
        std::unordered_set<size_t> deleted_copy_writes;
        std::unordered_set<size_t> deleted_copy_edges;
        int64_t                    removed_bytes = 0;

        for (const auto * edge : copy_readers) {
            if (!PlainCopy(edge->copy)) return false;
            const auto & source = result_.View(edge->copy.source);
            const auto & dest   = result_.View(edge->copy.destination);
            if (dest.buffer_id == buffer || source.shape != dest.shape || source.dtype != dest.dtype ||
                source.shape.size() != reader_rank || source.dtype != reader_type ||
                result_.Buffer(dest.buffer_id).owner == SpineBufferOwner::kInit) {
                return false;
            }
            const auto box = ViewBox(*canonical, source);
            if (!box) return false;
            for (const auto & old : reader_boxes) {
                if (Intersect(old.box, *box)) return false;
            }
            reader_boxes.push_back({ *box, edge->epoch, edge, edge->copy.destination });
            deleted_copy_writes.insert(edge->write_index);
            deleted_copy_edges.insert(edge->edge_index);
            removed_bytes = CheckedAddBytes(
                removed_bytes, CheckedMulBytes(ViewElementCount(source.shape), source.dtype.bytes()));
        }
        if (removed_bytes <= 0) return false;

        std::vector<SpineBufferView>                                               views;
        std::unordered_map<const WriteSegEntry *, std::vector<SpineWriteSegment>>  replacements;
        const size_t                                                               rc = canonical->shape.size();

        for (const auto * writer : seg_writers) {
            const auto & wview  = result_.View(writer->segment.destination);
            const auto   layout = MatchSplitLayout(*canonical, wview);
            if (!layout) return false;
            const size_t rv       = wview.shape.size();
            int64_t      covered  = 0;
            auto &       out_segs = replacements[writer];

            for (const auto & rb : reader_boxes) {
                const auto part = Intersect(layout->request, rb.box);
                if (!part) continue;
                if (writer->epoch >= rb.epoch) return false;
                const auto & rb_dest = result_.View(rb.dest_view);

                std::vector<std::vector<Box>> axis_pieces(rc);
                size_t                        product_count = 1;
                for (size_t c = 0; c < rc; ++c) {
                    const int64_t        lo = part->origin[c] - layout->request.origin[c];
                    const int64_t        hi = CheckedAddBytes(lo, part->shape[c]);
                    std::vector<int64_t> dims;
                    for (size_t v = layout->group_begin[c]; v < layout->group_end[c]; ++v) {
                        dims.push_back(wview.shape[v]);
                    }
                    axis_pieces[c] = DecomposeInterval(dims, lo, hi);
                    if (axis_pieces[c].empty()) return false;
                    if (product_count > kMaxReadSegmentsPerOperand / axis_pieces[c].size()) {
                        return false;
                    }
                    product_count *= axis_pieces[c].size();
                }

                std::vector<size_t> choice(rc, 0);
                while (true) {
                    if (out_segs.size() >= kMaxReadSegmentsPerOperand) return false;

                    SpineBufferView leaf;
                    leaf.buffer_id    = rb_dest.buffer_id;
                    leaf.dtype        = rb_dest.dtype;
                    leaf.offset_bytes = rb_dest.offset_bytes;
                    leaf.shape.resize(rv);
                    leaf.strides_elements.resize(rv);
                    std::vector<int64_t> seg_origin(rv, 0);

                    for (size_t c = 0; c < rc; ++c) {
                        const auto & sub   = axis_pieces[c][choice[c]];
                        const size_t vb    = layout->group_begin[c];
                        const size_t ve    = layout->group_end[c];
                        int64_t      inner = 1;
                        int64_t      rel_c = 0;
                        for (size_t v = ve; v-- > vb;) {
                            const size_t j           = v - vb;
                            seg_origin[v]            = CheckedAddBytes(writer->segment.origin[v], sub.origin[j]);
                            leaf.shape[v]            = sub.shape[j];
                            leaf.strides_elements[v] = CheckedMulBytes(inner, rb_dest.strides_elements[c]);
                            rel_c                    = CheckedAddBytes(rel_c, CheckedMulBytes(sub.origin[j], inner));
                            inner                    = CheckedMulBytes(inner, wview.shape[v]);
                        }
                        const int64_t r_coord = CheckedAddBytes(layout->request.origin[c], rel_c) - rb.box.origin[c];
                        if (r_coord < 0 || r_coord >= rb.box.shape[c]) return false;
                        leaf.offset_bytes = CheckedAddBytes(
                            leaf.offset_bytes,
                            CheckedMulBytes(CheckedMulBytes(r_coord, rb_dest.strides_elements[c]),
                                            rb_dest.dtype.bytes()));
                    }

                    if (!WriteDestStable(leaf, writer->epoch, rb.epoch, deleted_copy_writes, deleted_copy_edges)) {
                        return false;
                    }
                    for (const auto & prev : views) {
                        if (!Disjoint(leaf, prev)) return false;
                    }
                    covered = CheckedAddBytes(covered, ViewElementCount(leaf.shape));
                    SpineWriteSegment segment{ result_.views_.size() + views.size(), std::move(seg_origin) };
                    views.push_back(std::move(leaf));
                    out_segs.push_back(std::move(segment));

                    bool advanced = false;
                    for (size_t c = rc; c-- > 0;) {
                        if (++choice[c] < axis_pieces[c].size()) {
                            advanced = true;
                            break;
                        }
                        choice[c] = 0;
                    }
                    if (!advanced) break;
                }
            }
            if (covered != ViewElementCount(wview.shape)) return false;
        }

        auto view_at = [&](SpineBufferViewId id) -> const SpineBufferView & {
            return id < result_.views_.size() ? result_.views_[id] : views[id - result_.views_.size()];
        };

        auto plans = result_.write_segments_;
        for (const auto * writer : seg_writers) plans[writer->op][writer->slot].clear();
        for (const auto & ws : write_segs_) {
            const bool affected = std::any_of(seg_writers.begin(), seg_writers.end(), [&](const WriteSegEntry * w) {
                return w->op == ws.op && w->slot == ws.slot;
            });
            if (!affected) continue;
            auto &     plan  = plans[ws.op][ws.slot];
            const auto found = replacements.find(&ws);
            if (found == replacements.end()) {
                plan.push_back(ws.segment);
            } else {
                plan.insert(plan.end(), found->second.begin(), found->second.end());
            }
            if (plan.size() > kMaxReadSegmentsPerOperand) return false;
            size_t max_r = 1;
            for (uint32_t in_slot = 0; in_slot < ws.op->num_operands(); ++in_slot) {
                max_r = std::max(max_r, result_.ReadSegments(ws.op, in_slot).size());
            }
            if (plan.size() > kMaxReadSegmentsPerOperand / max_r) return false;
        }
        // Verify all physical write leaves on each affected output slot stay pairwise disjoint.
        for (const auto * writer : seg_writers) {
            const auto & plan = plans[writer->op][writer->slot];
            for (size_t i = 0; i < plan.size(); ++i) {
                for (size_t j = 0; j < i; ++j) {
                    if (!Disjoint(view_at(plan[i].destination), view_at(plan[j].destination))) {
                        return false;
                    }
                }
            }
        }

        auto copies = result_.copies_;
        for (const auto * reader : copy_readers) {
            auto & actions = copies[reader->op];
            actions.erase(std::remove_if(actions.begin(), actions.end(), [&](const auto & copy) {
                return result_.View(copy.source).buffer_id == buffer;
            }), actions.end());
        }
        result_.views_.insert(result_.views_.end(), views.begin(), views.end());
        result_.copies_         = std::move(copies);
        result_.write_segments_ = std::move(plans);
        result_.section_decisions_.push_back("tile_write_composition buffer=" + std::to_string(buffer) +
            " removed_copy_bytes=" + std::to_string(removed_bytes));
        return true;
    }

    SpineBufferizationResult &          result_;
    std::vector<Edge>                   edges_;
    std::vector<Read>                   reads_;
    std::vector<WriteSegEntry>          write_segs_;
    std::vector<AnyRead>                all_reads_;
    std::vector<Write>                  writes_;
    std::vector<KernelWrite>            kernel_writes_;
    std::unordered_set<SpineBufferId>   anchored_;
    std::unordered_set<SpineBufferId>   non_copy_readers_;
    std::unordered_set<SpineBufferId>   write_anchored_;
};

void RunSpineCopyComposition(SpineBufferizationResult & result) {
    SpineCopyComposer(result).Run();
}

}  // namespace cinn::hlir::framework
