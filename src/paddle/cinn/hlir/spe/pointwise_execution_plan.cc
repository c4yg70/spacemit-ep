// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/cinn/hlir/spe/pointwise_execution_plan.h"

#include "paddle/cinn/hlir/framework/target_capabilities.h"
#include "paddle/cinn/hlir/spe/tile_access_lowering.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/cinn/ir/utils/ir_copy.h"
#include "paddle/cinn/ir/utils/ir_nodes_collector.h"
#include "paddle/cinn/optim/replace_var_with_expr.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_set>

namespace cinn::hlir::spe {
namespace {
ir::Expr E(int64_t n) {
    return ir::Expr(n);
}

ir::Expr Fold(ir::Expr x) {
    return framework::SimplifyTileExpr(x);
}

std::optional<int64_t> Constant(ir::Expr x) {
    x = Fold(x);
    if (const auto * n = x.As<ir::IntImm>()) {
        return n->value;
    }
    return std::nullopt;
}

std::optional<int64_t> At(const ir::Expr &             expr,
                          const std::vector<ir::Var> & indices,
                          const std::vector<int64_t> & values) {
    auto x = ir::ir_utils::IRCopy(expr);
    for (size_t i = 0; i < indices.size(); ++i) {
        optim::ReplaceVarWithExpr(&x, indices[i], E(values[i]));
    }
    return Constant(x);
}
}  // namespace

std::optional<PointwiseExecutionGeometry> DescribePointwiseExecution(const Binary2DCall &                    call,
                                                                     const std::vector<PointwiseLoopRange> & loops,
                                                                     const std::array<bool, 3> &             ddr,
                                                                     int64_t                                 workers) {
    PointwiseExecutionGeometry g;
    g.workers = workers;
    g.ddr     = ddr;
    for (size_t i = 0; i < 3; ++i) {
        const auto pitch = Constant(call.addresses[i].pitch_bytes);
        if (!pitch || *pitch <= 0) {
            return std::nullopt;
        }
        g.pitches[i] = *pitch;
    }
    // Proof effort is a compiler resource limit, not a performance threshold.
    // Never enumerate unrelated loops or sample endpoints as an exact proof.
    constexpr int64_t               kMaxGeometryProofPoints = 4096;
    std::unordered_set<std::string> referenced;
    for (const auto & r : call.inputs) {
        for (const auto & expression : { r.rows, r.cols }) {
            for (const auto & v : ir::ir_utils::CollectIRNodesWithoutTensor(
                     expression, [](const ir::Expr * x) { return x->As<ir::_Var_>() != nullptr; })) {
                referenced.insert(v.As<ir::_Var_>()->name);
            }
        }
    }
    std::vector<ir::Var> indices;
    std::vector<int64_t> minima, extents;
    int64_t              count = 1;
    for (const auto & loop : loops) {
        if (!referenced.erase(loop.variable->name)) {
            continue;
        }
        const auto min = Constant(loop.min), extent = Constant(loop.extent);
        if (!min || !extent || *extent <= 0 || *extent > kMaxGeometryProofPoints / count ||
            *min > std::numeric_limits<int64_t>::max() - (*extent - 1)) {
            return std::nullopt;
        }
        indices.push_back(loop.variable);
        minima.push_back(*min);
        extents.push_back(*extent);
        count *= *extent;
    }
    if (!referenced.empty()) {
        return std::nullopt;
    }
    for (int64_t ordinal = 0; ordinal < count; ++ordinal) {
        auto                 rest = ordinal;
        std::vector<int64_t> values(extents.size());
        for (size_t i = 0; i < extents.size(); ++i) {
            values[i] = minima[i] + rest % extents[i];
            rest /= extents[i];
        }
        const auto rows = At(call.inputs[0].rows, indices, values);
        const auto cols = At(call.inputs[0].cols, indices, values);
        if (!rows || !cols || *rows < 0 || *cols < 0) {
            return std::nullopt;
        }
        if (At(call.inputs[1].rows, indices, values) != rows || At(call.inputs[1].cols, indices, values) != cols) {
            return std::nullopt;
        }
        if (!*rows || !*cols) {
            continue;
        }
        if (g.cols && g.cols != *cols) {
            return std::nullopt;
        }
        g.rows = std::max(g.rows, *rows);
        g.cols = *cols;
    }
    if (g.rows <= 0 || g.cols <= 0) {
        return std::nullopt;
    }
    for (auto pitch : g.pitches) {
        if (pitch < g.cols) {
            return std::nullopt;
        }
    }
    return g;
}

std::vector<PointwiseExecutionPlan> PlanPointwiseExecution(const PointwiseExecutionGeometry &    g,
                                                           const framework::TargetCapabilities & caps,
                                                           const PointwiseExecutionProfile &     profile) {
    std::vector<PointwiseExecutionPlan> plans;
    if (g.rows <= 1 || g.cols <= 0 || g.workers < 1 || g.workers > profile.max_workers ||
        g.rows > std::numeric_limits<int32_t>::max() / g.cols) {
        return plans;
    }
    const auto &  c = profile.cost;
    const int64_t v = profile.vector_elements;
    if (v <= 0) {
        return plans;
    }
    PointwiseExecutionPlan p;
    p.vector_elements = v;
    p.cols            = g.cols;
    int    stages     = 0;
    double ddr_kib = 0, pitch_sum = 0;
    for (size_t i = 0; i < 3; ++i) {
        if (g.pitches[i] < g.cols) {
            return plans;
        }
        p.stage[i] = g.pitches[i] != g.cols;
        stages += p.stage[i];
        pitch_sum += g.pitches[i];
        if (g.ddr[i]) {
            ddr_kib += double(g.rows) * g.pitches[i] / 1024;
        }
    }
    auto cost = [&](int64_t chunk) {
        const double vectors = chunk ? double((g.rows * g.cols + v - 1) / v) : double(g.rows) * ((g.cols + v - 1) / v);
        // A non-vector-aligned final block is emitted as main + safe tail.
        const double calls =
            chunk ? double((g.rows + chunk - 1) / chunk) * (1 + stages) + (g.rows * g.cols % v != 0) : 1;
        const double stream =
            chunk ? std::max(0.0, std::log2(std::max(1.0, chunk * pitch_sum / c.stream_window_bytes))) : 1;
        return c.call_us * calls + c.vector_us * vectors + c.copy_row_us * (chunk ? double(g.rows) * stages : 0) +
               ddr_kib * g.workers * (c.ddr_kib_worker_us + c.stream_kib_worker_us * stream);
    };
    p.direct_us           = cost(0);
    const int64_t quantum = v / std::gcd(v, g.cols);
    const int64_t limit   = stages ? std::min(g.rows, caps.PerCoreTcmBytes() / stages / g.cols) : g.rows;
    if (limit <= 0) {
        return plans;
    }
    std::vector<int64_t> chunks;
    for (int64_t n = quantum; n <= limit; n *= 2) {
        chunks.push_back(n);
    }
    if (limit == g.rows) {
        chunks.push_back(limit);
    }
    std::sort(chunks.begin(), chunks.end());
    chunks.erase(std::unique(chunks.begin(), chunks.end()), chunks.end());
    for (auto chunk : chunks) {
        p.row_chunk     = chunk;
        p.scratch_bytes = stages * chunk * g.cols;
        p.planned_us    = cost(chunk);
        if (p.planned_us <= c.max_cost_fraction * p.direct_us) {
            plans.push_back(p);
        }
    }
    std::stable_sort(plans.begin(), plans.end(),
                     [](const auto & a, const auto & b) { return a.planned_us < b.planned_us; });
    return plans;
}

MaterializedPointwiseExecution MaterializePointwiseExecution(const Binary2DCall &           original,
                                                             const PointwiseExecutionPlan & p,
                                                             const std::string &            site_name) {
    ir::Var                        ordinal(site_name + "_row", common::Int(32));
    const auto                     axis = MakeOutputAxisBlock({ E(0), original.inputs[0].rows }, ordinal, p.row_chunk);
    const auto                     rows = axis.active_count, cols = original.inputs[0].cols;
    const auto                     n    = Fold(ir::Mul::Make(rows, cols));
    auto                           flat = original;
    std::array<ir::Tensor, 3>      scratch;
    MaterializedPointwiseExecution result;
    std::vector<SpeCallDecl>       calls;
    auto                           declare = [&](ir::Expr call, const std::vector<ir::Expr> & semantic_reads) {
        SpeCallDecl d;
        d.call                   = std::move(call);
        d.id                     = site_name + "_" + std::to_string(calls.size());
        d.loop_deps              = { ordinal };
        d.writes_disjoint_output = true;
        const auto * kernel      = d.call.As<ir::Call>();
        for (const auto & tensor : scratch) {
            if (!tensor.defined()) {
                continue;
            }
            for (const auto & write : kernel->write_args) {
                if (write.as_tensor() && write.as_tensor()->name == tensor->name) {
                    d.writes.push_back(tensor->name);
                    d.write_numel.push_back(p.row_chunk * p.cols);
                }
            }
            for (const auto & read : semantic_reads) {
                if (read.as_tensor() && read.as_tensor()->name == tensor->name) {
                    d.reads.push_back(tensor->name);
                }
            }
        }
        return d;
    };
    auto append = [&](ir::Expr call, ir::Expr source) {
        calls.push_back(declare(std::move(call), { source }));
    };
    auto copy = [&](const PointwiseAddress & src, const PointwiseAddress & dst) {
        return MakeSpeCall("spe_memcpy2d",
                           {
                               src.tensor, src.offset_bytes, src.pitch_bytes, dst.tensor, dst.offset_bytes,
                               dst.pitch_bytes, rows, cols
        },
                           { dst.tensor, dst.offset_bytes },
                           { { "spe.name_space", "spekernel" }, { "spe.dtype", "int8_t" } });
    };
    std::array<PointwiseAddress, 3> chunk;
    for (size_t i = 0; i < 3; ++i) {
        chunk[i] = original.addresses[i];
        chunk[i].offset_bytes =
            Fold(ir::Add::Make(chunk[i].offset_bytes, ir::Mul::Make(axis.logical_begin, chunk[i].pitch_bytes)));
        flat.addresses[i] = chunk[i];
        if (p.stage[i]) {
            scratch[i] = MakeTempTensor(site_name + "_scratch_" + std::to_string(i), { E(p.row_chunk * p.cols) },
                                        common::Int(8));
            result.scratch.push_back(scratch[i]->buffer);
            flat.addresses[i] = { ir::Expr(scratch[i]), E(0), cols };
            if (i < 2) {
                append(copy(chunk[i], flat.addresses[i]), chunk[i].tensor);
            }
        }
        flat.addresses[i].pitch_bytes = n;
    }
    const auto main    = Fold(ir::Mul::Make(ir::Div::Make(n, E(p.vector_elements)), E(p.vector_elements)));
    auto       compute = [&](ir::Expr start, ir::Expr count) {
        auto part = flat;
        for (auto & address : part.addresses) {
            address.offset_bytes = Fold(ir::Add::Make(address.offset_bytes, start));
        }
        for (auto & input : part.inputs) {
            input = { E(1), count };
        }
        part.attrs["spe.pointwise_row_chunk"]  = static_cast<int>(p.row_chunk);
        part.attrs["spe.pointwise_stage_mask"] = int(p.stage[0] | (p.stage[1] << 1) | (p.stage[2] << 2));
        auto call                              = part.Encode();
        auto d          = declare(call, { part.addresses[0].tensor, part.addresses[1].tensor });
        d.lowered_stmts = { ir::stmt::IfThenElse(ir::GT::Make(count, E(0)),
                                                       ir::stmt::BlockRef({ ir::stmt::Evaluate(call) })) };
        calls.push_back(std::move(d));
    };
    compute(E(0), main);
    compute(main, Fold(ir::Sub::Make(n, main)));
    if (p.stage[2]) {
        append(copy({ flat.addresses[2].tensor, E(0), cols }, chunk[2]), flat.addresses[2].tensor);
    }
    result.body = ApplyLoopSchedule(calls,
                                    {
                                        {ordinal, original.inputs[0].rows, p.row_chunk}
    },
                                    {});
    return result;
}
}  // namespace cinn::hlir::spe
