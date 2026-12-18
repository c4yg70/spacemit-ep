// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/spine_compute_dense_schedule.h"
#include "backend/default/impl/spine_compute_dense_analysis.h"
#include "core/core.h"
#include "core/target_hardware_profile.h"

namespace spacemit::operator_impl::detail {
namespace {
int64_t BiasReservation(int64_t bias_bytes, int64_t capacity, SpineCoreArchID arch) {
    if (arch != SpineCoreArchID::CoreArchA100 || !bias_bytes) {
        return 0;
    }
    const int64_t reserved = Multiply(CeilDivide(bias_bytes, 4096), 4096);
    return reserved <= capacity ? reserved : 0;
}
}  // namespace

// Migrated from SetMMT4DTile and CopyEpilogueToTCM. On dedicated hardware TCM
// targets (A100/A60), B has priority over A and A100's epilogue reservation is
// honored by placement as well as scoring; on cacheable scratch targets (X100),
// B staging is skipped to avoid duplicating weights across per-core L2 lines.
DenseTcmLayout PlaceDenseStorage(int64_t         a_bytes,
                                 int64_t         b_bytes,
                                 int64_t         bias_bytes,
                                 int64_t         capacity,
                                 SpineCoreArchID arch) {
    if (capacity < 0 || a_bytes < 0 || b_bytes < 0 || bias_bytes < 0) {
        SPINE_THROW_INVALID_ARGUMENT("negative dense storage size/capacity");
    }
    a_bytes    = Align(a_bytes);
    b_bytes    = Align(b_bytes);
    bias_bytes = Align(bias_bytes);
    DenseTcmLayout result;
    const int64_t  ab_capacity = capacity - BiasReservation(bias_bytes, capacity, arch);
    result.data_capacity       = ab_capacity;
    const bool use_hw_tcm      = ::spacemit::core::GetTargetHardwareProfile(arch).has_hardware_tcm;
    result.has_hardware_tcm    = use_hw_tcm;
    int64_t offset             = 0;
    // Only stage read-only weights into shared_buffer when it maps to dedicated
    // hardware TCM SRAM. On cacheable scratch targets (e.g. K3-X100), copying B
    // wastes bandwidth and duplicates weights across per-core buffers in shared L2.
    if (use_hw_tcm && b_bytes > 0 && b_bytes <= ab_capacity) {
        result.b_offset = offset;
        offset          = Add(offset, b_bytes);
    }
    if (a_bytes > 0 && a_bytes <= ab_capacity - offset) {
        result.a_offset = offset;
        offset          = Add(offset, a_bytes);
    }
    if (bias_bytes > 0 && bias_bytes <= capacity - offset) {
        result.bias_offset = offset;
        offset             = Add(offset, bias_bytes);
    }
    result.required_bytes = offset;
    return result;
}

bool CanUseDenseTcm(const DenseTcmLayout & layout, const void * data, size_t bytes) {
    return data && reinterpret_cast<uintptr_t>(data) % SPINE_CACHE_LINE == 0 && layout.required_bytes > 0 &&
           bytes >= static_cast<size_t>(layout.required_bytes);
}

int64_t DensePackedACacheBytes(int64_t a_tile_bytes, int64_t m_loops, int64_t n_loops) {
    if (m_loops <= 1 || n_loops <= 1 || a_tile_bytes <= 0 || a_tile_bytes > kDensePackedACacheBudget / m_loops) {
        return 0;
    }
    return a_tile_bytes * m_loops;
}

DenseWorkerRange GetDenseWorkerRange(const DenseSchedule & p, int64_t worker) {
    ValidateWorker(worker, p.workers, p.workers);
    DenseWorkerRange r;
    r.group_step = p.group_teams;
    if (worker >= p.group_teams * p.team_workers || p.m == 0) {
        r.group_begin = p.groups;
        return r;
    }
    r.group_begin              = worker / p.team_workers;
    const int64_t local_worker = worker % p.team_workers;
    if (local_worker >= Multiply(p.m_threads, p.n_threads)) {
        r.group_begin = p.groups;
        return r;
    }
    // Map m_threads tightly so neighboring workers in the same CPU cluster share B slices in L2.
    const int64_t m_tid = local_worker % p.m_threads;
    const int64_t n_tid = local_worker / p.m_threads;
    const int64_t per_m = Multiply(CeilDivide(CeilDivide(p.m, p.mb), p.m_threads), p.mb);
    const int64_t per_n = Multiply(CeilDivide(CeilDivide(p.n, p.nb), p.n_threads), p.nb);
    r.m_begin           = std::min(Multiply(m_tid, per_m), p.m);
    r.m_end             = std::min(Add(r.m_begin, per_m), p.m);
    r.n_begin           = std::min(Multiply(n_tid, per_n), p.n);
    r.n_end             = std::min(Add(r.n_begin, per_n), p.n);
    return r;
}

DenseSchedule MakeDenseSchedule(int64_t                     m,
                                int64_t                     n,
                                int64_t                     k,
                                int64_t                     groups,
                                int64_t                     element_bytes,
                                const DenseMetadataSize &   metadata_size,
                                bool                        with_im2col,
                                const ConvKernelConfig &    config,
                                const NativeKernelOptions & options,
                                bool                        allow_shared_packed_a,
                                bool                        allow_a_cache) {
    ValidateOptions(options);
    if (!metadata_size || m < 0 || n <= 0 || k <= 0 || groups <= 0 || element_bytes <= 0 || config.mb <= 0 ||
        config.nb <= 0 || config.kb <= 0 || options.shared_mem_bytes > static_cast<size_t>(INT64_MAX)) {
        SPINE_THROW_INVALID_ARGUMENT("invalid dense schedule geometry");
    }
    DenseSchedule p;
    p.m                             = m;
    p.n                             = n;
    p.k                             = k;
    p.groups                        = groups;
    p.workers                       = options.workers;
    p.mb                            = config.mb;
    p.nb                            = config.nb;
    p.kb                            = config.kb;
    p.group_teams                   = std::min(groups, options.workers);
    p.team_workers                  = options.workers / p.group_teams;
    const int64_t          capacity = options.shared_mem_bytes;
    const SpineArchInfoDef arch{ options.arch };
    const int64_t          k_aligned     = Multiply(CeilDivide(k, config.kb), config.kb);
    const int64_t          a_row_bytes   = Multiply(k_aligned, element_bytes);
    const int64_t          b_block_bytes = Multiply(Multiply(config.nb, k_aligned), element_bytes);
    auto                   a_size        = [=](int64_t mt, int64_t) {
        return Align(Multiply(mt, a_row_bytes));
    };
    auto b_size = [=](int64_t nt, int64_t) {
        return Align(Multiply(CeilDivide(nt, config.nb), b_block_bytes));
    };
    auto metadata_bytes = [&](int64_t mt, int64_t nt) {
        const auto bytes = metadata_size(mt, nt);
        if (bytes < 0) {
            SPINE_THROW_INVALID_ARGUMENT("negative dense metadata size");
        }
        return Align(bytes);
    };
    p.m_tile     = config.mb;
    p.n_tile     = config.nb;
    p.bias_bytes = metadata_bytes(p.m_tile, p.n_tile);
    if (!m) {
        return p;
    }
    // Im2col convolutions disable private packed-A caching or trigger full-matrix
    // outloop im2col when split across N threads; restrict 2D grids to GEMM/1x1.
    DenseAnalysisOptions analysis_options;
    analysis_options.element_bytes         = element_bytes;
    analysis_options.ops_per_mnk           = 2.0;
    analysis_options.allow_shared_packed_a = allow_shared_packed_a && groups == 1;
    analysis_options.allow_a_cache         = allow_a_cache;
    analysis_options.allow_2d_grid         = !with_im2col;
    analysis_options.with_im2col           = with_im2col;
    MatMulTileAnalysis analysis(m, n, k_aligned, p.team_workers, a_size, b_size, capacity, arch.fields.core_arch_id,
                                metadata_bytes, {}, analysis_options);
    MatMulTileConfig   tile{ config.mb, config.nb, config.kb, 1, 1 };
    analysis.BestTileConfig(tile);
    p.m_tile               = tile.m_tile;
    p.n_tile               = tile.n_tile;
    p.m_threads            = tile.m_thread;
    p.n_threads            = tile.n_thread;
    p.bias_bytes           = metadata_bytes(p.m_tile, p.n_tile);
    p.a_bytes              = a_size(p.m_tile, k_aligned);
    p.b_bytes              = b_size(p.n_tile, k_aligned);
    p.tcm                  = PlaceDenseStorage(p.a_bytes, p.b_bytes, p.bias_bytes, capacity, arch.fields.core_arch_id);
    p.order                = tile.prefer_nm ? DenseLoopOrder::NM : DenseLoopOrder::MN;
    const int64_t per_m    = Multiply(CeilDivide(CeilDivide(m, config.mb), p.m_threads), config.mb);
    const int64_t n_blocks = CeilDivide(n, config.nb);
    const int64_t per_n_blks  = CeilDivide(n_blocks, p.n_threads);
    const int64_t active_n    = CeilDivide(n_blocks, per_n_blks);
    const int64_t per_n       = Multiply(per_n_blks, config.nb);
    const int64_t max_m_tiles = CeilDivide(per_m, p.m_tile);
    const int64_t n_loops     = CeilDivide(per_n, p.n_tile);
    if (allow_shared_packed_a && groups == 1 && active_n > 1) {
        p.shared_a_bytes = Align(Multiply(CeilDivide(m, config.mb), Multiply(config.mb, a_row_bytes)));
        p.a_cache_bytes  = 0;
    } else {
        p.shared_a_bytes = 0;
        p.a_cache_bytes  = (allow_a_cache && active_n == 1 && p.order == DenseLoopOrder::NM) ?
                               DensePackedACacheBytes(p.a_bytes, max_m_tiles, n_loops) :
                               0;
    }
    // Private tile im2col also supports context-free calls without shared writes.
    p.a_offset        = with_im2col ? Align(Multiply(Multiply(p.m_tile, k), element_bytes)) : 0;
    p.bias_offset     = Add(p.a_offset, p.a_bytes);
    p.a_cache_offset  = Add(p.bias_offset, p.bias_bytes);
    p.worker_bytes    = Align(Add(p.a_cache_offset, p.a_cache_bytes));
    p.workspace_bytes = Add(p.shared_a_bytes, Multiply(p.worker_bytes, p.workers));
    return p;
}
}  // namespace spacemit::operator_impl::detail
