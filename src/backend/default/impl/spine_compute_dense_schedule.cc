// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/spine_compute_dense_schedule.h"
#include "backend/default/impl/spine_compute_dense_analysis.h"
#include "core/core.h"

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

// Migrated from SetMMT4DTile and CopyEpilogueToTCM. B has priority over A;
// A100's epilogue reservation is now honored by placement as well as scoring.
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
    int64_t offset             = 0;
    if (b_bytes > 0 && b_bytes <= ab_capacity) {
        result.b_offset = offset;
        offset          = Add(offset, b_bytes);
        if (a_bytes > 0 && a_bytes <= ab_capacity - offset) {
            result.a_offset = offset;
            offset          = Add(offset, a_bytes);
        }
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
    const int64_t per_m        = Multiply(CeilDivide(CeilDivide(p.m, p.m_tile), p.m_threads), p.m_tile);
    const int64_t per_n        = Multiply(CeilDivide(CeilDivide(p.n, p.n_tile), p.n_threads), p.n_tile);
    r.m_begin                  = std::min(Multiply(local_worker % p.m_threads, per_m), p.m);
    r.m_end                    = std::min(Add(r.m_begin, per_m), p.m);
    r.n_begin                  = std::min(Multiply(local_worker % p.n_threads, per_n), p.n);
    r.n_end                    = std::min(Add(r.n_begin, per_n), p.n);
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
                                const NativeKernelOptions & options) {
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
    MatMulTileAnalysis analysis(m, n, k_aligned, p.team_workers, a_size, b_size, capacity, arch.fields.core_arch_id,
                                metadata_bytes);
    MatMulTileConfig   tile{ config.mb, config.nb, config.kb, 1, 1 };
    analysis.BestTileConfig(tile);
    p.m_tile              = tile.m_tile;
    p.n_tile              = tile.n_tile;
    p.m_threads           = tile.m_thread;
    p.n_threads           = tile.n_thread;
    p.bias_bytes          = metadata_bytes(p.m_tile, p.n_tile);
    p.a_bytes             = a_size(p.m_tile, k_aligned);
    p.b_bytes             = b_size(p.n_tile, k_aligned);
    p.tcm                 = PlaceDenseStorage(p.a_bytes, p.b_bytes, p.bias_bytes, capacity, arch.fields.core_arch_id);
    const int64_t n_loops = CeilDivide(n, Multiply(p.n_tile, p.n_threads));
    p.order               = n_loops > 1 ? DenseLoopOrder::NM : DenseLoopOrder::MN;
    const int64_t max_m_tiles = CeilDivide(CeilDivide(m, p.m_tile), p.m_threads);
    p.a_cache_bytes           = DensePackedACacheBytes(p.a_bytes, max_m_tiles, n_loops);
    // Private tile im2col also supports context-free calls without shared writes.
    p.a_offset                = with_im2col ? Align(Multiply(Multiply(p.m_tile, k), element_bytes)) : 0;
    p.bias_offset             = Add(p.a_offset, p.a_bytes);
    p.a_cache_offset          = Add(p.bias_offset, p.bias_bytes);
    p.worker_bytes            = Align(Add(p.a_cache_offset, p.a_cache_bytes));
    p.workspace_bytes         = Multiply(p.worker_bytes, p.workers);
    return p;
}
}  // namespace spacemit::operator_impl::detail
