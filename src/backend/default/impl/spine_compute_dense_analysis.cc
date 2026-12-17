// Copyright (c) 2025 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default/impl/spine_compute_dense_analysis.h"
#include "backend/default/impl/spine_compute_dense_schedule.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "spacemit_ep_core.h"
#include "utils/utils.h"

// Physical-time Roofline cost model for dense GEMM/Conv schedules.
// Compute, SoC DDR, per-core TCM/L2, and packing times are evaluated in seconds
// using the shared per-target TargetHardwareProfile, aligned with TileCompiler's
// TargetCapabilities.
namespace spacemit::operator_impl::detail {

namespace {
constexpr double kSharedAReplication = 0.35;
constexpr double kClusterL2BSkew     = 0.25;
constexpr double kSecondaryRoofline  = 0.25;
constexpr double kLoopLaunchTieSec   = 1.0e-8;   // 10 ns per tile iteration tie-breaker
constexpr double kUnusedTcmTieSec    = 1.0e-12;  // 1 ps per unused TCM byte tie-breaker
}  // namespace

struct MatMulTileAnalysis::MatMulTileAnalysisImpl {
    MatMulTileAnalysisImpl(int64_t                                            m,
                           int64_t                                            n,
                           int64_t                                            k,
                           int64_t                                            threads,
                           const MatMulTileAnalysis::tile_to_tcm_size_func &  tile_a_to_tcm_size,
                           const MatMulTileAnalysis::tile_to_tcm_size_func &  tile_b_to_tcm_size,
                           int64_t                                            tcm_size,
                           const SpineCoreArchID                              core_arch_id,
                           const DenseMetadataSize &                          metadata_size,
                           const MatMulTileAnalysis::storage_placement_func & placement,
                           const DenseAnalysisOptions &                       options) :
        m_(m),
        n_(n),
        k_(k),
        threads_(threads),
        tcm_size_(tcm_size),
        core_arch_id_(core_arch_id),
        metadata_size_(metadata_size),
        placement_(placement),
        options_(options),
        profile_(options.profile ? *options.profile : ::spacemit::core::GetTargetHardwareProfile(core_arch_id)) {
        // Detach caller-owned raw pointer after copying the profile value.
        options_.profile    = nullptr;
        tile_a_to_tcm_size_ = tile_a_to_tcm_size;
        tile_b_to_tcm_size_ = tile_b_to_tcm_size;
    }

    struct Evaluation {
        double cost{ std::numeric_limits<double>::infinity() };
        bool   prefer_nm{ false };
    };

    Evaluation Evaluate(const MatMulTileConfig & cfg, int64_t mb, int64_t nb) const {
        const int64_t m_blocks     = detail::CeilDivide(m_, mb);
        const int64_t n_blocks     = detail::CeilDivide(n_, nb);
        const int64_t per_m_blocks = detail::CeilDivide(m_blocks, cfg.m_thread);
        const int64_t per_n_blocks = detail::CeilDivide(n_blocks, cfg.n_thread);
        const int64_t per_m        = Multiply(per_m_blocks, mb);
        const int64_t per_n        = Multiply(per_n_blocks, nb);
        const int64_t active_m     = detail::CeilDivide(m_blocks, per_m_blocks);
        const int64_t active_n     = detail::CeilDivide(n_blocks, per_n_blocks);
        const int64_t m_loops      = detail::CeilDivide(per_m, cfg.m_tile);
        const int64_t n_loops      = detail::CeilDivide(per_n, cfg.n_tile);
        const int64_t m_panels     = detail::CeilDivide(cfg.m_tile, mb);
        const int64_t n_panels     = detail::CeilDivide(cfg.n_tile, nb);

        const int64_t a_tile_bytes  = tile_a_to_tcm_size_(cfg.m_tile, k_);
        const int64_t b_tile_bytes  = tile_b_to_tcm_size_(cfg.n_tile, k_);
        const int64_t a_panel_bytes = tile_a_to_tcm_size_(mb, k_);
        const int64_t b_panel_bytes = tile_b_to_tcm_size_(nb, k_);
        const int64_t metadata      = metadata_size_(cfg.m_tile, cfg.n_tile);
        const auto    placement     = placement_ ?
                                          placement_(a_tile_bytes, b_tile_bytes, metadata) :
                                          PlaceDenseStorage(a_tile_bytes, b_tile_bytes, metadata, tcm_size_, core_arch_id_);
        const bool    a_in_tcm      = placement.a_offset >= 0;
        const bool    b_in_tcm      = placement.b_offset >= 0;

        const int64_t tail_m      = per_m - (m_loops - 1) * cfg.m_tile;
        const int64_t tail_n      = per_n - (n_loops - 1) * cfg.n_tile;
        const double  per_a_bytes = static_cast<double>(m_loops - 1) * static_cast<double>(a_tile_bytes) +
                                   static_cast<double>(tile_a_to_tcm_size_(tail_m, k_));
        const double per_b_bytes = static_cast<double>(n_loops - 1) * static_cast<double>(b_tile_bytes) +
                                   static_cast<double>(tile_b_to_tcm_size_(tail_n, k_));
        const double total_a_bytes = static_cast<double>(tile_a_to_tcm_size_(Multiply(m_blocks, mb), k_));
        const double total_b_bytes = static_cast<double>(tile_b_to_tcm_size_(Multiply(n_blocks, nb), k_));

        const double  flops_per_sec = std::max(1.0, profile_.MatrixOpsPerSec(options_.element_bytes));
        const double  ddr_bw        = std::max(1.0, profile_.ddr_bandwidth_bytes_per_sec);
        const double  tcm_bw        = std::max(1.0, profile_.tcm_bandwidth_bytes_per_sec);
        const double  l2_bw         = std::max(1.0, profile_.l2_bandwidth_bytes_per_sec);
        const double  cluster_l2_bw = std::max(1.0, profile_.cluster_l2_bandwidth_bytes_per_sec);
        const double  pack_bw       = std::max(1.0, profile_.pack_bandwidth_bytes_per_sec);
        const int64_t cores_per_cl  = std::max<int64_t>(1, profile_.cores_per_cluster);
        const int64_t l2_usable     = std::max<int64_t>(1, (profile_.cluster_l2_bytes * 3) / 4);
        const double  non_tcm_rate  = profile_.has_hardware_tcm ? std::max(0.0, (1.0 / l2_bw) - (1.0 / tcm_bw)) : 0.0;

        const double compute_ops = static_cast<double>(per_m) * static_cast<double>(per_n) * static_cast<double>(k_) *
                                   std::max(1.0, options_.ops_per_mnk);
        const double compute_time = compute_ops / flops_per_sec;

        // GetDenseWorkerRange maps m_threads tightly into each CPU cluster so
        // neighboring workers share B slices in the cluster's shared L2 cache.
        const int64_t m_per_cl   = std::min(active_m, cores_per_cl);
        const int64_t n_per_cl   = std::max<int64_t>(1, std::min(active_n, cores_per_cl / m_per_cl));
        const int64_t clusters_m = detail::CeilDivide(active_m, m_per_cl);
        const bool    shared_a   = options_.allow_shared_packed_a && active_n > 1;
        const double  a_rep =
            shared_a ? (1.0 + kSharedAReplication * static_cast<double>(active_n - 1)) : static_cast<double>(active_n);
        const double b_rep =
            static_cast<double>(clusters_m) + kClusterL2BSkew * static_cast<double>(active_m - clusters_m);

        // All IME1, IME2, and RVV dense/direct-conv micro-kernels execute outer M
        // panels (m_panels * b_reuse_per_m_block) and inner N panels (n_panels):
        // one A panel is held across N while the full B tile streams on every M
        // iteration. Only dedicated hardware TCM SRAM bypasses L2; cacheable
        // software scratch (e.g. K3-X100) shares cluster L2 across distinct A and
        // B slices resident in the cluster.
        const bool    a_in_hw_tcm   = profile_.has_hardware_tcm && a_in_tcm;
        const bool    b_in_hw_tcm   = profile_.has_hardware_tcm && b_in_tcm;
        const int64_t distinct_a    = shared_a ? m_per_cl : std::min(active_m * active_n, cores_per_cl);
        const int64_t distinct_b    = n_per_cl;
        const int64_t a_l2_budget   = b_in_hw_tcm ? (l2_usable / distinct_a) : (l2_usable / (2 * distinct_a));
        const int64_t b_l2_budget   = a_in_hw_tcm ? (l2_usable / distinct_b) : (l2_usable / (2 * distinct_b));
        const bool    a_fits_l2     = a_in_hw_tcm || a_tile_bytes <= a_l2_budget;
        const bool    b_fits_l2     = b_in_hw_tcm || b_tile_bytes <= b_l2_budget;
        const int64_t inner_m_iters = m_panels * std::max<int64_t>(1, options_.b_reuse_per_m_block);
        const int64_t inner_a_mult  = (a_in_hw_tcm || a_panel_bytes <= a_l2_budget || n_panels == 1) ? 1 : n_panels;
        const int64_t inner_b_mult  = (b_fits_l2 || inner_m_iters == 1) ? 1 : inner_m_iters;

        // On targets without hardware TCM (e.g. K3-X100: 64 KB private L1D, 4 MB
        // shared L2), multi-panel tiles exceeding private L1D spill into the shared
        // cluster L2 and contend for shared L2 bandwidth across all active cores.
        const int64_t a_l1_budget = std::max<int64_t>(1, profile_.l1d_bytes);
        const int64_t b_l1_budget = std::max(a_l1_budget, b_panel_bytes);
        const bool    a_fits_l1   = a_tile_bytes <= a_l1_budget;
        const bool    b_fits_l1   = b_tile_bytes <= b_l1_budget;
        const int64_t inner_b_l1  = (b_fits_l1 || inner_m_iters == 1) ? 1 : inner_m_iters;

        // Out-of-loop im2col writes and reads back the full [M, K] matrix via DRAM.
        const double outloop_im2col_bytes =
            (options_.with_im2col && (active_n > 1 || n_loops > 1)) ? (2.0 * total_a_bytes) : 0.0;
        const bool use_a_cache = !shared_a && options_.allow_a_cache && active_n == 1 &&
                                 DensePackedACacheBytes(a_tile_bytes, m_loops, n_loops) > 0;

        // NM order is profitable when the dispatcher supports NM and either B is
        // resident (hardware TCM or L2 without HW TCM) or A is cooperatively
        // pre-packed once (avoiding repeated A packs).
        const bool allow_nm = options_.allow_nm && (b_in_tcm || (!profile_.has_hardware_tcm && b_fits_l2) || shared_a);

        Evaluation best;
        for (const bool nm : { false, true }) {
            if (nm && !allow_nm) {
                continue;
            }
            int64_t extra_a_tcm_copies = 0;
            int64_t b_tcm_copies       = 1;
            int64_t a_dram_passes      = 1;
            int64_t b_dram_passes      = 1;
            int64_t a_l2_passes        = 1;
            int64_t b_l2_passes        = 1;
            int64_t pack_a_passes      = 1;
            double  cache_dram_bytes   = 0.0;
            if (!nm) {
                // MN: outer m (m_loops), inner n (n_loops).
                extra_a_tcm_copies = (shared_a && a_in_hw_tcm) ? 1 : 0;
                b_tcm_copies       = n_loops == 1 ? 1 : m_loops;
                a_dram_passes      = ((n_loops == 1 || a_fits_l2) ? 1 : n_loops) * inner_a_mult;
                b_dram_passes      = ((n_loops == 1 && b_fits_l2) ? 1 : m_loops) * inner_b_mult;
                a_l2_passes        = (n_loops == 1 || a_fits_l1) ? 1 : n_loops;
                b_l2_passes        = ((n_loops == 1 && b_fits_l1) ? 1 : m_loops) * inner_b_l1;
            } else {
                // NM: outer n (n_loops), inner m (m_loops).
                b_tcm_copies               = 1;
                b_dram_passes              = ((m_loops == 1 || b_fits_l2) ? 1 : m_loops) * inner_b_mult;
                b_l2_passes                = ((m_loops == 1 || b_fits_l1) ? 1 : m_loops) * inner_b_l1;
                a_l2_passes                = (m_loops == 1 && a_fits_l1) ? 1 : n_loops;
                const int64_t a_tcm_copies = m_loops == 1 ? 1 : n_loops;
                if (shared_a) {
                    // Shared A is packed once cooperatively. Hardware-TCM targets copy
                    // each tile into TCM; cacheable-scratch targets read shared A zero-copy.
                    a_dram_passes      = ((m_loops == 1 && a_fits_l2) ? 1 : n_loops) * inner_a_mult;
                    extra_a_tcm_copies = a_in_hw_tcm ? a_tcm_copies : 0;
                } else if (use_a_cache) {
                    // Packed once into a_cache on first N-loop, then copied into TCM/scratch
                    // on subsequent N-loops. Charge 1 raw A DRAM pass plus n_loops cache
                    // write/read passes only if the cached A exceeds the L2 budget.
                    a_dram_passes = inner_a_mult;
                    if (per_a_bytes > static_cast<double>(a_l2_budget)) {
                        cache_dram_bytes = total_a_bytes * a_rep * static_cast<double>(n_loops);
                    }
                    extra_a_tcm_copies = a_in_hw_tcm ? std::max<int64_t>(0, a_tcm_copies - 1) : 0;
                } else {
                    // Without shared_a or a_cache, multi-tile NM repacks directly into
                    // TCM/scratch on every N-loop (no separate TCM copy on top of pack).
                    pack_a_passes      = m_loops == 1 ? 1 : n_loops;
                    a_dram_passes      = ((m_loops == 1 && a_fits_l2) ? 1 : n_loops) * inner_a_mult;
                    extra_a_tcm_copies = 0;
                }
            }

            const double pack_a_time = (shared_a ? (total_a_bytes / static_cast<double>(threads_)) :
                                                   (per_a_bytes * static_cast<double>(pack_a_passes))) /
                                       pack_bw;
            const double dram_bytes = total_a_bytes * a_rep * static_cast<double>(a_dram_passes) +
                                      total_b_bytes * b_rep * static_cast<double>(b_dram_passes) +
                                      outloop_im2col_bytes + cache_dram_bytes;
            const double dram_time = dram_bytes / ddr_bw;

            double mem_time = dram_time;
            if (!profile_.has_hardware_tcm) {
                const int64_t active_clusters = detail::CeilDivide(active_m * active_n, cores_per_cl);
                const double  agg_l2_bw       = cluster_l2_bw * static_cast<double>(active_clusters);
                const double  l2_bytes =
                    total_a_bytes * static_cast<double>(active_n) * static_cast<double>(a_l2_passes) +
                    total_b_bytes * static_cast<double>(active_m) * static_cast<double>(b_l2_passes);
                mem_time = std::max(dram_time, l2_bytes / agg_l2_bw);
            }

            double tcm_time = 0.0;
            if (tcm_size_ > 0) {
                if (a_in_tcm) {
                    tcm_time += per_a_bytes * static_cast<double>(extra_a_tcm_copies) / tcm_bw;
                } else {
                    tcm_time += per_a_bytes * static_cast<double>(per_n_blocks) * non_tcm_rate;
                }
                if (b_in_tcm) {
                    tcm_time += per_b_bytes * static_cast<double>(b_tcm_copies) / tcm_bw;
                } else {
                    const int64_t b_reads = per_m_blocks * std::max<int64_t>(1, options_.b_reuse_per_m_block);
                    tcm_time += per_b_bytes * static_cast<double>(b_reads) * non_tcm_rate;
                }
            }

            const double roofline = std::max(compute_time, mem_time) +
                                    kSecondaryRoofline * std::min(compute_time, mem_time) + pack_a_time + tcm_time;
            if (roofline < best.cost) {
                best.cost      = roofline;
                best.prefer_nm = nm;
            }
        }

        const int64_t used       = (a_in_tcm || b_in_tcm) ? std::max(a_in_tcm ? placement.a_offset + a_tile_bytes : 0,
                                                               b_in_tcm ? placement.b_offset + b_tile_bytes : 0) :
                                                            0;
        const int64_t unused_tcm = profile_.has_hardware_tcm ? std::max<int64_t>(0, placement.data_capacity - used) : 0;
        best.cost += static_cast<double>(m_loops * n_loops) * kLoopLaunchTieSec +
                     static_cast<double>(unused_tcm) * kUnusedTcmTieSec;
        return best;
    }

    int64_t                                    m_{ 0 };
    int64_t                                    n_{ 0 };
    int64_t                                    k_{ 0 };
    int64_t                                    threads_{ 1 };
    int64_t                                    tcm_size_{ 0 };
    MatMulTileAnalysis::tile_to_tcm_size_func  tile_a_to_tcm_size_{ nullptr };
    MatMulTileAnalysis::tile_to_tcm_size_func  tile_b_to_tcm_size_{ nullptr };
    SpineCoreArchID                            core_arch_id_;
    DenseMetadataSize                          metadata_size_;
    MatMulTileAnalysis::storage_placement_func placement_;
    DenseAnalysisOptions                       options_;
    ::spacemit::core::TargetHardwareProfile    profile_;
};

MatMulTileAnalysis::MatMulTileAnalysis(int64_t                        m,
                                       int64_t                        n,
                                       int64_t                        k,
                                       int64_t                        threads,
                                       const tile_to_tcm_size_func &  tile_a_to_tcm_size,
                                       const tile_to_tcm_size_func &  tile_b_to_tcm_size,
                                       const int64_t                  tcm_size,
                                       const SpineCoreArchID          core_arch_id,
                                       const DenseMetadataSize &      metadata_size,
                                       const storage_placement_func & placement,
                                       const DenseAnalysisOptions &   options) :
    m_(m),
    n_(n),
    k_(k),
    threads_(threads) {
    impl_ = new MatMulTileAnalysisImpl(m, n, k, threads, tile_a_to_tcm_size, tile_b_to_tcm_size, tcm_size, core_arch_id,
                                       metadata_size, placement, options);
}

MatMulTileAnalysis::~MatMulTileAnalysis() {
    delete impl_;
    impl_ = nullptr;
}

void MatMulTileAnalysis::BestTileConfig(MatMulTileConfig & tile_config) {
    const int64_t mb = tile_config.m_tile;
    const int64_t nb = tile_config.n_tile;
    if (m_ <= 0 || n_ <= 0 || k_ <= 0 || mb <= 0 || nb <= 0 || threads_ <= 0) {
        tile_config.m_thread  = 1;
        tile_config.n_thread  = std::max<int64_t>(1, threads_);
        tile_config.prefer_nm = false;
        return;
    }

    const int64_t m_blocks = detail::CeilDivide(m_, mb);
    const int64_t n_blocks = detail::CeilDivide(n_, nb);

    std::vector<std::pair<int64_t, int64_t>> grids;
    auto                                     add_grid = [&](int64_t mt, int64_t nt) {
        if (mt <= 0 || nt <= 0 || mt > threads_ / nt) {
            return;
        }
        const std::pair<int64_t, int64_t> pair{ mt, nt };
        if (std::find(grids.begin(), grids.end(), pair) == grids.end()) {
            grids.push_back(pair);
        }
    };
    if (impl_->options_.allow_2d_grid) {
        for (int64_t mt = 1; mt <= threads_; ++mt) {
            if (threads_ % mt == 0) {
                add_grid(mt, threads_ / mt);
            }
        }
        const int64_t mt_cap = std::min(m_blocks, threads_);
        add_grid(mt_cap, std::min(n_blocks, std::max<int64_t>(1, threads_ / mt_cap)));
        const int64_t nt_cap = std::min(n_blocks, threads_);
        add_grid(std::min(m_blocks, std::max<int64_t>(1, threads_ / nt_cap)), nt_cap);
    } else {
        add_grid(threads_, 1);
        add_grid(1, threads_);
    }

    auto collect_tiles = [&](int64_t step, int64_t limit, const tile_to_tcm_size_func & size_fn) {
        std::vector<int64_t> values;
        if (step <= 0 || limit <= 0) {
            return values;
        }
        auto push = [&](int64_t v) {
            if (v > 0 && v <= limit) {
                values.push_back(v);
            }
        };
        const int64_t max_mult = limit / step;
        push(step);
        push(limit);
        if (impl_->tcm_size_ > 0) {
            // Exact small multiples cover standard tile sizes; binary search + geometric
            // steps bound candidate count to O(log(limit / step)) for large M/N or small K.
            constexpr int64_t kLinearLimit = 16;
            const int64_t     linear_cap   = std::min(max_mult, kLinearLimit);
            bool              capped_early = false;
            for (int64_t mult = 1; mult <= linear_cap; ++mult) {
                const int64_t v = mult * step;
                if (size_fn(v, k_) > impl_->tcm_size_) {
                    capped_early = true;
                    break;
                }
                push(v);
            }
            if (!capped_early && max_mult > kLinearLimit) {
                int64_t lo = kLinearLimit, hi = max_mult;
                while (lo < hi) {
                    const int64_t mid = lo + (hi - lo + 1) / 2;
                    if (size_fn(mid * step, k_) <= impl_->tcm_size_) {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                const int64_t fit_mult = lo;
                push(fit_mult * step);
                if (fit_mult > 1) {
                    push((fit_mult - 1) * step);
                    push((fit_mult / 2) * step);
                }
                for (int64_t mult = 32; mult <= fit_mult; mult *= 2) {
                    push(mult * step);
                    if (mult > fit_mult / 2) {
                        break;
                    }
                }
                for (const int64_t div : { 2, 3, 4, 6, 8 }) {
                    const int64_t mult = detail::CeilDivide(max_mult, div);
                    if (mult > 0 && mult <= fit_mult) {
                        push(mult * step);
                    }
                }
            }
        } else {
            for (const int64_t mult : { 2, 4, 8 }) {
                if (mult <= max_mult) {
                    push(mult * step);
                }
            }
        }
        std::sort(values.begin(), values.end());
        values.erase(std::unique(values.begin(), values.end()), values.end());
        return values;
    };

    bool             found     = false;
    double           best_cost = std::numeric_limits<double>::infinity();
    MatMulTileConfig best_cfg  = tile_config;

    for (const auto & [mt, nt] : grids) {
        const int64_t per_m   = Multiply(detail::CeilDivide(m_blocks, mt), mb);
        const int64_t per_n   = Multiply(detail::CeilDivide(n_blocks, nt), nb);
        const auto    m_cands = collect_tiles(mb, per_m, impl_->tile_a_to_tcm_size_);
        const auto    n_cands = collect_tiles(nb, per_n, impl_->tile_b_to_tcm_size_);
        for (const int64_t mi : m_cands) {
            for (const int64_t ni : n_cands) {
                MatMulTileConfig cand{ mi, ni, k_, mt, nt, false };
                const auto       eval = impl_->Evaluate(cand, mb, nb);
                if (!found || eval.cost < best_cost) {
                    found              = true;
                    best_cost          = eval.cost;
                    best_cfg           = cand;
                    best_cfg.prefer_nm = eval.prefer_nm;
                }
            }
        }
    }

    if (found) {
        tile_config.m_tile    = best_cfg.m_tile;
        tile_config.n_tile    = best_cfg.n_tile;
        tile_config.m_thread  = best_cfg.m_thread;
        tile_config.n_thread  = best_cfg.n_thread;
        tile_config.prefer_nm = best_cfg.prefer_nm;
    } else {
        tile_config.m_thread  = 1;
        tile_config.n_thread  = threads_;
        tile_config.prefer_nm = false;
    }
}

}  // namespace spacemit::operator_impl::detail
