// Copyright (c) 2025 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default/impl/spine_compute_dense_analysis.h"

#include "spacemit_ep_core.h"
#include "utils/utils.h"

// Candidate ordering and workload scores follow legacy. Residency is evaluated
// through the same resource contract used by execution.
namespace spacemit::operator_impl::detail {

namespace {}  // namespace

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
                           const MatMulTileAnalysis::storage_placement_func & placement) :
        m_(m),
        n_(n),
        k_(k),
        threads_(threads),
        tcm_size_(tcm_size),
        core_arch_id_(core_arch_id),
        metadata_size_(metadata_size),
        placement_(placement) {
        tile_a_to_tcm_size_ = tile_a_to_tcm_size;
        tile_b_to_tcm_size_ = tile_b_to_tcm_size;
    }

    int64_t ComputationIntensityOnCacheAnalysis(MatMulTileConfig & tiling_config) {
        int64_t score = 0;

        const int64_t tcm_latency_factor = 1;
        const int64_t ddr_latency_factor = 20;

        const auto m_tile = tiling_config.m_tile;
        const auto n_tile = tiling_config.n_tile;

        const auto a_to_tcm_size = tile_a_to_tcm_size_(m_tile, tiling_config.k_tile);
        const auto b_to_tcm_size = tile_b_to_tcm_size_(n_tile, tiling_config.k_tile);
        const auto metadata      = metadata_size_(m_tile, n_tile);
        const auto placement     = placement_ ?
                                       placement_(a_to_tcm_size, b_to_tcm_size, metadata) :
                                       PlaceDenseStorage(a_to_tcm_size, b_to_tcm_size, metadata, tcm_size_, core_arch_id_);

        const auto per_thread_m = ::spacemit::utils::ceil_divide(m_, tiling_config.m_thread);
        const auto per_thread_n = ::spacemit::utils::ceil_divide(n_, tiling_config.n_thread);

        auto m_loop = ::spacemit::utils::ceil_divide(per_thread_m, m_tile);
        auto n_loop = ::spacemit::utils::ceil_divide(per_thread_n, n_tile);

        const int64_t shared_n_thread = 1;

        if (placement.b_offset >= 0) {
            n_loop = ::spacemit::utils::ceil_divide(per_thread_n, n_tile * shared_n_thread);
            if ((n_tile * shared_n_thread - per_thread_n) > 0) {
                score += (n_tile * shared_n_thread - per_thread_n) * tiling_config.k_tile / 1024;
            }
        }

        if (m_tile > per_thread_m) {
            score += (m_tile - per_thread_m) * tiling_config.k_tile;
        }

        auto a_to_tcm_score = [&]() {
            if (m_loop > 1) {
                score += tcm_latency_factor * (per_thread_m * tiling_config.k_tile) * n_loop;
            } else {
                score += tcm_latency_factor * (per_thread_m * tiling_config.k_tile);
            }
        };

        auto a_to_ddr_score = [&]() {
            if (m_loop > 1) {
                score += ddr_latency_factor * (per_thread_m * tiling_config.k_tile) * n_loop;
            } else {
                score += ddr_latency_factor * (per_thread_m * tiling_config.k_tile);
            }
        };

        auto b_to_tcm_score = [&]() {
            score += tcm_latency_factor * (n_loop * n_tile * tiling_config.k_tile);
        };

        auto b_to_ddr_score = [&]() {
            score += ddr_latency_factor * (n_loop * n_tile * tiling_config.k_tile);
        };

        if (placement.a_offset >= 0) {
            a_to_tcm_score();
        } else {
            a_to_ddr_score();
        }
        if (placement.b_offset >= 0) {
            b_to_tcm_score();
        } else {
            b_to_ddr_score();
        }
        if (placement.a_offset >= 0 || placement.b_offset >= 0) {
            // A read-only tail may overlap B; count the occupied span once.
            const auto used = std::max(placement.a_offset >= 0 ? placement.a_offset + a_to_tcm_size : 0,
                                       placement.b_offset >= 0 ? placement.b_offset + b_to_tcm_size : 0);
            score += std::max<int64_t>(0, placement.data_capacity - used) / 1024;
        }

        return std::max(score, int64_t{ 0 });
    }

    int64_t WorkloadBalancedAnalysis(MatMulTileConfig & tiling_config) {
        int64_t score = 0;

        auto m_tile = tiling_config.m_tile;
        auto n_tile = tiling_config.n_tile;

        auto per_thread_m = ::spacemit::utils::ceil_divide(m_, tiling_config.m_thread);
        auto per_thread_n = ::spacemit::utils::ceil_divide(n_, tiling_config.n_thread);

        auto m_loop = ::spacemit::utils::ceil_divide(per_thread_m, m_tile);
        auto n_loop = ::spacemit::utils::ceil_divide(per_thread_n, n_tile);

        auto m_task_wasted = ((m_loop * m_tile - per_thread_m) * (tiling_config.m_thread - 1) +
                              per_thread_m * tiling_config.m_thread - m_) *
                             per_thread_n;

        auto n_task_wasted = ((n_loop * n_tile - per_thread_n) * (tiling_config.n_thread - 1) +
                              per_thread_n * tiling_config.n_thread - n_) *
                             per_thread_m;

        score += (m_task_wasted + n_task_wasted);

        return std::max(score, int64_t{ 0 });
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
                                       const storage_placement_func & placement) :
    m_(m),
    n_(n),
    k_(k),
    threads_(threads),
    core_arch_id_(core_arch_id) {
    impl_ = new MatMulTileAnalysisImpl(m, n, k, threads, tile_a_to_tcm_size, tile_b_to_tcm_size, tcm_size, core_arch_id,
                                       metadata_size, placement);
}

MatMulTileAnalysis::~MatMulTileAnalysis() {
    delete impl_;
    impl_ = nullptr;
}

void MatMulTileAnalysis::BestTileConfig(MatMulTileConfig & tile_config) {
    const int64_t mb = tile_config.m_tile;
    const int64_t nb = tile_config.n_tile;
    const int64_t kb = tile_config.k_tile;

    std::vector<MatMulTileConfig>       tile_candidate;
    std::vector<std::array<int64_t, 2>> tile_score;
    size_t candidate_size = ::spacemit::utils::ceil_divide(m_, mb) * ::spacemit::utils::ceil_divide(n_, nb) + 16;
    tile_candidate.reserve(candidate_size);
    tile_score.reserve(candidate_size);

    int64_t mi = 0, ni = 0;

    auto align_m = ::spacemit::utils::ceil_align(m_, mb);
    auto align_n = ::spacemit::utils::ceil_align(n_, nb);

    // For M threads
    mi = 0;
    do {
        mi += mb;
        ni = 0;
        do {
            ni += nb;
            if (mi * threads_ <= align_m) {
                tile_score.emplace_back(std::array<int64_t, 2>({ tile_candidate.size(), 0 }));
                tile_candidate.emplace_back(
                    MatMulTileConfig{ .m_tile = mi, .n_tile = ni, .k_tile = k_, .m_thread = threads_, .n_thread = 1 });
            }
        } while (ni <= align_n);
    } while ((mi * threads_) <= align_m);

    // For N threads
    if (threads_ > 1 || tile_score.size() == 0) {
        mi = 0;
        do {
            mi += mb;
            ni = 0;
            do {
                ni += nb;
                if (ni * threads_ <= align_n) {
                    tile_score.emplace_back(std::array<int64_t, 2>({ tile_candidate.size(), 0 }));
                    tile_candidate.emplace_back(MatMulTileConfig{
                        .m_tile = mi, .n_tile = ni, .k_tile = k_, .m_thread = 1, .n_thread = threads_ });
                }
            } while ((ni * threads_) <= align_n);
        } while (mi <= align_m);
    }

    int64_t sel_end = tile_score.size();

    if (sel_end > 1) {
        for (int64_t i = 0; i < sel_end; i++) {
            auto & tile_score_item = tile_score[i];
            tile_score_item[1]     = impl_->WorkloadBalancedAnalysis(tile_candidate[tile_score_item[0]]);
        }
        std::stable_sort(
            tile_score.begin(), tile_score.begin() + sel_end,
            [](std::array<int64_t, 2> score0, std::array<int64_t, 2> score1) { return score0[1] < score1[1]; });

        auto min_score  = tile_score[0][1];
        auto mid_score  = tile_score[sel_end / 2][1];
        auto score_thre = (min_score + mid_score) / 2;

        sel_end = 0;
        for (auto & tile_score_item : tile_score) {
            if (tile_score_item[1] <= score_thre) {
                sel_end++;
            } else {
                break;
            }
        }
    }

    if (sel_end > 1) {
        for (int64_t i = 0; i < sel_end; i++) {
            auto & tile_score_item = tile_score[i];
            tile_score_item[1]     = impl_->ComputationIntensityOnCacheAnalysis(tile_candidate[tile_score_item[0]]);
        }
        std::stable_sort(
            tile_score.begin(), tile_score.begin() + sel_end,
            [](std::array<int64_t, 2> score0, std::array<int64_t, 2> score1) { return score0[1] < score1[1]; });
    }

    if (tile_score.size() > 0) {
        int64_t sel_index    = tile_score[0][0];
        tile_config.m_tile   = tile_candidate[sel_index].m_tile;
        tile_config.n_tile   = tile_candidate[sel_index].n_tile;
        tile_config.m_thread = tile_candidate[sel_index].m_thread;
        tile_config.n_thread = tile_candidate[sel_index].n_thread;
    } else {
        tile_config.m_thread = 1;
        tile_config.n_thread = threads_;
    }
}

}  // namespace spacemit::operator_impl::detail
