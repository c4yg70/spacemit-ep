// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/impl/spine_compute_dense_storage.h"

namespace spacemit::operator_impl::detail {
enum class DenseLoopOrder { MN, NM };

inline constexpr int64_t kDensePackedACacheBudget = 4 * 1024 * 1024;
int64_t                  DensePackedACacheBytes(int64_t a_tile_bytes, int64_t m_loops, int64_t n_loops);

struct DenseSchedule {
    int64_t        m{ 0 }, n{ 0 }, k{ 0 }, groups{ 1 }, workers{ 1 };
    int64_t        mb{ 0 }, nb{ 0 }, kb{ 0 };
    int64_t        m_tile{ 0 }, n_tile{ 0 }, m_threads{ 1 }, n_threads{ 1 };
    int64_t        group_teams{ 1 }, team_workers{ 1 };
    DenseLoopOrder order{ DenseLoopOrder::MN };
    int64_t        a_bytes{ 0 }, b_bytes{ 0 }, bias_bytes{ 0 }, a_cache_bytes{ 0 }, shared_a_bytes{ 0 };
    int64_t        a_offset{ 0 }, bias_offset{ 0 }, a_cache_offset{ 0 };
    int64_t        worker_bytes{ 0 }, workspace_bytes{ 0 };
    DenseTcmLayout tcm;
};

struct DenseWorkerRange {
    int64_t group_begin{ 0 }, group_step{ 1 }, m_begin{ 0 }, m_end{ 0 }, n_begin{ 0 }, n_end{ 0 };
};

DenseSchedule    MakeDenseSchedule(int64_t                     m,
                                   int64_t                     n,
                                   int64_t                     k,
                                   int64_t                     groups,
                                   int64_t                     element_bytes,
                                   const DenseMetadataSize &   metadata_size,
                                   bool                        with_im2col,
                                   const ConvKernelConfig &    config,
                                   const NativeKernelOptions & options,
                                   bool                        allow_shared_packed_a = false,
                                   bool                        allow_a_cache         = false);
DenseWorkerRange GetDenseWorkerRange(const DenseSchedule & schedule, int64_t worker);
}  // namespace spacemit::operator_impl::detail
