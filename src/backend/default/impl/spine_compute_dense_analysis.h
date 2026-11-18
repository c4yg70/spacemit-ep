// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once
#include "backend/default/impl/spine_compute_dense_storage.h"

// Retain legacy candidate ordering and workload scores; actual storage placement
// determines residency for the cache score.
namespace spacemit::operator_impl::detail {

struct MatMulTileConfig {
    int64_t m_tile{ 0 };
    int64_t n_tile{ 0 };
    int64_t k_tile{ 0 };
    int64_t m_thread{ 1 };
    int64_t n_thread{ 1 };
};

class MatMulTileAnalysis {
  public:
    using tile_to_tcm_size_func  = std::function<int64_t(int64_t, int64_t)>;
    using storage_placement_func = std::function<DenseTcmLayout(int64_t, int64_t, int64_t)>;
    MatMulTileAnalysis(int64_t                        m,
                       int64_t                        n,
                       int64_t                        k,
                       int64_t                        threads,
                       const tile_to_tcm_size_func &  tile_a_to_tcm_size,
                       const tile_to_tcm_size_func &  tile_b_to_tcm_size,
                       const int64_t                  tcm_size,
                       const SpineCoreArchID          core_arch_id,
                       const DenseMetadataSize &      metadata_size,
                       const storage_placement_func & placement = {});
    ~MatMulTileAnalysis();
    void BestTileConfig(MatMulTileConfig & tile_config);

  private:
    struct MatMulTileAnalysisImpl;
    MatMulTileAnalysisImpl * impl_{ nullptr };
    int64_t                  m_{ 0 };
    int64_t                  n_{ 0 };
    int64_t                  k_{ 0 };
    int64_t                  threads_{ 1 };
    SpineCoreArchID          core_arch_id_{ SpineCoreArchID::CoreArchA60 };
};

}  // namespace spacemit::operator_impl::detail
