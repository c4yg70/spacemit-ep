// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once
#include "backend/default/impl/spine_compute_dense_storage.h"
#include "core/target_hardware_profile.h"

// Physical-time Roofline cost model shared across GEMM and Conv schedules.
// Residency is evaluated through the same storage placement contract used at
// execution time, and hardware bandwidth/throughput parameters come from the
// shared per-target TargetHardwareProfile table.
namespace spacemit::operator_impl::detail {

struct MatMulTileConfig {
    int64_t m_tile{ 0 };
    int64_t n_tile{ 0 };
    int64_t k_tile{ 0 };
    int64_t m_thread{ 1 };
    int64_t n_thread{ 1 };
    bool    prefer_nm{ false };
};

struct DenseAnalysisOptions {
    int64_t                                         element_bytes{ 1 };
    double                                          ops_per_mnk{ 2.0 };
    // Number of micro-kernel reads of each B panel per M block (1 for GEMM / Conv1D,
    // ceil(ow / mb) for DirectConv2D where M iterates over output height only).
    int64_t                                         b_reuse_per_m_block{ 1 };
    bool                                            allow_shared_packed_a{ false };
    bool                                            allow_a_cache{ false };
    bool                                            allow_nm{ true };
    bool                                            allow_2d_grid{ false };
    bool                                            with_im2col{ false };
    const ::spacemit::core::TargetHardwareProfile * profile{ nullptr };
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
                       const storage_placement_func & placement = {},
                       const DenseAnalysisOptions &   options   = {});
    ~MatMulTileAnalysis();
    void BestTileConfig(MatMulTileConfig & tile_config);

  private:
    struct MatMulTileAnalysisImpl;
    MatMulTileAnalysisImpl * impl_{ nullptr };
    int64_t                  m_{ 0 };
    int64_t                  n_{ 0 };
    int64_t                  k_{ 0 };
    int64_t                  threads_{ 1 };
};

}  // namespace spacemit::operator_impl::detail
