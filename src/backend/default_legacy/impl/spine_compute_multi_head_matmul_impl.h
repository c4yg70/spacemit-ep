// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/impl/spine_compute_dense_impl.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

struct SpineMultiHeadMatMulImpl : SpineGemmDispatchMMT4D {
    using SpineGemmDispatchMMT4D::SpineGemmDispatchMMT4D;

    enum class TransposeACase : uint8_t {
        Identity,
        A0213,
    };

    enum class TransposeBCase : uint8_t {
        Identity,
        B0132,
        B0213,
        B0231,
    };

    enum class TransposeCCase : uint8_t {
        Identity,
        C0213,
    };

    void ReDispatch(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override;

    bool Support(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override;

    bool SpecialLayout(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override;

    void SetGemmShapeInfo(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override;

    void SetFunctionPackB(SpineDefaultLegacyGraphExecutor &,
                          SpineOperator *,
                          const uint64_t pack_core_info_u64) override;

    void PackOnlineWeight(SpineComputeContext *, SpineOperatorPackedTensor *) override;

    void PackOnlineRowSum(SpineComputeContext *, SpineOperatorPackedTensor *, void *) override;

    BlockPtr<2> MakeThreadedABlockPtr(SpineOperatorPackedTensor & a_tensor_pkg,
                                      int8_t *                    a_ptr,
                                      int64_t                     batch_index,
                                      int64_t                     threaded_m_tile) override;

    BlockPtr<2> MakeThreadedCBlockPtr(SpineOperatorPackedTensor & c_tensor_pkg,
                                      int8_t *                    c_ptr,
                                      int64_t                     batch_index,
                                      int64_t                     threaded_m_tile,
                                      int64_t                     threaded_n_tile) override;

    SpineDims final_transpose_a_{};
    SpineDims final_transpose_b_{};
    SpineDims final_transpose_c_{};
    SpineDims batch_index_map_{};

    TransposeACase transpose_a_case_{ TransposeACase::Identity };
    TransposeBCase transpose_b_case_{ TransposeBCase::B0132 };
    TransposeCCase transpose_c_case_{ TransposeCCase::Identity };

    int64_t batch_count_{ 0 };
    int64_t head_count_{ 0 };
    int64_t batch_stride_{ 0 };
    int64_t head_stride_{ 0 };
    int64_t n_stride_{ 0 };
    int64_t k_stride_{ 0 };
};

}  // namespace spacemit::operators
