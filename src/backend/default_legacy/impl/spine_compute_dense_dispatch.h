// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/impl/spine_block_ptr.h"
#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

struct SpineDenseDispatch : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    void *                 epilogue_buffer{ nullptr };
    int64_t                epilogue_buffer_size{ 0 };
    void *                 packed_mmz_buffer_realloc{ nullptr };
    std::array<int64_t, 4> epilogue_offset;
    bool                   fp16_epilogue{ false };
    int64_t                fused_with_binary{ 0 };

    bool dynamic_quantized{ false };
    bool static_quantized{ false };
    bool transB{ false };

    void *  pad_buffer{ nullptr };
    int64_t pad_buffer_size{ 0 };

    int64_t a_byte_size{ 0 };
    int64_t b_byte_size{ 0 };
    int64_t c_byte_size{ 0 };

    int64_t packed_a_buffer_size{ 0 };
    int64_t packed_b_buffer_size{ 0 };
    int64_t packed_c_buffer_size{ 0 };

    bool    epilogue_to_tcm{ false };
    int64_t epilogue_to_tcm_offset{ 0 };

    bool    packed_a_to_tcm{ false };
    int64_t packed_a_offset{ 0 };

    bool    packed_b_to_tcm{ false };
    int64_t packed_b_offset{ 0 };

    bool    packed_c_to_tcm{ false };
    int64_t packed_c_offset{ 0 };

    int64_t extra_tcm_size{ 0 };
    int64_t extra_tcm_offset{ 0 };

    // [nc, kc]
    BlockPtr<2> b_block_ptr{ 0, nullptr };

    void CopyEpilogueToTCM(SpineComputeContext * context, void * epilogue);

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    void SetActivationEpilogue(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                               SpineOperator *                   operator_impl,
                               void *                            epilogue);

    void SetMinMaxEpilogue(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                           SpineOperator *                   operator_impl,
                           void *                            epilogue);

    void SetLeakyReluEpilogue(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                              SpineOperator *                   operator_impl,
                              void *                            epilogue);

    void SetPadBuffer(SpineOperatorPackedTensor & feature_tensor_pkg);
};

}  // namespace spacemit::operators
