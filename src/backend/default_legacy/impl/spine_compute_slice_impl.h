// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

struct SpineSliceImpl : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    enum class Mode { Element, RowMemcpy, Memcpy2D };

    using kernel_function_def = std::function<void(void *, void *, int64_t, int64_t)>;

    kernel_function_def kernel_function;

    int64_t type_size{ 0 };

    SpineDims input_dims;
    SpineDims output_dims;
    SpineDims input_strides;
    SpineDims output_strides;

    std::vector<int64_t> starts_full;
    std::vector<int64_t> steps_full;

    Mode mode{ Mode::Element };

    int64_t work_items{ 0 };

    int64_t rows{ 0 };
    int64_t row_width_elems{ 0 };
    int64_t row_bytes{ 0 };

    int64_t blocks{ 0 };
    int64_t height{ 0 };
    int64_t width_elems{ 0 };
    int64_t src_row_stride_bytes{ 0 };
    int64_t dst_row_stride_bytes{ 0 };

    SpineDims            row_dims;
    std::vector<int64_t> row_strides;

    SpineDims            prefix_dims;
    std::vector<int64_t> prefix_strides;

    mlir::speir::spekernel::spe_memcpy2d_function_def memcpy2d_fn;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override;
};

}  // namespace spacemit::operators
