// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext::scalar {
namespace {

template <typename O>
void ReduceQuantized(const int8_t *         input,
                     uint8_t *              output,
                     int64_t                c_stride,
                     int64_t                n_stride,
                     int64_t                out_stride,
                     int64_t                c,
                     int64_t                n,
                     QuantizedAverageParams params,
                     int32_t                out_zero_point) {
    for (int64_t ci = 0; ci < c; ++ci) {
        int64_t sum = 0;
        for (int64_t ni = 0; ni < n; ++ni) {
            sum += input[ci * c_stride + ni * n_stride];
        }
        *reinterpret_cast<O *>(output + ci * out_stride) =
            reduce_detail::ConvertQuantizedReduction<O>(sum - params.colsum, params.scale, out_zero_point);
    }
}

}  // namespace

template <typename in_type, typename out_type, spekernel::spe_reduce_op op>
void spe_reduce_quantize_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                            MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                            int64_t c,
                            int64_t n,
                            float   in_scale,
                            int32_t in_zero_point,
                            float   out_scale,
                            int32_t out_zero_point) {
    static_assert(std::is_same_v<in_type, int8_t>);
    static_assert(op == spekernel::spe_reduce_op::ReduceMean || op == spekernel::spe_reduce_op::ReduceSum);
    const int64_t divisor = op == spekernel::spe_reduce_op::ReduceMean ? n : 1;
    const auto    params =
        reduce_detail::PrepareQuantizedReduction<out_type>(n, divisor, in_scale, in_zero_point, out_scale);
    ReduceQuantized<out_type>(static_cast<const int8_t *>(in) + in_offset, static_cast<uint8_t *>(out) + out_offset,
                              in_stride[1], in_stride[0], out_stride[0], c, n, params, out_zero_point);
}

template <typename in_type, typename out_type, spekernel::spe_reduce_op op>
void spe_reduce_quantize_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                            MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                            int64_t c,
                            int64_t n,
                            float   in_scale,
                            int32_t in_zero_point,
                            float   out_scale,
                            int32_t out_zero_point) {
    static_assert(std::is_same_v<in_type, int8_t>);
    static_assert(op == spekernel::spe_reduce_op::ReduceMean || op == spekernel::spe_reduce_op::ReduceSum);
    const int64_t divisor = op == spekernel::spe_reduce_op::ReduceMean ? n : 1;
    const auto    params =
        reduce_detail::PrepareQuantizedReduction<out_type>(n, divisor, in_scale, in_zero_point, out_scale);
    ReduceQuantized<out_type>(static_cast<const int8_t *>(in) + in_offset, static_cast<uint8_t *>(out) + out_offset,
                              in_stride[0], in_stride[1], out_stride[0], c, n, params, out_zero_point);
}

}  // namespace mlir::speir::spekernel_ext::scalar

SPE_REDUCE_QUANTIZE_INSTANCES(SPE_INSTANTIATE_QUANTIZED_REDUCE, scalar)
