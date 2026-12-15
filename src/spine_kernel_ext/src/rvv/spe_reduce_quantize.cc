// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "quantized_average.h"
#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {

// I8 inputs and zero points bound every partial and corrected sum by 255*n.
template <typename O>
bool CanVectorize(int64_t n, int64_t inner_stride, int64_t out_stride, int32_t in_zp, int32_t out_zp) {
    return inner_stride == 1 && out_stride == sizeof(O) && n <= std::numeric_limits<int32_t>::max() / 255 &&
           in_zp >= -128 && in_zp <= 127 && (!std::is_same_v<O, int8_t> || (out_zp >= -128 && out_zp <= 127));
}

// An i16 lane holds at most 256 signed bytes (-32768 .. 32512).
// Split rows into two independent chains and widen their sum to i32 before
// applying it to the running, zero-point-corrected result.
constexpr int64_t kSafeByteCount = 256;

inline vint32m4_t SumNc(const int8_t * row, int64_t pitch, int64_t n, int32_t correction, size_t vl) {
    // Seed with the odd last row, if any. This also handles n == 1
    // without setting up partial accumulators or switching vector widths.
    auto sum = __riscv_vmv_v_x_i32m4(correction, vl);
    if (n & 1) {
        const auto last = __riscv_vle8_v_i8m1(row + (n - 1) * pitch, vl);
        sum             = __riscv_vadd_vx_i32m4(__riscv_vsext_vf4_i32m4(last, vl), correction, vl);
    }
    // Alternate the v0/v1 and v2/v3 load pairs. Only preload a pair
    // after proving there are two more complete rows in the block.
    for (int64_t i = 0; i < n / 2; i += kSafeByteCount) {
        const auto * ptr   = row + (2 * i) * pitch;
        int64_t      pairs = std::min(n / 2 - i, kSafeByteCount);
        asm volatile(
            "vsetvli                zero, %[vl], e16, m2, ta, ma      \n\t"
            "vmv.v.i                v8, 0                             \n\t"
            "vmv.v.i                v10, 0                            \n\t"
            "vsetvli                zero, zero, e8, m1, ta, ma        \n\t"
            "vle8.v                 v0, (%[ptr])                      \n\t"
            "add                    %[ptr], %[ptr], %[pitch]          \n\t"
            "vle8.v                 v1, (%[ptr])                      \n\t"
            "add                    %[ptr], %[ptr], %[pitch]          \n\t"
            "addi                   %[pairs], %[pairs], -1            \n\t"
            "beqz                   %[pairs], 2f                      \n\t"
            "1:                                                       \n\t"
            "vle8.v                 v2, (%[ptr])                      \n\t"
            "add                    %[ptr], %[ptr], %[pitch]          \n\t"
            "vwadd.wv               v8, v8, v0                        \n\t"
            "vle8.v                 v3, (%[ptr])                      \n\t"
            "add                    %[ptr], %[ptr], %[pitch]          \n\t"
            "vwadd.wv               v10, v10, v1                      \n\t"
            "addi                   %[pairs], %[pairs], -1            \n\t"
            "beqz                   %[pairs], 3f                      \n\t"
            "vle8.v                 v0, (%[ptr])                      \n\t"
            "add                    %[ptr], %[ptr], %[pitch]          \n\t"
            "vwadd.wv               v8, v8, v2                        \n\t"
            "vle8.v                 v1, (%[ptr])                      \n\t"
            "add                    %[ptr], %[ptr], %[pitch]          \n\t"
            "vwadd.wv               v10, v10, v3                      \n\t"
            "addi                   %[pairs], %[pairs], -1            \n\t"
            "bnez                   %[pairs], 1b                      \n\t"
            "2:                                                       \n\t"
            "vwadd.wv               v8, v8, v0                        \n\t"
            "vwadd.wv               v10, v10, v1                      \n\t"
            "j                      4f                                \n\t"
            "3:                                                       \n\t"
            "vwadd.wv               v8, v8, v2                        \n\t"
            "vwadd.wv               v10, v10, v3                      \n\t"
            "4:                                                       \n\t"
            "vsetvli                zero, zero, e16, m2, ta, ma       \n\t"
            "vwadd.vv               v12, v8, v10                      \n\t"
            "vsetvli                zero, zero, e32, m4, ta, ma       \n\t"
            "vadd.vv                %[sum], %[sum], v12               \n\t"
            : [sum] "+&vr"(sum), [ptr] "+&r"(ptr), [pairs] "+&r"(pairs)
            : [vl] "r"(vl), [pitch] "r"(pitch)
            : "v0", "v1", "v2", "v3", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "memory");
    }
    return sum;
}

template <typename O>
void ReduceQuantizedNc(const int8_t *         input,
                       O *                    output,
                       int64_t                pitch,
                       int64_t                c,
                       int64_t                n,
                       QuantizedAverageParams params,
                       int32_t                out_zero_point) {
    for (int64_t ci = 0; ci < c;) {
        const size_t vl         = __riscv_vsetvl_e32m4(c - ci);
        const auto   a          = SumNc(input + ci, pitch, n, -params.colsum, vl);
        const auto   normalized = __riscv_vfmul_vf_f32m4(__riscv_vfcvt_f_x_v_f32m4(a, vl), params.scale, vl);
        if constexpr (std::is_same_v<O, int8_t>) {
            __riscv_vse8_v_i8m1(output + ci, QuantizeAverage(normalized, out_zero_point, vl), vl);
        } else if constexpr (std::is_same_v<O, float>) {
            __riscv_vse32_v_f32m4(output + ci, normalized, vl);
        } else {
            __riscv_vse16_v_f16m2(output + ci, __riscv_vfncvt_f_f_w_f16m2(normalized, vl), vl);
        }
        ci += vl;
    }
}

// Two rows share the strip bounds and use independent accumulators.
// e8,m2 and e16,m4 have equal capacity. Keep untouched lanes on the
// final strip and restore the initial VL for the widening reduction.
template <bool paired>
inline void SumCn(const int8_t * row, int64_t pitch, int64_t n, int32_t correction, int32_t & a, int32_t & b) {
    const int64_t limit = kSafeByteCount * __riscv_vsetvlmax_e8m2();
    a                   = correction;
    b                   = correction;
    for (int64_t ni = 0; ni < n; ni += limit) {
        const auto * src   = row + ni;
        const auto * other = paired ? src + pitch : src;
        int64_t      len   = std::min(n - ni, limit);
        int64_t      initial, vl;
        int32_t      sum_a, sum_b;
        asm volatile(
            "vsetivli               zero, 1, e32, m1, ta, ma            \n\t"
            "vmv.s.x                v6, zero                            \n\t"
            "vsetvli                %[initial], %[len], e16, m4, ta, ma \n\t"
            "vle8.v                 v0, (%[src])                        \n\t"
            ".if                    %c[paired]                          \n\t"
            "vle8.v                 v2, (%[other])                      \n\t"
            ".endif                                                     \n\t"
            "sub                    %[len], %[len], %[initial]          \n\t"
            "vsext.vf2              v8, v0                              \n\t"
            ".if                    %c[paired]                          \n\t"
            "vsext.vf2              v12, v2                             \n\t"
            ".endif                                                     \n\t"
            "beqz                   %[len], 2f                          \n\t"
            "mv                     %[vl], %[initial]                   \n\t"
            "1:                                                         \n\t"
            "add                    %[src], %[src], %[vl]               \n\t"
            ".if                    %c[paired]                          \n\t"
            "add                    %[other], %[other], %[vl]           \n\t"
            ".endif                                                     \n\t"
            "vsetvli                %[vl], %[len], e8, m2, tu, ma       \n\t"
            "vle8.v                 v0, (%[src])                        \n\t"
            ".if                    %c[paired]                          \n\t"
            "vle8.v                 v2, (%[other])                      \n\t"
            ".endif                                                     \n\t"
            "sub                    %[len], %[len], %[vl]               \n\t"
            "vwadd.wv               v8, v8, v0                          \n\t"
            ".if                    %c[paired]                          \n\t"
            "vwadd.wv               v12, v12, v2                        \n\t"
            ".endif                                                     \n\t"
            "bnez                   %[len], 1b                          \n\t"
            "vsetvli                zero, %[initial], e16, m4, ta, ma   \n\t"
            "2:                                                         \n\t"
            "vwredsum.vs            v4, v8, v6                          \n\t"
            ".if                    %c[paired]                          \n\t"
            "vwredsum.vs            v5, v12, v6                         \n\t"
            ".endif                                                     \n\t"
            "vsetivli               zero, 1, e32, m1, ta, ma            \n\t"
            "vmv.x.s                %[a], v4                            \n\t"
            ".if                    %c[paired]                          \n\t"
            "vmv.x.s                %[b], v5                            \n\t"
            ".endif                                                     \n\t"
            : [a] "=r"(sum_a), [b] "=r"(sum_b), [src] "+&r"(src), [other] "+&r"(other), [len] "+&r"(len),
              [initial] "=&r"(initial), [vl] "=&r"(vl)
            : [paired] "i"(paired)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "memory");
        a += sum_a;
        if constexpr (paired) {
            b += sum_b;
        }
    }
}

// CN finishes one scalar per row. Match QuantizeInt8Rne with the hardware
// conversion instead of a scalar floor() call. With an I8 zero point, both
// clamp bounds are exactly representable in F32.
template <typename O> inline O ConvertCn(int32_t centered_sum, float scale, int32_t out_zero_point) {
    if constexpr (std::is_same_v<O, int8_t>) {
        const float value = static_cast<float>(centered_sum) * scale;
        const float clamped =
            std::clamp(std::isnan(value) ? 0.f : value, -128.f - out_zero_point, 127.f - out_zero_point);
        int32_t rounded;
        asm("fcvt.w.s %0, %1, rne" : "=r"(rounded) : "f"(clamped));
        return static_cast<int8_t>(rounded + out_zero_point);
    } else {
        return reduce_detail::ConvertQuantizedReduction<O>(centered_sum, scale, out_zero_point);
    }
}

template <typename O>
void ReduceQuantizedCn(const int8_t *         input,
                       O *                    output,
                       int64_t                pitch,
                       int64_t                c,
                       int64_t                n,
                       QuantizedAverageParams params,
                       int32_t                out_zero_point) {
    int64_t ci = 0;
    int32_t a, b;
    for (; ci + 1 < c; ci += 2) {
        SumCn<true>(input + ci * pitch, pitch, n, -params.colsum, a, b);
        output[ci]     = ConvertCn<O>(a, params.scale, out_zero_point);
        output[ci + 1] = ConvertCn<O>(b, params.scale, out_zero_point);
    }
    if (ci < c) {
        SumCn<false>(input + ci * pitch, pitch, n, -params.colsum, a, b);
        output[ci] = ConvertCn<O>(a, params.scale, out_zero_point);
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
    if (!CanVectorize<out_type>(n, in_stride[1], out_stride[0], in_zero_point, out_zero_point)) {
        scalar::spe_reduce_quantize_nc<in_type, out_type, op>(in, in_offset, in_stride, out, out_offset, out_stride, c,
                                                              n, in_scale, in_zero_point, out_scale, out_zero_point);
        return;
    }
    const int64_t divisor = op == spekernel::spe_reduce_op::ReduceMean ? n : 1;
    const auto    params =
        reduce_detail::PrepareQuantizedReduction<out_type>(n, divisor, in_scale, in_zero_point, out_scale);
    const auto * input  = static_cast<const int8_t *>(in) + in_offset;
    auto *       output = reinterpret_cast<out_type *>(static_cast<uint8_t *>(out) + out_offset);
    if (c == 1 && in_stride[0] == sizeof(in_type)) {
        return ReduceQuantizedCn(input, output, in_stride[0], c, n, params, out_zero_point);
    }
    ReduceQuantizedNc(input, output, in_stride[0], c, n, params, out_zero_point);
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
    if (!CanVectorize<out_type>(n, in_stride[1], out_stride[0], in_zero_point, out_zero_point)) {
        scalar::spe_reduce_quantize_cn<in_type, out_type, op>(in, in_offset, in_stride, out, out_offset, out_stride, c,
                                                              n, in_scale, in_zero_point, out_scale, out_zero_point);
        return;
    }
    const int64_t divisor = op == spekernel::spe_reduce_op::ReduceMean ? n : 1;
    const auto    params =
        reduce_detail::PrepareQuantizedReduction<out_type>(n, divisor, in_scale, in_zero_point, out_scale);
    ReduceQuantizedCn(static_cast<const int8_t *>(in) + in_offset,
                      reinterpret_cast<out_type *>(static_cast<uint8_t *>(out) + out_offset), in_stride[0], c, n,
                      params, out_zero_point);
}

}  // namespace mlir::speir::spekernel_ext::rvv

SPE_REDUCE_QUANTIZE_INSTANCES(SPE_INSTANTIATE_QUANTIZED_REDUCE, rvv)
