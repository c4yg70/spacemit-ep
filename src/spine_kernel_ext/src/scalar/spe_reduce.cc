// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>

#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext::scalar {
namespace {
using namespace reduce_detail;

template <Op op, Layout layout, typename T> void Reduce(Input<T> input, T * output, int64_t c, int64_t n) {
    if constexpr (op == Op::ReduceMean && std::is_integral_v<T>) {
        IntegerAverage<layout>(input, output, c, n);
    } else {
        for (int64_t ci = 0; ci < c; ++ci) {
            const auto value = [&](int64_t ni) {
                return input.template At<layout>(ci, ni);
            };
            if constexpr (op == Op::ReduceL2) {
                double sum = 0;
                for (int64_t start = 0; start < n;) {
                    const int64_t end  = start + std::min(n - start, kL2Block);
                    float         part = 0;
                    for (; start < end; ++start) {
                        const float x = static_cast<float>(value(start));
                        part += x * x;
                    }
                    sum += part;
                }
                output[ci] = static_cast<T>(std::sqrt(static_cast<float>(sum)));
            } else if constexpr (!kAdditive<op>) {
                // A data seed preserves all-NaN windows, infinities and signed extrema.
                T acc = value(0);
                for (int64_t ni = 1; ni < n; ++ni) {
                    const T x = value(ni);
                    if constexpr (std::is_integral_v<T>) {
                        acc = op == Op::ReduceMax ? std::max(acc, x) : std::min(acc, x);
                    } else {
                        using F   = std::conditional_t<std::is_same_v<T, double>, double, float>;
                        const F a = static_cast<F>(acc);
                        const F b = static_cast<F>(x);
                        acc       = static_cast<T>(op == Op::ReduceMax ? std::fmax(a, b) : std::fmin(a, b));
                    }
                }
                output[ci] = acc;
            } else if constexpr (std::is_integral_v<T>) {
                using U = std::make_unsigned_t<T>;
                U sum   = 0;
                for (int64_t ni = 0; ni < n; ++ni) {
                    sum = static_cast<U>(sum + static_cast<U>(value(ni)));
                }
                output[ci] = static_cast<T>(sum);
            } else {
                double sum = 0;
                for (int64_t ni = 0; ni < n; ++ni) {
                    sum += static_cast<double>(value(ni));
                }
                output[ci] = static_cast<T>(op == Op::ReduceMean ? sum / static_cast<double>(n) : sum);
            }
        }
    }
}

}  // namespace

template <typename in_type, typename out_type, spekernel::spe_reduce_op op>
void spe_reduce_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                   MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                   int64_t c,
                   int64_t n) {
    static_assert(std::is_same_v<in_type, out_type>);
    assert(c > 0 && n > 0);
    assert(in_stride[1] == sizeof(in_type) && out_stride[0] == sizeof(out_type));
    const reduce_detail::Input<in_type> input{ static_cast<const uint8_t *>(in) + in_offset, in_stride[0] };
    auto *                              output = reinterpret_cast<out_type *>(static_cast<uint8_t *>(out) + out_offset);
    if (c == 1 && in_stride[0] == sizeof(in_type)) {
        return Reduce<op, reduce_detail::Layout::CN>(input, output, c, n);
    }
    Reduce<op, reduce_detail::Layout::NC>(input, output, c, n);
}

template <typename in_type, typename out_type, spekernel::spe_reduce_op op>
void spe_reduce_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                   MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                   int64_t c,
                   int64_t n) {
    static_assert(std::is_same_v<in_type, out_type>);
    assert(c > 0 && n > 0);
    assert(in_stride[1] == sizeof(in_type) && out_stride[0] == sizeof(out_type));
    const reduce_detail::Input<in_type> input{ static_cast<const uint8_t *>(in) + in_offset, in_stride[0] };
    auto *                              output = reinterpret_cast<out_type *>(static_cast<uint8_t *>(out) + out_offset);
    Reduce<op, reduce_detail::Layout::CN>(input, output, c, n);
}

}  // namespace mlir::speir::spekernel_ext::scalar

SPE_REDUCE_NUMERIC_TYPES(SPE_INSTANTIATE_REDUCE, scalar)
SPE_INSTANTIATE_REDUCE_OP(scalar, float, ReduceL2)
SPE_INSTANTIATE_REDUCE_OP(scalar, _spe_fp16_, ReduceL2)
