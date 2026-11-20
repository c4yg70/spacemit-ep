// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <riscv_vector.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {

// Accumulate contiguous [channel, K2] strips along the flattened K0/K1 axis.
// Widen the i16 lanes before a block of i8 terms could overflow them.
vint32m4_t SumWeightRows(const int8_t * input, int64_t stride, int64_t rows, size_t vl) {
    constexpr auto rows_per_partial = std::numeric_limits<int16_t>::min() / std::numeric_limits<int8_t>::min();
    auto           total            = __riscv_vmv_v_x_i32m4(0, vl);
    for (int64_t row = 0; row < rows;) {
        const auto end     = row + std::min<int64_t>(rows - row, rows_per_partial);
        auto       partial = __riscv_vmv_v_x_i16m2(0, vl);
        for (; row < end; ++row) {
            partial = __riscv_vwadd_wv_i16m2(partial, __riscv_vle8_v_i8m1(input + row * stride, vl), vl);
        }
        total = __riscv_vwadd_wv_i32m4(total, partial, vl);
    }
    return total;
}

}  // namespace

template <typename T, typename C>
void spe_colsum(void *                 in,
                void *                 out,
                std::array<int64_t, 5> shape,
                int64_t                in_nc_stride,
                int64_t                out_nc_stride,
                int64_t                nb,
                T                      zp) {
    static_assert(std::is_same_v<T, int8_t> && std::is_same_v<C, int32_t>);
    const auto [nc, k0, k1, packed_nb, k2] = shape;
    if (nb < 0 || nb > packed_nb) {
        throw std::invalid_argument("colsum NB exceeds packed channel dimension");
    }
    if (!nb || nc <= 0) {
        return;
    }

    const int32_t multiplier = -static_cast<int32_t>(zp);
    auto *        output     = static_cast<int32_t *>(out);
    if (multiplier == 0) {
        for (int64_t block = 0; block < nc; ++block) {
            auto * dst = output + block * out_nc_stride;
            for (int64_t c = 0; c < nb;) {
                const auto vl = __riscv_vsetvl_e32m4(nb - c);
                __riscv_vse32_v_i32m4(dst + c, __riscv_vmv_v_x_i32m4(0, vl), vl);
                c += vl;
            }
        }
        return;
    }

    // The scalar path keeps its i64 accumulation and value-dependent checked
    // narrowing when the conservative vector bound cannot prove safety.
    constexpr auto max_weight = -static_cast<int32_t>(std::numeric_limits<int8_t>::min());
    const auto     magnitude  = multiplier < 0 ? -multiplier : multiplier;
    const int64_t  max_terms  = std::numeric_limits<int32_t>::max() / (max_weight * magnitude);
    if (k0 <= 0 || k1 <= 0 || k2 <= 0 || k1 > max_terms / k2 || k0 > max_terms / k2 / k1) {
        scalar::spe_colsum<T, C>(in, out, shape, in_nc_stride, out_nc_stride, nb, zp);
        return;
    }

    const auto *  input      = static_cast<const int8_t *>(in);
    const int64_t rows       = k0 * k1;
    const int64_t row_stride = packed_nb * k2;
    const int64_t lanes      = __riscv_vsetvlmax_e8m1();
    const auto    seed       = __riscv_vmv_v_x_i32m1(0, 1);
    for (int64_t block = 0; block < nc; ++block) {
        const auto * src = input + block * in_nc_stride;
        auto *       dst = output + block * out_nc_stride;
        if (k2 > lanes) {
            for (int64_t c = 0; c < nb; ++c) {
                auto sum = seed;
                for (int64_t k = 0; k < k2;) {
                    const auto vl    = std::min(k2 - k, lanes);
                    const auto accum = SumWeightRows(src + c * k2 + k, row_stride, rows, vl);
                    sum              = __riscv_vredsum_vs_i32m4_i32m1(accum, sum, vl);
                    k += vl;
                }
                dst[c] = multiplier * __riscv_vmv_x_s_i32m1_i32(sum);
            }
            continue;
        }
        for (int64_t c = 0; c < nb;) {
            const auto count = std::min(nb - c, lanes / k2);
            const auto vl    = count * k2;
            const auto accum = SumWeightRows(src + c * k2, row_stride, rows, vl);
            if (k2 == 1) {
                __riscv_vse32_v_i32m4(dst + c, __riscv_vmul_vx_i32m4(accum, multiplier, vl), vl);
            } else {
                for (int64_t i = 0; i < count; ++i) {
                    const auto strip = __riscv_vslidedown_vx_i32m4(accum, i * k2, k2);
                    const auto sum   = __riscv_vredsum_vs_i32m4_i32m1(strip, seed, k2);
                    dst[c + i]       = multiplier * __riscv_vmv_x_s_i32m1_i32(sum);
                }
            }
            c += count;
        }
    }
}

template void spe_colsum<int8_t, int32_t>(void *, void *, std::array<int64_t, 5>, int64_t, int64_t, int64_t, int8_t);
}  // namespace mlir::speir::spekernel_ext::rvv
