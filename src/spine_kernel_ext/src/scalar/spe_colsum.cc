// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext::scalar {
template <typename T, typename C>
void spe_colsum(void *                 in,
                void *                 out,
                std::array<int64_t, 5> shape,
                int64_t                in_nc_stride,
                int64_t                out_nc_stride,
                int64_t                nb,
                T                      zp) {
    static_assert(std::is_same_v<T, int8_t> && std::is_same_v<C, int32_t>);
    if (nb < 0 || nb > shape[3]) {
        throw std::invalid_argument("colsum NB exceeds packed channel dimension");
    }
    const auto * input  = static_cast<const T *>(in);
    auto *       output = static_cast<C *>(out);
    for (int64_t nc = 0; nc < shape[0]; ++nc) {
        for (int64_t channel = 0; channel < nb; ++channel) {
            int64_t sum = 0;
            for (int64_t k0 = 0; k0 < shape[1]; ++k0) {
                for (int64_t k1 = 0; k1 < shape[2]; ++k1) {
                    for (int64_t k2 = 0; k2 < shape[4]; ++k2) {
                        const int64_t index =
                            nc * in_nc_stride + ((k0 * shape[2] + k1) * shape[3] + channel) * shape[4] + k2;
                        sum += input[index];
                    }
                }
            }
            const int64_t correction = -static_cast<int64_t>(zp) * sum;
            if (correction < std::numeric_limits<C>::min() || correction > std::numeric_limits<C>::max()) {
                throw std::overflow_error("quantized weight correction exceeds int32");
            }
            output[nc * out_nc_stride + channel] = static_cast<C>(correction);
        }
    }
}

template void spe_colsum<int8_t, int32_t>(void *, void *, std::array<int64_t, 5>, int64_t, int64_t, int64_t, int8_t);
}  // namespace mlir::speir::spekernel_ext::scalar
